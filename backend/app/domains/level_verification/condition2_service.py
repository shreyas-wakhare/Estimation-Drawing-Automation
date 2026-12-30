"""Condition 2 (Pile Cap / Pile Layout) Stage 3 Verification Service Operations.

Handles:
- Global Stage 3 defaults updates (`Datum / Offset`, `GWT`, default `PCC = 0.15m`,
  optional `Roadbase` & `Plot Area`) with strict guarded recalculation so already-ticked
  (`✓`) verified piles are NEVER silently overwritten unless `recalculate_verified=True`.
- Manual pile/cap creation (`POST /piles`), per-row 4-field edits + `✓` / `✗` actions
  (`PATCH /piles/{pile_id}`), and deletion (`DELETE /piles/{pile_id}`).
- Exact `Decimal` (`0.01 m`, `ROUND_HALF_UP`) excavation level, drawdown, and net polygon
  area synchronization with `EstimationWorkspace`.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy.orm import Session

from app.domains.drawing_extraction.callout_layout import compute_collision_free_labels
from app.domains.drawing_extraction.condition2_pile_extractor import (
    compute_condition2_excavation_level,
    sort_pile_items_shallowest_first,
)
from app.domains.drawing_extraction.zone_detector import resolve_polygon_nesting_and_net_areas
from app.domains.estimations.service import get_estimation_record
from app.domains.level_verification.color_assigner import assign_level_color
from app.domains.level_verification.models import EstimationWorkspaceStateRecord
from app.domains.level_verification.service import (
    DocumentNotFoundError,
    _get_or_create_workspace_state,
    _parse_pile_defaults,
    _parse_pile_items,
    get_workspace,
)
from app.domains.level_verification.sorter import (
    LEVEL_MERGE_TOLERANCE_M,
    attach_zone_metrics_to_levels,
    compute_required_drawdown_m,
    quantize_m,
)
from app.domains.soil_analysis.schemas import SoilData
from app.schemas.canonical import (
    Condition2DefaultsConfig,
    Condition2DefaultsUpdateRequest,
    ConfidenceLevel,
    CreatePileItemRequest,
    DatumStatus,
    DetectionSource,
    DrawingExtractionMode,
    EstimationWorkspace,
    LevelPin,
    PileCapItem,
    PileVerificationStatus,
    PlotZone,
    SiteDatumMode,
    UniqueLevel,
    UpdatePileItemRequest,
)


def _sync_condition2_workspace_from_piles(
    state: EstimationWorkspaceStateRecord,
    pile_items: list[PileCapItem],
    pile_defaults: Condition2DefaultsConfig,
    gwt_dmd: Decimal | None,
) -> None:
    """Re-sort Condition 2 piles shallowest->deepest and sync levels, zones, and pins atomically."""
    existing_zones = [
        PlotZone.model_validate(item) for item in json.loads(state.zones_json or "[]")
    ]
    existing_pins = [
        LevelPin.model_validate(item) for item in json.loads(state.pins_json or "[]")
    ]

    sorted_piles = sort_pile_items_shallowest_first(pile_items)

    # Map every zone_id to its owning pile item
    zone_owner: dict[str, PileCapItem] = {}
    for pile in sorted_piles:
        for zid in pile.zone_ids:
            zone_owner[zid] = pile

    # Group active (non-excluded) computed piles into canonical shallowest->deepest UniqueLevel rows.
    # Keep unverified optional Raft rows isolated when active pile-cap rows exist so Rafts stay
    # uncolored by default until explicitly verified (✓) by the engineer.
    def _is_optional_unverified_raft(pile: PileCapItem) -> bool:
        return pile.pile_tag.strip().upper().startswith("RAFT") and not pile.is_verified

    has_non_raft_computed = any(
        not p.is_excluded
        and p.computed_excavation_level_dmd is not None
        and not p.pile_tag.strip().upper().startswith("RAFT")
        for p in sorted_piles
    )

    computed_active = [
        p
        for p in sorted_piles
        if not p.is_excluded
        and p.computed_excavation_level_dmd is not None
        and not (has_non_raft_computed and _is_optional_unverified_raft(p))
    ]
    computed_active.sort(
        key=lambda p: p.computed_excavation_level_dmd or Decimal("-9999"),
        reverse=True,
    )

    merged_clusters: list[tuple[Decimal, list[PileCapItem]]] = []
    for p in computed_active:
        elev = quantize_m(p.computed_excavation_level_dmd or Decimal("0.00"))
        if merged_clusters and abs(merged_clusters[-1][0] - elev) <= LEVEL_MERGE_TOLERANCE_M:
            merged_clusters[-1][1].append(p)
        else:
            merged_clusters.append((elev, [p]))

    pile_id_to_level: dict[str, UniqueLevel] = {}
    synced_levels: list[UniqueLevel] = []
    used_level_colors: set[str] = set()
    for idx, (q_elev, members) in enumerate(merged_clusters):
        level_id = f"Level {idx + 1:02d}"
        primary = members[0]
        # Prefer a verified/non-slate member color if available; avoid duplicate colors across levels
        chosen_color = primary.color_hex.upper()
        if chosen_color == "#64748B" or chosen_color in used_level_colors:
            chosen_color = assign_level_color(idx, used_level_colors).upper()
        used_level_colors.add(chosen_color)
        tags: list[str] = []
        all_pin_ids: list[str] = []
        for m in members:
            if m.pile_tag not in tags:
                tags.append(m.pile_tag)
            for pid in m.pin_ids:
                if pid not in all_pin_ids:
                    all_pin_ids.append(pid)
        raw_exc = (
            quantize_m(
                primary.top_level_m
                - abs(primary.thickness_m)
                - abs(primary.pcc_thickness_m)
                - abs(primary.roadbase_thickness_m)
            )
            if primary.top_level_m is not None and primary.thickness_m is not None
            else q_elev
        )
        drawdown = compute_required_drawdown_m(gwt_dmd, q_elev)
        lvl = UniqueLevel(
            level_id=level_id,
            excavation_level_dmd=q_elev,
            raw_elevation_m=raw_exc,
            datum_offset_m=primary.datum_offset_m,
            source_member_tag=", ".join(tags)[:200],
            required_drawdown_m=drawdown,
            color_hex=chosen_color,
            x_ratio=primary.x_ratio,
            y_ratio=primary.y_ratio,
            detection_source=primary.detection_source,
            pin_ids=all_pin_ids,
            zone_ids=[],
            zones_count=0,
            net_area_sqm=Decimal("0.00"),
            confidence=(
                ConfidenceLevel.HIGH if all(m.is_verified for m in members) else primary.confidence
            ),
            needs_review=not all(m.is_verified for m in members),
            formula_audit=primary.formula_audit,
            pile_tag=primary.pile_tag,
            top_level_m=primary.top_level_m,
            thickness_m=primary.thickness_m,
            pcc_thickness_m=primary.pcc_thickness_m,
            roadbase_thickness_m=primary.roadbase_thickness_m,
            verification_status=primary.verification_status,
            is_verified=all(m.is_verified for m in members),
            is_excluded=False,
            computed_excavation_level_dmd=q_elev,
        )
        synced_levels.append(lvl)
        for m in members:
            pile_id_to_level[m.pile_id] = lvl

    # Update zones with unified per-level color & elevation and recompute nested net areas
    updated_zones: list[PlotZone] = []
    for z in existing_zones:
        owner = zone_owner.get(z.zone_id)
        if owner is None:
            updated_zones.append(z)
            continue
        lvl = pile_id_to_level.get(owner.pile_id)
        updated_zones.append(
            z.model_copy(
                update={
                    "level_id": lvl.level_id if lvl is not None else owner.pile_id,
                    "source_tag": owner.pile_tag,
                    "excavation_level_dmd": (
                        lvl.excavation_level_dmd
                        if lvl is not None
                        else (owner.computed_excavation_level_dmd or Decimal("0.00"))
                    ),
                    "datum_offset_m": owner.datum_offset_m,
                    "color_hex": (lvl.color_hex if lvl is not None else owner.color_hex).upper(),
                }
            )
        )

    resolved_zones = resolve_polygon_nesting_and_net_areas(updated_zones)
    resolved_zones = compute_collision_free_labels(resolved_zones, force_recompute=False)
    zone_area_by_id = {z.zone_id: z.area_sqm for z in resolved_zones}

    final_piles: list[PileCapItem] = []
    for p in sorted_piles:
        net_area = quantize_m(
            sum((zone_area_by_id.get(zid, Decimal("0.00")) for zid in p.zone_ids), Decimal("0.00"))
        )
        lvl = pile_id_to_level.get(p.pile_id)
        final_piles.append(
            p.model_copy(
                update={
                    "color_hex": (lvl.color_hex if lvl is not None else p.color_hex).upper(),
                    "zones_count": len(p.zone_ids),
                    "net_area_sqm": net_area,
                }
            )
        )

    # Sync pins with latest pile elevations
    pin_owner: dict[str, PileCapItem] = {}
    for p in final_piles:
        for pid in p.pin_ids:
            pin_owner[pid] = p

    updated_pins: list[LevelPin] = []
    for pin in existing_pins:
        owner = pin_owner.get(pin.pin_id)
        if owner is None:
            updated_pins.append(pin)
            continue
        updated_pins.append(
            pin.model_copy(
                update={
                    "level_id": owner.pile_id,
                    "excavation_level_dmd": owner.computed_excavation_level_dmd or Decimal("0.00"),
                }
            )
        )

    enriched_levels = attach_zone_metrics_to_levels(synced_levels, resolved_zones)
    state.pile_items_json = json.dumps([p.model_dump(mode="json") for p in final_piles])
    state.pile_defaults_json = pile_defaults.model_dump_json()
    state.levels_json = json.dumps([lvl.model_dump(mode="json") for lvl in enriched_levels])
    state.zones_json = json.dumps([z.model_dump(mode="json") for z in resolved_zones])
    state.pins_json = json.dumps([p.model_dump(mode="json") for p in updated_pins])


def update_condition2_defaults(
    db: Session,
    estimation_id: str,
    payload: Condition2DefaultsUpdateRequest,
) -> EstimationWorkspace:
    """Update Condition 2 Stage 3 global defaults with guarded recalculation for verified rows.

    When `payload.recalculate_verified` is False, ONLY un-ticked (`PENDING`) rows are updated;
    already-verified (`✓`) rows preserve their locked elevation/PCC/roadbase/drawdown values.
    When `payload.recalculate_verified` is True, all non-excluded rows recalculate cleanly.
    """
    get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    prev_defaults = _parse_pile_defaults(state) or Condition2DefaultsConfig()
    new_defaults = Condition2DefaultsConfig(
        datum_mode=payload.datum_mode,
        datum_offset_m=payload.datum_offset_m,
        datum_label=payload.datum_label,
        gwt_dmd=payload.gwt_dmd,
        egl_dmd=payload.egl_dmd,
        default_pcc_thickness_m=payload.default_pcc_thickness_m,
        default_roadbase_thickness_m=payload.default_roadbase_thickness_m,
        plot_length_m=payload.plot_length_m,
        plot_width_m=payload.plot_width_m,
        plot_area_sqm=payload.plot_area_sqm,
    )

    new_offset = (
        Decimal("0.00")
        if new_defaults.datum_mode == SiteDatumMode.DMD_DIRECT
        else quantize_m(new_defaults.datum_offset_m)
    )
    new_status = (
        DatumStatus.DMD_DIRECT.value
        if new_defaults.datum_mode == SiteDatumMode.DMD_DIRECT
        else DatumStatus.MANUAL_OFFSET_APPLIED.value
    )
    datum_label = new_defaults.datum_label or "Gate Level"
    new_rule_summary = (
        "Already in DMD (+0.00 m)"
        if new_defaults.datum_mode == SiteDatumMode.DMD_DIRECT
        else f"Condition 2 Local Datum ({datum_label}): ±0.00 = {new_offset:+.2f} M DMD"
    )

    existing_soil = (
        SoilData.model_validate_json(state.soil_json) if state.soil_json else SoilData()
    )
    updated_soil = existing_soil.model_copy(
        update={
            "natural_water_level_dmd": new_defaults.gwt_dmd,
            "existing_ground_level_dmd": new_defaults.egl_dmd,
            "confidence": (
                ConfidenceLevel.HIGH if new_defaults.gwt_dmd is not None else ConfidenceLevel.MEDIUM
            ),
            "needs_review": new_defaults.gwt_dmd is None,
        }
    )

    # Proportionally rescale zone areas/perimeters when plot_area_sqm is updated
    existing_zones = [
        PlotZone.model_validate(item) for item in json.loads(state.zones_json or "[]")
    ]
    if (
        existing_zones
        and new_defaults.plot_area_sqm is not None
        and new_defaults.plot_area_sqm != prev_defaults.plot_area_sqm
    ):
        current_total = sum((z.area_sqm for z in existing_zones), Decimal("0.00"))
        if current_total > Decimal("0.00"):
            area_scale = new_defaults.plot_area_sqm / current_total
            lin_scale = Decimal(str(math.sqrt(float(area_scale))))
            rescaled_zones = [
                z.model_copy(
                    update={
                        "raw_area_sqm": quantize_m(z.raw_area_sqm * area_scale),
                        "area_sqm": quantize_m(z.area_sqm * area_scale),
                        "perimeter_m": quantize_m(z.perimeter_m * lin_scale),
                    }
                )
                for z in existing_zones
            ]
            state.zones_json = json.dumps([z.model_dump(mode="json") for z in rescaled_zones])

    pile_items = _parse_pile_items(state)
    updated_piles: list[PileCapItem] = []
    for item in pile_items:
        if item.is_excluded:
            updated_piles.append(item)
            continue
        if item.is_verified and not payload.recalculate_verified:
            # Strict guard: preserve locked verified row values until explicit Re-calculate All
            updated_piles.append(item)
            continue

        next_pcc = (
            new_defaults.default_pcc_thickness_m
            if item.pcc_thickness_m == prev_defaults.default_pcc_thickness_m
            else item.pcc_thickness_m
        )
        next_rb = (
            new_defaults.default_roadbase_thickness_m
            if item.roadbase_thickness_m == prev_defaults.default_roadbase_thickness_m
            else item.roadbase_thickness_m
        )
        _raw_exc, dmd_exc, audit = compute_condition2_excavation_level(
            top_level_m=item.top_level_m,
            thickness_m=item.thickness_m,
            pcc_thickness_m=next_pcc,
            roadbase_thickness_m=next_rb,
            datum_offset_m=new_offset,
            explicit_dmd=item.explicit_dmd,
            tag_label=item.pile_tag,
        )
        drawdown = (
            compute_required_drawdown_m(new_defaults.gwt_dmd, dmd_exc)
            if dmd_exc is not None
            else Decimal("0.00")
        )
        updated_piles.append(
            item.model_copy(
                update={
                    "pcc_thickness_m": next_pcc,
                    "roadbase_thickness_m": next_rb,
                    "datum_offset_m": new_offset,
                    "computed_excavation_level_dmd": dmd_exc,
                    "required_drawdown_m": drawdown,
                    "formula_audit": audit,
                }
            )
        )

    state.datum_status = new_status
    state.datum_offset_m = f"{new_offset:.2f}"
    state.datum_rule_summary = new_rule_summary
    state.soil_json = updated_soil.model_dump_json()
    _sync_condition2_workspace_from_piles(
        state=state,
        pile_items=updated_piles,
        pile_defaults=new_defaults,
        gwt_dmd=new_defaults.gwt_dmd,
    )
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    return get_workspace(db, estimation_id)


def create_condition2_pile_item(
    db: Session,
    estimation_id: str,
    payload: CreatePileItemRequest,
) -> EstimationWorkspace:
    """Create a manual Condition 2 pile/cap row (with optional plot pin coordinates)."""
    get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    defaults = _parse_pile_defaults(state) or Condition2DefaultsConfig()
    existing_soil = (
        SoilData.model_validate_json(state.soil_json) if state.soil_json else SoilData()
    )
    gwt = defaults.gwt_dmd if defaults.gwt_dmd is not None else existing_soil.natural_water_level_dmd
    offset = (
        Decimal("0.00")
        if defaults.datum_mode == SiteDatumMode.DMD_DIRECT
        else quantize_m(defaults.datum_offset_m)
    )

    pcc = (
        quantize_m(payload.pcc_thickness_m)
        if payload.pcc_thickness_m is not None
        else defaults.default_pcc_thickness_m
    )
    rb = (
        quantize_m(payload.roadbase_thickness_m)
        if payload.roadbase_thickness_m is not None
        else defaults.default_roadbase_thickness_m
    )

    if payload.verification_status == PileVerificationStatus.VERIFIED and (
        payload.top_level_m is None or payload.thickness_m is None
    ):
        raise ValueError(
            "Top Level and Thickness are required before marking a pile as Verified (✓)."
        )

    pile_items = _parse_pile_items(state)
    existing_ids = {p.pile_id for p in pile_items}
    seq = len(pile_items) + 1
    while f"PILE-{seq:02d}" in existing_ids:
        seq += 1
    new_pile_id = f"PILE-{seq:02d}"

    used_colors = {p.color_hex.upper() for p in pile_items}
    color_hex = (payload.color_hex or assign_level_color(len(pile_items), used_colors)).upper()

    _raw_exc, dmd_exc, audit = compute_condition2_excavation_level(
        top_level_m=payload.top_level_m,
        thickness_m=payload.thickness_m,
        pcc_thickness_m=pcc,
        roadbase_thickness_m=rb,
        datum_offset_m=offset,
        explicit_dmd=payload.explicit_dmd,
        tag_label=payload.pile_tag.strip(),
    )
    drawdown = (
        compute_required_drawdown_m(gwt, dmd_exc)
        if dmd_exc is not None
        else Decimal("0.00")
    )

    pin_ids: list[str] = []
    if payload.x_ratio is not None and payload.y_ratio is not None:
        existing_pins = [
            LevelPin.model_validate(item) for item in json.loads(state.pins_json or "[]")
        ]
        pin_id = f"P-{len(existing_pins) + 1:02d}"
        existing_pins.append(
            LevelPin(
                pin_id=pin_id,
                level_id=new_pile_id,
                raw_elevation_m=_raw_exc if _raw_exc is not None else Decimal("0.00"),
                excavation_level_dmd=dmd_exc if dmd_exc is not None else Decimal("0.00"),
                raw_text=payload.pile_tag.strip(),
                x_ratio=round(payload.x_ratio, 4),
                y_ratio=round(payload.y_ratio, 4),
                detection_source=DetectionSource.ENGINEER_PIN.value,
                confidence=ConfidenceLevel.HIGH,
            )
        )
        state.pins_json = json.dumps([p.model_dump(mode="json") for p in existing_pins])
        pin_ids.append(pin_id)

    new_item = PileCapItem(
        pile_id=new_pile_id,
        pile_tag=payload.pile_tag.strip(),
        top_level_m=payload.top_level_m,
        thickness_m=payload.thickness_m,
        pcc_thickness_m=pcc,
        roadbase_thickness_m=rb,
        datum_offset_m=offset,
        explicit_dmd=payload.explicit_dmd,
        computed_excavation_level_dmd=dmd_exc,
        required_drawdown_m=drawdown,
        verification_status=payload.verification_status,
        is_verified=(payload.verification_status == PileVerificationStatus.VERIFIED),
        is_excluded=(payload.verification_status == PileVerificationStatus.EXCLUDED),
        color_hex=color_hex,
        x_ratio=round(payload.x_ratio, 4) if payload.x_ratio is not None else None,
        y_ratio=round(payload.y_ratio, 4) if payload.y_ratio is not None else None,
        pin_ids=pin_ids,
        zone_ids=list(payload.zone_ids),
        zones_count=len(payload.zone_ids),
        net_area_sqm=Decimal("0.00"),
        detection_source=DetectionSource.ENGINEER_PIN.value,
        confidence=ConfidenceLevel.HIGH,
        formula_audit=audit,
        raw_text=payload.pile_tag.strip(),
    )
    pile_items.append(new_item)

    if state.detected_mode == DrawingExtractionMode.AUTO_DETECT.value:
        state.detected_mode = DrawingExtractionMode.PILE_LAYOUT.value

    _sync_condition2_workspace_from_piles(
        state=state,
        pile_items=pile_items,
        pile_defaults=defaults,
        gwt_dmd=gwt,
    )
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    return get_workspace(db, estimation_id)


def update_condition2_pile_item(
    db: Session,
    estimation_id: str,
    pile_id: str,
    payload: UpdatePileItemRequest,
) -> EstimationWorkspace:
    """Update a Condition 2 pile row's 4 fields and/or verification state (`✓` / `✗`)."""
    get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    defaults = _parse_pile_defaults(state) or Condition2DefaultsConfig()
    existing_soil = (
        SoilData.model_validate_json(state.soil_json) if state.soil_json else SoilData()
    )
    gwt = defaults.gwt_dmd if defaults.gwt_dmd is not None else existing_soil.natural_water_level_dmd
    offset = (
        Decimal("0.00")
        if defaults.datum_mode == SiteDatumMode.DMD_DIRECT
        else quantize_m(defaults.datum_offset_m)
    )

    pile_items = _parse_pile_items(state)
    target_idx = next((i for i, p in enumerate(pile_items) if p.pile_id == pile_id), None)
    if target_idx is None:
        raise DocumentNotFoundError(f"Pile item '{pile_id}' was not found for this estimation.")

    current = pile_items[target_idx]
    fields_set = payload.model_fields_set

    next_tag = (
        payload.pile_tag.strip()
        if "pile_tag" in fields_set and payload.pile_tag is not None
        else current.pile_tag
    )
    next_top = payload.top_level_m if "top_level_m" in fields_set else current.top_level_m
    next_thk = payload.thickness_m if "thickness_m" in fields_set else current.thickness_m
    next_pcc = (
        quantize_m(payload.pcc_thickness_m)
        if "pcc_thickness_m" in fields_set and payload.pcc_thickness_m is not None
        else current.pcc_thickness_m
    )
    next_rb = (
        quantize_m(payload.roadbase_thickness_m)
        if "roadbase_thickness_m" in fields_set and payload.roadbase_thickness_m is not None
        else current.roadbase_thickness_m
    )
    next_explicit_dmd = (
        payload.explicit_dmd
        if "explicit_dmd" in fields_set and payload.explicit_dmd is not None
        else current.explicit_dmd
    )
    next_color = (
        payload.color_hex.upper()
        if "color_hex" in fields_set and payload.color_hex is not None
        else current.color_hex
    )
    next_zone_ids = (
        list(payload.zone_ids)
        if "zone_ids" in fields_set and payload.zone_ids is not None
        else current.zone_ids
    )
    next_status = (
        payload.verification_status
        if "verification_status" in fields_set and payload.verification_status is not None
        else current.verification_status
    )

    if next_status == PileVerificationStatus.VERIFIED and (
        next_top is None or next_thk is None
    ):
        raise ValueError(
            f"Cannot verify '{next_tag}' (✓): enter valid numeric Top Level and Thickness first."
        )

    _raw_exc, dmd_exc, audit = compute_condition2_excavation_level(
        top_level_m=next_top,
        thickness_m=next_thk,
        pcc_thickness_m=next_pcc,
        roadbase_thickness_m=next_rb,
        datum_offset_m=offset,
        explicit_dmd=next_explicit_dmd,
        tag_label=next_tag,
    )
    drawdown = (
        compute_required_drawdown_m(gwt, dmd_exc)
        if dmd_exc is not None
        else Decimal("0.00")
    )

    pile_items[target_idx] = current.model_copy(
        update={
            "pile_tag": next_tag,
            "top_level_m": next_top,
            "thickness_m": next_thk,
            "pcc_thickness_m": next_pcc,
            "roadbase_thickness_m": next_rb,
            "datum_offset_m": offset,
            "explicit_dmd": next_explicit_dmd,
            "computed_excavation_level_dmd": dmd_exc,
            "required_drawdown_m": drawdown,
            "verification_status": next_status,
            "is_verified": (next_status == PileVerificationStatus.VERIFIED),
            "is_excluded": (next_status == PileVerificationStatus.EXCLUDED),
            "color_hex": next_color,
            "zone_ids": next_zone_ids,
            "confidence": (
                ConfidenceLevel.HIGH
                if next_status == PileVerificationStatus.VERIFIED
                else current.confidence
            ),
            "formula_audit": audit,
        }
    )

    _sync_condition2_workspace_from_piles(
        state=state,
        pile_items=pile_items,
        pile_defaults=defaults,
        gwt_dmd=gwt,
    )
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    return get_workspace(db, estimation_id)


def delete_condition2_pile_item(
    db: Session,
    estimation_id: str,
    pile_id: str,
) -> EstimationWorkspace:
    """Delete a Condition 2 pile item and remove its orphan pins."""
    get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    defaults = _parse_pile_defaults(state) or Condition2DefaultsConfig()
    existing_soil = (
        SoilData.model_validate_json(state.soil_json) if state.soil_json else SoilData()
    )
    gwt = defaults.gwt_dmd if defaults.gwt_dmd is not None else existing_soil.natural_water_level_dmd

    pile_items = _parse_pile_items(state)
    target = next((p for p in pile_items if p.pile_id == pile_id), None)
    if target is None:
        raise DocumentNotFoundError(f"Pile item '{pile_id}' was not found for this estimation.")

    remaining = [p for p in pile_items if p.pile_id != pile_id]
    removed_pin_ids = set(target.pin_ids)
    if removed_pin_ids:
        existing_pins = [
            LevelPin.model_validate(item) for item in json.loads(state.pins_json or "[]")
        ]
        state.pins_json = json.dumps(
            [p.model_dump(mode="json") for p in existing_pins if p.pin_id not in removed_pin_ids]
        )

    _sync_condition2_workspace_from_piles(
        state=state,
        pile_items=remaining,
        pile_defaults=defaults,
        gwt_dmd=gwt,
    )
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    return get_workspace(db, estimation_id)
