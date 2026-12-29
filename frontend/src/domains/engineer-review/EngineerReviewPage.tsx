import { useEffect, useRef, useState } from 'react'
import { ArrowRight, CheckCircle2, ShieldCheck } from 'lucide-react'
import { extractApiErrorMessage, resolveApiAssetUrl } from '../../shared/apiClient'
import {
  CONDITION_2_DEFAULT_PCC_M,
  CONDITION_2_DEFAULT_ROADBASE_M,
  type ApproveLevelsPayload,
  type EstimationWorkspace,
  type PileVerificationStatus,
  type SiteDatumMode,
  type UniqueLevel,
} from '../../shared/types/estimation'
import { parseFiniteNumber } from '../../shared/utils/decimal'
import {
  applyDatumOffset,
  approveLevels,
  createCondition2Pile,
  deleteCondition2Pile,
  updateCondition2Defaults,
  updateCondition2Pile,
} from './api'
import { Condition2DefaultsStrip } from './components/Condition2DefaultsStrip'
import { DatumOffsetBar } from './components/DatumOffsetBar'
import { DetectedPlotPinMap } from './components/DetectedPlotPinMap'
import { LevelsReviewTable, type EditableLevelRow } from './components/LevelsReviewTable'
import { PileVerificationTable, type PileFieldDraft } from './components/PileVerificationTable'
import { WaterLevelBanner } from './components/WaterLevelBanner'

interface EngineerReviewPageProps {
  workspace: EstimationWorkspace
  onWorkspaceUpdated?: (updatedWorkspace: EstimationWorkspace) => void
  onApproved: (updatedWorkspace: EstimationWorkspace) => void
  onGoBackToUpload: () => void
}

const FALLBACK_COLORS = [
  '#2563EB',
  '#059669',
  '#D97706',
  '#DC2626',
  '#7C3AED',
  '#0891B2',
  '#DB2777',
  '#65A30D',
  '#EA580C',
  '#4F46E5',
]

function buildInitialRowsAndDrafts(levels: UniqueLevel[]): {
  rows: EditableLevelRow[]
  drafts: Record<string, string>
} {
  const rows: EditableLevelRow[] = []
  const drafts: Record<string, string> = {}

  levels.forEach((lvl, idx) => {
    const rowKey = `${lvl.level_id}-${idx}`
    rows.push({
      rowKey,
      originalLevelId: lvl.level_id,
      levelId: lvl.level_id,
      rawElevationM: lvl.raw_elevation_m,
      datumOffsetM: lvl.datum_offset_m,
      sourceMemberTag: lvl.source_member_tag,
      colorHex: lvl.color_hex.toUpperCase(),
      xRatio: lvl.x_ratio,
      yRatio: lvl.y_ratio,
      detectionSource: lvl.detection_source,
      zoneIds: lvl.zone_ids,
      zonesCount: lvl.zones_count,
      netAreaSqm: lvl.net_area_sqm,
      confidence: lvl.confidence,
      needsReview: lvl.needs_review,
      formulaAudit: lvl.formula_audit,
    })
    drafts[rowKey] = lvl.excavation_level_dmd
  })

  return { rows, drafts }
}

function workspaceSyncSignature(workspace: EstimationWorkspace): string {
  return [
    workspace.estimation.id,
    workspace.estimation.updated_at,
    workspace.approved_at ?? '',
    workspace.site_parameters?.configured_at ?? '',
    workspace.soil?.natural_water_level_dmd ?? '',
    workspace.datum_status,
    workspace.datum_offset_m,
    workspace.levels.length,
    workspace.pile_items.length,
    workspace.pile_defaults?.default_pcc_thickness_m ?? '',
    workspace.pile_defaults?.default_roadbase_thickness_m ?? '',
    workspace.pile_defaults?.plot_area_sqm ?? '',
  ].join('::')
}

export function EngineerReviewPage({
  workspace,
  onWorkspaceUpdated,
  onApproved,
  onGoBackToUpload,
}: EngineerReviewPageProps) {
  const isCondition2 =
    workspace.detected_mode === 'PILE_LAYOUT' ||
    workspace.site_parameters?.extraction_condition === 'CONDITION_2_PILE_CAP'

  const initialState = buildInitialRowsAndDrafts(workspace.levels)

  const [gwtText, setGwtText] = useState<string>(
    workspace.pile_defaults?.gwt_dmd ?? workspace.soil?.natural_water_level_dmd ?? '',
  )
  const [eglText, setEglText] = useState<string>(
    workspace.pile_defaults?.egl_dmd ?? workspace.soil?.existing_ground_level_dmd ?? '',
  )
  const [rows, setRows] = useState<EditableLevelRow[]>(initialState.rows)
  const [levelElevationDrafts, setLevelElevationDrafts] = useState<Record<string, string>>(
    initialState.drafts,
  )
  const [engineerNoteText, setEngineerNoteText] = useState<string>(
    workspace.engineer_notes.join('\n'),
  )
  const [selectedRowKey, setSelectedRowKey] = useState<string | null>(
    initialState.rows[0]?.rowKey ?? null,
  )
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})
  const [datumBusy, setDatumBusy] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [statusNotice, setStatusNotice] = useState<string | null>(null)

  // Condition 2 (Pile Cap / Pile Layout) Stage 3 state
  const [defaultPccText, setDefaultPccText] = useState<string>(
    workspace.pile_defaults?.default_pcc_thickness_m ?? CONDITION_2_DEFAULT_PCC_M,
  )
  const [defaultRoadbaseText, setDefaultRoadbaseText] = useState<string>(
    workspace.pile_defaults?.default_roadbase_thickness_m ?? CONDITION_2_DEFAULT_ROADBASE_M,
  )
  const [plotAreaText, setPlotAreaText] = useState<string>(
    workspace.pile_defaults?.plot_area_sqm ?? workspace.site_parameters?.plot_area_sqm ?? '',
  )
  const [selectedPileId, setSelectedPileId] = useState<string | null>(
    workspace.pile_items[0]?.pile_id ?? null,
  )
  const [hoveredPileId, setHoveredPileId] = useState<string | null>(null)
  const [busyPileId, setBusyPileId] = useState<string | null>(null)
  const [addingPile, setAddingPile] = useState(false)
  const [defaultsBusy, setDefaultsBusy] = useState(false)
  const [showRecalculatePrompt, setShowRecalculatePrompt] = useState(false)

  // Guarded initialization: only re-hydrate local drafts when estimation ID or persisted backend revision changes
  const lastSyncedSignatureRef = useRef<string>(workspaceSyncSignature(workspace))

  useEffect(() => {
    const nextSignature = workspaceSyncSignature(workspace)
    if (lastSyncedSignatureRef.current === nextSignature) {
      return
    }
    lastSyncedSignatureRef.current = nextSignature

    const rebuilt = buildInitialRowsAndDrafts(workspace.levels)
    setGwtText(workspace.pile_defaults?.gwt_dmd ?? workspace.soil?.natural_water_level_dmd ?? '')
    setEglText(workspace.pile_defaults?.egl_dmd ?? workspace.soil?.existing_ground_level_dmd ?? '')
    setRows(rebuilt.rows)
    setLevelElevationDrafts(rebuilt.drafts)
    setEngineerNoteText(workspace.engineer_notes.join('\n'))
    setSelectedRowKey(rebuilt.rows[0]?.rowKey ?? null)
    setDefaultPccText(
      workspace.pile_defaults?.default_pcc_thickness_m ?? CONDITION_2_DEFAULT_PCC_M,
    )
    setDefaultRoadbaseText(
      workspace.pile_defaults?.default_roadbase_thickness_m ?? CONDITION_2_DEFAULT_ROADBASE_M,
    )
    setPlotAreaText(
      workspace.pile_defaults?.plot_area_sqm ?? workspace.site_parameters?.plot_area_sqm ?? '',
    )
    if (
      workspace.pile_items.length > 0 &&
      !workspace.pile_items.some((p) => p.pile_id === selectedPileId)
    ) {
      setSelectedPileId(workspace.pile_items[0].pile_id)
    }
    setFieldErrors({})
  }, [workspace, selectedPileId])

  function clearFieldError(fieldKey: string) {
    setFieldErrors((prev) => {
      if (!(fieldKey in prev)) {
        return prev
      }
      const next = { ...prev }
      delete next[fieldKey]
      return next
    })
  }

  function handleGwtChange(rawValue: string) {
    setGwtText(rawValue)
    clearFieldError('gwt')
    setStatusNotice(null)
  }

  function handleGwtBlur() {
    const parsed = parseFiniteNumber(gwtText)
    if (parsed !== null) {
      const formatted = parsed.toFixed(2)
      setGwtText(formatted)
      const persistedGwt =
        workspace.pile_defaults?.gwt_dmd ?? workspace.soil?.natural_water_level_dmd ?? null
      if (isCondition2 && formatted !== persistedGwt && !defaultsBusy && !submitting) {
        void handleApplyCondition2Defaults(false, undefined, formatted)
      }
    }
  }

  function handleEglChange(rawValue: string) {
    setEglText(rawValue)
    clearFieldError('egl')
    setStatusNotice(null)
  }

  function handleEglBlur() {
    const trimmed = eglText.trim()
    if (!trimmed) {
      setEglText('')
      return
    }
    const parsed = parseFiniteNumber(trimmed)
    if (parsed !== null) {
      setEglText(parsed.toFixed(2))
    }
  }

  function handleElevationChange(rowKey: string, rawValue: string) {
    setLevelElevationDrafts((prev) => ({ ...prev, [rowKey]: rawValue }))
    clearFieldError(`elev:${rowKey}`)
    setStatusNotice(null)
  }

  function handleElevationBlur(rowKey: string) {
    const raw = levelElevationDrafts[rowKey] ?? ''
    const parsed = parseFiniteNumber(raw)
    if (parsed !== null) {
      setLevelElevationDrafts((prev) => ({ ...prev, [rowKey]: parsed.toFixed(2) }))
    }
  }

  function handleUpdateRow(rowKey: string, patch: Partial<EditableLevelRow>) {
    setRows((prev) =>
      prev.map((row) => (row.rowKey === rowKey ? { ...row, ...patch } : row)),
    )
    if ('sourceMemberTag' in patch) {
      clearFieldError(`tag:${rowKey}`)
    }
    setStatusNotice(null)
  }

  function handleDeleteRow(rowKey: string) {
    setRows((prev) => prev.filter((row) => row.rowKey !== rowKey))
    setLevelElevationDrafts((prev) => {
      const next = { ...prev }
      delete next[rowKey]
      return next
    })
    if (selectedRowKey === rowKey) {
      setSelectedRowKey(null)
    }
    clearFieldError(`elev:${rowKey}`)
    clearFieldError(`tag:${rowKey}`)
    setStatusNotice(null)
  }

  function addNewLevelRow(pinCoords?: { xRatio: number; yRatio: number }) {
    const nextIndex = rows.length
    const nextColor = FALLBACK_COLORS[nextIndex % FALLBACK_COLORS.length]
    const deepestVal = rows.reduce((minVal, r) => {
      const parsed = parseFiniteNumber(levelElevationDrafts[r.rowKey] ?? '')
      return parsed !== null ? Math.min(minVal, parsed) : minVal
    }, 0)
    const suggestedLevel = rows.length > 0 ? (deepestVal - 1.0).toFixed(2) : '-1.00'
    const newRowKey = `manual-${Date.now()}-${nextIndex}`

    setRows((prev) => [
      ...prev,
      {
        rowKey: newRowKey,
        originalLevelId: null,
        levelId: `Level ${String(nextIndex + 1).padStart(2, '0')}`,
        rawElevationM: suggestedLevel,
        datumOffsetM: workspace.datum_offset_m || '0.00',
        sourceMemberTag: pinCoords ? 'Pinned Excavation Zone' : 'Manual Excavation Zone',
        colorHex: nextColor,
        xRatio: pinCoords ? pinCoords.xRatio : null,
        yRatio: pinCoords ? pinCoords.yRatio : null,
        detectionSource: 'ENGINEER_PIN',
        zoneIds: [],
        zonesCount: 0,
        netAreaSqm: '0.00',
        confidence: 'HIGH',
        needsReview: false,
        formulaAudit: pinCoords
          ? `Pinned by Engineer @ (${Math.round(pinCoords.xRatio * 100)}%, ${Math.round(pinCoords.yRatio * 100)}%)`
          : 'Entered by Civil Engineer in Stage 3',
      },
    ])
    setLevelElevationDrafts((prev) => ({ ...prev, [newRowKey]: suggestedLevel }))
    setSelectedRowKey(newRowKey)
    setErrorMessage(null)
  }

  function handleRecalculateAndSort() {
    const parsedGwt = parseFiniteNumber(gwtText)
    if (parsedGwt !== null) {
      setGwtText(parsedGwt.toFixed(2))
    }
    const parsedEgl = parseFiniteNumber(eglText)
    if (parsedEgl !== null) {
      setEglText(parsedEgl.toFixed(2))
    }

    const formattedDrafts: Record<string, string> = { ...levelElevationDrafts }
    for (const row of rows) {
      const parsed = parseFiniteNumber(formattedDrafts[row.rowKey] ?? '')
      if (parsed !== null) {
        formattedDrafts[row.rowKey] = parsed.toFixed(2)
      }
    }

    const sorted = [...rows].sort((a, b) => {
      const va = parseFiniteNumber(formattedDrafts[a.rowKey] ?? '')
      const vb = parseFiniteNumber(formattedDrafts[b.rowKey] ?? '')
      const safeA = va ?? -9999
      const safeB = vb ?? -9999
      return safeB - safeA // Descending DMD = shallowest (Level 01) to deepest (Level N)
    })

    setLevelElevationDrafts(formattedDrafts)
    setRows(
      sorted.map((row, idx) => ({
        ...row,
        levelId: `Level ${String(idx + 1).padStart(2, '0')}`,
      })),
    )
    setStatusNotice('Levels sorted shallowest to deepest and drawdowns recalculated.')
  }

  // Condition 2: Guarded global defaults update (preserves ✓ verified rows unless recalculateVerified=true)
  async function handleApplyCondition2Defaults(
    recalculateVerified: boolean,
    datumOverride?: { useDmdDirect: boolean; offsetStr: string },
    gwtOverride?: string,
  ) {
    setErrorMessage(null)
    setStatusNotice(null)
    const nextErrors: Record<string, string> = {}

    const trimmedGwt = (gwtOverride ?? gwtText).trim()
    const parsedGwt = trimmedGwt ? parseFiniteNumber(trimmedGwt) : null
    if (trimmedGwt && parsedGwt === null) {
      nextErrors.gwt = 'Enter a valid numeric GWT (e.g., 2.00 or -0.50).'
    }

    const trimmedEgl = eglText.trim()
    const parsedEgl = trimmedEgl ? parseFiniteNumber(trimmedEgl) : null
    if (trimmedEgl && parsedEgl === null) {
      nextErrors.egl = 'Enter a valid numeric EGL or leave blank.'
    }

    const parsedPcc = parseFiniteNumber(defaultPccText)
    if (parsedPcc === null || parsedPcc < 0) {
      nextErrors.pcc = 'Enter PCC ≥ 0 (e.g., 0.15).'
    }

    const parsedRb = parseFiniteNumber(defaultRoadbaseText)
    if (parsedRb === null || parsedRb < 0) {
      nextErrors.roadbase = 'Enter Roadbase ≥ 0 (e.g., 0.00).'
    }

    const trimmedArea = plotAreaText.trim()
    const parsedArea = trimmedArea ? parseFiniteNumber(trimmedArea) : null
    if (trimmedArea && (parsedArea === null || parsedArea <= 0)) {
      nextErrors.plotArea = 'Enter a positive Plot Area (m²) or leave blank.'
    }

    if (Object.keys(nextErrors).length > 0) {
      setFieldErrors((prev) => ({ ...prev, ...nextErrors }))
      setErrorMessage('Correct the highlighted global default fields before applying.')
      return
    }

    const activeOffsetVal = datumOverride
      ? datumOverride.useDmdDirect
        ? '0.00'
        : datumOverride.offsetStr
      : workspace.pile_defaults?.datum_offset_m ?? workspace.datum_offset_m ?? '0.00'
    const activeDatumMode: SiteDatumMode = datumOverride
      ? datumOverride.useDmdDirect
        ? 'DMD_DIRECT'
        : 'LOCAL_OFFSET'
      : (parseFiniteNumber(activeOffsetVal) ?? 0) !== 0
        ? 'LOCAL_OFFSET'
        : 'DMD_DIRECT'

    const verifiedBefore = workspace.pile_items.filter((p) => p.is_verified && !p.is_excluded).length

    setDefaultsBusy(true)
    setDatumBusy(Boolean(datumOverride))
    try {
      const updated = await updateCondition2Defaults(workspace.estimation.id, {
        datum_mode: activeDatumMode,
        datum_offset_m: activeOffsetVal,
        datum_label:
          activeDatumMode === 'LOCAL_OFFSET'
            ? (workspace.pile_defaults?.datum_label ?? 'Gate Level')
            : null,
        gwt_dmd: parsedGwt !== null ? parsedGwt.toFixed(2) : null,
        egl_dmd: parsedEgl !== null ? parsedEgl.toFixed(2) : null,
        default_pcc_thickness_m: parsedPcc!.toFixed(2),
        default_roadbase_thickness_m: parsedRb!.toFixed(2),
        plot_length_m: workspace.pile_defaults?.plot_length_m ?? null,
        plot_width_m: workspace.pile_defaults?.plot_width_m ?? null,
        plot_area_sqm: parsedArea !== null ? parsedArea.toFixed(2) : null,
        recalculate_verified: recalculateVerified,
      })
      onWorkspaceUpdated?.(updated)
      lastSyncedSignatureRef.current = workspaceSyncSignature(updated)

      if (!recalculateVerified && verifiedBefore > 0) {
        setShowRecalculatePrompt(true)
        setStatusNotice(
          `Global defaults updated for un-ticked rows only. ${verifiedBefore} verified (✓) pile(s) kept their locked values.`,
        )
      } else {
        setShowRecalculatePrompt(false)
        setStatusNotice(
          recalculateVerified
            ? 'Global defaults applied and ALL verified & pending pile rows recalculated via exact Decimal math.'
            : 'Global defaults saved and applied to pending pile rows.',
        )
      }
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to apply Condition 2 global defaults.'))
    } finally {
      setDefaultsBusy(false)
      setDatumBusy(false)
    }
  }

  async function handleDatumUpdate(useDmdDirect: boolean, offsetStr: string) {
    if (isCondition2) {
      await handleApplyCondition2Defaults(false, { useDmdDirect, offsetStr })
      return
    }
    setDatumBusy(true)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const updated = await applyDatumOffset(workspace.estimation.id, {
        datum_offset_m: offsetStr,
        use_dmd_direct: useDmdDirect,
      })
      onWorkspaceUpdated?.(updated)
      const rebuilt = buildInitialRowsAndDrafts(updated.levels)
      setRows(rebuilt.rows)
      setLevelElevationDrafts(rebuilt.drafts)
      lastSyncedSignatureRef.current = workspaceSyncSignature(updated)
      setStatusNotice(
        useDmdDirect
          ? 'Datum reset to Direct DMD (+0.00m); levels recalculated.'
          : `Applied datum offset (${offsetStr} M DMD) across all levels using exact Decimal math.`,
      )
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to apply datum offset.'))
    } finally {
      setDatumBusy(false)
    }
  }

  async function handleAddCondition2Pile(pinCoords?: { xRatio: number; yRatio: number }) {
    setAddingPile(true)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const nextNum = workspace.pile_items.length + 1
      const tag = pinCoords ? `PC-PIN-${nextNum}` : `PC-${nextNum}`
      const parsedPcc = parseFiniteNumber(defaultPccText)
      const parsedRb = parseFiniteNumber(defaultRoadbaseText)
      const updated = await createCondition2Pile(workspace.estimation.id, {
        pile_tag: tag,
        top_level_m: null,
        thickness_m: null,
        pcc_thickness_m: parsedPcc !== null && parsedPcc >= 0 ? parsedPcc.toFixed(2) : CONDITION_2_DEFAULT_PCC_M,
        roadbase_thickness_m: parsedRb !== null && parsedRb >= 0 ? parsedRb.toFixed(2) : CONDITION_2_DEFAULT_ROADBASE_M,
        x_ratio: pinCoords ? pinCoords.xRatio : null,
        y_ratio: pinCoords ? pinCoords.yRatio : null,
        verification_status: 'PENDING',
      })
      onWorkspaceUpdated?.(updated)
      lastSyncedSignatureRef.current = workspaceSyncSignature(updated)
      const created = updated.pile_items.find((p) => p.pile_tag === tag)
      if (created) {
        setSelectedPileId(created.pile_id)
      }
      setStatusNotice(
        pinCoords
          ? `Added pile pin '${tag}' on canvas. Fill its 4 fields below and tick ✓ to verify.`
          : `Added manual pile row '${tag}'. Fill its 4 fields and tick ✓ to verify.`,
      )
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to add manual pile item.'))
    } finally {
      setAddingPile(false)
    }
  }

  async function handleCommitCondition2Pile(
    pileId: string,
    draft: PileFieldDraft,
    nextStatus: PileVerificationStatus,
  ) {
    setBusyPileId(pileId)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const parsedTop = parseFiniteNumber(draft.topText)
      const parsedThk = parseFiniteNumber(draft.thicknessText)
      const parsedPcc = parseFiniteNumber(draft.pccText) ?? 0.15
      const parsedRb = parseFiniteNumber(draft.roadbaseText) ?? 0.0
      const updated = await updateCondition2Pile(workspace.estimation.id, pileId, {
        pile_tag: draft.pileTag.trim(),
        top_level_m: parsedTop !== null ? parsedTop.toFixed(2) : null,
        thickness_m: parsedThk !== null ? parsedThk.toFixed(2) : null,
        pcc_thickness_m: parsedPcc.toFixed(2),
        roadbase_thickness_m: parsedRb.toFixed(2),
        explicit_dmd: draft.explicitDmd,
        color_hex: draft.colorHex.toUpperCase(),
        verification_status: nextStatus,
      })
      onWorkspaceUpdated?.(updated)
      lastSyncedSignatureRef.current = workspaceSyncSignature(updated)
      setStatusNotice(
        nextStatus === 'VERIFIED'
          ? `Pile '${draft.pileTag.trim()}' verified (✓) & locked with exact Decimal math.`
          : nextStatus === 'EXCLUDED'
            ? `Pile '${draft.pileTag.trim()}' excluded (✗) from Stage 4/5 export.`
            : `Saved draft values for '${draft.pileTag.trim()}'.`,
      )
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to update pile row.'))
    } finally {
      setBusyPileId(null)
    }
  }

  async function handleDeleteCondition2Pile(pileId: string) {
    setBusyPileId(pileId)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const updated = await deleteCondition2Pile(workspace.estimation.id, pileId)
      if (selectedPileId === pileId) {
        setSelectedPileId(updated.pile_items[0]?.pile_id ?? null)
      }
      onWorkspaceUpdated?.(updated)
      lastSyncedSignatureRef.current = workspaceSyncSignature(updated)
      setStatusNotice('Pile row removed.')
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to delete pile row.'))
    } finally {
      setBusyPileId(null)
    }
  }

  const verifiedCondition2Piles = workspace.pile_items.filter(
    (p) => p.is_verified && !p.is_excluded && p.computed_excavation_level_dmd !== null,
  )
  const pendingCondition2Count = workspace.pile_items.filter(
    (p) => !p.is_verified && !p.is_excluded,
  ).length

  async function handleConfirmApproval() {
    setErrorMessage(null)
    setStatusNotice(null)

    const nextErrors: Record<string, string> = {}

    const parsedGwt = parseFiniteNumber(gwtText)
    if (parsedGwt === null) {
      nextErrors.gwt = 'Enter a valid numeric elevation (e.g., 2.00 or -0.50).'
    }

    const trimmedEgl = eglText.trim()
    const parsedEgl = trimmedEgl ? parseFiniteNumber(trimmedEgl) : null
    if (trimmedEgl && parsedEgl === null) {
      nextErrors.egl = 'Enter a valid numeric EGL or leave blank.'
    }

    if (isCondition2) {
      if (verifiedCondition2Piles.length === 0) {
        setFieldErrors(nextErrors)
        setErrorMessage(
          'Verify at least one pile with ✓ (with valid Top Level & Thickness) before unlocking Stage 4 & Stage 5.',
        )
        return
      }
      if (Object.keys(nextErrors).length > 0) {
        setFieldErrors(nextErrors)
        setErrorMessage(
          'Enter a valid Natural Water Level (GWT in M DMD) before confirming Stage 3.',
        )
        return
      }

      setFieldErrors({})
      const payload: ApproveLevelsPayload = {
        natural_water_level_dmd: parsedGwt!.toFixed(2),
        existing_ground_level_dmd: parsedEgl !== null ? parsedEgl.toFixed(2) : null,
        levels: verifiedCondition2Piles.map((pile) => ({
          level_id: null,
          excavation_level_dmd: pile.computed_excavation_level_dmd!,
          raw_elevation_m:
            pile.top_level_m !== null && pile.thickness_m !== null
              ? (
                  Number(pile.top_level_m) -
                  Math.abs(Number(pile.thickness_m)) -
                  Math.abs(Number(pile.pcc_thickness_m)) -
                  Math.abs(Number(pile.roadbase_thickness_m))
                ).toFixed(2)
              : pile.computed_excavation_level_dmd!,
          source_member_tag: pile.pile_tag,
          color_hex: pile.color_hex.toUpperCase(),
          x_ratio: pile.x_ratio,
          y_ratio: pile.y_ratio,
          detection_source: pile.detection_source,
          zone_ids: pile.zone_ids,
          pile_id: pile.pile_id,
          pile_tag: pile.pile_tag,
          top_level_m: pile.top_level_m,
          thickness_m: pile.thickness_m,
          pcc_thickness_m: pile.pcc_thickness_m,
          roadbase_thickness_m: pile.roadbase_thickness_m,
          verification_status: 'VERIFIED',
          is_verified: true,
          is_excluded: false,
          computed_excavation_level_dmd: pile.computed_excavation_level_dmd,
        })),
        zone_reassignments: [],
        engineer_notes: engineerNoteText
          .split('\n')
          .map((line) => line.trim())
          .filter(Boolean),
      }

      setSubmitting(true)
      try {
        const updated = await approveLevels(workspace.estimation.id, payload)
        onApproved(updated)
      } catch (error) {
        setErrorMessage(extractApiErrorMessage(error, 'Failed to approve verified pile levels.'))
      } finally {
        setSubmitting(false)
      }
      return
    }

    // Condition 1 / Condition 3 approval path (unchanged)
    if (rows.length === 0) {
      setFieldErrors(nextErrors)
      setErrorMessage('At least one excavation level is required to approve Stage 3.')
      return
    }

    const parsedLevels: Array<{ row: EditableLevelRow; elevation: number }> = []
    for (const row of rows) {
      const rawElev = levelElevationDrafts[row.rowKey] ?? ''
      const parsedElev = parseFiniteNumber(rawElev)
      if (parsedElev === null) {
        nextErrors[`elev:${row.rowKey}`] = 'Invalid number (e.g., -1.50)'
      } else {
        parsedLevels.push({ row, elevation: parsedElev })
      }
      if (!row.sourceMemberTag.trim()) {
        nextErrors[`tag:${row.rowKey}`] = 'Source Member / Tag is required.'
      }
    }

    if (Object.keys(nextErrors).length > 0) {
      setFieldErrors(nextErrors)
      setErrorMessage(
        'Please correct the highlighted numeric elevation or tag fields before confirming.',
      )
      return
    }

    setFieldErrors({})
    const payload: ApproveLevelsPayload = {
      natural_water_level_dmd: parsedGwt!.toFixed(2),
      existing_ground_level_dmd: parsedEgl !== null ? parsedEgl.toFixed(2) : null,
      levels: parsedLevels.map(({ row, elevation }) => ({
        level_id: row.originalLevelId,
        excavation_level_dmd: elevation.toFixed(2),
        raw_elevation_m: row.rawElevationM ?? elevation.toFixed(2),
        source_member_tag: row.sourceMemberTag.trim(),
        color_hex: row.colorHex.toUpperCase(),
        x_ratio: row.xRatio,
        y_ratio: row.yRatio,
        detection_source: row.detectionSource,
        zone_ids: row.zoneIds,
      })),
      zone_reassignments: [],
      engineer_notes: engineerNoteText
        .split('\n')
        .map((line) => line.trim())
        .filter(Boolean),
    }

    setSubmitting(true)
    try {
      const updated = await approveLevels(workspace.estimation.id, payload)
      onApproved(updated)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to approve excavation levels.'))
    } finally {
      setSubmitting(false)
    }
  }

  const plotPreviewUrl = resolveApiAssetUrl(workspace.plot_base_url)
  const approveDisabled =
    submitting ||
    defaultsBusy ||
    busyPileId !== null ||
    (isCondition2 && verifiedCondition2Piles.length === 0)

  return (
    <div className="space-y-5" aria-busy={submitting || defaultsBusy || busyPileId !== null}>
      {/* Hard Gate Header Notice */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300/80 bg-amber-50 px-5 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-500/15 text-amber-800">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <p className="text-xs font-bold uppercase tracking-wider text-amber-900">
              {isCondition2
                ? 'Stage 3 · Condition 2 Pile Verification Gate'
                : 'Stage 3 · Mandatory Civil Engineer Verification Gate'}
            </p>
            <p className="text-xs text-amber-800">
              {isCondition2
                ? 'Configure global Datum/GWT/PCC defaults, click any pile row or polygon to verify its 4 fields with ✓, and lock approval to unlock Stage 4 & Stage 5.'
                : 'Verify detected pins, datum offset, and Groundwater Table (GWT). Color-mapped plot rendering (Stage 4) remains locked until you confirm this dataset.'}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onGoBackToUpload}
          className="rounded-lg border border-amber-300 bg-white px-3 py-1.5 text-xs font-semibold text-amber-900 transition hover:bg-amber-100/60"
        >
          ← Re-upload / Re-extract
        </button>
      </div>

      {errorMessage && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
        >
          {errorMessage}
        </div>
      )}
      {statusNotice && (
        <div
          role="status"
          className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800"
        >
          {statusNotice}
        </div>
      )}

      {/* Water Level & Extraction Summary Banner (Reused across Condition 1 & Condition 2) */}
      <WaterLevelBanner
        gwtText={gwtText}
        onGwtChange={handleGwtChange}
        onGwtBlur={handleGwtBlur}
        gwtError={fieldErrors.gwt}
        eglText={eglText}
        onEglChange={handleEglChange}
        onEglBlur={handleEglBlur}
        eglError={fieldErrors.egl}
        soil={workspace.soil}
        detectedMode={workspace.detected_mode}
        condition1SubMode={
          workspace.site_parameters?.extraction_condition === 'CONDITION_1_DIRECT'
            ? workspace.site_parameters.condition1_sub_mode
            : null
        }
        formulaSummary={workspace.formula_summary}
        warnings={workspace.warnings}
        isApproved={workspace.is_engineer_approved}
        disabled={submitting || defaultsBusy}
      />

      {/* Smart Datum Offset Control Bar (Reused; routes through guarded handler on Condition 2) */}
      <DatumOffsetBar
        datumStatus={workspace.datum_status}
        datumOffsetM={workspace.datum_offset_m}
        datumRuleSummary={workspace.datum_rule_summary}
        busy={datumBusy || defaultsBusy || submitting}
        onApplyDmdDirect={() => void handleDatumUpdate(true, '0.00')}
        onApplyOffset={(offsetStr) => void handleDatumUpdate(false, offsetStr)}
      />

      {/* Condition 2 Global Defaults Strip (PCC = 0.15m default, Roadbase, Plot Area + Re-calculate All Guard) */}
      {isCondition2 && (
        <Condition2DefaultsStrip
          defaultPccText={defaultPccText}
          onDefaultPccChange={(v) => {
            setDefaultPccText(v)
            clearFieldError('pcc')
          }}
          pccError={fieldErrors.pcc}
          defaultRoadbaseText={defaultRoadbaseText}
          onDefaultRoadbaseChange={(v) => {
            setDefaultRoadbaseText(v)
            clearFieldError('roadbase')
          }}
          roadbaseError={fieldErrors.roadbase}
          plotAreaText={plotAreaText}
          onPlotAreaChange={(v) => {
            setPlotAreaText(v)
            clearFieldError('plotArea')
          }}
          plotAreaError={fieldErrors.plotArea}
          verifiedCount={verifiedCondition2Piles.length}
          pendingCount={pendingCondition2Count}
          showRecalculatePrompt={showRecalculatePrompt}
          busy={defaultsBusy || submitting}
          onApplyDefaults={(recalcVerified) =>
            void handleApplyCondition2Defaults(recalcVerified)
          }
          onDismissRecalculatePrompt={() => setShowRecalculatePrompt(false)}
        />
      )}

      {/* Interactive Pin & Polygon Canvas on Cropped 2400px Plot */}
      <DetectedPlotPinMap
        plotPreviewUrl={plotPreviewUrl}
        rows={rows}
        pins={workspace.pins}
        zones={isCondition2 ? workspace.zones : undefined}
        pileItems={isCondition2 ? workspace.pile_items : undefined}
        levelElevationDrafts={levelElevationDrafts}
        selectedRowKey={selectedRowKey}
        selectedPileId={isCondition2 ? selectedPileId : null}
        hoveredPileId={isCondition2 ? hoveredPileId : null}
        onSelectRow={setSelectedRowKey}
        onSelectPile={isCondition2 ? setSelectedPileId : undefined}
        onHoverPile={isCondition2 ? setHoveredPileId : undefined}
        onDropNewPin={(xRatio, yRatio) => {
          if (isCondition2) {
            void handleAddCondition2Pile({ xRatio, yRatio })
          } else {
            addNewLevelRow({ xRatio, yRatio })
          }
        }}
        disabled={submitting || addingPile}
      />

      {/* Interactive Verification Table (Pile-Aware for Condition 2; Levels Table for Condition 1/3) */}
      {isCondition2 ? (
        <PileVerificationTable
          pileItems={workspace.pile_items}
          gwtText={gwtText}
          offsetText={workspace.datum_offset_m || '0.00'}
          selectedPileId={selectedPileId}
          busyPileId={busyPileId}
          addingPile={addingPile}
          disabled={submitting || defaultsBusy}
          onSelectPile={setSelectedPileId}
          onHoverPile={setHoveredPileId}
          onCommitPile={handleCommitCondition2Pile}
          onAddManualPile={() => handleAddCondition2Pile()}
          onDeletePile={handleDeleteCondition2Pile}
        />
      ) : (
        <LevelsReviewTable
          rows={rows}
          gwtText={gwtText}
          levelElevationDrafts={levelElevationDrafts}
          fieldErrors={fieldErrors}
          selectedRowKey={selectedRowKey}
          onSelectRow={setSelectedRowKey}
          onElevationChange={handleElevationChange}
          onElevationBlur={handleElevationBlur}
          onUpdateRow={handleUpdateRow}
          onDeleteRow={handleDeleteRow}
          onAddLevel={() => addNewLevelRow()}
          onRecalculateAndSort={handleRecalculateAndSort}
          disabled={submitting}
        />
      )}

      {/* Engineer Notes */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
        <label
          htmlFor="engineer-notes-textarea"
          className="block text-xs font-bold uppercase tracking-wider text-slate-600"
        >
          Additional Sheet Notes (Displayed in Stage 4 Right-Side NOTES Block)
        </label>
        <textarea
          id="engineer-notes-textarea"
          rows={3}
          value={engineerNoteText}
          onChange={(e) => setEngineerNoteText(e.target.value)}
          placeholder="One note per line (e.g., All elevations referenced to Dubai Municipality Datum DMD; Dewatering designed for 1.0m dry working margin below formation level.)"
          className="mt-2 w-full rounded-lg border border-slate-300 bg-white p-3 text-xs text-slate-900 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
        />
      </div>

      {/* Primary Hard Gate Confirmation Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#0f2952]/20 bg-[#0f2952] px-6 py-4 text-white shadow-sm">
        <div className="flex items-center gap-3">
          <CheckCircle2 className="h-5 w-5 text-emerald-300" />
          <div>
            <p className="text-sm font-semibold">
              {workspace.is_engineer_approved
                ? 'Verification Gate Approved — Stage 4 Unlocked'
                : 'Ready to Lock Civil Engineer Verification?'}
            </p>
            <p className="text-xs text-sky-200">
              {isCondition2
                ? verifiedCondition2Piles.length === 0
                  ? 'Verify at least one pile with ✓ (Top Level & Thickness required) to unlock Stage 4 & Stage 5.'
                  : `Locks GWT (${gwtText.trim() || '—'} M DMD) and ${verifiedCondition2Piles.length} verified (✓) pile group(s) for Horizontal Landscape Sheet rendering.`
                : `Locks GWT (${gwtText.trim() || '—'} M DMD) and ${rows.length} sorted excavation level(s) for Horizontal Landscape Sheet rendering.`}
            </p>
          </div>
        </div>
        <button
          type="button"
          disabled={approveDisabled}
          onClick={() => void handleConfirmApproval()}
          className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-xs transition hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {submitting ? 'Locking Approval...' : 'Confirm & Generate Color-Coded Plot'}
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  )
}
