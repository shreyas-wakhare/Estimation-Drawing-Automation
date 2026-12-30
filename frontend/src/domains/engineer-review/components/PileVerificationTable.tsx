import { Fragment, useEffect, useState } from 'react'
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Loader2,
  MapPin,
  Plus,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react'
import type { PileCapItem, PileVerificationStatus } from '../../../shared/types/estimation'
import {
  computeLiveDrawdown,
  computePileExcavationPreview,
  formatBlurDecimal,
  parseFiniteNumber,
} from '../../../shared/utils/decimal'

export interface PileFieldDraft {
  pileTag: string
  topText: string
  thicknessText: string
  pccText: string
  roadbaseText: string
  explicitDmd: boolean
  colorHex: string
}

interface PileVerificationTableProps {
  pileItems: PileCapItem[]
  gwtText: string
  offsetText: string
  selectedPileId: string | null
  busyPileId: string | null
  addingPile: boolean
  disabled?: boolean
  onSelectPile: (pileId: string | null) => void
  onHoverPile: (pileId: string | null) => void
  onCommitPile: (
    pileId: string,
    draft: PileFieldDraft,
    nextStatus: PileVerificationStatus,
  ) => Promise<void>
  onAddManualPile: () => Promise<void>
  onDeletePile: (pileId: string) => Promise<void>
}

function buildDraftFromPile(pile: PileCapItem): PileFieldDraft {
  return {
    pileTag: pile.pile_tag,
    topText: pile.top_level_m ?? '',
    thicknessText: pile.thickness_m ?? '',
    pccText: pile.pcc_thickness_m ?? '0.15',
    roadbaseText: pile.roadbase_thickness_m ?? '0.00',
    explicitDmd: pile.explicit_dmd,
    colorHex: pile.color_hex.toUpperCase(),
  }
}

function validatePileDraft(
  draft: PileFieldDraft,
  requireComputedForVerify: boolean,
): Record<string, string> {
  const errors: Record<string, string> = {}

  if (!draft.pileTag.trim()) {
    errors.pileTag = 'Pile / Cap tag is required.'
  }

  const topTrim = draft.topText.trim()
  const parsedTop = topTrim ? parseFiniteNumber(topTrim) : null
  if (requireComputedForVerify && parsedTop === null) {
    errors.topText = 'Enter numeric Top Level (e.g., -3.10).'
  } else if (topTrim && parsedTop === null) {
    errors.topText = 'Invalid decimal number.'
  }

  const thkTrim = draft.thicknessText.trim()
  const parsedThk = thkTrim ? parseFiniteNumber(thkTrim) : null
  if (requireComputedForVerify && (parsedThk === null || parsedThk < 0)) {
    errors.thicknessText = 'Enter non-negative Thickness (m).'
  } else if (thkTrim && (parsedThk === null || parsedThk < 0)) {
    errors.thicknessText = 'Must be a number ≥ 0.'
  }

  const parsedPcc = parseFiniteNumber(draft.pccText)
  if (parsedPcc === null || parsedPcc < 0) {
    errors.pccText = 'Enter PCC ≥ 0 (e.g., 0.15).'
  }

  const parsedRb = parseFiniteNumber(draft.roadbaseText)
  if (parsedRb === null || parsedRb < 0) {
    errors.roadbaseText = 'Enter Roadbase ≥ 0 (e.g., 0.00).'
  }

  return errors
}

function StatusBadge({ status }: { status: PileVerificationStatus }) {
  if (status === 'VERIFIED') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800 ring-1 ring-emerald-200">
        <Check className="h-3 w-3 stroke-[2.5]" />
        Verified
      </span>
    )
  }
  if (status === 'EXCLUDED') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-slate-200 px-2 py-0.5 text-[10px] font-bold text-slate-600">
        <X className="h-3 w-3 stroke-[2.5]" />
        Excluded
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-bold text-amber-900 ring-1 ring-amber-200">
      Pending
    </span>
  )
}

export function PileVerificationTable({
  pileItems,
  gwtText,
  offsetText,
  selectedPileId,
  busyPileId,
  addingPile,
  disabled = false,
  onSelectPile,
  onHoverPile,
  onCommitPile,
  onAddManualPile,
  onDeletePile,
}: PileVerificationTableProps) {
  const [drafts, setDrafts] = useState<Record<string, PileFieldDraft>>(() => {
    const map: Record<string, PileFieldDraft> = {}
    for (const p of pileItems) {
      map[p.pile_id] = buildDraftFromPile(p)
    }
    return map
  })
  const [rowErrors, setRowErrors] = useState<Record<string, Record<string, string>>>({})

  // Sync fresh server pile snapshots while keeping active edits on expanded row safe unless server values changed
  useEffect(() => {
    setDrafts((prev) => {
      const next: Record<string, PileFieldDraft> = {}
      for (const p of pileItems) {
        next[p.pile_id] = buildDraftFromPile(p)
      }
      // Keep unsaved local text only for the currently open row if user hasn't just saved it
      if (selectedPileId && prev[selectedPileId] && next[selectedPileId]) {
        const srv = next[selectedPileId]
        const loc = prev[selectedPileId]
        if (
          loc.pileTag === srv.pileTag &&
          loc.topText === srv.topText &&
          loc.thicknessText === srv.thicknessText &&
          loc.pccText === srv.pccText &&
          loc.roadbaseText === srv.roadbaseText
        ) {
          next[selectedPileId] = loc
        }
      }
      return next
    })
  }, [pileItems, selectedPileId])

  function getDraft(pile: PileCapItem): PileFieldDraft {
    return drafts[pile.pile_id] ?? buildDraftFromPile(pile)
  }

  function updateDraft(pile: PileCapItem, patch: Partial<PileFieldDraft>) {
    setDrafts((prev) => ({
      ...prev,
      [pile.pile_id]: { ...(prev[pile.pile_id] ?? buildDraftFromPile(pile)), ...patch },
    }))
    setRowErrors((prev) => {
      if (!prev[pile.pile_id]) {
        return prev
      }
      const nextRowErrs = { ...prev[pile.pile_id] }
      for (const k of Object.keys(patch)) {
        delete nextRowErrs[k]
      }
      return { ...prev, [pile.pile_id]: nextRowErrs }
    })
  }

  async function handleAction(pile: PileCapItem, targetStatus: PileVerificationStatus) {
    const draft = getDraft(pile)
    const requireVerifyFields = targetStatus === 'VERIFIED'
    const errs = validatePileDraft(draft, requireVerifyFields)
    if (Object.keys(errs).length > 0) {
      setRowErrors((prev) => ({ ...prev, [pile.pile_id]: errs }))
      onSelectPile(pile.pile_id) // Expand row so engineer immediately sees inline errors
      return
    }
    setRowErrors((prev) => {
      const next = { ...prev }
      delete next[pile.pile_id]
      return next
    })
    await onCommitPile(pile.pile_id, draft, targetStatus)
  }

  const verifiedCount = pileItems.filter((p) => p.is_verified && !p.is_excluded).length
  const excludedCount = pileItems.filter((p) => p.is_excluded).length
  const pendingCount = pileItems.length - verifiedCount - excludedCount

  return (
    <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Pile / Cap Verification Table (Shallowest → Deepest)
            </h3>
            <span className="rounded-full bg-emerald-100 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-800">
              {verifiedCount} ✓ Verified
            </span>
            <span className="rounded-full bg-amber-100 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-900">
              {pendingCount} Pending
            </span>
            {excludedCount > 0 && (
              <span className="rounded-full bg-slate-200 px-2 py-0.5 font-mono text-[10px] font-bold text-slate-600">
                {excludedCount} ✗ Excluded
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            Click any pile row to expand its 4 calculation fields (Top Level, Thickness, PCC,
            Roadbase) and cross-highlight its polygon &amp; pins on the plot. Use ✓ to lock or ✗ to
            exclude.
          </p>
        </div>

        <button
          type="button"
          disabled={disabled || addingPile}
          onClick={() => void onAddManualPile()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#0f2952] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#163a72] disabled:opacity-50"
        >
          {addingPile ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Plus className="h-3.5 w-3.5" />
          )}
          Add Manual Pile / Cap
        </button>
      </div>

      <div className="overflow-x-auto">
        <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
          <thead className="bg-slate-50 text-[11px] font-bold uppercase tracking-wider text-slate-600">
            <tr>
              <th className="px-4 py-3">Pile / Cap &amp; Status</th>
              <th className="px-4 py-3">Excavation Level (M DMD)</th>
              <th className="px-4 py-3">Drawdown (m)</th>
              <th className="px-4 py-3">4-Field Inputs (Top / Thk / PCC / RB)</th>
              <th className="px-4 py-3">Color &amp; Zones</th>
              <th className="px-4 py-3 text-right">Verify (✓ / ✗)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white">
            {pileItems.length === 0 ? (
              <tr>
                <td colSpan={6} className="px-6 py-10 text-center">
                  <AlertCircle className="mx-auto h-7 w-7 text-amber-500" />
                  <p className="mt-2 text-sm font-semibold text-slate-800">
                    No pile caps or pile tags were detected in the drawing
                  </p>
                  <p className="mx-auto mt-1 max-w-md text-xs text-slate-500">
                    Click <strong>+ Add Manual Pile / Cap</strong> below or use{' '}
                    <strong>Drop Pin on Plot</strong> on the canvas above to add pile rows and
                    verify them with ✓.
                  </p>
                  <button
                    type="button"
                    disabled={disabled || addingPile}
                    onClick={() => void onAddManualPile()}
                    className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white hover:bg-[#163a72] disabled:opacity-50"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    Add Manual Pile / Cap
                  </button>
                </td>
              </tr>
            ) : (
              pileItems.map((pile, idx) => {
                const draft = getDraft(pile)
                const isExpanded = selectedPileId === pile.pile_id
                const isRowBusy = busyPileId === pile.pile_id
                const errs = rowErrors[pile.pile_id] ?? {}
                const hasErrs = Object.keys(errs).length > 0

                const preview = computePileExcavationPreview({
                  topText: draft.topText,
                  thicknessText: draft.thicknessText,
                  pccText: draft.pccText,
                  roadbaseText: draft.roadbaseText,
                  offsetText,
                  explicitDmd: draft.explicitDmd,
                })
                const displayElev =
                  preview.computedDmd ?? pile.computed_excavation_level_dmd ?? null
                const liveDrawdown =
                  displayElev !== null ? computeLiveDrawdown(gwtText, displayElev) : '—'
                const numDrawdown = parseFiniteNumber(liveDrawdown)

                return (
                  <Fragment key={pile.pile_id}>
                    <tr
                      onClick={() => onSelectPile(isExpanded ? null : pile.pile_id)}
                      onMouseEnter={() => onHoverPile(pile.pile_id)}
                      onMouseLeave={() => onHoverPile(null)}
                      aria-expanded={isExpanded}
                      className={`cursor-pointer transition ${
                        pile.is_excluded
                          ? 'bg-slate-50/80 text-slate-400 line-through opacity-75 hover:bg-slate-100/70'
                          : isExpanded
                            ? 'bg-sky-50/90 ring-1 ring-inset ring-[#0f2952]/30'
                            : pile.is_verified
                              ? 'bg-emerald-50/35 hover:bg-emerald-50/60'
                              : 'hover:bg-slate-50/70'
                      }`}
                    >
                      <td className="px-4 py-3 align-top whitespace-nowrap">
                        <div className="flex items-center gap-2">
                          {isExpanded ? (
                            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#0f2952]" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                          )}
                          <span
                            className="inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1 font-mono text-[10px] font-bold text-white shadow-2xs"
                            style={{ backgroundColor: draft.colorHex }}
                          >
                            #{idx + 1}
                          </span>
                          <span className="font-mono font-bold text-slate-900">
                            {pile.pile_tag}
                          </span>
                          <StatusBadge status={pile.verification_status} />
                          {/^RAFT\b/i.test(pile.pile_tag) &&
                            !pile.is_verified &&
                            !pile.is_excluded && (
                              <span
                                title="Optional Raft slab — kept uncolored by default unless verified with ✓"
                                className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600 ring-1 ring-slate-200"
                              >
                                Optional Raft
                              </span>
                            )}
                        </div>
                        {pile.x_ratio !== null && pile.y_ratio !== null && (
                          <p className="mt-1 ml-6 inline-flex items-center gap-1 font-mono text-[10px] text-slate-500">
                            <MapPin className="h-2.5 w-2.5 text-[#0f2952]" />
                            Pin @ ({Math.round(pile.x_ratio * 100)}%, {Math.round(pile.y_ratio * 100)}
                            %)
                          </p>
                        )}
                      </td>

                      <td className="px-4 py-3 align-top whitespace-nowrap">
                        {displayElev !== null ? (
                          <span className="font-mono text-xs font-bold text-slate-900">
                            {Number(displayElev) >= 0 ? `+${displayElev}` : displayElev} M DMD
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-900">
                            <AlertCircle className="h-3 w-3" />
                            Enter Top &amp; Thk
                          </span>
                        )}
                        {hasErrs && (
                          <p className="mt-1 text-[10px] font-semibold text-red-600">
                            Fix inline field errors
                          </p>
                        )}
                      </td>

                      <td className="px-4 py-3 align-top whitespace-nowrap">
                        <span
                          className={`inline-flex rounded-md px-2.5 py-1 font-mono text-xs font-bold ${
                            numDrawdown !== null && numDrawdown > 0
                              ? 'bg-sky-50 text-[#0f2952] ring-1 ring-sky-200'
                              : 'bg-slate-100 text-slate-600'
                          }`}
                        >
                          {liveDrawdown === '—' ? '—' : `${liveDrawdown} m`}
                        </span>
                      </td>

                      <td className="px-4 py-3 align-top">
                        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-slate-700">
                          <span className="rounded bg-slate-100 px-1.5 py-0.5">
                            Top: <strong>{draft.topText || '—'}</strong>
                          </span>
                          <span className="rounded bg-slate-100 px-1.5 py-0.5">
                            Thk: <strong>{draft.thicknessText || '—'}</strong>
                          </span>
                          <span className="rounded bg-slate-100 px-1.5 py-0.5">
                            PCC: <strong>{draft.pccText || '0.15'}</strong>
                          </span>
                          <span className="rounded bg-slate-100 px-1.5 py-0.5">
                            RB: <strong>{draft.roadbaseText || '0.00'}</strong>
                          </span>
                        </div>
                      </td>

                      <td className="px-4 py-3 align-top whitespace-nowrap">
                        <div className="flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
                          <input
                            type="color"
                            disabled={disabled || isRowBusy}
                            value={draft.colorHex}
                            onChange={(e) =>
                              updateDraft(pile, { colorHex: e.target.value.toUpperCase() })
                            }
                            aria-label={`Color swatch for ${pile.pile_tag}`}
                            className="h-6 w-8 cursor-pointer rounded border border-slate-300 bg-white p-0.5"
                          />
                          <div className="font-mono text-[10px] text-slate-600">
                            <span>{pile.zones_count} poly</span>
                            {Number.parseFloat(pile.net_area_sqm) > 0 && (
                              <span className="block text-slate-500">{pile.net_area_sqm} m²</span>
                            )}
                          </div>
                        </div>
                      </td>

                      <td
                        className="px-4 py-3 text-right align-top whitespace-nowrap"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={disabled || isRowBusy}
                            onClick={() => void handleAction(pile, 'VERIFIED')}
                            title="Verify & lock pile excavation level (✓)"
                            aria-label={`Verify ${pile.pile_tag}`}
                            className={`inline-flex h-7 w-7 items-center justify-center rounded-md border transition disabled:opacity-50 ${
                              pile.is_verified
                                ? 'border-emerald-600 bg-emerald-600 text-white shadow-2xs'
                                : 'border-emerald-300 bg-emerald-50 text-emerald-700 hover:bg-emerald-600 hover:text-white'
                            }`}
                          >
                            {isRowBusy ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <Check className="h-4 w-4 stroke-[2.5]" />
                            )}
                          </button>

                          {pile.is_excluded ? (
                            <button
                              type="button"
                              disabled={disabled || isRowBusy}
                              onClick={() => void handleAction(pile, 'PENDING')}
                              title="Restore excluded pile to Pending"
                              aria-label={`Restore ${pile.pile_tag}`}
                              className="inline-flex h-7 items-center gap-1 rounded-md border border-slate-300 bg-white px-2 text-[10px] font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                            >
                              <RotateCcw className="h-3 w-3" />
                              Restore
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={disabled || isRowBusy}
                              onClick={() => void handleAction(pile, 'EXCLUDED')}
                              title="Exclude pile from approved levels & export (✗)"
                              aria-label={`Exclude ${pile.pile_tag}`}
                              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-red-200 bg-red-50 text-red-600 transition hover:bg-red-600 hover:text-white disabled:opacity-50"
                            >
                              <X className="h-4 w-4 stroke-[2.5]" />
                            </button>
                          )}

                          <button
                            type="button"
                            disabled={disabled || isRowBusy}
                            onClick={() => void onDeletePile(pile.pile_id)}
                            title="Delete pile row"
                            aria-label={`Delete ${pile.pile_tag}`}
                            className="rounded-md p-1.5 text-slate-400 transition hover:bg-red-50 hover:text-red-600 disabled:opacity-50"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>

                    {/* Expanded Inline 4-Field Geotechnical Editor */}
                    {isExpanded && (
                      <tr className="bg-sky-50/50">
                        <td colSpan={6} className="border-t border-sky-200/80 px-5 py-4">
                          <div className="space-y-3">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#0f2952]">
                                  Edit 4 Per-Pile Engineering Fields — {pile.pile_tag}
                                </span>
                                <label className="ml-2 inline-flex items-center gap-1.5 text-[11px] text-slate-600">
                                  <input
                                    type="checkbox"
                                    disabled={disabled || isRowBusy}
                                    checked={draft.explicitDmd}
                                    onChange={(e) =>
                                      updateDraft(pile, { explicitDmd: e.target.checked })
                                    }
                                    className="h-3.5 w-3.5 accent-[#0f2952]"
                                  />
                                  Top Level already in DMD (ignore local offset)
                                </label>
                              </div>

                              <div className="flex items-center gap-2">
                                <label
                                  htmlFor={`pile-tag-${pile.pile_id}`}
                                  className="text-[10px] font-bold uppercase tracking-wider text-slate-500"
                                >
                                  Tag:
                                </label>
                                <input
                                  id={`pile-tag-${pile.pile_id}`}
                                  type="text"
                                  disabled={disabled || isRowBusy}
                                  value={draft.pileTag}
                                  onChange={(e) => updateDraft(pile, { pileTag: e.target.value })}
                                  className={`w-36 rounded-md border px-2 py-1 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                                    errs.pileTag
                                      ? 'border-red-500 bg-red-50/40'
                                      : 'border-slate-300 bg-white focus:border-[#0f2952]'
                                  }`}
                                />
                              </div>
                            </div>

                            {/* 4 Per-Pile Inputs: Top Level, Thickness, PCC, Roadbase */}
                            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                              <div>
                                <label
                                  htmlFor={`pile-top-${pile.pile_id}`}
                                  className="block text-[10px] font-bold uppercase tracking-wider text-slate-600"
                                >
                                  1. Top Level (M) <span className="text-red-500">*</span>
                                </label>
                                <input
                                  id={`pile-top-${pile.pile_id}`}
                                  type="text"
                                  inputMode="decimal"
                                  autoComplete="off"
                                  spellCheck={false}
                                  disabled={disabled || isRowBusy}
                                  value={draft.topText}
                                  onChange={(e) => updateDraft(pile, { topText: e.target.value })}
                                  onBlur={() =>
                                    updateDraft(pile, { topText: formatBlurDecimal(draft.topText) })
                                  }
                                  placeholder="e.g., -3.10"
                                  aria-invalid={Boolean(errs.topText)}
                                  className={`mt-1 w-full rounded-md border px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none ${
                                    errs.topText
                                      ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                                      : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                                  }`}
                                />
                                {errs.topText && (
                                  <p className="mt-1 text-[10px] font-medium text-red-600">
                                    {errs.topText}
                                  </p>
                                )}
                              </div>

                              <div>
                                <label
                                  htmlFor={`pile-thk-${pile.pile_id}`}
                                  className="block text-[10px] font-bold uppercase tracking-wider text-slate-600"
                                >
                                  2. Thickness / Cap Depth (m){' '}
                                  <span className="text-red-500">*</span>
                                </label>
                                <input
                                  id={`pile-thk-${pile.pile_id}`}
                                  type="text"
                                  inputMode="decimal"
                                  autoComplete="off"
                                  spellCheck={false}
                                  disabled={disabled || isRowBusy}
                                  value={draft.thicknessText}
                                  onChange={(e) =>
                                    updateDraft(pile, { thicknessText: e.target.value })
                                  }
                                  onBlur={() =>
                                    updateDraft(pile, {
                                      thicknessText: formatBlurDecimal(draft.thicknessText),
                                    })
                                  }
                                  placeholder="e.g., 1.90"
                                  aria-invalid={Boolean(errs.thicknessText)}
                                  className={`mt-1 w-full rounded-md border px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none ${
                                    errs.thicknessText
                                      ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                                      : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                                  }`}
                                />
                                {errs.thicknessText && (
                                  <p className="mt-1 text-[10px] font-medium text-red-600">
                                    {errs.thicknessText}
                                  </p>
                                )}
                              </div>

                              <div>
                                <label
                                  htmlFor={`pile-pcc-${pile.pile_id}`}
                                  className="block text-[10px] font-bold uppercase tracking-wider text-slate-600"
                                >
                                  3. PCC (m)
                                </label>
                                <input
                                  id={`pile-pcc-${pile.pile_id}`}
                                  type="text"
                                  inputMode="decimal"
                                  autoComplete="off"
                                  spellCheck={false}
                                  disabled={disabled || isRowBusy}
                                  value={draft.pccText}
                                  onChange={(e) => updateDraft(pile, { pccText: e.target.value })}
                                  onBlur={() =>
                                    updateDraft(pile, { pccText: formatBlurDecimal(draft.pccText) })
                                  }
                                  placeholder="0.15"
                                  aria-invalid={Boolean(errs.pccText)}
                                  className={`mt-1 w-full rounded-md border px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none ${
                                    errs.pccText
                                      ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                                      : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                                  }`}
                                />
                                {errs.pccText && (
                                  <p className="mt-1 text-[10px] font-medium text-red-600">
                                    {errs.pccText}
                                  </p>
                                )}
                              </div>

                              <div>
                                <label
                                  htmlFor={`pile-rb-${pile.pile_id}`}
                                  className="block text-[10px] font-bold uppercase tracking-wider text-slate-600"
                                >
                                  4. Roadbase (m)
                                </label>
                                <input
                                  id={`pile-rb-${pile.pile_id}`}
                                  type="text"
                                  inputMode="decimal"
                                  autoComplete="off"
                                  spellCheck={false}
                                  disabled={disabled || isRowBusy}
                                  value={draft.roadbaseText}
                                  onChange={(e) =>
                                    updateDraft(pile, { roadbaseText: e.target.value })
                                  }
                                  onBlur={() =>
                                    updateDraft(pile, {
                                      roadbaseText: formatBlurDecimal(draft.roadbaseText),
                                    })
                                  }
                                  placeholder="0.00"
                                  aria-invalid={Boolean(errs.roadbaseText)}
                                  className={`mt-1 w-full rounded-md border px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none ${
                                    errs.roadbaseText
                                      ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                                      : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                                  }`}
                                />
                                {errs.roadbaseText && (
                                  <p className="mt-1 text-[10px] font-medium text-red-600">
                                    {errs.roadbaseText}
                                  </p>
                                )}
                              </div>
                            </div>

                            {/* Live Formula Readout + Commit Buttons */}
                            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-3.5 py-2.5">
                              <p className="font-mono text-[11px] font-medium text-slate-700">
                                {preview.formulaText}
                              </p>
                              <div className="flex flex-wrap items-center gap-2">
                                <button
                                  type="button"
                                  disabled={disabled || isRowBusy}
                                  onClick={() => void handleAction(pile, 'PENDING')}
                                  className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                                >
                                  Save Draft
                                </button>
                                <button
                                  type="button"
                                  disabled={disabled || isRowBusy}
                                  onClick={() => void handleAction(pile, 'EXCLUDED')}
                                  className="inline-flex items-center gap-1 rounded-md border border-red-200 bg-red-50 px-3 py-1.5 text-xs font-semibold text-red-700 hover:bg-red-100 disabled:opacity-50"
                                >
                                  <X className="h-3.5 w-3.5" />
                                  Exclude (✗)
                                </button>
                                <button
                                  type="button"
                                  disabled={disabled || isRowBusy}
                                  onClick={() => void handleAction(pile, 'VERIFIED')}
                                  className="inline-flex items-center gap-1 rounded-md bg-emerald-600 px-3.5 py-1.5 text-xs font-bold text-white shadow-2xs hover:bg-emerald-500 disabled:opacity-50"
                                >
                                  {isRowBusy ? (
                                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                  ) : (
                                    <Check className="h-3.5 w-3.5 stroke-[2.5]" />
                                  )}
                                  Save &amp; Verify (✓)
                                </button>
                              </div>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                )
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}
