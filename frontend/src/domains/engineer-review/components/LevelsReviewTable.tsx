import { AlertCircle, MapPin, Plus, RefreshCw, Trash2 } from 'lucide-react'
import type { ConfidenceLevel, DetectionSource } from '../../../shared/types/estimation'

export interface EditableLevelRow {
  rowKey: string
  originalLevelId: string | null
  levelId: string
  rawElevationM: string | null
  datumOffsetM: string
  sourceMemberTag: string
  colorHex: string
  xRatio: number | null
  yRatio: number | null
  detectionSource: DetectionSource | string
  zoneIds: string[]
  zonesCount: number
  netAreaSqm: string
  confidence: ConfidenceLevel
  needsReview: boolean
  formulaAudit: string | null
}

const STRICT_DECIMAL_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/

/**
 * Safely parse a raw decimal draft string to a finite number without mutating input state.
 * Returns `null` for incomplete or non-numeric strings (`""`, `"-"`, `"+"`, `"."`, `"abc"`).
 */
export function parseFiniteNumber(raw: string): number | null {
  const trimmed = raw.trim()
  if (!trimmed || !STRICT_DECIMAL_RE.test(trimmed)) {
    return null
  }
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}

export function computeLiveDrawdown(gwtText: string, levelText: string): string {
  const gwt = parseFiniteNumber(gwtText)
  const lvl = parseFiniteNumber(levelText)
  if (gwt === null || lvl === null) {
    return '—'
  }
  const diff = Math.max(0, gwt - lvl)
  return diff.toFixed(2)
}

function formatSourceBadge(source: string): { label: string; classes: string } {
  switch (source) {
    case 'CAD_ENTITY':
      return { label: 'CAD Text', classes: 'bg-indigo-50 text-indigo-800 ring-indigo-200' }
    case 'PDF_TEXT':
      return { label: 'PDF Text', classes: 'bg-sky-50 text-sky-800 ring-sky-200' }
    case 'VISION_TILE':
      return { label: 'Vision Tile', classes: 'bg-purple-50 text-purple-800 ring-purple-200' }
    case 'OCR_TILE':
      return { label: 'OCR Tile', classes: 'bg-amber-50 text-amber-900 ring-amber-200' }
    case 'SHEET_NOTE':
      return { label: 'General Note', classes: 'bg-slate-100 text-slate-700 ring-slate-200' }
    case 'ENGINEER_PIN':
      return { label: 'Engineer Pin', classes: 'bg-emerald-50 text-emerald-800 ring-emerald-200' }
    case 'LEGEND_SWATCH':
      return { label: 'Legend Swatch', classes: 'bg-teal-50 text-teal-800 ring-teal-200' }
    default:
      return { label: source, classes: 'bg-slate-100 text-slate-700 ring-slate-200' }
  }
}

interface LevelsReviewTableProps {
  rows: EditableLevelRow[]
  gwtText: string
  levelElevationDrafts: Record<string, string>
  fieldErrors: Record<string, string>
  selectedRowKey: string | null
  onSelectRow: (rowKey: string) => void
  onElevationChange: (rowKey: string, rawValue: string) => void
  onElevationBlur: (rowKey: string) => void
  onUpdateRow: (rowKey: string, patch: Partial<EditableLevelRow>) => void
  onDeleteRow: (rowKey: string) => void
  onAddLevel: () => void
  onRecalculateAndSort: () => void
  disabled?: boolean
}

export function LevelsReviewTable({
  rows,
  gwtText,
  levelElevationDrafts,
  fieldErrors,
  selectedRowKey,
  onSelectRow,
  onElevationChange,
  onElevationBlur,
  onUpdateRow,
  onDeleteRow,
  onAddLevel,
  onRecalculateAndSort,
  disabled = false,
}: LevelsReviewTableProps) {
  return (
    <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Excavation Levels Verification Table (Shallowest → Deepest)
          </h3>
          <p className="text-xs text-slate-500">
            Click any row to highlight its pin on the plot. Levels automatically sort from Level 01
            (shallowest) to Level N (deepest) upon recalculation or approval.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={disabled}
            onClick={onRecalculateAndSort}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Recalculate Drawdowns
          </button>
          <button
            type="button"
            disabled={disabled}
            onClick={onAddLevel}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#0f2952] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#163a72] disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" />
            Add Missing Level
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
          <thead className="bg-slate-50 text-[11px] font-bold uppercase tracking-wider text-slate-600">
            <tr>
              <th className="px-4 py-3">Pin / Level ID</th>
              <th className="px-4 py-3">Excavation Level (M DMD)</th>
              <th className="px-4 py-3">Source Member &amp; Provenance</th>
              <th className="px-4 py-3">Required Drawdown (m)</th>
              <th className="px-4 py-3">Color Swatch</th>
              <th className="px-4 py-3 text-center">Zones</th>
              <th className="px-4 py-3 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white">
            {rows.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-5 py-10 text-center text-sm text-slate-500">
                  No excavation levels extracted yet. Click{' '}
                  <button
                    type="button"
                    onClick={onAddLevel}
                    className="font-semibold text-[#0f2952] underline"
                  >
                    + Add Missing Level
                  </button>{' '}
                  or use <strong>Drop Pin on Plot</strong> above to place a level directly on the
                  drawing.
                </td>
              </tr>
            ) : (
              rows.map((row, idx) => {
                const elevDraft = levelElevationDrafts[row.rowKey] ?? ''
                const elevError = fieldErrors[`elev:${row.rowKey}`]
                const tagError = fieldErrors[`tag:${row.rowKey}`]
                const liveDrawdown = computeLiveDrawdown(gwtText, elevDraft)
                const numericDrawdown = parseFiniteNumber(liveDrawdown)
                const isSelected = row.rowKey === selectedRowKey
                const srcBadge = formatSourceBadge(row.detectionSource)
                const hasOffset = (parseFiniteNumber(row.datumOffsetM) ?? 0) !== 0

                return (
                  <tr
                    key={row.rowKey}
                    onClick={() => onSelectRow(row.rowKey)}
                    className={`cursor-pointer transition ${
                      isSelected
                        ? 'bg-sky-50/80 ring-1 ring-inset ring-[#0f2952]/30'
                        : row.needsReview
                          ? 'bg-amber-50/30 hover:bg-amber-50/50'
                          : 'hover:bg-slate-50/70'
                    }`}
                  >
                    <td className="px-4 py-3 align-top whitespace-nowrap">
                      <span className="inline-flex items-center gap-2 font-mono font-bold text-slate-900">
                        <span
                          className="inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1 text-[10px] font-bold text-white shadow-2xs"
                          style={{ backgroundColor: row.colorHex }}
                        >
                          #{idx + 1}
                        </span>
                        Level {String(idx + 1).padStart(2, '0')}
                      </span>
                    </td>

                    <td className="px-4 py-3 align-top whitespace-nowrap">
                      <input
                        type="text"
                        inputMode="decimal"
                        autoComplete="off"
                        spellCheck={false}
                        disabled={disabled}
                        value={elevDraft}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => onElevationChange(row.rowKey, e.target.value)}
                        onBlur={() => onElevationBlur(row.rowKey)}
                        placeholder="-1.50"
                        aria-label={`Excavation level for row ${idx + 1}`}
                        aria-invalid={Boolean(elevError)}
                        className={`w-32 rounded-md border px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none disabled:opacity-60 ${
                          elevError
                            ? 'border-red-500 bg-red-50/40 focus:border-red-600 focus:ring-red-200'
                            : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                        }`}
                      />
                      {hasOffset && row.rawElevationM && (
                        <p className="mt-1 font-mono text-[10px] text-slate-500">
                          Raw {row.rawElevationM} + ({row.datumOffsetM})
                        </p>
                      )}
                      {elevError && (
                        <p className="mt-1 text-[10px] font-medium text-red-600">{elevError}</p>
                      )}
                    </td>

                    <td className="min-w-[230px] px-4 py-3 align-top">
                      <input
                        type="text"
                        disabled={disabled}
                        value={row.sourceMemberTag}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) =>
                          onUpdateRow(row.rowKey, { sourceMemberTag: e.target.value })
                        }
                        placeholder="e.g., Raft Slab, F1, Lift Pit"
                        aria-label={`Source member tag for row ${idx + 1}`}
                        aria-invalid={Boolean(tagError)}
                        className={`w-full rounded-md border px-2.5 py-1.5 text-xs text-slate-900 focus:ring-2 focus:outline-none disabled:opacity-60 ${
                          tagError
                            ? 'border-red-500 bg-red-50/40 focus:border-red-600 focus:ring-red-200'
                            : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                        }`}
                      />
                      {tagError && (
                        <p className="mt-1 text-[10px] font-medium text-red-600">{tagError}</p>
                      )}

                      {/* Provenance & Coordinate Pills */}
                      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
                        <span
                          className={`rounded px-1.5 py-0.5 font-semibold ring-1 ${srcBadge.classes}`}
                        >
                          {srcBadge.label}
                        </span>
                        {row.xRatio !== null && row.yRatio !== null && (
                          <span className="inline-flex items-center gap-0.5 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-600">
                            <MapPin className="h-2.5 w-2.5 text-[#0f2952]" />
                            Plot @ ({Math.round(row.xRatio * 100)}%, {Math.round(row.yRatio * 100)}
                            %)
                          </span>
                        )}
                        {row.needsReview && (
                          <span className="inline-flex items-center gap-0.5 font-semibold text-amber-700">
                            <AlertCircle className="h-3 w-3" />
                            {row.confidence}
                          </span>
                        )}
                      </div>
                    </td>

                    <td className="px-4 py-3 align-top whitespace-nowrap">
                      <span
                        className={`inline-flex rounded-md px-2.5 py-1 font-mono text-xs font-bold ${
                          numericDrawdown !== null && numericDrawdown > 0
                            ? 'bg-sky-50 text-[#0f2952] ring-1 ring-sky-200'
                            : 'bg-slate-100 text-slate-600'
                        }`}
                      >
                        {liveDrawdown === '—' ? '—' : `${liveDrawdown} m`}
                      </span>
                    </td>

                    <td className="px-4 py-3 align-top whitespace-nowrap">
                      <div className="flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
                        <input
                          type="color"
                          disabled={disabled}
                          value={row.colorHex}
                          onChange={(e) =>
                            onUpdateRow(row.rowKey, { colorHex: e.target.value.toUpperCase() })
                          }
                          aria-label={`Color swatch for row ${idx + 1}`}
                          className="h-7 w-9 cursor-pointer rounded border border-slate-300 bg-white p-0.5"
                        />
                        <span className="font-mono text-[11px] text-slate-600">
                          {row.colorHex.toUpperCase()}
                        </span>
                      </div>
                    </td>

                    <td className="px-4 py-3 text-center align-top whitespace-nowrap">
                      <span className="inline-flex rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-xs font-semibold text-slate-800">
                        {row.zonesCount}
                      </span>
                      {Number.parseFloat(row.netAreaSqm) > 0 && (
                        <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                          {row.netAreaSqm} m²
                        </p>
                      )}
                    </td>

                    <td className="px-4 py-3 text-right align-top whitespace-nowrap">
                      <button
                        type="button"
                        disabled={disabled}
                        onClick={(e) => {
                          e.stopPropagation()
                          onDeleteRow(row.rowKey)
                        }}
                        className="rounded-md p-1.5 text-slate-400 transition hover:bg-red-50 hover:text-red-600 disabled:opacity-50"
                        title="Delete level row"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </td>
                  </tr>
                )
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}
