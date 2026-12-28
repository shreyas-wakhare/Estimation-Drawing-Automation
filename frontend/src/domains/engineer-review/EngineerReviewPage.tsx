import { useEffect, useRef, useState } from 'react'
import { ArrowRight, CheckCircle2, ShieldCheck } from 'lucide-react'
import { extractApiErrorMessage, resolveApiAssetUrl } from '../../shared/apiClient'
import type {
  ApproveLevelsPayload,
  EstimationWorkspace,
  UniqueLevel,
} from '../../shared/types/estimation'
import { applyDatumOffset, approveLevels } from './api'
import { DatumOffsetBar } from './components/DatumOffsetBar'
import { DetectedPlotPinMap } from './components/DetectedPlotPinMap'
import {
  LevelsReviewTable,
  parseFiniteNumber,
  type EditableLevelRow,
} from './components/LevelsReviewTable'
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
  ].join('::')
}

export function EngineerReviewPage({
  workspace,
  onWorkspaceUpdated,
  onApproved,
  onGoBackToUpload,
}: EngineerReviewPageProps) {
  const initialState = buildInitialRowsAndDrafts(workspace.levels)

  const [gwtText, setGwtText] = useState<string>(
    workspace.soil?.natural_water_level_dmd ?? '',
  )
  const [eglText, setEglText] = useState<string>(
    workspace.soil?.existing_ground_level_dmd ?? '',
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

  // Guarded initialization: only re-hydrate local drafts when estimation ID or persisted backend revision changes
  const lastSyncedSignatureRef = useRef<string>(workspaceSyncSignature(workspace))

  useEffect(() => {
    const nextSignature = workspaceSyncSignature(workspace)
    if (lastSyncedSignatureRef.current === nextSignature) {
      return
    }
    lastSyncedSignatureRef.current = nextSignature

    const rebuilt = buildInitialRowsAndDrafts(workspace.levels)
    setGwtText(workspace.soil?.natural_water_level_dmd ?? '')
    setEglText(workspace.soil?.existing_ground_level_dmd ?? '')
    setRows(rebuilt.rows)
    setLevelElevationDrafts(rebuilt.drafts)
    setEngineerNoteText(workspace.engineer_notes.join('\n'))
    setSelectedRowKey(rebuilt.rows[0]?.rowKey ?? null)
    setFieldErrors({})
  }, [workspace])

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
      setGwtText(parsed.toFixed(2))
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

  async function handleDatumUpdate(useDmdDirect: boolean, offsetStr: string) {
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

  return (
    <div className="space-y-5">
      {/* Hard Gate Header Notice */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300/80 bg-amber-50 px-5 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-500/15 text-amber-800">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <p className="text-xs font-bold uppercase tracking-wider text-amber-900">
              Stage 3 · Mandatory Civil Engineer Verification Gate
            </p>
            <p className="text-xs text-amber-800">
              Verify detected pins, datum offset, and Groundwater Table (GWT). Color-mapped plot
              rendering (Stage 4) remains locked until you confirm this dataset.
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

      {/* Water Level & Extraction Summary Banner */}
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
        disabled={submitting}
      />

      {/* Smart Datum Offset Control Bar */}
      <DatumOffsetBar
        datumStatus={workspace.datum_status}
        datumOffsetM={workspace.datum_offset_m}
        datumRuleSummary={workspace.datum_rule_summary}
        busy={datumBusy || submitting}
        onApplyDmdDirect={() => void handleDatumUpdate(true, '0.00')}
        onApplyOffset={(offsetStr) => void handleDatumUpdate(false, offsetStr)}
      />

      {/* Interactive Pin Map on Cropped 2400px Plot */}
      <DetectedPlotPinMap
        plotPreviewUrl={plotPreviewUrl}
        rows={rows}
        pins={workspace.pins}
        levelElevationDrafts={levelElevationDrafts}
        selectedRowKey={selectedRowKey}
        onSelectRow={setSelectedRowKey}
        onDropNewPin={(xRatio, yRatio) => addNewLevelRow({ xRatio, yRatio })}
        disabled={submitting}
      />

      {/* Interactive Verification Table */}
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
              Locks GWT ({gwtText.trim() || '—'} M DMD) and {rows.length} sorted excavation level(s)
              for Horizontal Landscape Sheet rendering.
            </p>
          </div>
        </div>
        <button
          type="button"
          disabled={submitting}
          onClick={() => void handleConfirmApproval()}
          className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-xs transition hover:bg-amber-300 disabled:opacity-60"
        >
          {submitting ? 'Locking Approval...' : 'Confirm & Generate Color-Coded Plot'}
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  )
}
