import { useEffect, useState } from 'react'
import {
  ArrowRight,
  Check,
  Crop,
  Eye,
  EyeOff,
  FileDown,
  Maximize2,
  MousePointerClick,
  PenTool,
  Sparkles,
  Trash2,
  Undo2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { extractApiErrorMessage, resolveApiAssetUrl } from '../../shared/apiClient'
import {
  LANDSCAPE_SHEET_GRID,
  type EstimationWorkspace,
  type NormalizedPoint,
} from '../../shared/types/estimation'
import { PlotPreviewModal } from '../document-upload/components/PlotPreviewModal'
import {
  autoArrangeLabels,
  createPlotZone,
  deletePlotZone,
  reassignZoneLevel,
  updatePlotZone,
} from './api'
import { PlotColorCanvas } from './components/PlotColorCanvas'
import { RightLegendPanel } from './components/RightLegendPanel'

interface HorizontalSheetViewProps {
  workspace: EstimationWorkspace
  onWorkspaceUpdated: (updated: EstimationWorkspace) => void
  onProceedToExport: () => void
  onQuickDownloadPdf: () => void
}

export function HorizontalSheetView({
  workspace,
  onWorkspaceUpdated,
  onProceedToExport,
  onQuickDownloadPdf,
}: HorizontalSheetViewProps) {
  const [zoom, setZoom] = useState(1.0)
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const [showCallouts, setShowCallouts] = useState(true)
  const [selectedZoneId, setSelectedZoneId] = useState<string | null>(null)
  const [highlightedLevelId, setHighlightedLevelId] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [statusNotice, setStatusNotice] = useState<string | null>(null)
  const [isCropModalOpen, setIsCropModalOpen] = useState(false)
  const [plotCacheNonce, setPlotCacheNonce] = useState<number>(() => Date.now())

  // Interactive Polygon Draw Mode state
  const [drawMode, setDrawMode] = useState(false)
  const [drawTargetLevelId, setDrawTargetLevelId] = useState<string>(
    workspace.levels[0]?.level_id ?? '',
  )
  const [draftPoints, setDraftPoints] = useState<NormalizedPoint[]>([])

  useEffect(() => {
    if (
      workspace.levels.length > 0 &&
      !workspace.levels.some((l) => l.level_id === drawTargetLevelId)
    ) {
      setDrawTargetLevelId(workspace.levels[0].level_id)
    }
  }, [workspace.levels, drawTargetLevelId])

  const selectedZone =
    workspace.zones.find((z) => z.zone_id === selectedZoneId) ?? null
  const selectedLevel = selectedZone
    ? workspace.levels.find((l) => l.level_id === selectedZone.level_id) ?? null
    : null
  const activeDrawLevel =
    workspace.levels.find((l) => l.level_id === drawTargetLevelId) ?? workspace.levels[0] ?? null

  const rawPlotBaseUrl = resolveApiAssetUrl(workspace.plot_base_url)
  const plotBaseUrl = rawPlotBaseUrl ? `${rawPlotBaseUrl}?v=${plotCacheNonce}` : null

  // Keyboard shortcuts during polygon drawing (Enter = Finish, Backspace = Undo, Escape = Cancel)
  useEffect(() => {
    if (!drawMode) {
      return
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setDrawMode(false)
        setDraftPoints([])
      } else if (event.key === 'Backspace') {
        setDraftPoints((prev) => prev.slice(0, -1))
      } else if (event.key === 'Enter' && draftPoints.length >= 3) {
        event.preventDefault()
        void handleFinishPolygon()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  })

  function handleResetFit() {
    setZoom(1.0)
    setPan({ x: 0, y: 0 })
  }

  async function handleFinishPolygon() {
    if (!activeDrawLevel || draftPoints.length < 3 || busy) {
      return
    }
    setBusy(true)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const updated = await createPlotZone(workspace.estimation.id, {
        level_id: activeDrawLevel.level_id,
        points: draftPoints,
        source_tag: activeDrawLevel.source_member_tag,
      })
      onWorkspaceUpdated(updated)
      setDraftPoints([])
      setDrawMode(false)
      const newestZone = updated.zones[updated.zones.length - 1]
      if (newestZone) {
        setSelectedZoneId(newestZone.zone_id)
      }
      setStatusNotice(
        `Painted new ${activeDrawLevel.level_id} zone polygon & updated Stage 5 BOQ totals.`,
      )
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to save custom zone polygon.'))
    } finally {
      setBusy(false)
    }
  }

  async function handleReassignLevel(targetLevelId: string) {
    if (!selectedZone || targetLevelId === selectedZone.level_id) {
      return
    }
    setBusy(true)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const updated = await reassignZoneLevel(
        workspace.estimation.id,
        selectedZone.zone_id,
        targetLevelId,
      )
      onWorkspaceUpdated(updated)
      setStatusNotice(`Zone ${selectedZone.zone_id} reassigned to ${targetLevelId}.`)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to reassign zone level.'))
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteSelectedZone() {
    if (!selectedZone || busy) {
      return
    }
    setBusy(true)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const removedId = selectedZone.zone_id
      const updated = await deletePlotZone(workspace.estimation.id, removedId)
      setSelectedZoneId(null)
      onWorkspaceUpdated(updated)
      setStatusNotice(`Deleted Zone ${removedId} and recalculated net areas & BOQ totals.`)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to delete zone polygon.'))
    } finally {
      setBusy(false)
    }
  }

  async function handleLabelDragged(zoneId: string, labelX: number, labelY: number) {
    setErrorMessage(null)
    try {
      const updated = await updatePlotZone(workspace.estimation.id, zoneId, {
        label_x: labelX,
        label_y: labelY,
      })
      onWorkspaceUpdated(updated)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to save callout label position.'))
    }
  }

  async function handleAutoArrangeLabels() {
    if (busy || workspace.zones.length === 0) {
      return
    }
    setBusy(true)
    setErrorMessage(null)
    setStatusNotice(null)
    try {
      const updated = await autoArrangeLabels(workspace.estimation.id)
      onWorkspaceUpdated(updated)
      setStatusNotice('All callout labels arranged collision-free (synced 1:1 with A3 PDF).')
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to auto-arrange labels.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4">
      {/* Stage 4 Interactive Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-2xs">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center rounded-lg border border-slate-300 bg-slate-50 p-0.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.15).toFixed(2))))}
              className="rounded-md p-1.5 text-slate-700 hover:bg-white"
              title="Zoom Out"
            >
              <ZoomOut className="h-4 w-4" />
            </button>
            <span className="px-2 font-mono text-xs font-semibold text-slate-700">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(4.0, Number((z + 0.15).toFixed(2))))}
              className="rounded-md p-1.5 text-slate-700 hover:bg-white"
              title="Zoom In"
            >
              <ZoomIn className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={handleResetFit}
              className="ml-1 inline-flex items-center gap-1 rounded-md border-l border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-white"
              title="Reset Zoom & Pan"
            >
              <Maximize2 className="h-3.5 w-3.5" />
              Fit
            </button>
          </div>

          <button
            type="button"
            disabled={busy || workspace.levels.length === 0}
            onClick={() => {
              setDrawMode((prev) => !prev)
              setDraftPoints([])
              setSelectedZoneId(null)
              setErrorMessage(null)
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
              drawMode
                ? 'border-amber-500 bg-amber-400 text-slate-950 shadow-2xs'
                : 'border-[#0f2952] bg-[#0f2952] text-white hover:bg-[#163a72]'
            }`}
          >
            <PenTool className="h-3.5 w-3.5" />
            {drawMode ? 'Exit Draw Mode' : '+ Draw Zone Polygon'}
          </button>

          <button
            type="button"
            disabled={busy || workspace.zones.length === 0}
            onClick={() => void handleAutoArrangeLabels()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
            title="Automatically resolve any label overlaps"
          >
            <Sparkles className="h-3.5 w-3.5 text-[#0f2952]" />
            Auto-Arrange Labels
          </button>

          <button
            type="button"
            onClick={() => setShowCallouts((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              showCallouts
                ? 'border-slate-300 bg-slate-100 text-slate-900'
                : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            {showCallouts ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            {showCallouts ? 'Hide Labels' : 'Show Labels'}
          </button>

          <button
            type="button"
            onClick={() => setIsCropModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            title="Reframe or reset the 2400px plot viewport"
          >
            <Crop className="h-3.5 w-3.5 text-[#0f2952]" />
            Re-Crop Plot
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onQuickDownloadPdf}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-800 transition hover:bg-slate-50"
          >
            <FileDown className="h-3.5 w-3.5 text-[#0f2952]" />
            A3 Landscape PDF
          </button>
          <button
            type="button"
            onClick={onProceedToExport}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#0f2952] px-4 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-[#163a72]"
          >
            Stage 5 · BOQ &amp; Exports
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Interactive Polygon Drawing Sub-Bar */}
      {drawMode && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <span className="font-bold text-amber-950">Draw Zone Polygon Mode:</span>
            <label htmlFor="draw-level-select" className="text-amber-900">
              Paint Level:
            </label>
            <select
              id="draw-level-select"
              value={drawTargetLevelId}
              onChange={(e) => setDrawTargetLevelId(e.target.value)}
              className="rounded-md border border-amber-300 bg-white px-2.5 py-1 font-mono text-xs font-semibold text-slate-900 focus:border-[#0f2952] focus:outline-none"
            >
              {workspace.levels.map((lvl) => (
                <option key={lvl.level_id} value={lvl.level_id}>
                  {lvl.level_id} ({lvl.excavation_level_dmd} M DMD) — {lvl.source_member_tag}
                </option>
              ))}
            </select>
            <span className="text-amber-900">
              Click plot corners ({draftPoints.length} vertices). Click first green dot,
              double-click, or press <kbd className="rounded bg-white px-1 font-mono">Enter</kbd> to
              close.
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={draftPoints.length === 0 || busy}
              onClick={() => setDraftPoints((prev) => prev.slice(0, -1))}
              className="inline-flex items-center gap-1 rounded-md border border-amber-300 bg-white px-2.5 py-1 font-semibold text-amber-900 hover:bg-amber-100 disabled:opacity-50"
            >
              <Undo2 className="h-3.5 w-3.5" />
              Undo
            </button>
            <button
              type="button"
              disabled={draftPoints.length < 3 || busy}
              onClick={() => void handleFinishPolygon()}
              className="inline-flex items-center gap-1 rounded-md bg-emerald-600 px-3 py-1 font-bold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              <Check className="h-3.5 w-3.5" />
              Finish Polygon
            </button>
            <button
              type="button"
              onClick={() => {
                setDrawMode(false)
                setDraftPoints([])
              }}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-semibold text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {errorMessage && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700">
          {errorMessage}
        </div>
      )}
      {statusNotice && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-800">
          {statusNotice}
        </div>
      )}

      {/* Docked Zone Inspector, Level Reassignment & Delete Bar */}
      {selectedZone && !drawMode && (
        <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#0f2952]/30 bg-sky-50/90 px-4 py-3 text-xs shadow-2xs">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-2 font-mono font-bold text-slate-900">
              <span
                className="h-3.5 w-3.5 rounded-xs border border-slate-900/40"
                style={{ backgroundColor: selectedZone.color_hex }}
              />
              Zone {selectedZone.zone_id}
              <span className="font-sans font-normal text-slate-500">
                ({selectedZone.source_tag})
              </span>
            </span>
            <span className="font-mono text-slate-700">
              <strong>Net Area:</strong> {selectedZone.area_sqm} m²
            </span>
            <span className="font-mono text-slate-700">
              <strong>Perimeter:</strong> {selectedZone.perimeter_m} m
            </span>
            <span className="font-mono text-[#0f2952]">
              <strong>Drawdown:</strong> {selectedLevel?.required_drawdown_m ?? '0.00'} m
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label
              htmlFor="zone-level-reassign"
              className="text-[11px] font-semibold text-slate-600"
            >
              Assigned Level:
            </label>
            <select
              id="zone-level-reassign"
              disabled={busy}
              value={selectedZone.level_id}
              onChange={(e) => void handleReassignLevel(e.target.value)}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-mono text-xs font-semibold text-slate-900 focus:border-[#0f2952] focus:outline-none"
            >
              {workspace.levels.map((lvl) => (
                <option key={lvl.level_id} value={lvl.level_id}>
                  {lvl.level_id} ({lvl.excavation_level_dmd} M DMD)
                </option>
              ))}
            </select>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleDeleteSelectedZone()}
              className="inline-flex items-center gap-1 rounded-md border border-red-300 bg-white px-2.5 py-1 text-xs font-semibold text-red-700 transition hover:bg-red-50 disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete Zone
            </button>
            <button
              type="button"
              onClick={() => setSelectedZoneId(null)}
              className="rounded p-1 text-slate-500 hover:bg-white hover:text-slate-800"
              aria-label="Close zone inspector"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {!selectedZone && !drawMode && (
        <p className="flex items-center gap-1.5 px-1 text-[11px] text-slate-500">
          <MousePointerClick className="h-3.5 w-3.5 text-slate-400" />
          Drag any <strong>Level XX</strong> callout pill to reposition it (saved 1:1 to A3 PDF),
          click any colored zone to inspect/reassign/delete, or click{' '}
          <strong>+ Draw Zone Polygon</strong> to paint a new area.
        </p>
      )}

      {/* Horizontal Landscape Sheet (1.414:1 ISO A3/A1 Aspect Ratio: 78% Plot | 22% Right Strip) */}
      <div className="overflow-x-auto rounded-xl border border-slate-300 bg-slate-200/80 p-3 shadow-inner">
        <div
          className="mx-auto flex min-w-[920px] overflow-hidden border-2 border-[#0f2952] bg-white shadow-xl"
          style={{ aspectRatio: `${LANDSCAPE_SHEET_GRID.aspectRatio} / 1` }}
        >
          {/* Left/Center 78% Plot Canvas */}
          <div style={{ width: `${LANDSCAPE_SHEET_GRID.plotCanvasWidthRatio * 100}%` }}>
            <PlotColorCanvas
              plotBaseUrl={plotBaseUrl}
              zones={workspace.zones}
              selectedZoneId={selectedZoneId}
              highlightedLevelId={highlightedLevelId}
              showCallouts={showCallouts}
              drawMode={drawMode}
              drawColorHex={activeDrawLevel?.color_hex ?? '#2563EB'}
              draftPoints={draftPoints}
              zoom={zoom}
              pan={pan}
              onZoomChange={setZoom}
              onPanChange={setPan}
              onSelectZone={setSelectedZoneId}
              onAddDraftPoint={(pt) => setDraftPoints((prev) => [...prev, pt])}
              onCompleteDraftPolygon={() => void handleFinishPolygon()}
              onLabelDragged={(zoneId, lx, ly) => void handleLabelDragged(zoneId, lx, ly)}
            />
          </div>

          {/* Right 22% Vertical Strip */}
          <div style={{ width: `${LANDSCAPE_SHEET_GRID.rightPanelWidthRatio * 100}%` }}>
            <RightLegendPanel
              workspace={workspace}
              highlightedLevelId={highlightedLevelId}
              onHighlightLevel={setHighlightedLevelId}
            />
          </div>
        </div>
      </div>

      <PlotPreviewModal
        isOpen={isCropModalOpen}
        estimationId={workspace.estimation.id}
        plotPreviewUrl={plotBaseUrl}
        primaryDocument={workspace.documents.structural_drawings[0] ?? null}
        plotCropBox={workspace.plot_crop_box}
        hasRightSideNotes={workspace.has_right_side_notes}
        plotImageWidthPx={workspace.plot_image_width_px}
        plotImageHeightPx={workspace.plot_image_height_px}
        initialCropMode={true}
        onWorkspaceUpdated={(updated) => {
          setPlotCacheNonce(Date.now())
          onWorkspaceUpdated(updated)
        }}
        onClose={() => setIsCropModalOpen(false)}
      />
    </div>
  )
}
