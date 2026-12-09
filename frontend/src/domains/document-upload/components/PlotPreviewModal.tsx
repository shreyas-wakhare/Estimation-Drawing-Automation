import { useEffect, useRef, useState, type MouseEvent } from 'react'
import {
  CheckCircle2,
  Crop,
  FileCheck2,
  Loader2,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'
import { extractApiErrorMessage } from '../../../shared/apiClient'
import type {
  EstimationWorkspace,
  PlotCropBox,
  UploadedDocument,
} from '../../../shared/types/estimation'
import { cropPlotArea } from '../api'
import { formatFileSize } from './FileDropzone'

interface PlotPreviewModalProps {
  isOpen: boolean
  estimationId: string
  plotPreviewUrl: string | null
  primaryDocument: UploadedDocument | null
  plotCropBox: PlotCropBox
  hasRightSideNotes: boolean
  plotImageWidthPx: number | null
  plotImageHeightPx: number | null
  initialCropMode?: boolean
  onWorkspaceUpdated?: (updated: EstimationWorkspace) => void
  onClose: () => void
}

interface DragSelection {
  startX: number
  startY: number
  currentX: number
  currentY: number
}

function clamp01(val: number): number {
  return Math.min(Math.max(val, 0), 1)
}

export function PlotPreviewModal({
  isOpen,
  estimationId,
  plotPreviewUrl,
  primaryDocument,
  plotCropBox,
  hasRightSideNotes,
  plotImageWidthPx,
  plotImageHeightPx,
  initialCropMode = false,
  onWorkspaceUpdated,
  onClose,
}: PlotPreviewModalProps) {
  const imgRef = useRef<HTMLImageElement | null>(null)
  const [cropMode, setCropMode] = useState(initialCropMode)
  const [isDragging, setIsDragging] = useState(false)
  const [selection, setSelection] = useState<DragSelection | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [successNote, setSuccessNote] = useState<string | null>(null)

  useEffect(() => {
    if (isOpen) {
      setCropMode(initialCropMode)
      setSelection(null)
      setIsDragging(false)
      setErrorMessage(null)
      setSuccessNote(null)
    }
  }, [isOpen, initialCropMode])

  if (!isOpen) {
    return null
  }

  const formatLabel = primaryDocument
    ? primaryDocument.dwg_version
      ? `${primaryDocument.file_format} (${primaryDocument.dwg_version})`
      : primaryDocument.file_format
    : 'DRAWING'

  const isCropped =
    plotCropBox.x_min > 0.005 ||
    plotCropBox.y_min > 0.005 ||
    plotCropBox.x_max < 0.995 ||
    plotCropBox.y_max < 0.995

  function getNormalizedPointer(event: MouseEvent<HTMLDivElement>): { x: number; y: number } | null {
    const img = imgRef.current
    if (!img) {
      return null
    }
    const rect = img.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) {
      return null
    }
    return {
      x: clamp01((event.clientX - rect.left) / rect.width),
      y: clamp01((event.clientY - rect.top) / rect.height),
    }
  }

  function handleMouseDown(event: MouseEvent<HTMLDivElement>) {
    if (!cropMode || submitting) {
      return
    }
    const pt = getNormalizedPointer(event)
    if (!pt) {
      return
    }
    event.preventDefault()
    setErrorMessage(null)
    setSuccessNote(null)
    setIsDragging(true)
    setSelection({ startX: pt.x, startY: pt.y, currentX: pt.x, currentY: pt.y })
  }

  function handleMouseMove(event: MouseEvent<HTMLDivElement>) {
    if (!isDragging || !selection) {
      return
    }
    const pt = getNormalizedPointer(event)
    if (!pt) {
      return
    }
    setSelection((prev) => (prev ? { ...prev, currentX: pt.x, currentY: pt.y } : prev))
  }

  function handleMouseUp() {
    if (isDragging) {
      setIsDragging(false)
    }
  }

  const normalizedSelection = selection
    ? {
        x0: Math.min(selection.startX, selection.currentX),
        y0: Math.min(selection.startY, selection.currentY),
        x1: Math.max(selection.startX, selection.currentX),
        y1: Math.max(selection.startY, selection.currentY),
      }
    : null

  const hasValidSelection =
    normalizedSelection !== null &&
    normalizedSelection.x1 - normalizedSelection.x0 >= 0.03 &&
    normalizedSelection.y1 - normalizedSelection.y0 >= 0.03

  async function handleApplyManualCrop() {
    if (!normalizedSelection || !hasValidSelection) {
      setErrorMessage('Drag a larger box around the Main Plot Plan before applying crop.')
      return
    }
    setSubmitting(true)
    setErrorMessage(null)
    setSuccessNote(null)
    try {
      // Compose drag rectangle relative to the currently displayed crop box -> exact full-sheet [0..1]
      const spanX = plotCropBox.x_max - plotCropBox.x_min
      const spanY = plotCropBox.y_max - plotCropBox.y_min
      const fullCrop: PlotCropBox = {
        x_min: Number(clamp01(plotCropBox.x_min + normalizedSelection.x0 * spanX).toFixed(4)),
        y_min: Number(clamp01(plotCropBox.y_min + normalizedSelection.y0 * spanY).toFixed(4)),
        x_max: Number(clamp01(plotCropBox.x_min + normalizedSelection.x1 * spanX).toFixed(4)),
        y_max: Number(clamp01(plotCropBox.y_min + normalizedSelection.y1 * spanY).toFixed(4)),
      }
      const updated = await cropPlotArea(estimationId, fullCrop)
      onWorkspaceUpdated?.(updated)
      setSelection(null)
      setSuccessNote(
        `Plot focused & re-rendered at ${updated.plot_image_width_px ?? 2400}×${updated.plot_image_height_px ?? '—'} px.`,
      )
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to apply plot crop.'))
    } finally {
      setSubmitting(false)
    }
  }

  async function handleResetFullSheet() {
    setSubmitting(true)
    setErrorMessage(null)
    setSuccessNote(null)
    try {
      const updated = await cropPlotArea(estimationId, { reset_full: true })
      onWorkspaceUpdated?.(updated)
      setSelection(null)
      setSuccessNote('Viewport reset to 100% full sheet extents (2400px HD).')
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to reset full sheet view.'))
    } finally {
      setSubmitting(false)
    }
  }

  async function handleAutoIsolate() {
    setSubmitting(true)
    setErrorMessage(null)
    setSuccessNote(null)
    try {
      const updated = await cropPlotArea(estimationId, { auto_isolate: true })
      onWorkspaceUpdated?.(updated)
      setSelection(null)
      setSuccessNote('Primary plot plan cluster auto-isolated at 2400px HD.')
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to auto-isolate main plot.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-labelledby="plot-preview-modal-title"
    >
      <div className="flex max-h-[94vh] w-full max-w-6xl flex-col overflow-hidden rounded-xl border border-slate-300 bg-white shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between gap-4 border-b border-slate-200 bg-[#0f2952] px-5 py-3.5 text-white">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <FileCheck2 className="h-4 w-4 text-emerald-300" />
              <h3 id="plot-preview-modal-title" className="truncate text-sm font-semibold">
                Plot Preview &amp; Focus Crop —{' '}
                {primaryDocument?.original_filename ?? 'Rendered Plot Base'}
              </h3>
              <span className="rounded bg-white/15 px-2 py-0.5 font-mono text-[10px] font-bold text-sky-100">
                {formatLabel}
              </span>
              {plotImageWidthPx && plotImageHeightPx && (
                <span className="rounded bg-emerald-400/20 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-200">
                  {plotImageWidthPx} × {plotImageHeightPx} px HD
                </span>
              )}
            </div>
            {primaryDocument?.sha256_checksum && (
              <p className="mt-0.5 truncate font-mono text-[11px] text-sky-200/90">
                Immutable SHA-256: {primaryDocument.sha256_checksum}
              </p>
            )}
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-sky-100 transition hover:bg-white/10 hover:text-white"
            aria-label="Close plot preview"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Interactive Crop Toolbar & Verification Telemetry */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50 px-5 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={() => {
                setCropMode((prev) => !prev)
                setSelection(null)
                setErrorMessage(null)
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-semibold transition ${
                cropMode
                  ? 'border-[#0f2952] bg-[#0f2952] text-white shadow-2xs'
                  : 'border-slate-300 bg-white text-slate-800 hover:bg-slate-100'
              }`}
            >
              <Crop className="h-3.5 w-3.5" />
              {cropMode ? 'Crop Mode Active (Drag Box on Plot)' : 'Crop / Focus Plot Area'}
            </button>

            {cropMode && hasValidSelection && (
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleApplyManualCrop()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-3.5 py-1.5 font-bold text-slate-950 shadow-2xs transition hover:bg-amber-300 disabled:opacity-60"
              >
                {submitting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5" />
                )}
                Apply Crop (2400px HD)
              </button>
            )}

            <button
              type="button"
              disabled={submitting}
              onClick={() => void handleAutoIsolate()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-semibold text-slate-700 transition hover:bg-slate-100 disabled:opacity-50"
              title="Automatically isolate the primary plot cluster and ignore section cuts"
            >
              <Sparkles className="h-3.5 w-3.5 text-[#0f2952]" />
              Auto-Isolate Plot
            </button>

            {isCropped && (
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleResetFullSheet()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-semibold text-slate-700 transition hover:bg-slate-100 disabled:opacity-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Full Sheet
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                hasRightSideNotes
                  ? 'bg-sky-100 text-[#0f2952]'
                  : 'bg-slate-200/80 text-slate-700'
              }`}
            >
              {hasRightSideNotes
                ? 'Right-Side Notes Detected & Isolated'
                : 'Plot-Only Diagram (100% Area)'}
            </span>
            {primaryDocument && (
              <>
                {primaryDocument.integrity_verified ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    1:1 Lossless
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-900">
                    <ShieldAlert className="h-3.5 w-3.5" />
                    Read-Only Fallback
                  </span>
                )}
                <span className="font-mono text-[11px] text-slate-500">
                  {formatFileSize(primaryDocument.file_size_bytes)}
                </span>
              </>
            )}
          </div>
        </div>

        {/* Feedback Banners */}
        {errorMessage && (
          <div className="border-b border-red-200 bg-red-50 px-5 py-2 text-xs font-medium text-red-700">
            {errorMessage}
          </div>
        )}
        {successNote && (
          <div className="border-b border-emerald-200 bg-emerald-50 px-5 py-2 text-xs font-medium text-emerald-800">
            {successNote}
          </div>
        )}
        {cropMode && !hasValidSelection && !submitting && (
          <div className="border-b border-sky-200 bg-sky-50 px-5 py-2 text-xs text-[#0f2952]">
            Click and drag a box directly over the <strong>Main Plot Plan</strong> below to crop out
            section cuts or title blocks and re-render at crisp 2400px resolution.
          </div>
        )}

        {/* High-Resolution Interactive Preview Canvas */}
        <div className="flex-1 overflow-auto bg-slate-200/70 p-4">
          {plotPreviewUrl ? (
            <div className="mx-auto flex min-h-[380px] items-center justify-center">
              <div
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                onMouseUp={handleMouseUp}
                onMouseLeave={handleMouseUp}
                className={`relative inline-block overflow-hidden rounded-lg border border-slate-300 bg-white shadow-md select-none ${
                  cropMode ? 'cursor-crosshair' : ''
                }`}
              >
                <img
                  ref={imgRef}
                  src={plotPreviewUrl}
                  alt="Rendered Plot Preview"
                  draggable={false}
                  className="block max-h-[64vh] w-auto max-w-full object-contain"
                />

                {/* Drag-Box Selection Overlay */}
                {cropMode && normalizedSelection && (
                  <div
                    className="pointer-events-none absolute border-2 border-amber-500 bg-amber-400/20 shadow-[0_0_0_9999px_rgba(15,23,42,0.42)]"
                    style={{
                      left: `${normalizedSelection.x0 * 100}%`,
                      top: `${normalizedSelection.y0 * 100}%`,
                      width: `${(normalizedSelection.x1 - normalizedSelection.x0) * 100}%`,
                      height: `${(normalizedSelection.y1 - normalizedSelection.y0) * 100}%`,
                    }}
                  >
                    <span className="absolute -top-6 left-0 rounded bg-[#0f2952] px-1.5 py-0.5 font-mono text-[10px] font-bold text-white whitespace-nowrap">
                      {Math.round((normalizedSelection.x1 - normalizedSelection.x0) * 100)}% ×{' '}
                      {Math.round((normalizedSelection.y1 - normalizedSelection.y0) * 100)}%
                    </span>
                  </div>
                )}

                {submitting && (
                  <div className="absolute inset-0 flex items-center justify-center bg-white/70 backdrop-blur-[1px]">
                    <div className="inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white shadow-lg">
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Re-rendering 2400px HD Plot...
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center text-sm text-slate-500">
              Plot preview image is not available yet.
            </div>
          )}
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-slate-200 bg-white px-5 py-3 text-xs">
          <span className="font-mono text-[11px] text-slate-500">
            Active Crop Frame: [{plotCropBox.x_min.toFixed(2)}, {plotCropBox.y_min.toFixed(2)}] → [
            {plotCropBox.x_max.toFixed(2)}, {plotCropBox.y_max.toFixed(2)}]
          </span>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#163a72]"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  )
}
