import { useRef, useState, type MouseEvent } from 'react'
import { Crosshair, Image as ImageIcon, MapPin, PlusCircle } from 'lucide-react'
import type { LevelPin } from '../../../shared/types/estimation'
import type { EditableLevelRow } from './LevelsReviewTable'

interface DetectedPlotPinMapProps {
  plotPreviewUrl: string | null
  rows: EditableLevelRow[]
  pins?: LevelPin[]
  levelElevationDrafts: Record<string, string>
  selectedRowKey: string | null
  onSelectRow: (rowKey: string) => void
  onDropNewPin: (xRatio: number, yRatio: number) => void
  disabled?: boolean
}

interface RenderedPinMarker {
  markerKey: string
  rowKey: string
  displayNumber: number
  colorHex: string
  xRatio: number
  yRatio: number
  label: string
}

export function DetectedPlotPinMap({
  plotPreviewUrl,
  rows,
  pins = [],
  levelElevationDrafts,
  selectedRowKey,
  onSelectRow,
  onDropNewPin,
  disabled = false,
}: DetectedPlotPinMapProps) {
  const imgRef = useRef<HTMLImageElement | null>(null)
  const [dropMode, setDropMode] = useState(false)

  // Render every grouped box pin from `workspace.pins` linked to its editable level row,
  // falling back to row.xRatio/yRatio for manually dropped Stage 3 pins.
  const markers: RenderedPinMarker[] = []
  rows.forEach((row, idx) => {
    const displayNumber = idx + 1
    const matchedPins = row.originalLevelId
      ? pins.filter((p) => p.level_id === row.originalLevelId)
      : []
    if (matchedPins.length > 0) {
      matchedPins.forEach((pin) => {
        markers.push({
          markerKey: `${row.rowKey}-${pin.pin_id}`,
          rowKey: row.rowKey,
          displayNumber,
          colorHex: row.colorHex,
          xRatio: pin.x_ratio,
          yRatio: pin.y_ratio,
          label: `${row.levelId} (${pin.pin_id}): ${pin.raw_text || row.sourceMemberTag}`,
        })
      })
    } else if (row.xRatio !== null && row.yRatio !== null) {
      markers.push({
        markerKey: `row-${row.rowKey}`,
        rowKey: row.rowKey,
        displayNumber,
        colorHex: row.colorHex,
        xRatio: row.xRatio,
        yRatio: row.yRatio,
        label: `${row.levelId}: ${row.sourceMemberTag}`,
      })
    }
  })

  function handleCanvasClick(event: MouseEvent<HTMLDivElement>) {
    if (!dropMode || disabled) {
      return
    }
    const img = imgRef.current
    if (!img) {
      return
    }
    const rect = img.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) {
      return
    }
    const xRatio = Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 1)
    const yRatio = Math.min(Math.max((event.clientY - rect.top) / rect.height, 0), 1)
    onDropNewPin(Number(xRatio.toFixed(4)), Number(yRatio.toFixed(4)))
    setDropMode(false)
  }

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        <div className="flex items-center gap-2">
          <MapPin className="h-4 w-4 text-[#0f2952]" />
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
              Detected Level Pins on Cropped Plot (2400px HD)
            </h3>
            <p className="text-[11px] text-slate-500">
              Click any row or pin to cross-highlight. Drop a new pin directly on the plot to add a
              missing level at its exact coordinate.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
            {markers.length} box pin(s)
          </span>
          <button
            type="button"
            disabled={disabled || !plotPreviewUrl}
            onClick={() => setDropMode((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
              dropMode
                ? 'border-amber-500 bg-amber-400 text-slate-950 shadow-2xs'
                : 'border-slate-300 bg-white text-slate-800 hover:bg-slate-50'
            }`}
          >
            {dropMode ? (
              <>
                <Crosshair className="h-3.5 w-3.5" />
                Click on Plot to Place Pin...
              </>
            ) : (
              <>
                <PlusCircle className="h-3.5 w-3.5 text-[#0f2952]" />
                Drop Pin on Plot
              </>
            )}
          </button>
        </div>
      </div>

      {plotPreviewUrl ? (
        <div className="overflow-auto rounded-lg border border-slate-200 bg-slate-100 p-2 text-center">
          <div
            onClick={handleCanvasClick}
            className={`relative inline-block overflow-hidden rounded border border-slate-300 bg-white select-none ${
              dropMode ? 'cursor-crosshair ring-2 ring-amber-400' : ''
            }`}
          >
            <img
              ref={imgRef}
              src={plotPreviewUrl}
              alt="Detected Excavation Level Pin Map"
              draggable={false}
              className="block max-h-[380px] w-auto max-w-full object-contain"
            />

            {/* Numbered Color-Coded Pins (All Grouped Box Centroids Share Level Color & #) */}
            {markers.map((marker) => {
              const isSelected = marker.rowKey === selectedRowKey
              const elevStr = levelElevationDrafts[marker.rowKey] ?? ''
              return (
                <button
                  key={marker.markerKey}
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    onSelectRow(marker.rowKey)
                  }}
                  title={`#${marker.displayNumber} ${marker.label} (${elevStr || '—'} M DMD) @ (${Math.round(marker.xRatio * 100)}%, ${Math.round(marker.yRatio * 100)}%)`}
                  style={{
                    left: `${marker.xRatio * 100}%`,
                    top: `${marker.yRatio * 100}%`,
                  }}
                  className={`group absolute -translate-x-1/2 -translate-y-1/2 transition ${
                    isSelected ? 'z-30 scale-125' : 'z-20 hover:z-30 hover:scale-110'
                  }`}
                >
                  {isSelected && (
                    <span
                      className="absolute inset-0 -m-1.5 animate-ping rounded-full opacity-50"
                      style={{ backgroundColor: marker.colorHex }}
                    />
                  )}
                  <span
                    className={`relative flex h-6 min-w-6 items-center justify-center rounded-full border-2 px-1 font-mono text-[10px] font-bold text-white shadow-md ${
                      isSelected ? 'border-slate-950 ring-2 ring-amber-300' : 'border-white'
                    }`}
                    style={{ backgroundColor: marker.colorHex }}
                  >
                    #{marker.displayNumber}
                  </span>
                  {isSelected && (
                    <span className="pointer-events-none absolute top-7 left-1/2 -translate-x-1/2 rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] font-semibold text-white whitespace-nowrap shadow-md">
                      {elevStr || '—'} M DMD
                    </span>
                  )}
                </button>
              )
            })}
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 py-10 text-xs text-slate-400">
          <ImageIcon className="mb-2 h-6 w-6 text-slate-300" />
          No cropped plot image available yet.
        </div>
      )}
    </section>
  )
}
