import { useRef, useState, type MouseEvent } from 'react'
import { Check, Crosshair, Image as ImageIcon, MapPin, PlusCircle, X } from 'lucide-react'
import type { LevelPin, PileCapItem, PlotZone } from '../../../shared/types/estimation'
import type { EditableLevelRow } from './LevelsReviewTable'

interface DetectedPlotPinMapProps {
  plotPreviewUrl: string | null
  rows: EditableLevelRow[]
  pins?: LevelPin[]
  zones?: PlotZone[]
  pileItems?: PileCapItem[]
  levelElevationDrafts: Record<string, string>
  selectedRowKey: string | null
  selectedPileId?: string | null
  hoveredPileId?: string | null
  onSelectRow: (rowKey: string) => void
  onSelectPile?: (pileId: string) => void
  onHoverPile?: (pileId: string | null) => void
  onDropNewPin: (xRatio: number, yRatio: number) => void
  disabled?: boolean
}

interface RenderedPinMarker {
  markerKey: string
  targetKey: string
  isPileMarker: boolean
  displayNumber: number
  badgeText: string
  colorHex: string
  xRatio: number
  yRatio: number
  label: string
  elevationLabel: string
  status?: 'PENDING' | 'VERIFIED' | 'EXCLUDED'
}

export function DetectedPlotPinMap({
  plotPreviewUrl,
  rows,
  pins = [],
  zones = [],
  pileItems = [],
  levelElevationDrafts,
  selectedRowKey,
  selectedPileId = null,
  hoveredPileId = null,
  onSelectRow,
  onSelectPile,
  onHoverPile,
  onDropNewPin,
  disabled = false,
}: DetectedPlotPinMapProps) {
  const imgRef = useRef<HTMLImageElement | null>(null)
  const [dropMode, setDropMode] = useState(false)

  const isPileMode = pileItems.length > 0 || Boolean(onSelectPile)

  // Build map from zone_id -> owning PileCapItem for Condition 2 polygon cross-highlighting
  const zoneIdToPile = new Map<string, PileCapItem>()
  const pileById = new Map<string, PileCapItem>()
  pileItems.forEach((pile) => {
    pileById.set(pile.pile_id, pile)
    pile.zone_ids.forEach((zid) => zoneIdToPile.set(zid, pile))
  })

  // Render pins for Condition 2 (pile items + individual pile pins) OR Condition 1 (level rows)
  const markers: RenderedPinMarker[] = []
  if (isPileMode) {
    const pinById = new Map(pins.map((p) => [p.pin_id, p]))
    pileItems.forEach((pile, idx) => {
      const displayNumber = idx + 1
      const elevStr = pile.computed_excavation_level_dmd
        ? `${pile.computed_excavation_level_dmd} M DMD`
        : 'Pending Input'
      const linkedPins = pile.pin_ids
        .map((pid) => pinById.get(pid))
        .filter((p): p is LevelPin => Boolean(p))

      if (linkedPins.length > 0) {
        linkedPins.forEach((pin) => {
          markers.push({
            markerKey: `${pile.pile_id}-${pin.pin_id}`,
            targetKey: pile.pile_id,
            isPileMarker: true,
            displayNumber,
            badgeText: pile.is_verified ? '✓' : pile.is_excluded ? '✗' : `#${displayNumber}`,
            colorHex: pile.color_hex,
            xRatio: pin.x_ratio,
            yRatio: pin.y_ratio,
            label: `${pile.pile_tag} (${pin.raw_text || pin.pin_id})`,
            elevationLabel: elevStr,
            status: pile.verification_status,
          })
        })
      } else if (pile.x_ratio !== null && pile.y_ratio !== null) {
        markers.push({
          markerKey: `pile-${pile.pile_id}`,
          targetKey: pile.pile_id,
          isPileMarker: true,
          displayNumber,
          badgeText: pile.is_verified ? '✓' : pile.is_excluded ? '✗' : `#${displayNumber}`,
          colorHex: pile.color_hex,
          xRatio: pile.x_ratio,
          yRatio: pile.y_ratio,
          label: pile.pile_tag,
          elevationLabel: elevStr,
          status: pile.verification_status,
        })
      }
    })
  } else {
    rows.forEach((row, idx) => {
      const displayNumber = idx + 1
      const elevStr = levelElevationDrafts[row.rowKey]
        ? `${levelElevationDrafts[row.rowKey]} M DMD`
        : '— M DMD'
      const matchedPins = row.originalLevelId
        ? pins.filter((p) => p.level_id === row.originalLevelId)
        : []
      if (matchedPins.length > 0) {
        matchedPins.forEach((pin) => {
          markers.push({
            markerKey: `${row.rowKey}-${pin.pin_id}`,
            targetKey: row.rowKey,
            isPileMarker: false,
            displayNumber,
            badgeText: `#${displayNumber}`,
            colorHex: row.colorHex,
            xRatio: pin.x_ratio,
            yRatio: pin.y_ratio,
            label: `${row.levelId} (${pin.pin_id}): ${pin.raw_text || row.sourceMemberTag}`,
            elevationLabel: elevStr,
          })
        })
      } else if (row.xRatio !== null && row.yRatio !== null) {
        markers.push({
          markerKey: `row-${row.rowKey}`,
          targetKey: row.rowKey,
          isPileMarker: false,
          displayNumber,
          badgeText: `#${displayNumber}`,
          colorHex: row.colorHex,
          xRatio: row.xRatio,
          yRatio: row.yRatio,
          label: `${row.levelId}: ${row.sourceMemberTag}`,
          elevationLabel: elevStr,
        })
      }
    })
  }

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
              {isPileMode
                ? 'Detected Pile-Cap Polygons & Individual Pile Pins (2400px HD)'
                : 'Detected Level Pins on Cropped Plot (2400px HD)'}
            </h3>
            <p className="text-[11px] text-slate-500">
              {isPileMode
                ? 'Click any polygon, pile pin, or table row to cross-highlight and expand its 4 calculation fields. Drop a new pin on the plot to add a manual pile.'
                : 'Click any row or pin to cross-highlight. Drop a new pin directly on the plot to add a missing level at its exact coordinate.'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {isPileMode && (
            <span className="rounded bg-sky-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-[#0f2952] ring-1 ring-sky-200">
              {zones.length} polygon(s)
            </span>
          )}
          <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
            {markers.length} {isPileMode ? 'pile pin(s)' : 'box pin(s)'}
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
                {isPileMode ? 'Drop Pile Pin on Plot' : 'Drop Pin on Plot'}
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
              alt={
                isPileMode
                  ? 'Detected Pile-Cap Polygons and Pile Pins'
                  : 'Detected Excavation Level Pin Map'
              }
              draggable={false}
              className="block max-h-[420px] w-auto max-w-full object-contain"
            />

            {/* Synchronized SVG Polygon Overlay for Condition 2 Pile-Cap Cross-Highlighting */}
            {isPileMode && zones.length > 0 && (
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="pointer-events-none absolute inset-0 z-10 h-full w-full"
              >
                {zones.map((zone) => {
                  const ownerPile =
                    zoneIdToPile.get(zone.zone_id) ?? pileById.get(zone.level_id) ?? null
                  const ownerId = ownerPile?.pile_id ?? null
                  const isHighlighted =
                    ownerId !== null && (ownerId === selectedPileId || ownerId === hoveredPileId)
                  const isExcluded = Boolean(ownerPile?.is_excluded)
                  const isOptionalUnverifiedRaft = Boolean(
                    ownerPile &&
                      /^RAFT\b/i.test(ownerPile.pile_tag) &&
                      !ownerPile.is_verified &&
                      !ownerPile.is_excluded,
                  )
                  const ptsAttr = zone.points
                    .map((p) => `${(p.x * 100).toFixed(2)},${(p.y * 100).toFixed(2)}`)
                    .join(' ')

                  return (
                    <polygon
                      key={zone.zone_id}
                      points={ptsAttr}
                      fill={
                        isExcluded || isOptionalUnverifiedRaft
                          ? '#94A3B8'
                          : (ownerPile?.color_hex ?? zone.color_hex)
                      }
                      fillOpacity={
                        isExcluded
                          ? 0.1
                          : isOptionalUnverifiedRaft
                            ? isHighlighted
                              ? 0.18
                              : 0.0
                            : isHighlighted
                              ? 0.62
                              : 0.45
                      }
                      stroke={
                        isHighlighted
                          ? '#F59E0B'
                          : isOptionalUnverifiedRaft
                            ? '#64748B'
                            : '#111827'
                      }
                      strokeWidth={
                        isHighlighted ? 0.65 : isOptionalUnverifiedRaft ? 0.28 : 0.36
                      }
                      strokeDasharray={
                        isExcluded || isOptionalUnverifiedRaft ? '1.2 1.2' : undefined
                      }
                      className={
                        !dropMode && ownerId
                          ? 'pointer-events-auto cursor-pointer transition-opacity'
                          : 'pointer-events-none'
                      }
                      onMouseEnter={() => {
                        if (!dropMode && ownerId && onHoverPile) {
                          onHoverPile(ownerId)
                        }
                      }}
                      onMouseLeave={() => {
                        if (!dropMode && onHoverPile) {
                          onHoverPile(null)
                        }
                      }}
                      onClick={(e) => {
                        if (dropMode || !ownerId || !onSelectPile) {
                          return
                        }
                        e.stopPropagation()
                        onSelectPile(ownerId)
                      }}
                    >
                      <title>
                        {ownerPile
                          ? `${ownerPile.pile_tag} (${zone.area_sqm} m²)`
                          : `${zone.source_tag} (${zone.area_sqm} m²)`}
                      </title>
                    </polygon>
                  )
                })}
              </svg>
            )}

            {/* Numbered / Status-Coded Pins */}
            {markers.map((marker) => {
              const isSelected = marker.isPileMarker
                ? marker.targetKey === selectedPileId
                : marker.targetKey === selectedRowKey
              const isHovered = marker.isPileMarker && marker.targetKey === hoveredPileId
              const isActive = isSelected || isHovered
              const isExcluded = marker.status === 'EXCLUDED'

              return (
                <button
                  key={marker.markerKey}
                  type="button"
                  onMouseEnter={() => {
                    if (marker.isPileMarker && onHoverPile) {
                      onHoverPile(marker.targetKey)
                    }
                  }}
                  onMouseLeave={() => {
                    if (marker.isPileMarker && onHoverPile) {
                      onHoverPile(null)
                    }
                  }}
                  onClick={(e) => {
                    e.stopPropagation()
                    if (marker.isPileMarker && onSelectPile) {
                      onSelectPile(marker.targetKey)
                    } else {
                      onSelectRow(marker.targetKey)
                    }
                  }}
                  title={`${marker.label} (${marker.elevationLabel}) @ (${Math.round(marker.xRatio * 100)}%, ${Math.round(marker.yRatio * 100)}%)`}
                  style={{
                    left: `${marker.xRatio * 100}%`,
                    top: `${marker.yRatio * 100}%`,
                  }}
                  className={`group absolute -translate-x-1/2 -translate-y-1/2 transition ${
                    isActive ? 'z-30 scale-125' : 'z-20 hover:z-30 hover:scale-110'
                  } ${isExcluded ? 'opacity-50' : ''}`}
                >
                  {isActive && (
                    <span
                      className="absolute inset-0 -m-1.5 animate-ping rounded-full opacity-50"
                      style={{ backgroundColor: marker.colorHex }}
                    />
                  )}
                  <span
                    className={`relative flex h-6 min-w-6 items-center justify-center rounded-full border-2 px-1 font-mono text-[10px] font-bold text-white shadow-md ${
                      isActive ? 'border-slate-950 ring-2 ring-amber-300' : 'border-white'
                    }`}
                    style={{
                      backgroundColor:
                        marker.status === 'VERIFIED'
                          ? '#059669'
                          : isExcluded
                            ? '#64748B'
                            : marker.colorHex,
                    }}
                  >
                    {marker.status === 'VERIFIED' ? (
                      <Check className="h-3 w-3 stroke-[3]" />
                    ) : isExcluded ? (
                      <X className="h-3 w-3 stroke-[3]" />
                    ) : (
                      marker.badgeText
                    )}
                  </span>
                  {isActive && (
                    <span className="pointer-events-none absolute top-7 left-1/2 -translate-x-1/2 rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] font-semibold text-white whitespace-nowrap shadow-md">
                      {marker.label} · {marker.elevationLabel}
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
