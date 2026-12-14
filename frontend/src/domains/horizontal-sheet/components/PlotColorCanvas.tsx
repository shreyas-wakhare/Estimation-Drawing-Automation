import { useEffect, useMemo, useRef, useState } from 'react'
import type { KonvaEventObject } from 'konva/lib/Node'
import {
  Circle,
  Group,
  Image as KonvaImage,
  Layer,
  Line,
  Rect,
  Stage,
  Text,
} from 'react-konva'
import type { NormalizedPoint, PlotZone } from '../../../shared/types/estimation'

interface PlotColorCanvasProps {
  plotBaseUrl: string | null
  zones: PlotZone[]
  selectedZoneId: string | null
  highlightedLevelId: string | null
  showCallouts: boolean
  drawMode: boolean
  drawColorHex: string
  draftPoints: NormalizedPoint[]
  zoom: number
  pan: { x: number; y: number }
  onZoomChange: (nextZoom: number) => void
  onPanChange: (nextPan: { x: number; y: number }) => void
  onSelectZone: (zoneId: string | null) => void
  onAddDraftPoint: (pt: NormalizedPoint) => void
  onCompleteDraftPolygon: () => void
  onLabelDragged: (zoneId: string, labelX: number, labelY: number) => void
}

interface FitRect {
  x: number
  y: number
  width: number
  height: number
}

function clamp01(val: number): number {
  return Math.min(Math.max(val, 0), 1)
}

function hexToRgba(hexCode: string, alpha: number): string {
  const cleaned = hexCode.trim().replace(/^#/, '')
  if (cleaned.length !== 6) {
    return `rgba(37, 99, 235, ${alpha})`
  }
  const r = Number.parseInt(cleaned.slice(0, 2), 16)
  const g = Number.parseInt(cleaned.slice(2, 4), 16)
  const b = Number.parseInt(cleaned.slice(4, 6), 16)
  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
    return `rgba(37, 99, 235, ${alpha})`
  }
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

function formatSignedNumber(value: string): string {
  const parsed = Number.parseFloat(value)
  if (!Number.isFinite(parsed)) {
    return value
  }
  const sign = parsed >= 0 ? '+' : ''
  return `${sign}${parsed.toFixed(2)}`
}

function formatDualPillLabel(
  levelId: string,
  excavationLevelDmd: string,
  rawElevationM: string | null | undefined,
): string {
  const dmdNum = Number.parseFloat(excavationLevelDmd)
  const rawNum = rawElevationM != null ? Number.parseFloat(rawElevationM) : Number.NaN
  if (
    Number.isFinite(dmdNum) &&
    Number.isFinite(rawNum) &&
    Math.abs(dmdNum - rawNum) >= 0.01
  ) {
    return `${levelId} / ${formatSignedNumber(rawElevationM!)} = ${formatSignedNumber(excavationLevelDmd)}m DMD`
  }
  return `${levelId} / ${formatSignedNumber(excavationLevelDmd)}m DMD`
}

function nearestPillEdgePoint(
  anchorX: number,
  anchorY: number,
  pillCx: number,
  pillCy: number,
  pillW: number,
  pillH: number,
): { x: number; y: number } {
  const halfW = pillW * 0.5
  const halfH = pillH * 0.5
  const dx = anchorX - pillCx
  const dy = anchorY - pillCy
  if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) {
    return { x: pillCx, y: pillCy }
  }
  const scaleX = Math.abs(dx) > 1e-4 ? halfW / Math.abs(dx) : Number.POSITIVE_INFINITY
  const scaleY = Math.abs(dy) > 1e-4 ? halfH / Math.abs(dy) : Number.POSITIVE_INFINITY
  const t = Math.min(scaleX, scaleY, 1.0)
  return { x: pillCx + dx * t, y: pillCy + dy * t }
}

export function PlotColorCanvas({
  plotBaseUrl,
  zones,
  selectedZoneId,
  highlightedLevelId,
  showCallouts,
  drawMode,
  drawColorHex,
  draftPoints,
  zoom,
  pan,
  onZoomChange,
  onPanChange,
  onSelectZone,
  onAddDraftPoint,
  onCompleteDraftPolygon,
  onLabelDragged,
}: PlotColorCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const [stageSize, setStageSize] = useState<{ width: number; height: number }>({
    width: 800,
    height: 600,
  })
  const [baseImage, setBaseImage] = useState<HTMLImageElement | null>(null)
  const [hoveredZoneId, setHoveredZoneId] = useState<string | null>(null)
  const [hoverNormPt, setHoverNormPt] = useState<NormalizedPoint | null>(null)
  // Live drag position overrides (normalized [0..1] pill center) so leader lines track at 60fps
  const [liveDragCenter, setLiveDragCenter] = useState<Record<string, { x: number; y: number }>>({})

  useEffect(() => {
    const el = containerRef.current
    if (!el) {
      return
    }
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0]
      if (!entry) {
        return
      }
      const nextW = Math.max(Math.floor(entry.contentRect.width), 200)
      const nextH = Math.max(Math.floor(entry.contentRect.height), 200)
      setStageSize({ width: nextW, height: nextH })
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (!plotBaseUrl) {
      setBaseImage(null)
      return
    }
    let cancelled = false
    const img = new window.Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      if (!cancelled) {
        setBaseImage(img)
      }
    }
    img.onerror = () => {
      if (!cancelled) {
        setBaseImage(null)
      }
    }
    img.src = plotBaseUrl
    return () => {
      cancelled = true
    }
  }, [plotBaseUrl])

  // Clear live drag overrides when backend zones refresh
  useEffect(() => {
    setLiveDragCenter({})
  }, [zones])

  // Aspect-preserving plot rectangle matching backend ReportLab placement 1:1
  const fitRect: FitRect = useMemo(() => {
    const pad = 12
    const availW = Math.max(stageSize.width - pad * 2, 100)
    const availH = Math.max(stageSize.height - pad * 2, 100)

    if (baseImage && baseImage.naturalWidth > 0 && baseImage.naturalHeight > 0) {
      const scale = Math.min(availW / baseImage.naturalWidth, availH / baseImage.naturalHeight)
      const w = baseImage.naturalWidth * scale
      const h = baseImage.naturalHeight * scale
      return {
        x: pad + (availW - w) * 0.5,
        y: pad + (availH - h) * 0.5,
        width: w,
        height: h,
      }
    }
    return { x: pad, y: pad, width: availW, height: availH }
  }, [stageSize, baseImage])

  const orderedZones = useMemo(
    () => [...zones].sort((a, b) => a.z_index - b.z_index),
    [zones],
  )

  function stageEventToNormalizedPoint(
    event: KonvaEventObject<MouseEvent>,
  ): NormalizedPoint | null {
    const stage = event.target.getStage()
    if (!stage) {
      return null
    }
    const pointer = stage.getPointerPosition()
    if (!pointer) {
      return null
    }
    const localX = (pointer.x - pan.x) / zoom
    const localY = (pointer.y - pan.y) / zoom
    const nx = clamp01((localX - fitRect.x) / Math.max(fitRect.width, 1))
    const ny = clamp01((localY - fitRect.y) / Math.max(fitRect.height, 1))
    return { x: Number(nx.toFixed(4)), y: Number(ny.toFixed(4)) }
  }

  function handleWheel(event: KonvaEventObject<WheelEvent>) {
    event.evt.preventDefault()
    const direction = event.evt.deltaY > 0 ? -1 : 1
    const factor = direction > 0 ? 1.12 : 1 / 1.12
    const nextZoom = Math.min(Math.max(zoom * factor, 0.6), 4.0)
    onZoomChange(Number(nextZoom.toFixed(2)))
  }

  function handleStageDragEnd(event: KonvaEventObject<DragEvent>) {
    if (event.target === event.target.getStage()) {
      onPanChange({ x: event.target.x(), y: event.target.y() })
    }
  }

  function handleStageClick(event: KonvaEventObject<MouseEvent>) {
    if (drawMode) {
      const pt = stageEventToNormalizedPoint(event)
      if (!pt) {
        return
      }
      // Close polygon if user clicks near the first vertex with >= 3 vertices
      if (draftPoints.length >= 3) {
        const first = draftPoints[0]
        const distPx = Math.hypot(
          (pt.x - first.x) * fitRect.width,
          (pt.y - first.y) * fitRect.height,
        )
        if (distPx <= 14 / zoom) {
          onCompleteDraftPolygon()
          return
        }
      }
      onAddDraftPoint(pt)
      return
    }

    if (event.target === event.target.getStage()) {
      onSelectZone(null)
    }
  }

  function handleStageDblClick() {
    if (drawMode && draftPoints.length >= 3) {
      onCompleteDraftPolygon()
    }
  }

  function handleStageMouseMove(event: KonvaEventObject<MouseEvent>) {
    if (!drawMode) {
      if (hoverNormPt !== null) {
        setHoverNormPt(null)
      }
      return
    }
    setHoverNormPt(stageEventToNormalizedPoint(event))
  }

  const fallbackGridLines = useMemo(() => {
    if (baseImage) {
      return []
    }
    const lines: number[][] = []
    const step = 36
    for (let x = fitRect.x + step; x < fitRect.x + fitRect.width; x += step) {
      lines.push([x, fitRect.y, x, fitRect.y + fitRect.height])
    }
    for (let y = fitRect.y + step; y < fitRect.y + fitRect.height; y += step) {
      lines.push([fitRect.x, y, fitRect.x + fitRect.width, y])
    }
    return lines
  }, [baseImage, fitRect])

  const draftFlatPoints = useMemo(() => {
    const pts: number[] = []
    for (const p of draftPoints) {
      pts.push(fitRect.x + p.x * fitRect.width, fitRect.y + p.y * fitRect.height)
    }
    if (hoverNormPt && draftPoints.length > 0) {
      pts.push(
        fitRect.x + hoverNormPt.x * fitRect.width,
        fitRect.y + hoverNormPt.y * fitRect.height,
      )
    }
    return pts
  }, [draftPoints, hoverNormPt, fitRect])

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full overflow-hidden bg-white select-none"
    >
      <Stage
        width={stageSize.width}
        height={stageSize.height}
        scaleX={zoom}
        scaleY={zoom}
        x={pan.x}
        y={pan.y}
        draggable={!drawMode}
        onWheel={handleWheel}
        onDragEnd={handleStageDragEnd}
        onClick={handleStageClick}
        onDblClick={handleStageDblClick}
        onMouseMove={handleStageMouseMove}
        className={drawMode ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}
      >
        <Layer>
          {/* High-DPI 2400px Plot Base Image or Coordinate Grid Fallback */}
          {baseImage ? (
            <KonvaImage
              image={baseImage}
              x={fitRect.x}
              y={fitRect.y}
              width={fitRect.width}
              height={fitRect.height}
              listening={false}
            />
          ) : (
            <Group listening={false}>
              <Rect
                x={fitRect.x}
                y={fitRect.y}
                width={fitRect.width}
                height={fitRect.height}
                fill="#FAFCFF"
                stroke="#CBD5E1"
                strokeWidth={1}
              />
              {fallbackGridLines.map((pts, idx) => (
                <Line key={idx} points={pts} stroke="#E2E8F0" strokeWidth={0.75} />
              ))}
            </Group>
          )}

          {/* Color-Mapped Plot Zones (depth-sorted by z_index, 0.58 fill & crisp #111827 border) */}
          {orderedZones.map((zone) => {
            const flatPoints: number[] = []
            for (const pt of zone.points) {
              flatPoints.push(fitRect.x + pt.x * fitRect.width, fitRect.y + pt.y * fitRect.height)
            }
            const isSelected = zone.zone_id === selectedZoneId
            const isHovered = zone.zone_id === hoveredZoneId
            const isLevelHighlighted =
              highlightedLevelId !== null && zone.level_id === highlightedLevelId

            const fillOpacity = isSelected
              ? 0.74
              : isLevelHighlighted || isHovered
                ? 0.72
                : 0.58

            return (
              <Line
                key={zone.zone_id}
                points={flatPoints}
                closed
                fill={hexToRgba(zone.color_hex, fillOpacity)}
                stroke="#111827"
                strokeWidth={isSelected ? 2.4 / zoom : (isHovered ? 2.0 : 1.6) / zoom}
                lineJoin="round"
                listening={!drawMode}
                onClick={(e) => {
                  if (drawMode) {
                    return
                  }
                  e.cancelBubble = true
                  onSelectZone(zone.zone_id)
                }}
                onTap={(e) => {
                  if (drawMode) {
                    return
                  }
                  e.cancelBubble = true
                  onSelectZone(zone.zone_id)
                }}
                onMouseEnter={(e) => {
                  if (drawMode) {
                    return
                  }
                  setHoveredZoneId(zone.zone_id)
                  const stage = e.target.getStage()
                  if (stage) {
                    stage.container().style.cursor = 'pointer'
                  }
                }}
                onMouseLeave={(e) => {
                  setHoveredZoneId((prev) => (prev === zone.zone_id ? null : prev))
                  const stage = e.target.getStage()
                  if (stage) {
                    stage.container().style.cursor = drawMode ? 'crosshair' : 'grab'
                  }
                }}
              />
            )
          })}

          {/* Live Polygon Drawing Draft Preview */}
          {drawMode && draftPoints.length > 0 && (
            <Group listening={false}>
              <Line
                points={draftFlatPoints}
                closed={draftPoints.length >= 3}
                fill={drawColorHex}
                opacity={0.28}
                stroke={drawColorHex}
                strokeWidth={2 / zoom}
                dash={[6 / zoom, 4 / zoom]}
              />
              {draftPoints.map((pt, idx) => (
                <Circle
                  key={`draft-v-${idx}`}
                  x={fitRect.x + pt.x * fitRect.width}
                  y={fitRect.y + pt.y * fitRect.height}
                  radius={(idx === 0 && draftPoints.length >= 3 ? 6.5 : 4.5) / zoom}
                  fill={idx === 0 && draftPoints.length >= 3 ? '#10B981' : '#FFFFFF'}
                  stroke="#0F2952"
                  strokeWidth={1.8 / zoom}
                />
              ))}
            </Group>
          )}

          {/* Draggable Collision-Free Callout Pills + Dynamic Nearest-Edge Leader Lines */}
          {showCallouts &&
            orderedZones
              .filter((zone) => zone.show_callout !== false)
              .map((zone, _idx, visibleArr) => {
              const isCompact = visibleArr.length > 8
              const anchorX = fitRect.x + zone.label_anchor.x * fitRect.width
              const anchorY = fitRect.y + zone.label_anchor.y * fitRect.height
              const labelText = formatDualPillLabel(
                zone.level_id,
                zone.excavation_level_dmd,
                zone.raw_elevation_m,
              )
              const pillW = isCompact
                ? Math.max(labelText.length * 5.2 + 18, 104)
                : Math.max(labelText.length * 5.8 + 20, 120)
              const pillH = isCompact ? 18 : 21

              const override = liveDragCenter[zone.zone_id]
              const lxNorm = override?.x ?? zone.label_x ?? zone.label_anchor.x
              const lyNorm = override?.y ?? zone.label_y ?? zone.label_anchor.y

              const rawCx = fitRect.x + lxNorm * fitRect.width
              const rawCy = fitRect.y + lyNorm * fitRect.height
              // Strict legend-safe clamping matching backend A3 PDF renderer (x∈[0.06, 0.88], y∈[0.05, 0.94])
              const safeMinX = fitRect.x + Math.max(fitRect.width * 0.06, 4)
              const safeMaxX = Math.max(
                safeMinX,
                fitRect.x + fitRect.width * 0.88 - pillW,
              )
              const safeMinY = fitRect.y + Math.max(fitRect.height * 0.05, 4)
              const safeMaxY = Math.max(
                safeMinY,
                fitRect.y + fitRect.height * 0.94 - pillH,
              )
              const pillX = Math.min(Math.max(rawCx - pillW * 0.5, safeMinX), safeMaxX)
              const pillY = Math.min(Math.max(rawCy - pillH * 0.5, safeMinY), safeMaxY)
              const clampedCx = pillX + pillW * 0.5
              const clampedCy = pillY + pillH * 0.5
              const edgePt = nearestPillEdgePoint(
                anchorX,
                anchorY,
                clampedCx,
                clampedCy,
                pillW,
                pillH,
              )
              const isSelected = zone.zone_id === selectedZoneId

              return (
                <Group key={`callout-${zone.zone_id}`}>
                  {/* Leader Line & Centroid Dot */}
                  <Line
                    points={[anchorX, anchorY, edgePt.x, edgePt.y]}
                    stroke="#0F172A"
                    strokeWidth={1.05 / zoom}
                    listening={false}
                  />
                  <Circle
                    x={anchorX}
                    y={anchorY}
                    radius={3.4 / zoom}
                    fill={zone.color_hex}
                    stroke="#0F172A"
                    strokeWidth={1 / zoom}
                    listening={false}
                  />

                  {/* Draggable Callout Pill */}
                  <Group
                    x={pillX}
                    y={pillY}
                    draggable={!drawMode}
                    listening={!drawMode}
                    onClick={(e) => {
                      e.cancelBubble = true
                      onSelectZone(zone.zone_id)
                    }}
                    onDragStart={(e) => {
                      e.cancelBubble = true
                      onSelectZone(zone.zone_id)
                    }}
                    onDragMove={(e) => {
                      e.cancelBubble = true
                      const halfWNorm = (pillW * 0.5) / Math.max(fitRect.width, 1)
                      const halfHNorm = (pillH * 0.5) / Math.max(fitRect.height, 1)
                      const nextCx = e.target.x() + pillW * 0.5
                      const nextCy = e.target.y() + pillH * 0.5
                      const nx = Math.min(
                        Math.max((nextCx - fitRect.x) / Math.max(fitRect.width, 1), 0.06 + halfWNorm),
                        0.88 - halfWNorm,
                      )
                      const ny = Math.min(
                        Math.max((nextCy - fitRect.y) / Math.max(fitRect.height, 1), 0.05 + halfHNorm),
                        0.94 - halfHNorm,
                      )
                      setLiveDragCenter((prev) => ({
                        ...prev,
                        [zone.zone_id]: { x: nx, y: ny },
                      }))
                    }}
                    onDragEnd={(e) => {
                      e.cancelBubble = true
                      const halfWNorm = (pillW * 0.5) / Math.max(fitRect.width, 1)
                      const halfHNorm = (pillH * 0.5) / Math.max(fitRect.height, 1)
                      const nextCx = e.target.x() + pillW * 0.5
                      const nextCy = e.target.y() + pillH * 0.5
                      const nx = Number(
                        Math.min(
                          Math.max((nextCx - fitRect.x) / Math.max(fitRect.width, 1), 0.06 + halfWNorm),
                          0.88 - halfWNorm,
                        ).toFixed(4),
                      )
                      const ny = Number(
                        Math.min(
                          Math.max((nextCy - fitRect.y) / Math.max(fitRect.height, 1), 0.05 + halfHNorm),
                          0.94 - halfHNorm,
                        ).toFixed(4),
                      )
                      onLabelDragged(zone.zone_id, nx, ny)
                    }}
                    onMouseEnter={(e) => {
                      const stage = e.target.getStage()
                      if (stage && !drawMode) {
                        stage.container().style.cursor = 'move'
                      }
                    }}
                    onMouseLeave={(e) => {
                      const stage = e.target.getStage()
                      if (stage && !drawMode) {
                        stage.container().style.cursor = 'grab'
                      }
                    }}
                  >
                    <Rect
                      width={pillW}
                      height={pillH}
                      cornerRadius={3.5}
                      fill="#FFFFFF"
                      stroke={isSelected ? '#0F172A' : zone.color_hex}
                      strokeWidth={(isSelected ? 1.8 : 1.2) / zoom}
                      shadowColor="#0F172A"
                      shadowBlur={4}
                      shadowOpacity={0.16}
                    />
                    <Rect
                      x={3}
                      y={3.5}
                      width={5.5}
                      height={pillH - 7}
                      cornerRadius={1}
                      fill={zone.color_hex}
                    />
                    <Text
                      x={12}
                      y={isCompact ? 4.5 : 5.5}
                      text={labelText}
                      fontSize={isCompact ? 9 : 10}
                      fontStyle="bold"
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                      fill="#0F172A"
                    />
                  </Group>
                </Group>
              )
            })}
        </Layer>
      </Stage>

      {zones.length === 0 && !drawMode && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <div className="rounded-lg border border-slate-200 bg-white/95 px-4 py-2.5 text-xs text-slate-700 shadow-xs">
            No polygons painted yet — click <strong>+ Draw Zone Polygon</strong> in the toolbar to
            trace any excavation zone directly on the plot.
          </div>
        </div>
      )}
    </div>
  )
}
