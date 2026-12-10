import type { EstimationWorkspace } from '../../../shared/types/estimation'
import { DwexTitleBlock } from './DwexTitleBlock'

interface RightLegendPanelProps {
  workspace: EstimationWorkspace
  highlightedLevelId: string | null
  onHighlightLevel: (levelId: string | null) => void
}

function formatDmd(value: string | null | undefined): string {
  if (!value) {
    return 'N/A'
  }
  const num = Number.parseFloat(value)
  if (!Number.isFinite(num)) {
    return `${value} M DMD`
  }
  return `${num >= 0 ? '+' : ''}${num.toFixed(2)} M DMD`
}

function formatDualLegendLabel(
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
    const rawStr = `${rawNum >= 0 ? '+' : ''}${rawNum.toFixed(2)}`
    const dmdStr = `${dmdNum >= 0 ? '+' : ''}${dmdNum.toFixed(2)}`
    return `${levelId}: ${rawStr} = ${dmdStr} M DMD`
  }
  return `${levelId}: ${formatDmd(excavationLevelDmd)}`
}

export function RightLegendPanel({
  workspace,
  highlightedLevelId,
  onHighlightLevel,
}: RightLegendPanelProps) {
  const gwtText = formatDmd(workspace.soil?.natural_water_level_dmd)

  return (
    <aside className="flex h-full w-full flex-col border-l-2 border-slate-900 bg-white">
      {/* 1. NOTES & LEGEND Header */}
      <div className="shrink-0 bg-[#0f2952] px-2 py-2 text-center">
        <p className="text-[11px] font-bold tracking-widest text-white uppercase">
          NOTES &amp; LEGEND
        </p>
      </div>

      {/* 2. EXCAVATION LEVELS Swatch List */}
      <div className="flex min-h-0 flex-1 flex-col border-b border-slate-900">
        <div className="shrink-0 border-b border-slate-300 bg-slate-100 px-2 py-1">
          <p className="text-[9px] font-bold tracking-wider text-[#0f2952] uppercase">
            EXCAVATION LEVELS
          </p>
        </div>
        <ul className="min-h-0 flex-1 space-y-1 overflow-y-auto px-2 py-1.5">
          {workspace.levels.map((lvl) => {
            const isHighlighted = highlightedLevelId === lvl.level_id
            return (
              <li key={lvl.level_id}>
                <button
                  type="button"
                  onMouseEnter={() => onHighlightLevel(lvl.level_id)}
                  onMouseLeave={() => onHighlightLevel(null)}
                  onClick={() =>
                    onHighlightLevel(isHighlighted ? null : lvl.level_id)
                  }
                  className={`flex w-full items-center gap-2 rounded px-1 py-0.5 text-left transition ${
                    isHighlighted ? 'bg-sky-50 ring-1 ring-[#0f2952]' : 'hover:bg-slate-50'
                  }`}
                >
                  <span
                    className="h-3 w-4 shrink-0 border border-slate-900/70"
                    style={{ backgroundColor: lvl.color_hex }}
                  />
                  <span
                    className="truncate font-mono text-[9.5px] font-bold text-slate-900"
                    title={formatDualLegendLabel(
                      lvl.level_id,
                      lvl.excavation_level_dmd,
                      lvl.raw_elevation_m,
                    )}
                  >
                    {formatDualLegendLabel(
                      lvl.level_id,
                      lvl.excavation_level_dmd,
                      lvl.raw_elevation_m,
                    )}
                  </span>
                </button>
              </li>
            )
          })}
          {workspace.levels.length === 0 && (
            <li className="text-[10px] text-slate-400 italic">No verified levels.</li>
          )}
        </ul>
      </div>

      {/* 3. NOTES Section */}
      <div className="shrink-0 bg-white">
        <div className="border-b border-slate-300 bg-slate-100 px-2 py-1">
          <p className="text-[9px] font-bold tracking-wider text-[#0f2952] uppercase">NOTES</p>
        </div>
        <ol className="space-y-0.5 px-2 py-1.5 text-[9px] leading-snug text-slate-700">
          <li className="font-semibold text-slate-900">1. Natural Water Level = {gwtText}</li>
          <li>2. All elevations referenced to Dubai Municipality Datum (DMD).</li>
          {workspace.engineer_notes.slice(0, 2).map((note, idx) => (
            <li key={`${idx}-${note.slice(0, 16)}`} className="truncate" title={note}>
              {idx + 3}. {note}
            </li>
          ))}
        </ol>
      </div>

      {/* 4. Structured DWEX Title Block */}
      <div className="shrink-0">
        <DwexTitleBlock estimation={workspace.estimation} />
      </div>
    </aside>
  )
}
