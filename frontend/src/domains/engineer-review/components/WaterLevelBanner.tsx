import { AlertTriangle, CheckCircle2, Droplets, Info, Layers } from 'lucide-react'
import {
  getCondition1SubModeMeta,
  type Condition1SubMode,
  type DrawingExtractionMode,
  type SoilData,
} from '../../../shared/types/estimation'

interface WaterLevelBannerProps {
  gwtText: string
  onGwtChange: (value: string) => void
  onGwtBlur: () => void
  gwtError?: string
  eglText: string
  onEglChange: (value: string) => void
  onEglBlur: () => void
  eglError?: string
  soil: SoilData | null
  detectedMode: DrawingExtractionMode
  condition1SubMode?: Condition1SubMode | null
  formulaSummary: string | null
  warnings: string[]
  isApproved: boolean
  disabled?: boolean
}

const MODE_LABELS: Record<DrawingExtractionMode, string> = {
  AUTO_DETECT: 'Auto-Detect',
  DIRECT_EXCAVATION: 'Condition 1 · Direct Excavation Levels',
  PILE_LAYOUT: 'Condition 2 · Pile Layout & Piling Schedule',
  FOUNDATION_LAYOUT: 'Condition 3 · Foundation Layout & Schedule',
}

export function WaterLevelBanner({
  gwtText,
  onGwtChange,
  onGwtBlur,
  gwtError,
  eglText,
  onEglChange,
  onEglBlur,
  eglError,
  soil,
  detectedMode,
  condition1SubMode = null,
  formulaSummary,
  warnings,
  isApproved,
  disabled = false,
}: WaterLevelBannerProps) {
  const hasLowConfidence =
    !isApproved && (soil === null || soil.needs_review || soil.confidence === 'LOW')
  const allNotes = [...(soil?.extraction_notes ?? []), ...warnings]
  const modeBadgeLabel =
    detectedMode === 'DIRECT_EXCAVATION' &&
    condition1SubMode &&
    condition1SubMode !== 'CONDITION_1_1_DIRECT_LABELS'
      ? `Condition 1 · ${getCondition1SubModeMeta(condition1SubMode).label}`
      : MODE_LABELS[detectedMode]

  return (
    <section className="rounded-xl border border-slate-200 bg-white shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50 px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#0f2952] text-sky-200">
            <Droplets className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Groundwater Table (GWT) &amp; Extraction Summary
            </h3>
            <p className="text-xs text-slate-500">
              Verify Natural Water Level (DMD) before locking excavation drawdown values
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-md bg-slate-200/80 px-2.5 py-1 font-mono text-[11px] font-semibold text-slate-800">
            <Layers className="h-3.5 w-3.5 text-[#0f2952]" />
            {modeBadgeLabel}
          </span>
          {isApproved ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-1 text-xs font-semibold text-emerald-800">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Engineer Approved
            </span>
          ) : hasLowConfidence ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-xs font-semibold text-amber-900">
              <AlertTriangle className="h-3.5 w-3.5" />
              Needs Civil Engineer Review
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-sky-100 px-2.5 py-1 text-xs font-semibold text-sky-900">
              <Info className="h-3.5 w-3.5" />
              Ready for Verification
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 p-5 md:grid-cols-12">
        {/* Editable GWT (Raw string draft, inputMode="decimal") */}
        <div className="md:col-span-4">
          <label
            htmlFor="gwt-dmd-input"
            className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600"
          >
            Natural Water Level (M DMD) <span className="text-red-500">*</span>
          </label>
          <div className="relative">
            <input
              id="gwt-dmd-input"
              type="text"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              disabled={disabled}
              value={gwtText}
              onChange={(e) => onGwtChange(e.target.value)}
              onBlur={onGwtBlur}
              placeholder="e.g., 2.00 or -0.50"
              aria-invalid={Boolean(gwtError)}
              className={`w-full rounded-lg border px-3.5 py-2 pr-16 font-mono text-sm font-semibold focus:ring-2 focus:outline-none disabled:opacity-60 ${
                gwtError
                  ? 'border-red-500 bg-red-50/40 text-slate-900 focus:border-red-600 focus:ring-red-200'
                  : gwtText.trim() === ''
                    ? 'border-amber-400 bg-amber-50/50 text-slate-900 focus:border-amber-500 focus:ring-amber-200'
                    : 'border-slate-300 bg-white text-slate-900 focus:border-[#0f2952] focus:ring-[#0f2952]/15'
              }`}
            />
            <span className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 font-mono text-xs font-semibold text-slate-400">
              M DMD
            </span>
          </div>
          {gwtError && <p className="mt-1 text-[11px] font-medium text-red-600">{gwtError}</p>}
        </div>

        {/* Optional EGL (Raw string draft, inputMode="decimal") */}
        <div className="md:col-span-3">
          <label
            htmlFor="egl-dmd-input"
            className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600"
          >
            Existing Ground Level (EGL)
          </label>
          <div className="relative">
            <input
              id="egl-dmd-input"
              type="text"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              disabled={disabled}
              value={eglText}
              onChange={(e) => onEglChange(e.target.value)}
              onBlur={onEglBlur}
              placeholder="Optional (e.g., 3.50)"
              aria-invalid={Boolean(eglError)}
              className={`w-full rounded-lg border px-3.5 py-2 pr-14 font-mono text-sm text-slate-900 focus:ring-2 focus:outline-none disabled:opacity-60 ${
                eglError
                  ? 'border-red-500 bg-red-50/40 focus:border-red-600 focus:ring-red-200'
                  : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
              }`}
            />
            <span className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 font-mono text-[11px] font-semibold text-slate-400">
              M DMD
            </span>
          </div>
          {eglError && <p className="mt-1 text-[11px] font-medium text-red-600">{eglError}</p>}
        </div>

        {/* Formula & Strata Readout */}
        <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 md:col-span-5">
          <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
            Applied Formula &amp; Soil Profile
          </p>
          <p className="mt-1 font-mono text-xs font-medium text-slate-800">
            {formulaSummary || 'Formula verified upon extraction.'}
          </p>
          {soil?.soil_strata_summary && (
            <p className="mt-1.5 text-[11px] text-slate-600">
              <strong className="text-slate-700">Strata:</strong> {soil.soil_strata_summary}
            </p>
          )}
        </div>
      </div>

      {/* Audit & Confidence Warning Banner */}
      {allNotes.length > 0 && (
        <div
          className={`border-t px-5 py-3 ${
            hasLowConfidence || warnings.length > 0
              ? 'border-amber-200 bg-amber-50/70'
              : 'border-slate-200 bg-slate-50/50'
          }`}
        >
          <p className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
            Parser Audit &amp; Verification Notes
          </p>
          <ul className="mt-1.5 space-y-1 text-xs text-slate-700">
            {allNotes.map((note, idx) => (
              <li key={`${idx}-${note.slice(0, 24)}`} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500" />
                <span>{note}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
