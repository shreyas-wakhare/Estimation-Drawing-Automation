import { AlertTriangle, Layers, Loader2, RefreshCw, Ruler, SlidersHorizontal } from 'lucide-react'
import { formatBlurDecimal } from '../../../shared/utils/decimal'

interface Condition2DefaultsStripProps {
  defaultPccText: string
  onDefaultPccChange: (value: string) => void
  pccError?: string
  defaultRoadbaseText: string
  onDefaultRoadbaseChange: (value: string) => void
  roadbaseError?: string
  plotAreaText: string
  onPlotAreaChange: (value: string) => void
  plotAreaError?: string
  verifiedCount: number
  pendingCount: number
  showRecalculatePrompt: boolean
  busy: boolean
  onApplyDefaults: (recalculateVerified: boolean) => void
  onDismissRecalculatePrompt: () => void
}

export function Condition2DefaultsStrip({
  defaultPccText,
  onDefaultPccChange,
  pccError,
  defaultRoadbaseText,
  onDefaultRoadbaseChange,
  roadbaseError,
  plotAreaText,
  onPlotAreaChange,
  plotAreaError,
  verifiedCount,
  pendingCount,
  showRecalculatePrompt,
  busy,
  onApplyDefaults,
  onDismissRecalculatePrompt,
}: Condition2DefaultsStripProps) {
  return (
    <section
      aria-busy={busy}
      className="rounded-xl border border-[#0f2952]/20 bg-white p-4 shadow-2xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0f2952] text-amber-300">
            <SlidersHorizontal className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800">
              Condition 2 Global Defaults Strip (PCC / Roadbase / Plot Area)
            </h3>
            <p className="text-[11px] text-slate-500">
              Global defaults apply automatically to un-ticked rows ({pendingCount} pending);{' '}
              verified rows ({verifiedCount} ✓) stay locked unless you confirm Re-calculate All.
            </p>
          </div>
        </div>

        <button
          type="button"
          disabled={busy}
          onClick={() => onApplyDefaults(false)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#0f2952] px-3.5 py-1.5 text-xs font-semibold text-white shadow-2xs transition hover:bg-[#163a72] disabled:opacity-50"
        >
          {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
          Apply Global Defaults
        </button>
      </div>

      <div className="mt-3.5 grid grid-cols-1 gap-4 sm:grid-cols-3">
        {/* Default PCC Thickness (0.15 m / 150 mm default) */}
        <div>
          <label
            htmlFor="c2-default-pcc-input"
            className="flex items-center gap-1 text-[11px] font-bold uppercase tracking-wider text-slate-700"
          >
            <Layers className="h-3 w-3 text-[#0f2952]" />
            Default PCC (m) <span className="font-normal text-slate-400">(150mm = 0.15)</span>
          </label>
          <div className="relative mt-1.5">
            <input
              id="c2-default-pcc-input"
              type="text"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              disabled={busy}
              value={defaultPccText}
              onChange={(e) => onDefaultPccChange(e.target.value)}
              onBlur={() => onDefaultPccChange(formatBlurDecimal(defaultPccText))}
              placeholder="0.15"
              aria-invalid={Boolean(pccError)}
              className={`w-full rounded-lg border px-3 py-1.5 pr-10 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none disabled:opacity-60 ${
                pccError
                  ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                  : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
              }`}
            />
            <span className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 font-mono text-[10px] font-semibold text-slate-400">
              m
            </span>
          </div>
          {pccError && <p className="mt-1 text-[10px] font-medium text-red-600">{pccError}</p>}
        </div>

        {/* Optional Roadbase Thickness */}
        <div>
          <label
            htmlFor="c2-default-roadbase-input"
            className="block text-[11px] font-bold uppercase tracking-wider text-slate-700"
          >
            Default Roadbase (m) <span className="font-normal text-slate-400">(Optional)</span>
          </label>
          <div className="relative mt-1.5">
            <input
              id="c2-default-roadbase-input"
              type="text"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              disabled={busy}
              value={defaultRoadbaseText}
              onChange={(e) => onDefaultRoadbaseChange(e.target.value)}
              onBlur={() => onDefaultRoadbaseChange(formatBlurDecimal(defaultRoadbaseText))}
              placeholder="0.00"
              aria-invalid={Boolean(roadbaseError)}
              className={`w-full rounded-lg border px-3 py-1.5 pr-10 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none disabled:opacity-60 ${
                roadbaseError
                  ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                  : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
              }`}
            />
            <span className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 font-mono text-[10px] font-semibold text-slate-400">
              m
            </span>
          </div>
          {roadbaseError && (
            <p className="mt-1 text-[10px] font-medium text-red-600">{roadbaseError}</p>
          )}
        </div>

        {/* Optional Plot Area (m²) */}
        <div>
          <label
            htmlFor="c2-plot-area-input"
            className="flex items-center gap-1 text-[11px] font-bold uppercase tracking-wider text-slate-700"
          >
            <Ruler className="h-3 w-3 text-[#0f2952]" />
            Plot Area (m²) <span className="font-normal text-slate-400">(Optional BOQ scale)</span>
          </label>
          <div className="relative mt-1.5">
            <input
              id="c2-plot-area-input"
              type="text"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              disabled={busy}
              value={plotAreaText}
              onChange={(e) => onPlotAreaChange(e.target.value)}
              onBlur={() => onPlotAreaChange(formatBlurDecimal(plotAreaText))}
              placeholder="Auto-scaled"
              aria-invalid={Boolean(plotAreaError)}
              className={`w-full rounded-lg border px-3 py-1.5 pr-10 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none disabled:opacity-60 ${
                plotAreaError
                  ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                  : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
              }`}
            />
            <span className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 font-mono text-[10px] font-semibold text-slate-400">
              m²
            </span>
          </div>
          {plotAreaError && (
            <p className="mt-1 text-[10px] font-medium text-red-600">{plotAreaError}</p>
          )}
        </div>
      </div>

      {/* Guarded Global Recalculation Confirmation Banner for Already-Verified (✓) Rows */}
      {showRecalculatePrompt && verifiedCount > 0 && (
        <div
          role="alert"
          className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-950"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <p className="font-semibold">
                {verifiedCount} Verified (✓) Pile Row(s) Preserved
              </p>
              <p className="mt-0.5 text-[11px] text-amber-900">
                Global GWT / Datum Offset / PCC / Roadbase changes were applied to un-ticked rows
                only. Click <strong>Re-calculate All</strong> to also update already-verified rows.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={onDismissRecalculatePrompt}
              className="rounded-lg border border-amber-300 bg-white px-3 py-1.5 text-xs font-semibold text-amber-950 transition hover:bg-amber-100/60 disabled:opacity-50"
            >
              Keep Verified Locks
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => onApplyDefaults(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-bold text-slate-950 shadow-2xs transition hover:bg-amber-400 disabled:opacity-50"
            >
              {busy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              Re-calculate All ({verifiedCount} Verified)
            </button>
          </div>
        </div>
      )}
    </section>
  )
}
