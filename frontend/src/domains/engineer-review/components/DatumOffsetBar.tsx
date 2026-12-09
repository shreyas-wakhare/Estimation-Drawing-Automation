import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, Compass, Loader2 } from 'lucide-react'
import type { DatumStatus } from '../../../shared/types/estimation'
import { parseFiniteNumber } from './LevelsReviewTable'

interface DatumOffsetBarProps {
  datumStatus: DatumStatus | string
  datumOffsetM: string
  datumRuleSummary: string | null
  busy: boolean
  onApplyDmdDirect: () => void
  onApplyOffset: (offsetDecimalStr: string) => void
}

export function DatumOffsetBar({
  datumStatus,
  datumOffsetM,
  datumRuleSummary,
  busy,
  onApplyDmdDirect,
  onApplyOffset,
}: DatumOffsetBarProps) {
  const isOffsetModeInitially =
    datumStatus === 'AUTO_OFFSET_DETECTED' ||
    datumStatus === 'MANUAL_OFFSET_APPLIED' ||
    (parseFiniteNumber(datumOffsetM) ?? 0) !== 0

  const [mode, setMode] = useState<'dmd' | 'offset'>(isOffsetModeInitially ? 'offset' : 'dmd')
  const [offsetText, setOffsetText] = useState<string>(datumOffsetM || '0.00')
  const [offsetError, setOffsetError] = useState<string | null>(null)

  const lastServerOffsetRef = useRef<string>(`${datumStatus}::${datumOffsetM}`)
  useEffect(() => {
    const sig = `${datumStatus}::${datumOffsetM}`
    if (lastServerOffsetRef.current === sig) {
      return
    }
    lastServerOffsetRef.current = sig
    setOffsetText(datumOffsetM || '0.00')
    setMode(
      datumStatus === 'AUTO_OFFSET_DETECTED' ||
        datumStatus === 'MANUAL_OFFSET_APPLIED' ||
        (parseFiniteNumber(datumOffsetM) ?? 0) !== 0
        ? 'offset'
        : 'dmd',
    )
    setOffsetError(null)
  }, [datumStatus, datumOffsetM])

  const needsCheck = datumStatus === 'UNSPECIFIED_CHECK_OFFSET'

  function handleOffsetBlur() {
    const parsed = parseFiniteNumber(offsetText)
    if (parsed !== null) {
      setOffsetText(parsed.toFixed(2))
    }
  }

  function handleSubmitOffset() {
    const parsed = parseFiniteNumber(offsetText)
    if (parsed === null) {
      setOffsetError('Enter a valid numeric offset (e.g., 4.53 or -1.20).')
      return
    }
    setOffsetError(null)
    onApplyOffset(parsed.toFixed(2))
  }

  return (
    <section
      className={`rounded-xl border px-5 py-4 shadow-2xs ${
        needsCheck ? 'border-amber-300 bg-amber-50/70' : 'border-slate-200 bg-white'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <div
            className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${
              needsCheck ? 'bg-amber-500/15 text-amber-800' : 'bg-[#0f2952]/10 text-[#0f2952]'
            }`}
          >
            <Compass className="h-4 w-4" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800">
                Datum &amp; Gate-Level Offset Conversion
              </h3>
              {needsCheck ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-200/80 px-2 py-0.5 text-[10px] font-bold text-amber-950">
                  <AlertTriangle className="h-3 w-3" />
                  No Datum Note Found — Check Offset
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                  <CheckCircle2 className="h-3 w-3" />
                  {datumStatus === 'AUTO_OFFSET_DETECTED'
                    ? 'Auto-Detected Datum Rule'
                    : datumStatus === 'MANUAL_OFFSET_APPLIED'
                      ? 'Engineer Offset Active'
                      : 'Direct DMD'}
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-slate-600">
              {datumRuleSummary ||
                'Toggle between direct DMD levels (+0.00m) or apply a Gate/FFL local datum offset.'}
            </p>
          </div>
        </div>

        {/* Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              setMode('dmd')
              setOffsetText('0.00')
              setOffsetError(null)
              onApplyDmdDirect()
            }}
            className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
              mode === 'dmd'
                ? 'border-[#0f2952] bg-[#0f2952] text-white'
                : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
            }`}
          >
            Already in DMD (+0.00m)
          </button>

          <button
            type="button"
            disabled={busy}
            onClick={() => setMode('offset')}
            className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
              mode === 'offset'
                ? 'border-[#0f2952] bg-[#0f2952] text-white'
                : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
            }`}
          >
            Apply Datum Offset (±0.00 = DMD)
          </button>

          {mode === 'offset' && (
            <div className="flex items-center gap-1.5">
              <div className="relative">
                <input
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  spellCheck={false}
                  disabled={busy}
                  value={offsetText}
                  onChange={(e) => {
                    setOffsetText(e.target.value)
                    setOffsetError(null)
                  }}
                  onBlur={handleOffsetBlur}
                  placeholder="+4.53"
                  aria-label="Datum offset in meters DMD"
                  className={`w-28 rounded-lg border px-2.5 py-1.5 pr-11 font-mono text-xs font-semibold text-slate-900 focus:ring-2 focus:outline-none ${
                    offsetError
                      ? 'border-red-500 bg-red-50/40 focus:ring-red-200'
                      : 'border-slate-300 bg-white focus:border-[#0f2952] focus:ring-[#0f2952]/15'
                  }`}
                />
                <span className="pointer-events-none absolute top-1/2 right-2 -translate-y-1/2 font-mono text-[10px] font-semibold text-slate-400">
                  DMD
                </span>
              </div>
              <button
                type="button"
                disabled={busy}
                onClick={handleSubmitOffset}
                className="inline-flex items-center gap-1 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-amber-300 disabled:opacity-50"
              >
                {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Apply
              </button>
            </div>
          )}
        </div>
      </div>

      {offsetError && <p className="mt-2 text-xs font-medium text-red-600">{offsetError}</p>}
    </section>
  )
}
