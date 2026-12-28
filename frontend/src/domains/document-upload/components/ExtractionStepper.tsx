import { CheckCircle2, Circle, Loader2 } from 'lucide-react'

export type ExtractionPhaseIndex = 0 | 1 | 2 | 3 | 4

interface ExtractionStepperProps {
  activeStep: ExtractionPhaseIndex
  isRunning: boolean
}

const STEPS = [
  'Validating & Storing Drawing / Image Files',
  'Parsing Soil Investigation Report & GWT Datum',
  'Running 3-Condition Drawing Extraction Router',
  'Detecting Zone Polygons & Sorting Levels (01..N)',
] as const

export function ExtractionStepper({ activeStep, isRunning }: ExtractionStepperProps) {
  if (!isRunning && activeStep === 0) {
    return null
  }

  return (
    <div className="rounded-xl border border-[#0f2952]/20 bg-[#0f2952]/[0.03] p-4">
      <div className="flex items-center justify-between">
        <p className="text-xs font-bold uppercase tracking-wider text-[#0f2952]">
          Geotechnical Extraction Pipeline
        </p>
        <span className="font-mono text-xs font-semibold text-[#0f2952]">
          {Math.min(activeStep, STEPS.length)} / {STEPS.length}
        </span>
      </div>
      <ol className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
        {STEPS.map((label, idx) => {
          const stepNumber = idx + 1
          const isDone = activeStep > stepNumber || (!isRunning && activeStep >= stepNumber)
          const isActive = isRunning && activeStep === stepNumber
          return (
            <li
              key={label}
              className={`flex items-center gap-2.5 rounded-lg border px-3 py-2 text-xs transition ${
                isDone
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-900'
                  : isActive
                    ? 'border-[#0f2952] bg-white font-semibold text-[#0f2952] shadow-2xs'
                    : 'border-slate-200 bg-white/70 text-slate-500'
              }`}
            >
              {isDone ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
              ) : isActive ? (
                <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[#0f2952]" />
              ) : (
                <Circle className="h-4 w-4 shrink-0 text-slate-300" />
              )}
              <span>{label}</span>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
