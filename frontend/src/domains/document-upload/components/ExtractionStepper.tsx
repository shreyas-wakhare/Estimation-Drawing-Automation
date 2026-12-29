import { CheckCircle2, Circle, Loader2 } from 'lucide-react'
import type { ExtractionCondition } from '../../../shared/types/estimation'

export type ExtractionPhaseIndex = 0 | 1 | 2 | 3

interface ExtractionStepperProps {
  activeStep: ExtractionPhaseIndex
  isRunning: boolean
  condition?: ExtractionCondition
}

const CONDITION_1_STEPS = [
  'Uploading & Verifying Drawing Integrity (SHA-256 Vault)',
  'Running Drawing Extraction & Polygon Detection Engine',
  'Handing Off Verified Draft to Stage 3 Engineer Gate',
] as const

const CONDITION_2_STEPS = [
  'Uploading & Verifying Pile Layout Drawing (SHA-256 Vault)',
  'Detecting Closed Pile-Cap Polygons, Pile Tags & Schedule Depths',
  'Preparing Pile-Aware Stage 3 Verification Gate',
] as const

export function ExtractionStepper({
  activeStep,
  isRunning,
  condition = 'CONDITION_1_DIRECT',
}: ExtractionStepperProps) {
  if (!isRunning && activeStep === 0) {
    return null
  }

  const steps = condition === 'CONDITION_2_PILE_CAP' ? CONDITION_2_STEPS : CONDITION_1_STEPS

  return (
    <div
      aria-busy={isRunning}
      role="status"
      className="rounded-xl border border-[#0f2952]/20 bg-[#0f2952]/[0.03] p-4"
    >
      <div className="flex items-center justify-between">
        <p className="text-xs font-bold uppercase tracking-wider text-[#0f2952]">
          {condition === 'CONDITION_2_PILE_CAP'
            ? 'Condition 2 · Pile & Polygon Extraction Pipeline'
            : 'Geotechnical Extraction Pipeline'}
        </p>
        <span className="font-mono text-xs font-semibold text-[#0f2952]">
          {isRunning ? `Step ${Math.min(Math.max(activeStep, 1), steps.length)} of ${steps.length}` : 'Complete'}
        </span>
      </div>
      <ol className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
        {steps.map((label, idx) => {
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
