import type { ReactNode } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Clock,
  Compass,
  Eye,
  FileSpreadsheet,
  FileUp,
  Layers,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import {
  CONDITION1_SUB_MODE_OPTIONS,
  getCondition1SubModeMeta,
  type Condition1SubMode,
  type ExtractionCondition,
} from '../../../shared/types/estimation'

export type OnboardingCarouselStep = 'CONDITION' | 'BRANCH' | 'STAGE_1A'

interface ExtractionModeCarouselProps {
  activeStep: OnboardingCarouselStep
  direction: 'forward' | 'backward'
  selectedCondition: ExtractionCondition | null
  selectedCondition1SubMode: Condition1SubMode | null
  hasSavedSiteParameters: boolean
  onSelectCondition: (condition: ExtractionCondition, advance?: boolean) => void
  onSelectCondition1SubMode: (subMode: Condition1SubMode) => void
  onStepChange: (step: OnboardingCarouselStep, direction: 'forward' | 'backward') => void
  onCancelToUpload?: () => void
  stage1AContent: ReactNode
}

interface ConditionCardMeta {
  value: ExtractionCondition
  code: string
  title: string
  statusBadge: string
  isPreviewOnly: boolean
  summary: string
  detailNote: string
}

const CONDITION_CARDS: readonly ConditionCardMeta[] = [
  {
    value: 'CONDITION_1_DIRECT',
    code: 'Condition 1',
    title: 'Direct Excavation / Shoring Levels',
    statusBadge: 'Active · 2 Sub-Modes',
    isPreviewOnly: false,
    summary:
      'Extracts direct excavation callouts (-0.97, -5.50, EL., BOT. OF EXC.) or embedded legend color/hatch swatches on plot & shoring drawings.',
    detailNote: 'Supports 1.1 Direct Labels · 1.2 Legend Swatch',
  },
  {
    value: 'CONDITION_2_PILE_CAP',
    code: 'Condition 2',
    title: 'Pile Cap / Pile Layout',
    statusBadge: 'Flow Under Definition',
    isPreviewOnly: true,
    summary:
      'Computes excavation formation levels from Cut-Off Levels (COL), Pile Cap Depth, and PCC blinding thickness.',
    detailNote: 'UI Flow Preview · Final CAD workflow under definition',
  },
  {
    value: 'CONDITION_3_FOUNDATION_BOF',
    code: 'Condition 3',
    title: 'Foundation Layout',
    statusBadge: 'Flow Under Definition',
    isPreviewOnly: true,
    summary:
      'Computes excavation formation levels from Bottom of Foundation (BOF) schedules and PCC blinding thickness.',
    detailNote: 'UI Flow Preview · Final CAD workflow under definition',
  },
] as const

interface PlannedFlowStep {
  step: number
  title: string
  description: string
  icon: typeof Compass
}

const PREVIEW_FLOW_SPECS: Record<
  'CONDITION_2_PILE_CAP' | 'CONDITION_3_FOUNDATION_BOF',
  {
    heading: string
    formula: string
    subtitle: string
    steps: readonly PlannedFlowStep[]
  }
> = {
  CONDITION_2_PILE_CAP: {
    heading: 'Condition 2 · Pile Cap / Pile Layout',
    formula: 'Excavation Level = Cut-Off Level (COL) − Pile Cap Depth − PCC Thickness',
    subtitle:
      'The dedicated pile-cap geometry clustering and piling schedule workflow is currently being finalized. Below is a read-only preview of the planned flow.',
    steps: [
      {
        step: 1,
        title: 'Site Datum, GWT & Pile Defaults',
        description:
          'Configure reference datum offset, Groundwater Table (GWT), default Pile Cap Depth, and PCC thickness.',
        icon: Compass,
      },
      {
        step: 2,
        title: 'Pile Layout & Piling Schedule Ingestion',
        description:
          'Upload CAD/PDF pile layout plans alongside pile cap schedules (PC1, PC2, COL callouts) in the SHA-256 vault.',
        icon: FileUp,
      },
      {
        step: 3,
        title: 'Automated COL − Cap − PCC Polygon Mapping',
        description:
          'Group pile cap footprints by calculated formation level using exact Decimal arithmetic and clean polygon bounds.',
        icon: Layers,
      },
      {
        step: 4,
        title: 'Engineer Verification Gate → Sheet & BOQ',
        description:
          'Lock verified levels in Stage 3, inspect the 1.414:1 color-coded plot in Stage 4, and export A3 PDF + Excel BOQ.',
        icon: FileSpreadsheet,
      },
    ],
  },
  CONDITION_3_FOUNDATION_BOF: {
    heading: 'Condition 3 · Foundation Layout',
    formula: 'Excavation Level = Bottom of Foundation (BOF) − PCC Thickness',
    subtitle:
      'The dedicated foundation footing & raft schedule extraction workflow is currently being finalized. Below is a read-only preview of the planned flow.',
    steps: [
      {
        step: 1,
        title: 'Site Datum, GWT & PCC Thickness',
        description:
          'Configure reference datum offset, Groundwater Table (GWT), plot area calibration, and PCC blinding thickness.',
        icon: Compass,
      },
      {
        step: 2,
        title: 'Foundation Plan & Footing Schedule Upload',
        description:
          'Upload structural foundation drawings containing footing tags (F1, F2, Raft) and Bottom of Foundation (BOF) notes.',
        icon: FileUp,
      },
      {
        step: 3,
        title: 'Automated BOF − PCC Zone Detection',
        description:
          'Resolve footing/raft excavation zones, apply nested pit area subtraction, and assign unique high-contrast colors.',
        icon: Layers,
      },
      {
        step: 4,
        title: 'Engineer Verification Gate → Sheet & BOQ',
        description:
          'Confirm levels in Stage 3, fine-tune callouts on the horizontal sheet, and download A3 PDF + Excel BOQ.',
        icon: FileSpreadsheet,
      },
    ],
  },
}

const STEP_INDEX_MAP: Record<OnboardingCarouselStep, number> = {
  CONDITION: 0,
  BRANCH: 1,
  STAGE_1A: 2,
}

export function ExtractionModeCarousel({
  activeStep,
  direction,
  selectedCondition,
  selectedCondition1SubMode,
  hasSavedSiteParameters,
  onSelectCondition,
  onSelectCondition1SubMode,
  onStepChange,
  onCancelToUpload,
  stage1AContent,
}: ExtractionModeCarouselProps) {
  const activeStepIndex = STEP_INDEX_MAP[activeStep]
  const slideAnimationClass =
    direction === 'forward' ? 'dwex-slide-forward' : 'dwex-slide-backward'

  const isCondition1 = selectedCondition === 'CONDITION_1_DIRECT'
  const isPreviewCondition =
    selectedCondition === 'CONDITION_2_PILE_CAP' ||
    selectedCondition === 'CONDITION_3_FOUNDATION_BOF'

  const canReachStep2 = selectedCondition !== null
  const canReachStep3 =
    (isCondition1 && selectedCondition1SubMode !== null) || activeStep === 'STAGE_1A'

  const step2Subtitle = isCondition1
    ? selectedCondition1SubMode
      ? `Sub-Mode ${getCondition1SubModeMeta(selectedCondition1SubMode).code}`
      : 'Condition 1 Sub-Mode'
    : isPreviewCondition
      ? 'UI Flow Preview'
      : 'Sub-Mode / Flow'

  const stepItems: Array<{
    key: OnboardingCarouselStep
    number: number
    title: string
    subtitle: string
    enabled: boolean
  }> = [
    {
      key: 'CONDITION',
      number: 1,
      title: 'Select Condition',
      subtitle: selectedCondition
        ? (CONDITION_CARDS.find((c) => c.value === selectedCondition)?.code ?? '3-Condition Engine')
        : '3-Condition Engine',
      enabled: true,
    },
    {
      key: 'BRANCH',
      number: 2,
      title: 'Sub-Mode / Flow',
      subtitle: step2Subtitle,
      enabled: canReachStep2,
    },
    {
      key: 'STAGE_1A',
      number: 3,
      title: 'Site Parameters',
      subtitle: 'Stage 1A Engineering Gate',
      enabled: canReachStep3,
    },
  ]

  function handleStepperClick(target: OnboardingCarouselStep, enabled: boolean) {
    if (!enabled || target === activeStep) {
      return
    }
    const targetIdx = STEP_INDEX_MAP[target]
    onStepChange(target, targetIdx > activeStepIndex ? 'forward' : 'backward')
  }

  return (
    <div className="space-y-4">
      {/* Guided 3-Step Carousel Progress Bar */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#0f2952]" />
            <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#0f2952]">
              Guided Extraction Setup
            </span>
          </div>
          {hasSavedSiteParameters && onCancelToUpload && (
            <button
              type="button"
              onClick={onCancelToUpload}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Plot Upload
            </button>
          )}
        </div>

        <ol
          aria-label="Guided Extraction Setup Steps"
          className="grid grid-cols-1 gap-2 sm:grid-cols-3"
        >
          {stepItems.map((item, idx) => {
            const isActive = item.key === activeStep
            const isCompleted = idx < activeStepIndex
            return (
              <li key={item.key}>
                <button
                  type="button"
                  disabled={!item.enabled}
                  onClick={() => handleStepperClick(item.key, item.enabled)}
                  aria-current={isActive ? 'step' : undefined}
                  className={`flex w-full items-center gap-3 rounded-lg border px-3 py-2 text-left transition ${
                    isActive
                      ? 'border-[#0f2952] bg-[#0f2952]/[0.05] ring-1 ring-[#0f2952]'
                      : isCompleted
                        ? 'border-emerald-200 bg-emerald-50/50 hover:border-emerald-300'
                        : item.enabled
                          ? 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                          : 'cursor-not-allowed border-slate-200 bg-slate-50/70 opacity-60'
                  }`}
                >
                  <span
                    className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full font-mono text-xs font-bold ${
                      isCompleted
                        ? 'bg-emerald-600 text-white'
                        : isActive
                          ? 'bg-[#0f2952] text-white'
                          : 'bg-slate-200 text-slate-600'
                    }`}
                  >
                    {isCompleted ? <Check className="h-3.5 w-3.5" /> : item.number}
                  </span>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold text-slate-900">
                      {item.number}. {item.title}
                    </p>
                    <p className="truncate text-[11px] text-slate-500">{item.subtitle}</p>
                  </div>
                </button>
              </li>
            )
          })}
        </ol>
      </div>

      {/* Animated Slide Viewport */}
      <div className="overflow-hidden">
        {/* SLIDE 1: Select Drawing Extraction Mode (3-Condition Engine) */}
        {activeStep === 'CONDITION' && (
          <section
            key="slide-condition"
            aria-label="Step 1: Choose Drawing Extraction Mode"
            className={`space-y-4 ${slideAnimationClass}`}
          >
            <div className="rounded-xl border border-[#0f2952]/20 bg-[#0f2952] px-5 py-4 text-white shadow-xs">
              <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-amber-300">
                Slide 1 of 3 · Drawing Extraction Mode
              </p>
              <h2 className="mt-0.5 text-base font-semibold text-white">
                Choose the Drawing Extraction Condition for This Project
              </h2>
              <p className="mt-1 text-xs text-sky-200/90">
                Select how excavation levels are represented in your submitted drawings. Clicking a
                card highlights your choice and advances to Step 2.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              {CONDITION_CARDS.map((card) => {
                const isSelected = selectedCondition === card.value
                return (
                  <button
                    key={card.value}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => onSelectCondition(card.value, true)}
                    className={`group flex h-full flex-col justify-between rounded-xl border p-5 text-left transition focus:ring-2 focus:ring-[#0f2952]/30 focus:outline-none ${
                      isSelected
                        ? 'border-[#0f2952] bg-[#0f2952]/[0.04] ring-2 ring-[#0f2952] shadow-sm'
                        : 'border-slate-200 bg-white hover:border-[#0f2952]/50 hover:bg-slate-50/70 hover:shadow-xs'
                    }`}
                  >
                    <div>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="rounded bg-[#0f2952] px-2 py-0.5 font-mono text-[11px] font-bold text-white">
                          {card.code}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                            card.isPreviewOnly
                              ? 'bg-amber-100 text-amber-900 ring-1 ring-amber-300'
                              : 'bg-emerald-100 text-emerald-800 ring-1 ring-emerald-200'
                          }`}
                        >
                          {card.isPreviewOnly ? (
                            <Clock className="h-3 w-3" />
                          ) : (
                            <CheckCircle2 className="h-3 w-3" />
                          )}
                          {card.statusBadge}
                        </span>
                      </div>

                      <h3 className="mt-3.5 text-sm font-bold text-slate-900 group-hover:text-[#0f2952]">
                        {card.title}
                      </h3>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                        {card.summary}
                      </p>
                    </div>

                    <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3">
                      <span className="text-[11px] font-medium text-slate-500">
                        {card.detailNote}
                      </span>
                      <ArrowRight className="h-4 w-4 shrink-0 text-[#0f2952] transition group-hover:translate-x-0.5" />
                    </div>
                  </button>
                )
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-2xs">
              <p className="text-xs text-slate-500">
                {selectedCondition
                  ? `Selected: ${CONDITION_CARDS.find((c) => c.value === selectedCondition)?.code} — ${CONDITION_CARDS.find((c) => c.value === selectedCondition)?.title}`
                  : 'Select one of the 3 drawing conditions above to continue.'}
              </p>
              <button
                type="button"
                disabled={!selectedCondition}
                onClick={() => onStepChange('BRANCH', 'forward')}
                className="inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-[#163a72] disabled:cursor-not-allowed disabled:opacity-45"
              >
                Next: Sub-Mode / Flow
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>
          </section>
        )}

        {/* SLIDE 2A: Condition 1 Sub-Mode Selection */}
        {activeStep === 'BRANCH' && isCondition1 && (
          <section
            key="slide-branch-c1"
            aria-label="Step 2: Condition 1 Recognition Sub-Mode"
            className={`space-y-4 ${slideAnimationClass}`}
          >
            <div className="rounded-xl border border-[#0f2952]/20 bg-[#0f2952] px-5 py-4 text-white shadow-xs">
              <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-amber-300">
                Slide 2 of 3 · Condition 1 Recognition Sub-Mode
              </p>
              <h2 className="mt-0.5 text-base font-semibold text-white">
                Select How Excavation Levels Are Recognized on Your Plot Drawing
              </h2>
              <p className="mt-1 text-xs text-sky-200/90">
                Choose the Condition 1 sub-mode matching your drawing format. Downstream
                verification, color-mapped sheet rendering, and PDF/BOQ exports remain identical.
              </p>
            </div>

            <fieldset className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <legend className="sr-only">Condition 1 Recognition Sub-Mode</legend>
              <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
                {CONDITION1_SUB_MODE_OPTIONS.map((option) => {
                  const isSelected = selectedCondition1SubMode === option.value
                  return (
                    <label
                      key={option.value}
                      className={`flex cursor-pointer flex-col justify-between rounded-xl border p-4 transition ${
                        isSelected
                          ? 'border-[#0f2952] bg-[#0f2952]/[0.04] ring-2 ring-[#0f2952] shadow-2xs'
                          : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/70'
                      }`}
                    >
                      <div className="flex items-start gap-2.5">
                        <input
                          type="radio"
                          name="carousel_condition1_sub_mode"
                          value={option.value}
                          checked={isSelected}
                          onChange={() => onSelectCondition1SubMode(option.value)}
                          className="mt-1 h-4 w-4 shrink-0 accent-[#0f2952]"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-xs font-bold text-slate-900">{option.label}</span>
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                option.code === '1.2'
                                  ? 'bg-teal-100 text-teal-800'
                                  : 'bg-slate-100 text-slate-700'
                              }`}
                            >
                              {option.badge}
                            </span>
                          </div>
                          <p className="mt-2 text-xs leading-relaxed text-slate-600">
                            {option.description}
                          </p>
                        </div>
                      </div>
                    </label>
                  )
                })}
              </div>
            </fieldset>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-2xs">
              <button
                type="button"
                onClick={() => onStepChange('CONDITION', 'backward')}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Back to Conditions
              </button>

              <button
                type="button"
                disabled={!selectedCondition1SubMode}
                onClick={() => onStepChange('STAGE_1A', 'forward')}
                className="inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-[#163a72] disabled:cursor-not-allowed disabled:opacity-45"
              >
                Continue to Site Parameters
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>
          </section>
        )}

        {/* SLIDE 2B: Condition 2 & Condition 3 Read-Only UI Flow Preview */}
        {activeStep === 'BRANCH' && isPreviewCondition && (
          <section
            key={`slide-branch-${selectedCondition}`}
            aria-label="Step 2: Planned Workflow Preview"
            className={`space-y-4 ${slideAnimationClass}`}
          >
            {(() => {
              const spec = PREVIEW_FLOW_SPECS[selectedCondition]
              return (
                <>
                  <div className="rounded-xl border border-amber-300/80 bg-gradient-to-r from-[#0f2952] to-[#173b73] px-5 py-4 text-white shadow-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-400 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-slate-950">
                        <Clock className="h-3 w-3" />
                        Flow Under Definition
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-full bg-white/15 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-sky-100 ring-1 ring-white/25">
                        <Eye className="h-3 w-3" />
                        Preview Only
                      </span>
                    </div>
                    <h2 className="mt-2 text-base font-semibold text-white">{spec.heading}</h2>
                    <p className="mt-1 font-mono text-xs text-amber-200">{spec.formula}</p>
                    <p className="mt-1.5 text-xs text-sky-100/90">{spec.subtitle}</p>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
                      <div>
                        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                          Planned End-to-End Engineering Workflow (Read-Only Preview)
                        </h3>
                        <p className="mt-0.5 text-xs text-slate-500">
                          Extraction is intentionally gated on this preview slide until the
                          condition&apos;s final CAD workflow is locked.
                        </p>
                      </div>
                      <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2.5 py-1 font-mono text-[11px] font-semibold text-slate-600">
                        <ShieldCheck className="h-3.5 w-3.5 text-[#0f2952]" />
                        No Live Extraction Triggered
                      </span>
                    </div>

                    <ol className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                      {spec.steps.map((flowStep) => {
                        const Icon = flowStep.icon
                        return (
                          <li
                            key={flowStep.step}
                            className="flex items-start gap-3 rounded-xl border border-dashed border-slate-300 bg-slate-50/70 p-4"
                          >
                            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0f2952]/10 text-[#0f2952]">
                              <Icon className="h-4 w-4" />
                            </div>
                            <div className="min-w-0 flex-1">
                              <p className="font-mono text-[10px] font-bold uppercase tracking-wider text-slate-500">
                                Planned Step {flowStep.step}
                              </p>
                              <p className="mt-0.5 text-xs font-semibold text-slate-900">
                                {flowStep.title}
                              </p>
                              <p className="mt-1 text-[11px] leading-relaxed text-slate-600">
                                {flowStep.description}
                              </p>
                            </div>
                          </li>
                        )
                      })}
                    </ol>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50/80 px-5 py-3.5">
                    <p className="text-xs text-amber-950">
                      To run a live estimation right now, return to Step 1 and select{' '}
                      <strong>Condition 1 (Direct Excavation / Shoring Levels)</strong>.
                    </p>
                    <button
                      type="button"
                      onClick={() => onStepChange('CONDITION', 'backward')}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-[#163a72]"
                    >
                      <ArrowLeft className="h-3.5 w-3.5" />
                      Back to Conditions
                    </button>
                  </div>
                </>
              )
            })()}
          </section>
        )}

        {/* SLIDE 3: Stage 1A · Pre-Upload Engineering Gate */}
        {activeStep === 'STAGE_1A' && (
          <div
            key="slide-stage-1a"
            aria-label="Step 3: Stage 1A Pre-Upload Engineering Gate"
            className={slideAnimationClass}
          >
            {stage1AContent}
          </div>
        )}
      </div>
    </div>
  )
}
