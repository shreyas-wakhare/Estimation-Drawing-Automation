import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react'
import {
  ArrowLeft,
  Building2,
  Calendar,
  Check,
  CheckCircle2,
  FileSpreadsheet,
  FileUp,
  HardHat,
  Layers,
  Lock,
  Map as MapIcon,
  ShieldCheck,
  Stamp,
  Upload,
} from 'lucide-react'
import { extractApiErrorMessage, resolveApiAssetUrl } from '../../../shared/apiClient'
import {
  DEFAULT_CONDITION1_SUB_MODE,
  getCondition1SubModeMeta,
  normalizeCondition1SubMode,
  type Condition1SubMode,
  type DocumentListResponse,
  type EstimationCard,
  type EstimationStage,
  type EstimationWorkspace,
  type ExtractionCondition,
} from '../../../shared/types/estimation'
import {
  ExtractionModeCarousel,
  type OnboardingCarouselStep,
} from '../../document-upload/components/ExtractionModeCarousel'
import {
  SiteParametersForm,
  type SiteParametersDraft,
} from '../../document-upload/components/SiteParametersForm'
import { UploadWorkspace } from '../../document-upload/UploadWorkspace'
import { fetchWorkspace } from '../../engineer-review/api'
import { EngineerReviewPage } from '../../engineer-review/EngineerReviewPage'
import { downloadLandscapePdf } from '../../export-summary/api'
import { ExportSummaryPage } from '../../export-summary/ExportSummaryPage'
import { HorizontalSheetView } from '../../horizontal-sheet/HorizontalSheetView'
import { updateEstimation, uploadEstimationStamp } from '../api'

interface ProjectWorkspaceShellProps {
  estimation: EstimationCard
  onBack: () => void
  onEstimationUpdated: (updated: EstimationCard) => void
}

interface WorkflowStepConfig {
  stepNumber: number
  stageKey: EstimationStage
  shortTitle: string
  subtitle: string
  icon: typeof FileUp
}

const WORKFLOW_STEPS: WorkflowStepConfig[] = [
  {
    stepNumber: 1,
    stageKey: 'STAGE_1_UPLOAD',
    shortTitle: 'Site Setup & Plot',
    subtitle: 'Parameters & Plot Drawing',
    icon: FileUp,
  },
  {
    stepNumber: 2,
    stageKey: 'STAGE_2_EXTRACTED',
    shortTitle: 'Level Extraction',
    subtitle: 'GWT & 3-Condition Router',
    icon: Layers,
  },
  {
    stepNumber: 3,
    stageKey: 'STAGE_3_VERIFIED',
    shortTitle: 'Engineer Gate',
    subtitle: 'Verification & Sign-Off',
    icon: ShieldCheck,
  },
  {
    stepNumber: 4,
    stageKey: 'STAGE_4_SHEET_READY',
    shortTitle: 'Landscape Sheet',
    subtitle: '1.414:1 Color-Mapped Plot',
    icon: MapIcon,
  },
  {
    stepNumber: 5,
    stageKey: 'STAGE_5_EXPORTED',
    shortTitle: 'PDF & BOQ Export',
    subtitle: 'A3/A1 PDF + Excel BOQ',
    icon: FileSpreadsheet,
  },
]

const STAGE_RANK: Record<EstimationStage, number> = {
  STAGE_0_METADATA: 0,
  STAGE_1_UPLOAD: 1,
  STAGE_2_EXTRACTED: 2,
  STAGE_3_VERIFIED: 3,
  STAGE_4_SHEET_READY: 4,
  STAGE_5_EXPORTED: 5,
}

function initialStepIndexForStage(stage: EstimationStage): number {
  switch (stage) {
    case 'STAGE_0_METADATA':
    case 'STAGE_1_UPLOAD':
      return 0
    case 'STAGE_2_EXTRACTED':
      return 2 // Jump straight into Stage 3 Civil Engineer Verification Gate
    case 'STAGE_3_VERIFIED':
    case 'STAGE_4_SHEET_READY':
      return 3
    case 'STAGE_5_EXPORTED':
      return 4
  }
}

type Stage1GateView = 'CAROUSEL_CONDITION' | 'CAROUSEL_BRANCH' | 'STAGE_1A_FORM' | 'STAGE_1B_UPLOAD'

export function ProjectWorkspaceShell({
  estimation,
  onBack,
  onEstimationUpdated,
}: ProjectWorkspaceShellProps) {
  const [selectedStepIndex, setSelectedStepIndex] = useState<number>(() =>
    initialStepIndexForStage(estimation.current_stage),
  )
  const [workspace, setWorkspace] = useState<EstimationWorkspace | null>(null)
  const [loadingWorkspace, setLoadingWorkspace] = useState(true)
  const [stampBusy, setStampBusy] = useState(false)
  const [stampCacheBuster, setStampCacheBuster] = useState<number>(() => Date.now())
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  // Guided Pre-Stage 1A Carousel & Site Parameters Gate state
  const [stage1View, setStage1View] = useState<Stage1GateView>('CAROUSEL_CONDITION')
  const [carouselDirection, setCarouselDirection] = useState<'forward' | 'backward'>('forward')
  const [selectedCondition, setSelectedCondition] = useState<ExtractionCondition | null>(null)
  const [selectedCondition1SubMode, setSelectedCondition1SubMode] =
    useState<Condition1SubMode | null>(null)
  const [siteParamsDraft, setSiteParamsDraft] = useState<SiteParametersDraft | null>(null)
  const [stage1SavedBanner, setStage1SavedBanner] = useState<string | null>(null)
  const hydratedEstimationIdRef = useRef<string | null>(null)

  const loadWorkspace = useCallback(async () => {
    setLoadingWorkspace(true)
    setErrorMessage(null)
    try {
      const data = await fetchWorkspace(estimation.id)
      setWorkspace(data)
      onEstimationUpdated(data.estimation)

      // Hydrate Stage 1 onboarding gate once per estimation so refreshes do not disrupt user edits
      if (hydratedEstimationIdRef.current !== data.estimation.id) {
        hydratedEstimationIdRef.current = data.estimation.id
        setSiteParamsDraft(null)
        setStage1SavedBanner(null)
        const savedParams = data.site_parameters
        const isExistingCondition2 =
          data.detected_mode === 'PILE_LAYOUT' ||
          data.estimation.drawing_mode === 'PILE_LAYOUT' ||
          data.pile_items.length > 0
        if (savedParams) {
          setSelectedCondition(savedParams.extraction_condition)
          setSelectedCondition1SubMode(
            savedParams.extraction_condition === 'CONDITION_1_DIRECT'
              ? normalizeCondition1SubMode(savedParams.condition1_sub_mode)
              : null,
          )
          setStage1View('STAGE_1B_UPLOAD')
        } else if (isExistingCondition2) {
          setSelectedCondition('CONDITION_2_PILE_CAP')
          setSelectedCondition1SubMode(null)
          setStage1View('STAGE_1B_UPLOAD')
        } else {
          setSelectedCondition(null)
          setSelectedCondition1SubMode(null)
          setCarouselDirection('forward')
          setStage1View('CAROUSEL_CONDITION')
        }
      }
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Unable to load estimation workspace.'))
    } finally {
      setLoadingWorkspace(false)
    }
  }, [estimation.id, onEstimationUpdated])

  useEffect(() => {
    void loadWorkspace()
  }, [loadWorkspace])

  const handleSelectCondition = useCallback(
    (condition: ExtractionCondition, advance = true) => {
      setSelectedCondition(condition)
      if (condition === 'CONDITION_1_DIRECT') {
        setSelectedCondition1SubMode((prev) => prev ?? DEFAULT_CONDITION1_SUB_MODE)
        if (advance) {
          setCarouselDirection('forward')
          setStage1View('CAROUSEL_BRANCH')
        }
      } else if (condition === 'CONDITION_2_PILE_CAP') {
        // Condition 2 bypasses sub-mode selection & Stage 1A -> straight to Stage 1B Drawing Upload
        setSelectedCondition1SubMode(null)
        if (advance) {
          setCarouselDirection('forward')
          setStage1View('STAGE_1B_UPLOAD')
        }
      } else {
        // Condition 3 remains UI Preview Only (clear any stale Condition 1 sub-mode)
        setSelectedCondition1SubMode(null)
        if (advance) {
          setCarouselDirection('forward')
          setStage1View('CAROUSEL_BRANCH')
        }
      }
    },
    [],
  )

  const handleCarouselStepChange = useCallback(
    (target: OnboardingCarouselStep, dir: 'forward' | 'backward') => {
      setCarouselDirection(dir)
      if (target === 'CONDITION') {
        setStage1View('CAROUSEL_CONDITION')
      } else if (target === 'BRANCH') {
        setStage1View('CAROUSEL_BRANCH')
      } else if (target === 'STAGE_1A') {
        setStage1View('STAGE_1A_FORM')
      }
    },
    [],
  )

  const handleOpenEditParameters = useCallback(() => {
    const saved = workspace?.site_parameters ?? null
    if (saved) {
      setSelectedCondition(saved.extraction_condition)
      setSelectedCondition1SubMode(
        saved.extraction_condition === 'CONDITION_1_DIRECT'
          ? normalizeCondition1SubMode(saved.condition1_sub_mode)
          : null,
      )
    }
    setSiteParamsDraft(null)
    setCarouselDirection('backward')
    setStage1View('STAGE_1A_FORM')
  }, [workspace?.site_parameters])

  const handleOpenChangeModeFromUpload = useCallback(() => {
    const saved = workspace?.site_parameters ?? null
    if (saved) {
      setSelectedCondition(saved.extraction_condition)
      setSelectedCondition1SubMode(
        saved.extraction_condition === 'CONDITION_1_DIRECT'
          ? normalizeCondition1SubMode(saved.condition1_sub_mode)
          : null,
      )
    }
    setCarouselDirection('backward')
    setStage1View('CAROUSEL_CONDITION')
  }, [workspace?.site_parameters])

  const handleCancelModeChangeToUpload = useCallback(() => {
    const saved = workspace?.site_parameters ?? null
    if (saved) {
      setSelectedCondition(saved.extraction_condition)
      setSelectedCondition1SubMode(
        saved.extraction_condition === 'CONDITION_1_DIRECT'
          ? normalizeCondition1SubMode(saved.condition1_sub_mode)
          : null,
      )
      setSiteParamsDraft(null)
      setStage1View('STAGE_1B_UPLOAD')
      return
    }
    if (
      workspace &&
      (workspace.detected_mode === 'PILE_LAYOUT' ||
        workspace.estimation.drawing_mode === 'PILE_LAYOUT' ||
        workspace.documents.structural_drawings.length > 0)
    ) {
      setSelectedCondition('CONDITION_2_PILE_CAP')
      setSelectedCondition1SubMode(null)
      setSiteParamsDraft(null)
      setStage1View('STAGE_1B_UPLOAD')
    }
  }, [workspace])

  const handleSiteParametersSaved = useCallback(
    (updatedWorkspace: EstimationWorkspace) => {
      setWorkspace(updatedWorkspace)
      onEstimationUpdated(updatedWorkspace.estimation)
      const saved = updatedWorkspace.site_parameters
      if (saved) {
        setSelectedCondition(saved.extraction_condition)
        setSelectedCondition1SubMode(
          saved.extraction_condition === 'CONDITION_1_DIRECT'
            ? normalizeCondition1SubMode(saved.condition1_sub_mode)
            : null,
        )
      }
      setSiteParamsDraft(null)
      setStage1SavedBanner(
        '✓ Site engineering parameters saved. Upload your Plot / Structural Drawing below.',
      )
      setStage1View('STAGE_1B_UPLOAD')
    },
    [onEstimationUpdated],
  )

  const activeEstimation = workspace?.estimation ?? estimation
  const currentRank = STAGE_RANK[activeEstimation.current_stage]
  const isApproved = workspace?.is_engineer_approved ?? false

  const rawStampUrl = resolveApiAssetUrl(activeEstimation.stamp_url)
  const activeStampUrl = rawStampUrl ? `${rawStampUrl}?v=${stampCacheBuster}` : null

  function handleDocumentsChanged(docs: DocumentListResponse) {
    setWorkspace((prev) =>
      prev
        ? {
            ...prev,
            documents: docs,
            plot_base_url: docs.plot_base_url,
            is_engineer_approved: false,
            approved_at: null,
          }
        : prev,
    )
    void loadWorkspace()
  }

  function handleExtractionComplete(updatedWorkspace: EstimationWorkspace) {
    setWorkspace(updatedWorkspace)
    onEstimationUpdated(updatedWorkspace.estimation)
    if (updatedWorkspace.detected_mode === 'PILE_LAYOUT') {
      setStatusMessage(
        `Condition 2 extraction completed (${updatedWorkspace.pile_items.length} pile/cap item(s), ${updatedWorkspace.zones.length} polygon(s)). Verify piles and defaults in Stage 3.`,
      )
    } else {
      setStatusMessage(
        `Extraction completed (${updatedWorkspace.levels.length} unique level(s), ${updatedWorkspace.zones.length} zone(s)). Review and confirm in Stage 3.`,
      )
    }
    setSelectedStepIndex(2) // Advance to Stage 3 Civil Engineer Verification Gate
  }

  function handleEngineerApproved(updatedWorkspace: EstimationWorkspace) {
    setWorkspace(updatedWorkspace)
    onEstimationUpdated(updatedWorkspace.estimation)
    setStatusMessage(
      `Civil Engineer Verification Gate locked (${updatedWorkspace.levels.length} approved level(s)). Stage 4 is now unlocked.`,
    )
    setSelectedStepIndex(3) // Advance to Stage 4
  }

  async function handleToggleStamp() {
    setStampBusy(true)
    setErrorMessage(null)
    setStatusMessage(null)
    try {
      const updated = await updateEstimation(activeEstimation.id, {
        sign_and_stamp_enabled: !activeEstimation.sign_and_stamp_enabled,
      })
      onEstimationUpdated(updated)
      setWorkspace((prev) => (prev ? { ...prev, estimation: updated } : prev))
      setStampCacheBuster(Date.now())
      setStatusMessage(
        updated.sign_and_stamp_enabled
          ? 'DWEX Sign & Stamp block enabled for layout sheets.'
          : 'DWEX Sign & Stamp block disabled.',
      )
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Unable to update stamp setting.'))
    } finally {
      setStampBusy(false)
    }
  }

  async function handleUseDefaultStamp() {
    setStampBusy(true)
    setErrorMessage(null)
    setStatusMessage(null)
    try {
      const updated = await updateEstimation(activeEstimation.id, {
        sign_and_stamp_enabled: true,
        use_default_stamp: true,
      })
      onEstimationUpdated(updated)
      setWorkspace((prev) => (prev ? { ...prev, estimation: updated } : prev))
      setStampCacheBuster(Date.now())
      setStatusMessage('Switched to built-in DWEX company seal & engineer signature.')
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Unable to switch to built-in DWEX seal.'))
    } finally {
      setStampBusy(false)
    }
  }

  async function handleCustomStampUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) {
      return
    }
    setStampBusy(true)
    setErrorMessage(null)
    setStatusMessage(null)
    try {
      const updated = await uploadEstimationStamp(activeEstimation.id, file)
      onEstimationUpdated(updated)
      setWorkspace((prev) => (prev ? { ...prev, estimation: updated } : prev))
      setStampCacheBuster(Date.now())
      setStatusMessage(`Custom stamp '${file.name}' uploaded and attached to this estimation.`)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Stamp upload failed.'))
    } finally {
      setStampBusy(false)
    }
  }

  const defaultEmptyDocs: DocumentListResponse = {
    estimation_id: activeEstimation.id,
    extraction_mode: activeEstimation.drawing_mode,
    soil_report: null,
    structural_drawings: [],
    plot_base_url: null,
  }

  const isFullWidthStage = (selectedStepIndex === 3 || selectedStepIndex === 4) && isApproved

  async function handleQuickDownloadPdf() {
    setErrorMessage(null)
    try {
      await downloadLandscapePdf(activeEstimation.id, activeEstimation.estimation_number)
      setStatusMessage('A3 Horizontal Landscape PDF downloaded and estimation marked COMPLETED.')
      await loadWorkspace()
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to download Landscape PDF.'))
    }
  }

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      {/* Locked Stage 0 Metadata Header */}
      <header className="border-b border-slate-200 bg-[#0f2952] text-white shadow-sm">
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-start gap-3">
              <button
                type="button"
                onClick={onBack}
                className="mt-0.5 inline-flex items-center gap-1.5 rounded-lg border border-white/20 bg-white/10 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-white/20"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Dashboard
              </button>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded bg-amber-400/20 px-2.5 py-0.5 font-mono text-xs font-bold text-amber-200 ring-1 ring-amber-300/40">
                    {activeEstimation.estimation_number}
                  </span>
                  <span className="inline-flex items-center gap-1 rounded bg-white/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-100 ring-1 ring-white/20">
                    {activeEstimation.workflow_status}
                  </span>
                  {isApproved && (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-400/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-200 ring-1 ring-emerald-300/40">
                      <CheckCircle2 className="h-3 w-3" />
                      Engineer Verified
                    </span>
                  )}
                </div>
                <h1 className="mt-1 text-lg font-semibold leading-snug tracking-tight text-white">
                  {activeEstimation.project_title}
                </h1>
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs text-sky-100">
              <Calendar className="h-4 w-4 text-sky-300" />
              <span className="font-mono">{activeEstimation.estimation_date}</span>
            </div>
          </div>

          {/* Compact Locked Metadata Strip */}
          <div className="mt-4 grid grid-cols-1 gap-2.5 rounded-lg border border-white/15 bg-white/5 p-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
            <div className="min-w-0">
              <p className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-sky-200/80">
                <Building2 className="h-3 w-3" />
                Client
              </p>
              <p
                className="mt-0.5 truncate font-medium text-white"
                title={activeEstimation.client_name}
              >
                {activeEstimation.client_name}
              </p>
            </div>
            <div className="min-w-0">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-sky-200/80">
                Consultant
              </p>
              <p
                className="mt-0.5 truncate font-medium text-white"
                title={activeEstimation.consultant}
              >
                {activeEstimation.consultant}
              </p>
            </div>
            <div className="min-w-0">
              <p className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-sky-200/80">
                <HardHat className="h-3 w-3" />
                Shoring Contractor
              </p>
              <p
                className="mt-0.5 truncate font-medium text-white"
                title={activeEstimation.shoring_contractor}
              >
                {activeEstimation.shoring_contractor}
              </p>
            </div>
            <div className="min-w-0">
              <p className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-sky-200/80">
                <Lock className="h-3 w-3 text-amber-300" />
                Sub-Contractor
              </p>
              <p
                className="mt-0.5 truncate font-medium text-sky-100"
                title={activeEstimation.sub_contractor}
              >
                {activeEstimation.sub_contractor}
              </p>
            </div>
          </div>
        </div>
      </header>

      {/* 5-Step Progress Stepper Bar */}
      <nav
        aria-label="Estimation Workflow Progress"
        className="border-b border-slate-200 bg-white shadow-2xs"
      >
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
          <ol className="grid grid-cols-1 gap-2 sm:grid-cols-5">
            {WORKFLOW_STEPS.map((step, index) => {
              const Icon = step.icon
              const isCompleted = currentRank >= step.stepNumber
              const isSelected = index === selectedStepIndex
              const isLockedGate = step.stepNumber >= 4 && !isApproved
              return (
                <li key={step.stageKey}>
                  <button
                    type="button"
                    onClick={() => setSelectedStepIndex(index)}
                    className={`flex w-full items-center gap-3 rounded-lg border px-3 py-2.5 text-left transition ${
                      isSelected
                        ? 'border-[#0f2952] bg-[#0f2952]/5 ring-1 ring-[#0f2952]'
                        : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    <div
                      className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs font-bold ${
                        isCompleted
                          ? 'bg-emerald-600 text-white'
                          : isSelected
                            ? 'bg-[#0f2952] text-white'
                            : 'bg-slate-100 text-slate-600'
                      }`}
                    >
                      {isCompleted ? <Check className="h-4 w-4" /> : step.stepNumber}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="truncate text-xs font-semibold text-slate-900">
                          {step.shortTitle}
                        </span>
                        {isLockedGate ? (
                          <Lock className="h-3.5 w-3.5 shrink-0 text-amber-500" />
                        ) : (
                          <Icon className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                        )}
                      </div>
                      <p className="truncate text-[11px] text-slate-500">{step.subtitle}</p>
                    </div>
                  </button>
                </li>
              )
            })}
          </ol>
        </div>
      </nav>

      {/* Workspace Body */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {errorMessage && (
          <div className="mb-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            {errorMessage}
          </div>
        )}
        {statusMessage && (
          <div className="mb-4 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
            {statusMessage}
          </div>
        )}

        {loadingWorkspace && !workspace ? (
          <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white p-6" />
        ) : (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Primary Stage Content (full 12 cols on Stage 4/5 approved; 9 cols on Stages 1–3) */}
            <div className={isFullWidthStage ? 'lg:col-span-12' : 'lg:col-span-9'}>
              {selectedStepIndex === 0 &&
                (stage1View === 'STAGE_1B_UPLOAD' &&
                (workspace?.site_parameters || selectedCondition === 'CONDITION_2_PILE_CAP') ? (
                  <UploadWorkspace
                    estimationId={activeEstimation.id}
                    siteParameters={workspace?.site_parameters ?? null}
                    activeCondition={
                      selectedCondition ??
                      workspace?.site_parameters?.extraction_condition ??
                      'CONDITION_1_DIRECT'
                    }
                    documents={workspace?.documents ?? defaultEmptyDocs}
                    plotCropBox={
                      workspace?.plot_crop_box ?? { x_min: 0, y_min: 0, x_max: 1, y_max: 1 }
                    }
                    hasRightSideNotes={workspace?.has_right_side_notes ?? false}
                    plotImageWidthPx={workspace?.plot_image_width_px ?? null}
                    plotImageHeightPx={workspace?.plot_image_height_px ?? null}
                    externalSuccessBanner={stage1SavedBanner}
                    onEditParameters={
                      workspace?.site_parameters ? handleOpenEditParameters : undefined
                    }
                    onChangeMode={handleOpenChangeModeFromUpload}
                    onDocumentsChanged={handleDocumentsChanged}
                    onWorkspaceUpdated={(updated) => {
                      setWorkspace(updated)
                      onEstimationUpdated(updated.estimation)
                    }}
                    onExtractionComplete={handleExtractionComplete}
                  />
                ) : (
                  <ExtractionModeCarousel
                    activeStep={
                      stage1View === 'CAROUSEL_BRANCH'
                        ? 'BRANCH'
                        : stage1View === 'STAGE_1A_FORM'
                          ? 'STAGE_1A'
                          : 'CONDITION'
                    }
                    direction={carouselDirection}
                    selectedCondition={selectedCondition}
                    selectedCondition1SubMode={selectedCondition1SubMode}
                    hasSavedSiteParameters={Boolean(
                      workspace?.site_parameters ||
                        workspace?.documents.structural_drawings.length,
                    )}
                    onSelectCondition={handleSelectCondition}
                    onSelectCondition1SubMode={setSelectedCondition1SubMode}
                    onStepChange={handleCarouselStepChange}
                    onCancelToUpload={
                      workspace?.site_parameters ||
                      workspace?.documents.structural_drawings.length
                        ? handleCancelModeChangeToUpload
                        : undefined
                    }
                    stage1AContent={
                      <SiteParametersForm
                        estimationId={activeEstimation.id}
                        initialParameters={workspace?.site_parameters ?? null}
                        selectedCondition={
                          selectedCondition ??
                          workspace?.site_parameters?.extraction_condition ??
                          'CONDITION_1_DIRECT'
                        }
                        selectedCondition1SubMode={selectedCondition1SubMode}
                        draft={siteParamsDraft}
                        onDraftChange={setSiteParamsDraft}
                        onChangeMode={() => handleCarouselStepChange('CONDITION', 'backward')}
                        onBackToCarousel={() =>
                          handleCarouselStepChange(
                            selectedCondition === 'CONDITION_1_DIRECT' ? 'BRANCH' : 'CONDITION',
                            'backward',
                          )
                        }
                        onSaved={handleSiteParametersSaved}
                      />
                    }
                  />
                ))}

              {selectedStepIndex === 1 && (
                <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="text-base font-semibold text-slate-900">
                    Stage 2 · Site Parameters &amp; 3-Condition Extraction Engine Summary
                  </h2>
                  <p className="mt-1 text-xs text-slate-500">
                    Extraction runs automatically from Stage 1 and hands off to the Stage 3 Civil
                    Engineer Verification Gate.
                  </p>

                  {workspace && workspace.levels.length > 0 ? (
                    <div className="mt-4 space-y-4">
                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                          <p className="text-[10px] font-bold uppercase text-slate-500">
                            Detected Condition
                          </p>
                          <p className="mt-1 font-mono text-xs font-bold text-[#0f2952]">
                            {workspace.detected_mode}
                          </p>
                          {workspace.site_parameters?.extraction_condition ===
                            'CONDITION_1_DIRECT' &&
                            workspace.site_parameters.condition1_sub_mode &&
                            workspace.site_parameters.condition1_sub_mode !==
                              'CONDITION_1_1_DIRECT_LABELS' && (
                              <p className="mt-0.5 text-[11px] font-medium text-slate-600">
                                {
                                  getCondition1SubModeMeta(
                                    workspace.site_parameters.condition1_sub_mode,
                                  ).label
                                }
                              </p>
                            )}
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                          <p className="text-[10px] font-bold uppercase text-slate-500">
                            Extracted Unique Levels
                          </p>
                          <p className="mt-1 font-mono text-lg font-bold text-slate-900">
                            {workspace.levels.length}
                          </p>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                          <p className="text-[10px] font-bold uppercase text-slate-500">
                            Detected Plot Zones
                          </p>
                          <p className="mt-1 font-mono text-lg font-bold text-slate-900">
                            {workspace.zones.length}
                          </p>
                        </div>
                      </div>
                      <p className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 font-mono text-xs text-slate-700">
                        {workspace.formula_summary}
                      </p>
                      <div className="flex flex-wrap gap-2.5">
                        <button
                          type="button"
                          onClick={() => setSelectedStepIndex(2)}
                          className="rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white hover:bg-[#163a72]"
                        >
                          Proceed to Stage 3 Engineer Gate →
                        </button>
                        <button
                          type="button"
                          onClick={() => setSelectedStepIndex(0)}
                          className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                        >
                          Back to Stage 1 Uploads
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="mt-4 rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center">
                      <p className="text-sm text-slate-600">
                        No extraction has been run yet for this project.
                      </p>
                      <button
                        type="button"
                        onClick={() => setSelectedStepIndex(0)}
                        className="mt-3 rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white hover:bg-[#163a72]"
                      >
                        Go to Stage 1 &amp; Run Extraction
                      </button>
                    </div>
                  )}
                </section>
              )}

              {selectedStepIndex === 2 && workspace && (
                <EngineerReviewPage
                  workspace={workspace}
                  onWorkspaceUpdated={(updated) => {
                    setWorkspace(updated)
                    onEstimationUpdated(updated.estimation)
                  }}
                  onApproved={handleEngineerApproved}
                  onGoBackToUpload={() => setSelectedStepIndex(0)}
                />
              )}

              {(selectedStepIndex === 3 || selectedStepIndex === 4) && (
                !isApproved || !workspace ? (
                  <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="rounded-xl border border-amber-300 bg-amber-50 p-6 text-center">
                      <Lock className="mx-auto h-8 w-8 text-amber-700" />
                      <h2 className="mt-3 text-base font-bold text-amber-950">
                        Stage {selectedStepIndex + 1} Locked by Civil Engineer Verification Gate
                      </h2>
                      <p className="mx-auto mt-1.5 max-w-lg text-xs text-amber-900">
                        Per DWEX QA protocol, Horizontal Landscape Sheet rendering (Stage 4) and
                        PDF/BOQ exports (Stage 5) cannot run until a Civil Engineer verifies and
                        confirms all extracted excavation levels and GWT in Stage 3.
                      </p>
                      <button
                        type="button"
                        onClick={() => setSelectedStepIndex(2)}
                        className="mt-4 rounded-lg bg-[#0f2952] px-4 py-2 text-xs font-semibold text-white hover:bg-[#163a72]"
                      >
                        Open Stage 3 Engineer Verification Gate →
                      </button>
                    </div>
                  </section>
                ) : selectedStepIndex === 3 ? (
                  <HorizontalSheetView
                    workspace={workspace}
                    onWorkspaceUpdated={(updated) => {
                      setWorkspace(updated)
                      onEstimationUpdated(updated.estimation)
                    }}
                    onProceedToExport={() => setSelectedStepIndex(4)}
                    onQuickDownloadPdf={() => void handleQuickDownloadPdf()}
                  />
                ) : (
                  <ExportSummaryPage
                    workspace={workspace}
                    onExportCompleted={() => void loadWorkspace()}
                    onBackToSheet={() => setSelectedStepIndex(3)}
                  />
                )
              )}
            </div>

            {/* Right 3 columns: Live DWEX Title Block & Stamp Reference (hidden when Stage 4/5 is full width) */}
            {!isFullWidthStage && (
            <aside className="h-fit rounded-xl border border-slate-300 bg-white shadow-2xs lg:col-span-3">
              <div className="border-b border-slate-300 bg-slate-900 px-3.5 py-2.5 text-center">
                <p className="text-[11px] font-bold tracking-widest text-white uppercase">
                  DWEX Title Block
                </p>
                <p className="text-[10px] text-slate-300">22% Right Strip Preview</p>
              </div>

              <div className="divide-y divide-slate-200 text-xs">
                <div className="px-3.5 py-2">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Client
                  </p>
                  <p className="mt-0.5 font-semibold text-slate-900">
                    {activeEstimation.client_name}
                  </p>
                </div>
                <div className="px-3.5 py-2">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Consultant
                  </p>
                  <p className="mt-0.5 font-medium text-slate-800">{activeEstimation.consultant}</p>
                </div>
                <div className="px-3.5 py-2">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Shoring Contractor
                  </p>
                  <p className="mt-0.5 font-medium text-slate-800">
                    {activeEstimation.shoring_contractor}
                  </p>
                </div>
                <div className="bg-slate-50 px-3.5 py-2">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Sub-Contractor
                  </p>
                  <p className="mt-0.5 text-[11px] font-semibold text-[#0f2952]">
                    {activeEstimation.sub_contractor}
                  </p>
                </div>

                {/* Sign & Stamp Box */}
                <div className="px-3.5 py-2.5">
                  <div className="flex items-center justify-between">
                    <p className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                      <Stamp className="h-3 w-3" />
                      Sign &amp; Stamp
                    </p>
                    <button
                      type="button"
                      disabled={stampBusy}
                      onClick={handleToggleStamp}
                      className="text-[11px] font-semibold text-[#0f2952] hover:underline disabled:opacity-50"
                    >
                      {activeEstimation.sign_and_stamp_enabled ? 'Disable' : 'Enable'}
                    </button>
                  </div>

                  {activeEstimation.sign_and_stamp_enabled && activeStampUrl ? (
                    <div className="mt-2 space-y-2">
                      <div className="flex h-20 items-center justify-center rounded border border-slate-200 bg-slate-50 p-1.5">
                        <img
                          src={activeStampUrl}
                          alt="DWEX Sign and Stamp"
                          className="max-h-full max-w-full object-contain"
                        />
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <label className="inline-flex cursor-pointer items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[10px] font-medium text-slate-700 hover:bg-slate-50">
                          <Upload className="h-3 w-3" />
                          Custom PNG
                          <input
                            type="file"
                            accept="image/png,image/jpeg"
                            disabled={stampBusy}
                            onChange={handleCustomStampUpload}
                            className="sr-only"
                          />
                        </label>
                        {!activeEstimation.use_default_stamp && (
                          <button
                            type="button"
                            disabled={stampBusy}
                            onClick={handleUseDefaultStamp}
                            className="text-[10px] font-medium text-slate-600 hover:text-[#0f2952] hover:underline"
                          >
                            Use DWEX Seal
                          </button>
                        )}
                      </div>
                    </div>
                  ) : (
                    <p className="mt-2 rounded border border-dashed border-slate-200 bg-slate-50 py-3 text-center text-[11px] text-slate-400">
                      Stamp disabled
                    </p>
                  )}
                </div>

                {/* Bottom Row */}
                <div className="grid grid-cols-2 divide-x divide-slate-200 bg-slate-50">
                  <div className="px-3 py-2">
                    <p className="text-[9px] font-bold uppercase tracking-wider text-slate-500">
                      Est. No.
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] font-bold text-slate-900">
                      {activeEstimation.estimation_number}
                    </p>
                  </div>
                  <div className="px-3 py-2">
                    <p className="text-[9px] font-bold uppercase tracking-wider text-slate-500">
                      Date
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900">
                      {activeEstimation.estimation_date}
                    </p>
                  </div>
                </div>
              </div>
            </aside>
            )}
          </div>
        )}
      </main>
    </div>
  )
}
