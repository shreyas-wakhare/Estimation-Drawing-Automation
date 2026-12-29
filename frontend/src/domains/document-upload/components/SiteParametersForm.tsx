import { useEffect, useMemo, useState } from 'react'
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Compass,
  Droplets,
  Layers,
  Repeat2,
  Ruler,
  SlidersHorizontal,
} from 'lucide-react'
import { extractApiErrorMessage } from '../../../shared/apiClient'
import {
  CONDITION1_SUB_MODE_OPTIONS,
  DEFAULT_CONDITION1_SUB_MODE,
  getCondition1SubModeMeta,
  type Condition1SubMode,
  type EstimationWorkspace,
  type ExtractionCondition,
  type SiteDatumMode,
  type SiteParametersConfig,
  type SiteParametersRequest,
} from '../../../shared/types/estimation'
import { parseFiniteNumber } from '../../engineer-review/components/LevelsReviewTable'
import { saveSiteParameters } from '../api'

export interface SiteParametersDraft {
  datumMode: SiteDatumMode
  datumLabel: string
  datumOffsetText: string
  gwtText: string
  eglText: string
  areaMode: 'DIMENSIONS' | 'TOTAL_AREA'
  lengthText: string
  widthText: string
  areaText: string
  pileCapDepthText: string
  pccThicknessText: string
}

interface SiteParametersFormProps {
  estimationId: string
  initialParameters: SiteParametersConfig | null
  selectedCondition?: ExtractionCondition
  selectedCondition1SubMode?: Condition1SubMode | null
  draft?: SiteParametersDraft | null
  onDraftChange?: (draft: SiteParametersDraft) => void
  onChangeMode?: () => void
  onBackToCarousel?: () => void
  onSaved: (workspace: EstimationWorkspace) => void
  onCancel?: () => void
}

type AreaInputMode = 'DIMENSIONS' | 'TOTAL_AREA'

interface ConditionCardSpec {
  value: ExtractionCondition
  title: string
  badge: string
  formula: string
}

const CONDITION_CARDS: ConditionCardSpec[] = [
  {
    value: 'CONDITION_1_DIRECT',
    title: 'Condition 1: Direct Excavation Levels',
    badge: 'Plot Plan',
    formula: 'Reads direct excavation callouts (-0.97, -5.50, EL., BOT. OF EXC., FFL) on the plot.',
  },
  {
    value: 'CONDITION_2_PILE_CAP',
    title: 'Condition 2: Pile Layout',
    badge: 'COL − Cap − PCC',
    formula: 'Excavation Level = Cut-Off Level (COL) − Pile Cap Depth − PCC Thickness.',
  },
  {
    value: 'CONDITION_3_FOUNDATION_BOF',
    title: 'Condition 3: Foundation Layout',
    badge: 'BOF − PCC',
    formula: 'Excavation Level = Bottom of Foundation (BOF) − PCC Thickness.',
  },
]

function formatBlurDecimal(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) {
    return ''
  }
  const parsed = parseFiniteNumber(trimmed)
  return parsed !== null ? parsed.toFixed(2) : raw
}

export function SiteParametersForm({
  estimationId,
  initialParameters,
  selectedCondition,
  selectedCondition1SubMode,
  draft,
  onDraftChange,
  onChangeMode,
  onBackToCarousel,
  onSaved,
  onCancel,
}: SiteParametersFormProps) {
  const isModeControlledByCarousel = selectedCondition !== undefined

  const [datumMode, setDatumMode] = useState<SiteDatumMode>(
    draft?.datumMode ?? initialParameters?.datum_mode ?? 'DMD_DIRECT',
  )
  const [datumLabel, setDatumLabel] = useState<string>(
    draft?.datumLabel ?? initialParameters?.datum_label ?? 'Gate Level',
  )
  const [datumOffsetText, setDatumOffsetText] = useState<string>(
    draft?.datumOffsetText ??
      (initialParameters?.datum_mode === 'LOCAL_OFFSET' ? initialParameters.datum_offset_m : ''),
  )
  const [gwtText, setGwtText] = useState<string>(draft?.gwtText ?? initialParameters?.gwt_dmd ?? '')
  const [eglText, setEglText] = useState<string>(draft?.eglText ?? initialParameters?.egl_dmd ?? '')

  const [areaMode, setAreaMode] = useState<AreaInputMode>(() => {
    if (draft?.areaMode) {
      return draft.areaMode
    }
    if (
      initialParameters?.plot_area_sqm &&
      (!initialParameters.plot_length_m || !initialParameters.plot_width_m)
    ) {
      return 'TOTAL_AREA'
    }
    return 'DIMENSIONS'
  })
  const [lengthText, setLengthText] = useState<string>(
    draft?.lengthText ?? initialParameters?.plot_length_m ?? '',
  )
  const [widthText, setWidthText] = useState<string>(
    draft?.widthText ?? initialParameters?.plot_width_m ?? '',
  )
  const [areaText, setAreaText] = useState<string>(
    draft?.areaText ?? initialParameters?.plot_area_sqm ?? '',
  )

  const [localCondition, setLocalCondition] = useState<ExtractionCondition>(
    selectedCondition ?? initialParameters?.extraction_condition ?? 'CONDITION_1_DIRECT',
  )
  const [localCondition1SubMode, setLocalCondition1SubMode] = useState<Condition1SubMode>(
    selectedCondition1SubMode ??
      initialParameters?.condition1_sub_mode ??
      DEFAULT_CONDITION1_SUB_MODE,
  )
  const [pileCapDepthText, setPileCapDepthText] = useState<string>(
    draft?.pileCapDepthText ?? initialParameters?.default_pile_cap_depth_m ?? '',
  )
  const [pccThicknessText, setPccThicknessText] = useState<string>(
    draft?.pccThicknessText ?? initialParameters?.default_pcc_thickness_m ?? '0.10',
  )

  const condition: ExtractionCondition = selectedCondition ?? localCondition
  const condition1SubMode: Condition1SubMode =
    condition === 'CONDITION_1_DIRECT'
      ? (selectedCondition1SubMode ?? localCondition1SubMode)
      : DEFAULT_CONDITION1_SUB_MODE

  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})
  const [formError, setFormError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    if (!onDraftChange) {
      return
    }
    onDraftChange({
      datumMode,
      datumLabel,
      datumOffsetText,
      gwtText,
      eglText,
      areaMode,
      lengthText,
      widthText,
      areaText,
      pileCapDepthText,
      pccThicknessText,
    })
  }, [
    onDraftChange,
    datumMode,
    datumLabel,
    datumOffsetText,
    gwtText,
    eglText,
    areaMode,
    lengthText,
    widthText,
    areaText,
    pileCapDepthText,
    pccThicknessText,
  ])

  const activeConditionCard =
    CONDITION_CARDS.find((card) => card.value === condition) ?? CONDITION_CARDS[0]
  const activeCondition1Meta = getCondition1SubModeMeta(condition1SubMode)

  const computedAreaPreview = useMemo(() => {
    if (areaMode !== 'DIMENSIONS') {
      return null
    }
    const l = parseFiniteNumber(lengthText)
    const w = parseFiniteNumber(widthText)
    if (l !== null && w !== null && l > 0 && w > 0) {
      return (l * w).toFixed(2)
    }
    return null
  }, [areaMode, lengthText, widthText])

  function clearError(key: string) {
    setFieldErrors((prev) => {
      if (!(key in prev)) {
        return prev
      }
      const next = { ...prev }
      delete next[key]
      return next
    })
  }

  async function handleSubmit() {
    setFormError(null)
    const errors: Record<string, string> = {}

    // 1. Validate Datum Offset
    let finalOffset = '0.00'
    if (datumMode === 'LOCAL_OFFSET') {
      const parsedOffset = parseFiniteNumber(datumOffsetText)
      if (parsedOffset === null) {
        errors.datumOffset = 'Enter a numeric offset in M DMD (e.g., 4.53).'
      } else {
        finalOffset = parsedOffset.toFixed(2)
      }
    }

    // 2. Validate Required Natural Water Level (GWT)
    const parsedGwt = parseFiniteNumber(gwtText)
    if (parsedGwt === null) {
      errors.gwt = 'Natural Water Level (GWT in M DMD) is required (e.g., 2.00 or -0.50).'
    }

    // 3. Validate Optional EGL
    const trimmedEgl = eglText.trim()
    const parsedEgl = trimmedEgl ? parseFiniteNumber(trimmedEgl) : null
    if (trimmedEgl && parsedEgl === null) {
      errors.egl = 'Enter a valid numeric EGL or leave blank.'
    }

    // 4. Validate Optional Plot Dimensions / Area
    let finalLength: string | null = null
    let finalWidth: string | null = null
    let finalArea: string | null = null

    if (areaMode === 'DIMENSIONS') {
      const hasL = lengthText.trim().length > 0
      const hasW = widthText.trim().length > 0
      if (hasL || hasW) {
        const parsedL = parseFiniteNumber(lengthText)
        const parsedW = parseFiniteNumber(widthText)
        if (parsedL === null || parsedL <= 0) {
          errors.plotLength = 'Enter a positive plot length (m).'
        }
        if (parsedW === null || parsedW <= 0) {
          errors.plotWidth = 'Enter a positive plot width (m).'
        }
        if (parsedL !== null && parsedL > 0 && parsedW !== null && parsedW > 0) {
          finalLength = parsedL.toFixed(2)
          finalWidth = parsedW.toFixed(2)
          finalArea = (parsedL * parsedW).toFixed(2)
        }
      }
    } else if (areaText.trim().length > 0) {
      const parsedArea = parseFiniteNumber(areaText)
      if (parsedArea === null || parsedArea <= 0) {
        errors.plotArea = 'Enter a positive total plot area (m²).'
      } else {
        finalArea = parsedArea.toFixed(2)
      }
    }

    // 5. Validate Condition 2 / Condition 3 Depth Inputs
    let finalPileCapDepth: string | null = null
    let finalPcc = '0.10'

    if (condition === 'CONDITION_2_PILE_CAP') {
      if (pileCapDepthText.trim().length > 0) {
        const parsedCap = parseFiniteNumber(pileCapDepthText)
        if (parsedCap === null || parsedCap <= 0) {
          errors.pileCapDepth = 'Enter a positive Pile Cap Depth (m), e.g., 1.50.'
        } else {
          finalPileCapDepth = parsedCap.toFixed(2)
        }
      }
      const parsedPcc = parseFiniteNumber(pccThicknessText)
      if (parsedPcc === null || parsedPcc < 0) {
        errors.pccThickness = 'Enter a valid PCC thickness (m), e.g., 0.10.'
      } else {
        finalPcc = parsedPcc.toFixed(2)
      }
    } else if (condition === 'CONDITION_3_FOUNDATION_BOF') {
      const parsedPcc = parseFiniteNumber(pccThicknessText)
      if (parsedPcc === null || parsedPcc < 0) {
        errors.pccThickness = 'Enter a valid PCC thickness (m), e.g., 0.10.'
      } else {
        finalPcc = parsedPcc.toFixed(2)
      }
    }

    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors)
      setFormError('Please correct the highlighted engineering parameter fields before continuing.')
      return
    }

    setFieldErrors({})
    setSubmitting(true)
    try {
      const payload: SiteParametersRequest = {
        datum_mode: datumMode,
        datum_offset_m: finalOffset,
        datum_label: datumMode === 'LOCAL_OFFSET' ? datumLabel.trim() || 'Gate Level' : null,
        gwt_dmd: parsedGwt!.toFixed(2),
        egl_dmd: parsedEgl !== null ? parsedEgl.toFixed(2) : null,
        plot_length_m: finalLength,
        plot_width_m: finalWidth,
        plot_area_sqm: finalArea,
        extraction_condition: condition,
        condition1_sub_mode:
          condition === 'CONDITION_1_DIRECT' ? condition1SubMode : DEFAULT_CONDITION1_SUB_MODE,
        default_pile_cap_depth_m: finalPileCapDepth,
        default_pcc_thickness_m: finalPcc,
      }
      const updatedWorkspace = await saveSiteParameters(estimationId, payload)
      onSaved(updatedWorkspace)
    } catch (error) {
      setFormError(extractApiErrorMessage(error, 'Failed to save site parameters.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="space-y-5">
      {/* Stage 1A Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#0f2952]/20 bg-[#0f2952] px-5 py-4 text-white shadow-xs">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-white/15 text-amber-300">
            <SlidersHorizontal className="h-5 w-5" />
          </div>
          <div>
            <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-amber-300">
              Stage 1A · Pre-Upload Engineering Gate
            </p>
            <h2 className="text-sm font-semibold text-white">
              Site Datum, Groundwater Table &amp; Drawing Extraction Parameters
            </h2>
          </div>
        </div>
        {onCancel && (
          <button
            type="button"
            disabled={submitting}
            onClick={onCancel}
            className="rounded-lg border border-white/25 bg-white/10 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-white/20"
          >
            Back to Plot Upload
          </button>
        )}
      </div>

      {formError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-xs text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <p className="font-medium">{formError}</p>
        </div>
      )}

      {/* Compact Locked Extraction Mode Summary Header (when launched via Guided Carousel) */}
      {isModeControlledByCarousel && (
        <section
          aria-label="Selected Extraction Mode Summary"
          className="rounded-xl border border-sky-200 bg-sky-50/70 px-5 py-3.5 shadow-2xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0f2952] text-sky-200">
                <Layers className="h-4 w-4" />
              </div>
              <div>
                <p className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#0f2952]">
                  Selected Extraction Mode
                </p>
                <div className="mt-0.5 flex flex-wrap items-center gap-2">
                  <span className="text-xs font-bold text-slate-900">
                    {activeConditionCard.title}
                  </span>
                  {condition === 'CONDITION_1_DIRECT' ? (
                    <span
                      className={`rounded px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        activeCondition1Meta.code === '1.2'
                          ? 'bg-teal-100 text-teal-800 ring-1 ring-teal-200'
                          : 'bg-white text-[#0f2952] ring-1 ring-slate-300'
                      }`}
                    >
                      Sub-Mode: {activeCondition1Meta.label}
                    </span>
                  ) : (
                    <span className="rounded bg-white px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-700 ring-1 ring-slate-300">
                      {activeConditionCard.badge}
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {onBackToCarousel && (
                <button
                  type="button"
                  disabled={submitting}
                  onClick={onBackToCarousel}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  Back
                </button>
              )}
              {onChangeMode && (
                <button
                  type="button"
                  disabled={submitting}
                  onClick={onChangeMode}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#0f2952]/30 bg-white px-3 py-1.5 text-xs font-semibold text-[#0f2952] transition hover:bg-[#0f2952]/[0.05] disabled:opacity-50"
                >
                  <Repeat2 className="h-3.5 w-3.5" />
                  Change Mode
                </button>
              )}
            </div>
          </div>
        </section>
      )}

      {/* 1. Reference Datum & Offset */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-[#0f2952]" />
          <h3 className="text-sm font-semibold text-slate-900">
            1. Reference Datum &amp; Conversion Offset
          </h3>
        </div>
        <p className="mt-1 text-xs text-slate-500">
          Specify whether drawing levels are already referenced to Dubai Municipality Datum (DMD) or
          require a fixed local Gate Level / FFL conversion offset.
        </p>

        <div className="mt-3.5 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label
            className={`flex cursor-pointer items-start gap-3 rounded-lg border p-3.5 transition ${
              datumMode === 'DMD_DIRECT'
                ? 'border-[#0f2952] bg-[#0f2952]/[0.04] ring-1 ring-[#0f2952]'
                : 'border-slate-200 bg-white hover:border-slate-300'
            }`}
          >
            <input
              type="radio"
              name="site_datum_mode"
              checked={datumMode === 'DMD_DIRECT'}
              disabled={submitting}
              onChange={() => {
                setDatumMode('DMD_DIRECT')
                clearError('datumOffset')
              }}
              className="mt-1 h-4 w-4 accent-[#0f2952]"
            />
            <div>
              <p className="text-xs font-semibold text-slate-900">Already in DMD (±0.00 m)</p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Extracted callouts are used directly as M DMD without adding an offset.
              </p>
            </div>
          </label>

          <label
            className={`flex cursor-pointer items-start gap-3 rounded-lg border p-3.5 transition ${
              datumMode === 'LOCAL_OFFSET'
                ? 'border-[#0f2952] bg-[#0f2952]/[0.04] ring-1 ring-[#0f2952]'
                : 'border-slate-200 bg-white hover:border-slate-300'
            }`}
          >
            <input
              type="radio"
              name="site_datum_mode"
              checked={datumMode === 'LOCAL_OFFSET'}
              disabled={submitting}
              onChange={() => setDatumMode('LOCAL_OFFSET')}
              className="mt-1 h-4 w-4 accent-[#0f2952]"
            />
            <div>
              <p className="text-xs font-semibold text-slate-900">
                Local Gate Level / FFL ±0.00 = Offset M DMD
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Applies exact <code className="font-mono">DMD = Local + Offset</code> (e.g.,{' '}
                <code className="font-mono">-5.50 + 4.53 = -0.97 M DMD</code>).
              </p>
            </div>
          </label>
        </div>

        {datumMode === 'LOCAL_OFFSET' && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-lg border border-sky-200 bg-sky-50/60 p-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="datum-label-input"
                className="block text-[11px] font-bold uppercase tracking-wider text-slate-600"
              >
                Local Benchmark Name
              </label>
              <input
                id="datum-label-input"
                type="text"
                value={datumLabel}
                disabled={submitting}
                onChange={(e) => setDatumLabel(e.target.value)}
                placeholder="e.g., Gate Level or FFL"
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
              />
            </div>
            <div>
              <label
                htmlFor="datum-offset-input"
                className="block text-[11px] font-bold uppercase tracking-wider text-slate-600"
              >
                ±0.00 Offset Value (M DMD) <span className="text-red-600">*</span>
              </label>
              <div className="relative mt-1.5">
                <input
                  id="datum-offset-input"
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  spellCheck={false}
                  value={datumOffsetText}
                  disabled={submitting}
                  onChange={(e) => {
                    setDatumOffsetText(e.target.value)
                    clearError('datumOffset')
                  }}
                  onBlur={() => setDatumOffsetText((v) => formatBlurDecimal(v))}
                  placeholder="e.g., +4.53"
                  className={`w-full rounded-lg border bg-white px-3 py-2 pr-16 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                    fieldErrors.datumOffset
                      ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                      : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                  }`}
                />
                <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center font-mono text-[11px] font-semibold text-slate-400">
                  M DMD
                </span>
              </div>
              {fieldErrors.datumOffset && (
                <p className="mt-1 text-[11px] font-medium text-red-600">
                  {fieldErrors.datumOffset}
                </p>
              )}
            </div>
          </div>
        )}
      </section>

      {/* 2. Geotechnical Levels (GWT & EGL — No Dry Working Margin) */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex items-center gap-2">
          <Droplets className="h-4 w-4 text-[#0f2952]" />
          <h3 className="text-sm font-semibold text-slate-900">
            2. Site Groundwater &amp; Ground Levels (DMD)
          </h3>
        </div>
        <p className="mt-1 text-xs text-slate-500">
          Enter the known Groundwater Table directly from the geotechnical report — no need to
          upload bulky Soil Report PDFs.
        </p>

        <div className="mt-3.5 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label
              htmlFor="site-gwt-input"
              className="block text-[11px] font-bold uppercase tracking-wider text-slate-700"
            >
              Natural Water Level — GWT (M DMD) <span className="text-red-600">*</span>
            </label>
            <div className="relative mt-1.5">
              <input
                id="site-gwt-input"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={gwtText}
                disabled={submitting}
                onChange={(e) => {
                  setGwtText(e.target.value)
                  clearError('gwt')
                }}
                onBlur={() => setGwtText((v) => formatBlurDecimal(v))}
                placeholder="e.g., +2.00 or -0.50"
                className={`w-full rounded-lg border bg-white px-3 py-2 pr-16 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                  fieldErrors.gwt
                    ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                    : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                }`}
              />
              <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center font-mono text-[11px] font-semibold text-slate-400">
                M DMD
              </span>
            </div>
            {fieldErrors.gwt && (
              <p className="mt-1 text-[11px] font-medium text-red-600">{fieldErrors.gwt}</p>
            )}
          </div>

          <div>
            <label
              htmlFor="site-egl-input"
              className="block text-[11px] font-bold uppercase tracking-wider text-slate-700"
            >
              Existing Ground Level — EGL (M DMD){' '}
              <span className="font-normal text-slate-400">(Optional)</span>
            </label>
            <div className="relative mt-1.5">
              <input
                id="site-egl-input"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={eglText}
                disabled={submitting}
                onChange={(e) => {
                  setEglText(e.target.value)
                  clearError('egl')
                }}
                onBlur={() => setEglText((v) => formatBlurDecimal(v))}
                placeholder="e.g., +4.20"
                className={`w-full rounded-lg border bg-white px-3 py-2 pr-16 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                  fieldErrors.egl
                    ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                    : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                }`}
              />
              <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center font-mono text-[11px] font-semibold text-slate-400">
                M DMD
              </span>
            </div>
            {fieldErrors.egl && (
              <p className="mt-1 text-[11px] font-medium text-red-600">{fieldErrors.egl}</p>
            )}
          </div>
        </div>
      </section>

      {/* 3. Plot Dimensions / Total Plot Area */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Ruler className="h-4 w-4 text-[#0f2952]" />
            <h3 className="text-sm font-semibold text-slate-900">
              3. Plot Dimensions / Total Area{' '}
              <span className="text-xs font-normal text-slate-400">(Recommended for BOQ m²)</span>
            </h3>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px] font-semibold">
            <button
              type="button"
              disabled={submitting}
              onClick={() => setAreaMode('DIMENSIONS')}
              className={`rounded-md px-2.5 py-1 transition ${
                areaMode === 'DIMENSIONS'
                  ? 'bg-white text-[#0f2952] shadow-2xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Length × Width (m)
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => setAreaMode('TOTAL_AREA')}
              className={`rounded-md px-2.5 py-1 transition ${
                areaMode === 'TOTAL_AREA'
                  ? 'bg-white text-[#0f2952] shadow-2xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Total Plot Area (m²)
            </button>
          </div>
        </div>
        <p className="mt-1 text-xs text-slate-500">
          Calibrates detected and custom-painted excavation polygons to real-world m² and linear
          meter perimeter quantities.
        </p>

        {areaMode === 'DIMENSIONS' ? (
          <div className="mt-3.5 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label
                htmlFor="plot-length-input"
                className="block text-[11px] font-bold uppercase tracking-wider text-slate-600"
              >
                Plot Length (m)
              </label>
              <input
                id="plot-length-input"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={lengthText}
                disabled={submitting}
                onChange={(e) => {
                  setLengthText(e.target.value)
                  clearError('plotLength')
                }}
                onBlur={() => setLengthText((v) => formatBlurDecimal(v))}
                placeholder="e.g., 50.00"
                className={`mt-1.5 w-full rounded-lg border bg-white px-3 py-2 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                  fieldErrors.plotLength
                    ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                    : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                }`}
              />
              {fieldErrors.plotLength && (
                <p className="mt-1 text-[11px] font-medium text-red-600">
                  {fieldErrors.plotLength}
                </p>
              )}
            </div>
            <div>
              <label
                htmlFor="plot-width-input"
                className="block text-[11px] font-bold uppercase tracking-wider text-slate-600"
              >
                Plot Width (m)
              </label>
              <input
                id="plot-width-input"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={widthText}
                disabled={submitting}
                onChange={(e) => {
                  setWidthText(e.target.value)
                  clearError('plotWidth')
                }}
                onBlur={() => setWidthText((v) => formatBlurDecimal(v))}
                placeholder="e.g., 40.00"
                className={`mt-1.5 w-full rounded-lg border bg-white px-3 py-2 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                  fieldErrors.plotWidth
                    ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                    : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                }`}
              />
              {fieldErrors.plotWidth && (
                <p className="mt-1 text-[11px] font-medium text-red-600">{fieldErrors.plotWidth}</p>
              )}
            </div>
            <div className="flex flex-col justify-end">
              <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2">
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                  Calculated Total Area
                </p>
                <p className="mt-0.5 font-mono text-sm font-bold text-[#0f2952]">
                  {computedAreaPreview ? `${computedAreaPreview} m²` : '—'}
                </p>
              </div>
            </div>
          </div>
        ) : (
          <div className="mt-3.5 max-w-sm">
            <label
              htmlFor="plot-area-input"
              className="block text-[11px] font-bold uppercase tracking-wider text-slate-600"
            >
              Total Plot Area (m²)
            </label>
            <div className="relative mt-1.5">
              <input
                id="plot-area-input"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={areaText}
                disabled={submitting}
                onChange={(e) => {
                  setAreaText(e.target.value)
                  clearError('plotArea')
                }}
                onBlur={() => setAreaText((v) => formatBlurDecimal(v))}
                placeholder="e.g., 2000.00"
                className={`w-full rounded-lg border bg-white px-3 py-2 pr-12 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                  fieldErrors.plotArea
                    ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                    : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                }`}
              />
              <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center font-mono text-[11px] font-semibold text-slate-400">
                m²
              </span>
            </div>
            {fieldErrors.plotArea && (
              <p className="mt-1 text-[11px] font-medium text-red-600">{fieldErrors.plotArea}</p>
            )}
          </div>
        )}
      </section>

      {/* 4. Drawing Extraction Mode (full selector in standalone mode; Condition 2/3 depth inputs only when mode is locked via Carousel) */}
      {(!isModeControlledByCarousel ||
        condition === 'CONDITION_2_PILE_CAP' ||
        condition === 'CONDITION_3_FOUNDATION_BOF') && (
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#0f2952]" />
          <h3 className="text-sm font-semibold text-slate-900">
            {isModeControlledByCarousel
              ? '4. Condition Depth & Blinding Parameters'
              : '4. Drawing Extraction Mode (3-Condition Engine)'}
          </h3>
        </div>

        {!isModeControlledByCarousel && (
        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
          {CONDITION_CARDS.map((card) => {
            const isSelected = condition === card.value
            return (
              <label
                key={card.value}
                className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-3.5 transition ${
                  isSelected
                    ? 'border-[#0f2952] bg-[#0f2952]/[0.04] ring-1 ring-[#0f2952]'
                    : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <input
                  type="radio"
                  name="site_extraction_condition"
                  checked={isSelected}
                  disabled={submitting}
                  onChange={() => {
                    setLocalCondition(card.value)
                    clearError('pileCapDepth')
                    clearError('pccThickness')
                  }}
                  className="mt-1 h-4 w-4 accent-[#0f2952]"
                />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-xs font-semibold text-slate-900">{card.title}</span>
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-600">
                      {card.badge}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{card.formula}</p>
                </div>
              </label>
            )
          })}
        </div>
        )}

        {/* Dynamic Sub-Mode Selector for Condition 1 (standalone fallback only) */}
        {!isModeControlledByCarousel && condition === 'CONDITION_1_DIRECT' && (
          <fieldset
            disabled={submitting}
            className="mt-4 rounded-lg border border-sky-200 bg-sky-50/60 p-4"
          >
            <legend className="px-1 text-[11px] font-bold uppercase tracking-wider text-[#0f2952]">
              Condition 1 Recognition Sub-Mode
            </legend>
            <p className="text-[11px] text-slate-600">
              Choose how excavation levels are recognized on the plot drawing. Downstream
              verification, color-mapped sheet rendering, and exports remain identical.
            </p>
            <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
              {CONDITION1_SUB_MODE_OPTIONS.map((option) => {
                const isSelected = condition1SubMode === option.value
                return (
                  <label
                    key={option.value}
                    className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-3 transition ${
                      isSelected
                        ? 'border-[#0f2952] bg-white ring-1 ring-[#0f2952] shadow-2xs'
                        : 'border-slate-200 bg-white/80 hover:border-slate-300'
                    }`}
                  >
                    <input
                      type="radio"
                      name="condition1_sub_mode"
                      value={option.value}
                      checked={isSelected}
                      disabled={submitting}
                      onChange={() => setLocalCondition1SubMode(option.value)}
                      className="mt-0.5 h-4 w-4 accent-[#0f2952]"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-xs font-semibold text-slate-900">{option.label}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            option.code === '1.2'
                              ? 'bg-teal-100 text-teal-800'
                              : 'bg-slate-100 text-slate-600'
                          }`}
                        >
                          {option.badge}
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                        {option.description}
                      </p>
                    </div>
                  </label>
                )
              })}
            </div>
          </fieldset>
        )}

        {/* Dynamic Sub-Inputs for Condition 2 & Condition 3 */}
        {(condition === 'CONDITION_2_PILE_CAP' || condition === 'CONDITION_3_FOUNDATION_BOF') && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-lg border border-amber-200 bg-amber-50/60 p-4 sm:grid-cols-2">
            {condition === 'CONDITION_2_PILE_CAP' && (
              <div>
                <label
                  htmlFor="pile-cap-depth-input"
                  className="block text-[11px] font-bold uppercase tracking-wider text-slate-700"
                >
                  Default Pile Cap Depth (m){' '}
                  <span className="font-normal text-slate-500">(Used if not in schedule)</span>
                </label>
                <input
                  id="pile-cap-depth-input"
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  spellCheck={false}
                  value={pileCapDepthText}
                  disabled={submitting}
                  onChange={(e) => {
                    setPileCapDepthText(e.target.value)
                    clearError('pileCapDepth')
                  }}
                  onBlur={() => setPileCapDepthText((v) => formatBlurDecimal(v))}
                  placeholder="e.g., 1.50"
                  className={`mt-1.5 w-full rounded-lg border bg-white px-3 py-2 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                    fieldErrors.pileCapDepth
                      ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                      : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                  }`}
                />
                {fieldErrors.pileCapDepth && (
                  <p className="mt-1 text-[11px] font-medium text-red-600">
                    {fieldErrors.pileCapDepth}
                  </p>
                )}
              </div>
            )}
            <div>
              <label
                htmlFor="pcc-thickness-input"
                className="block text-[11px] font-bold uppercase tracking-wider text-slate-700"
              >
                PCC / Blinding Thickness (m)
              </label>
              <input
                id="pcc-thickness-input"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={pccThicknessText}
                disabled={submitting}
                onChange={(e) => {
                  setPccThicknessText(e.target.value)
                  clearError('pccThickness')
                }}
                onBlur={() => setPccThicknessText((v) => formatBlurDecimal(v))}
                placeholder="0.10"
                className={`mt-1.5 w-full rounded-lg border bg-white px-3 py-2 font-mono text-xs font-semibold text-slate-900 focus:outline-none ${
                  fieldErrors.pccThickness
                    ? 'border-red-400 focus:ring-2 focus:ring-red-200'
                    : 'border-slate-300 focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15'
                }`}
              />
              {fieldErrors.pccThickness && (
                <p className="mt-1 text-[11px] font-medium text-red-600">
                  {fieldErrors.pccThickness}
                </p>
              )}
            </div>
          </div>
        )}
      </section>
      )}

      {/* Primary CTA Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-2xs">
        <div className="flex flex-wrap items-center gap-2">
          {onBackToCarousel && (
            <button
              type="button"
              disabled={submitting}
              onClick={onBackToCarousel}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              {condition === 'CONDITION_1_DIRECT' ? 'Back to Sub-Mode' : 'Back to Conditions'}
            </button>
          )}
          <p className="text-xs text-slate-500">
            Parameters are locked into this estimation and automatically applied during Plot Drawing
            extraction.
          </p>
        </div>
        <button
          type="button"
          disabled={submitting}
          onClick={() => void handleSubmit()}
          className="inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-[#163a72] disabled:cursor-not-allowed disabled:opacity-60"
        >
          {submitting ? 'Saving Parameters...' : 'Save & Proceed to Plot Upload'}
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  )
}
