import { useState } from 'react'
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Clock,
  Compass,
  Copy,
  Cpu,
  Droplets,
  Eye,
  FileCode2,
  FileText,
  Image as ImageIcon,
  Layers,
  Loader2,
  Pencil,
  RefreshCw,
  Repeat2,
  Ruler,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react'
import { extractApiErrorMessage, resolveApiAssetUrl } from '../../shared/apiClient'
import {
  getCondition1SubModeMeta,
  type Condition1SubMode,
  type DocumentListResponse,
  type DrawingExtractionMode,
  type EstimationWorkspace,
  type ExtractionCondition,
  type PlotCropBox,
  type SiteParametersConfig,
  type UploadedDocument,
} from '../../shared/types/estimation'
import { deleteDocument, runExtraction, uploadDocuments } from './api'
import { ExtractionStepper, type ExtractionPhaseIndex } from './components/ExtractionStepper'
import { FileDropzone, formatFileSize } from './components/FileDropzone'
import { PlotPreviewModal } from './components/PlotPreviewModal'
import { SiteParametersForm } from './components/SiteParametersForm'

interface UploadWorkspaceProps {
  estimationId: string
  siteParameters: SiteParametersConfig | null
  activeCondition?: ExtractionCondition
  documents: DocumentListResponse
  plotCropBox: PlotCropBox
  hasRightSideNotes: boolean
  plotImageWidthPx: number | null
  plotImageHeightPx: number | null
  externalSuccessBanner?: string | null
  onEditParameters?: () => void
  onChangeMode?: () => void
  onDocumentsChanged: (docs: DocumentListResponse) => void
  onWorkspaceUpdated: (workspace: EstimationWorkspace) => void
  onExtractionComplete: (workspace: EstimationWorkspace) => void
}

const CONDITION_TO_MODE: Record<ExtractionCondition, DrawingExtractionMode> = {
  CONDITION_1_DIRECT: 'DIRECT_EXCAVATION',
  CONDITION_2_PILE_CAP: 'PILE_LAYOUT',
  CONDITION_3_FOUNDATION_BOF: 'FOUNDATION_LAYOUT',
}

const CONDITION_LABELS: Record<ExtractionCondition, string> = {
  CONDITION_1_DIRECT: 'Condition 1 · Direct Excavation Levels',
  CONDITION_2_PILE_CAP: 'Condition 2 · Pile Layout (COL − Cap − PCC)',
  CONDITION_3_FOUNDATION_BOF: 'Condition 3 · Foundation Layout (BOF − PCC)',
}

const DRAWING_UPLOAD_ACCEPT =
  '.pdf,.dxf,.dwg,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg'
const DRAWING_ALLOWED_EXTENSIONS = ['.pdf', '.dxf', '.dwg', '.png', '.jpg', '.jpeg']

function formatShortHash(sha256: string): string {
  if (!sha256) {
    return '—'
  }
  if (sha256.length <= 16) {
    return sha256
  }
  return `${sha256.slice(0, 10)}…${sha256.slice(-6)}`
}

function formatSignedMeter(value: string | null): string {
  if (value === null || value === '') {
    return '—'
  }
  const n = Number.parseFloat(value)
  if (!Number.isFinite(n)) {
    return `${value} M DMD`
  }
  return `${n >= 0 ? '+' : ''}${n.toFixed(2)} M DMD`
}

function formatUploadTimestamp(isoString: string): string {
  const dt = new Date(isoString)
  if (Number.isNaN(dt.getTime())) {
    return isoString
  }
  return dt.toLocaleString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function UploadWorkspace({
  estimationId,
  siteParameters,
  activeCondition,
  documents,
  plotCropBox,
  hasRightSideNotes,
  plotImageWidthPx,
  plotImageHeightPx,
  externalSuccessBanner = null,
  onEditParameters,
  onChangeMode,
  onDocumentsChanged,
  onWorkspaceUpdated,
  onExtractionComplete,
}: UploadWorkspaceProps) {
  const [editingParameters, setEditingParameters] = useState<boolean>(false)
  const [stagedDrawings, setStagedDrawings] = useState<File[]>([])
  const [busy, setBusy] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadPercent, setUploadPercent] = useState(0)
  const [progressStep, setProgressStep] = useState<ExtractionPhaseIndex>(0)
  const [deletingDocId, setDeletingDocId] = useState<string | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [successBanner, setSuccessBanner] = useState<string | null>(null)
  const [previewNonce, setPreviewNonce] = useState<number>(() => Date.now())
  const [isPreviewModalOpen, setIsPreviewModalOpen] = useState(false)
  const [copiedHashId, setCopiedHashId] = useState<string | null>(null)

  const effectiveCondition: ExtractionCondition =
    activeCondition ?? siteParameters?.extraction_condition ?? 'CONDITION_1_DIRECT'
  const isCondition2DirectUpload = effectiveCondition === 'CONDITION_2_PILE_CAP'

  // Stage 1A Gate: Required before Stage 1B for Condition 1/3; bypassed for Condition 2 direct upload
  if ((!siteParameters && !isCondition2DirectUpload) || editingParameters) {
    return (
      <SiteParametersForm
        estimationId={estimationId}
        initialParameters={siteParameters}
        onSaved={(updatedWorkspace) => {
          setEditingParameters(false)
          setSuccessBanner(
            '✓ Site engineering parameters saved. Upload your Plot / Structural Drawing below.',
          )
          onWorkspaceUpdated(updatedWorkspace)
        }}
        onCancel={siteParameters ? () => setEditingParameters(false) : undefined}
      />
    )
  }

  const isCondition1 = effectiveCondition === 'CONDITION_1_DIRECT'
  const activeCondition1SubModeMeta = getCondition1SubModeMeta(
    siteParameters?.condition1_sub_mode,
  )
  const activeCondition1SubMode: Condition1SubMode = activeCondition1SubModeMeta.value
  const isLegendSwatchSubMode =
    isCondition1 && activeCondition1SubMode === 'CONDITION_1_2_LEGEND_SWATCH'
  const activeExtractionMode: DrawingExtractionMode = CONDITION_TO_MODE[effectiveCondition]
  const uploadedDrawings = documents.structural_drawings
  const hasStagedFiles = stagedDrawings.length > 0
  const hasUploadedDrawings = uploadedDrawings.length > 0
  const canAnalyze = hasStagedFiles || hasUploadedDrawings
  const plotPreviewUrl = documents.plot_base_url
    ? `${resolveApiAssetUrl(documents.plot_base_url)}?v=${previewNonce}`
    : null
  const primaryDrawingDoc = uploadedDrawings[0] ?? null

  function buildSuccessConfirmationMessage(files: File[]): string {
    if (files.length === 1) {
      const f = files[0]
      return `✓ '${f.name}' uploaded & integrity-verified (${formatFileSize(f.size)})`
    }
    const totalBytes = files.reduce((acc, f) => acc + f.size, 0)
    return `✓ ${files.length} drawing file(s) uploaded & integrity-verified (${formatFileSize(totalBytes)})`
  }

  async function performStagedUpload(): Promise<DocumentListResponse | null> {
    if (!hasStagedFiles) {
      return null
    }
    const filesBeingUploaded = [...stagedDrawings]
    setUploading(true)
    setUploadPercent(10)
    try {
      const updatedDocs = await uploadDocuments(estimationId, {
        soilReport: null,
        structuralDrawings: stagedDrawings,
        extractionMode: activeExtractionMode,
        onProgress: (pct) => setUploadPercent(pct),
      })
      setStagedDrawings([])
      setPreviewNonce(Date.now())
      onDocumentsChanged(updatedDocs)
      setSuccessBanner(buildSuccessConfirmationMessage(filesBeingUploaded))
      return updatedDocs
    } finally {
      setUploading(false)
      setUploadPercent(0)
    }
  }

  async function handleUploadOnly() {
    if (!hasStagedFiles) {
      return
    }
    setBusy(true)
    setErrorMessage(null)
    setSuccessBanner(null)
    try {
      await performStagedUpload()
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to upload & verify plot drawings.'))
    } finally {
      setBusy(false)
    }
  }

  async function handleAnalyzeAndExtract() {
    if (!canAnalyze) {
      setErrorMessage(
        'Please attach a Plot, Shoring, Pile, or Foundation Drawing (PDF / DXF / DWG / PNG / JPG).',
      )
      return
    }

    setBusy(true)
    setErrorMessage(null)
    setProgressStep(1)

    try {
      if (hasStagedFiles) {
        setProgressStep(1)
        await performStagedUpload()
      }

      setProgressStep(2)
      const workspace = await runExtraction(
        estimationId,
        activeExtractionMode,
        isCondition1 ? activeCondition1SubMode : undefined,
      )
      setProgressStep(3)
      onExtractionComplete(workspace)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Extraction pipeline failed.'))
      setProgressStep(0)
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteUploaded(doc: UploadedDocument) {
    setDeletingDocId(doc.id)
    setErrorMessage(null)
    setSuccessBanner(null)
    try {
      const updated = await deleteDocument(estimationId, doc.id)
      setPreviewNonce(Date.now())
      onDocumentsChanged(updated)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to delete drawing.'))
    } finally {
      setDeletingDocId(null)
    }
  }

  async function handleCopyChecksum(doc: UploadedDocument) {
    if (!doc.sha256_checksum) {
      return
    }
    try {
      await navigator.clipboard.writeText(doc.sha256_checksum)
      setCopiedHashId(doc.id)
      window.setTimeout(() => setCopiedHashId(null), 1800)
    } catch {
      // Clipboard API unavailable in non-HTTPS context
    }
  }

  const datumSummaryText = siteParameters
    ? siteParameters.datum_mode === 'LOCAL_OFFSET'
      ? `${siteParameters.datum_label || 'Local Gate / FFL'} ±0.00 = ${formatSignedMeter(siteParameters.datum_offset_m)}`
      : 'Already in DMD (±0.00 m)'
    : 'Auto-detected / verified in Stage 3'

  const areaSummaryText = siteParameters
    ? siteParameters.plot_length_m && siteParameters.plot_width_m
      ? `${siteParameters.plot_length_m}m × ${siteParameters.plot_width_m}m (${siteParameters.plot_area_sqm ?? '—'} m²)`
      : siteParameters.plot_area_sqm
        ? `${siteParameters.plot_area_sqm} m²`
        : 'Auto-scaled from drawing'
    : 'Optional · set in Stage 3'

  return (
    <div className="space-y-5" aria-busy={busy || uploading}>
      {/* Active Condition Banner (Stage 1A Summary OR Condition 2 Direct-Upload Header) */}
      {siteParameters ? (
        <section className="rounded-xl border border-[#0f2952]/20 bg-white shadow-2xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-[#0f2952]/[0.04] px-5 py-3">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#0f2952]">
                Stage 1A Complete · Configured Site Parameters
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {onChangeMode && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={onChangeMode}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#0f2952]/30 bg-white px-3 py-1 text-xs font-semibold text-[#0f2952] transition hover:bg-sky-50 disabled:opacity-50"
                >
                  <Repeat2 className="h-3.5 w-3.5" />
                  Change Mode
                </button>
              )}
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  if (onEditParameters) {
                    onEditParameters()
                  } else {
                    setEditingParameters(true)
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-[#0f2952] transition hover:bg-slate-50 disabled:opacity-50"
              >
                <Pencil className="h-3.5 w-3.5" />
                Edit Parameters
              </button>
            </div>
          </div>
          <div className="grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2">
              <p className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Compass className="h-3 w-3 text-[#0f2952]" />
                Reference Datum
              </p>
              <p className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900">
                {datumSummaryText}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2">
              <p className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Droplets className="h-3 w-3 text-sky-600" />
                GWT / EGL (DMD)
              </p>
              <p className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900">
                GWT {formatSignedMeter(siteParameters.gwt_dmd)}
                {siteParameters.egl_dmd ? ` · EGL ${formatSignedMeter(siteParameters.egl_dmd)}` : ''}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2">
              <p className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Ruler className="h-3 w-3 text-[#0f2952]" />
                Plot Calibration
              </p>
              <p className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900">
                {areaSummaryText}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2">
              <p className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Layers className="h-3 w-3 text-[#0f2952]" />
                Extraction Mode
              </p>
              <p className="mt-0.5 text-[11px] font-semibold text-slate-900">
                {CONDITION_LABELS[siteParameters.extraction_condition]}
              </p>
              {isCondition1 && (
                <p className="mt-0.5 font-mono text-[10px] text-slate-600">
                  Sub-mode: {activeCondition1SubModeMeta.label}
                </p>
              )}
              {siteParameters.extraction_condition === 'CONDITION_2_PILE_CAP' && (
                <p className="mt-0.5 font-mono text-[10px] text-slate-600">
                  Cap: {siteParameters.default_pile_cap_depth_m ?? 'Schedule'}m · PCC:{' '}
                  {siteParameters.default_pcc_thickness_m}m
                </p>
              )}
              {siteParameters.extraction_condition === 'CONDITION_3_FOUNDATION_BOF' && (
                <p className="mt-0.5 font-mono text-[10px] text-slate-600">
                  PCC: {siteParameters.default_pcc_thickness_m}m
                </p>
              )}
            </div>
          </div>
        </section>
      ) : (
        <section className="rounded-xl border border-[#0f2952]/25 bg-white shadow-2xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-[#0f2952] px-5 py-3.5 text-white">
            <div className="flex items-center gap-2.5">
              <Layers className="h-4 w-4 text-amber-300" />
              <div>
                <p className="font-mono text-[10px] font-bold uppercase tracking-wider text-amber-300">
                  Condition 2 · Pile Cap / Pile Layout (Direct Upload)
                </p>
                <p className="text-xs text-sky-100">
                  Upload your Pile Cap / Pile Layout drawing directly — Datum, GWT, default PCC
                  (0.15m / 150mm), Roadbase, and per-pile depths are verified in Stage 3.
                </p>
              </div>
            </div>
            {onChangeMode && (
              <button
                type="button"
                disabled={busy}
                onClick={onChangeMode}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/25 bg-white/10 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-white/20 disabled:opacity-50"
              >
                <Repeat2 className="h-3.5 w-3.5" />
                Change Mode
              </button>
            )}
          </div>
        </section>
      )}

      {/* Real-Time Upload Progress Indicator */}
      {uploading && (
        <div className="rounded-xl border border-sky-200 bg-sky-50 px-5 py-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs font-semibold text-[#0f2952]">
            <span className="inline-flex items-center gap-2">
              <Loader2 className="h-4 w-4 animate-spin text-[#0f2952]" />
              Uploading &amp; verifying integrity (SHA-256 &amp; CAD header audit)...
            </span>
            <span className="font-mono">{uploadPercent}%</span>
          </div>
          <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-sky-200/80">
            <div
              className="h-full rounded-full bg-[#0f2952] transition-all duration-200"
              style={{ width: `${Math.max(uploadPercent, 8)}%` }}
            />
          </div>
        </div>
      )}

      {/* Prominent Green Success Banner */}
      {(successBanner || externalSuccessBanner) && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-300 bg-emerald-50 px-5 py-3.5 text-sm font-semibold text-emerald-900 shadow-2xs"
        >
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-600" />
            <span>{successBanner || externalSuccessBanner}</span>
          </div>
          {plotPreviewUrl && (
            <button
              type="button"
              onClick={() => setIsPreviewModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-white px-3 py-1 text-xs font-semibold text-emerald-900 transition hover:bg-emerald-100/60"
            >
              <Eye className="h-3.5 w-3.5" />
              Preview &amp; Crop Plot
            </button>
          )}
        </div>
      )}

      {/* Actionable Red Error Alert with Retry */}
      {errorMessage && (
        <div
          role="alert"
          className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-red-300 bg-red-50 px-5 py-3.5 text-sm text-red-800 shadow-2xs"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div>
              <p className="font-semibold">Upload / Extraction Alert</p>
              <p className="mt-0.5 text-xs text-red-700">{errorMessage}</p>
            </div>
          </div>
          {canAnalyze && !busy && (
            <button
              type="button"
              onClick={() => void handleAnalyzeAndExtract()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-800 transition hover:bg-red-100/60"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Extraction
            </button>
          )}
        </div>
      )}

      {/* Stage 1B: Single Focused Plot / Structural Drawing Dropzone (Soil Report Removed) */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#0f2952]">
              Stage 1B · Plot / Structural / Shoring Drawing Upload
            </span>
            <h3 className="text-sm font-semibold text-slate-900">
              Upload Plot Plan, Shoring Layout, Pile Layout, or Foundation Schedule (PDF / DXF /
              DWG / PNG / JPG)
            </h3>
          </div>
          {uploadedDrawings.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
              <CheckCircle2 className="h-3 w-3" />
              {uploadedDrawings.length} verified
            </span>
          )}
        </div>
        <FileDropzone
          id="structural-drawings-dropzone"
          title={
            isLegendSwatchSubMode
              ? 'Drop Plot Drawing or Image with Embedded Legend Table here (PDF / DXF / DWG / PNG / JPG)'
              : 'Drop Plot Plan, Shoring, Pile, or Foundation Drawing files here (PDF / DXF / DWG / PNG / JPG)'
          }
          subtitle={
            isLegendSwatchSubMode
              ? 'Supports drawings & raster images with embedded color/hatch legend tables. Original uploads are SHA-256 locked untouched.'
              : 'Native AutoCAD .DWG, PDF, DXF, and PNG/JPG files preserved byte-for-byte in immutable SHA-256 vault (zero geometry mutation)'
          }
          accept={DRAWING_UPLOAD_ACCEPT}
          allowedExtensions={DRAWING_ALLOWED_EXTENSIONS}
          multiple={true}
          stagedFiles={stagedDrawings}
          onFilesSelected={(files) => {
            setErrorMessage(null)
            setStagedDrawings((prev) => [...prev, ...files])
          }}
          onRemoveStaged={(idx) =>
            setStagedDrawings((prev) => prev.filter((_, itemIdx) => itemIdx !== idx))
          }
          disabled={busy}
        />
      </div>

      {/* Live Extraction Progress Stepper */}
      <ExtractionStepper
        activeStep={progressStep}
        isRunning={busy && !uploading}
        condition={effectiveCondition}
      />

      {/* Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-2xs">
        <div className="text-xs text-slate-500">
          {hasStagedFiles
            ? `${stagedDrawings.length} drawing(s) queued — upload to preview/crop or run extraction immediately.`
            : hasUploadedDrawings
              ? 'Stored plot drawings are SHA-256 verified. Preview crop or click Analyze & Extract Levels.'
              : 'Attach your Plot / Structural Drawing (PDF / DXF / DWG / PNG / JPG) to extract excavation levels.'}
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          {hasStagedFiles && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleUploadOnly()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#0f2952] bg-white px-4 py-2 text-xs font-semibold text-[#0f2952] transition hover:bg-sky-50 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload &amp; Verify Drawing
            </button>
          )}
          {plotPreviewUrl && (
            <button
              type="button"
              disabled={busy}
              onClick={() => setIsPreviewModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
            >
              <Eye className="h-3.5 w-3.5 text-[#0f2952]" />
              Preview &amp; Crop Plot
            </button>
          )}
          <button
            type="button"
            disabled={busy || !canAnalyze}
            onClick={() => void handleAnalyzeAndExtract()}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-[#163a72] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Cpu className="h-4 w-4" />
            {busy ? 'Processing Drawings...' : 'Analyze & Extract Levels'}
          </button>
        </div>
      </div>

      {/* Verified Drawing Cards + Rendered Plot Preview */}
      {hasUploadedDrawings && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-7">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                Verified Plot Drawings (Immutable SHA-256 Vault)
              </h3>
              <span className="font-mono text-[11px] font-semibold text-slate-500">
                {uploadedDrawings.length} file(s)
              </span>
            </div>

            <ul className="mt-3 space-y-3">
              {uploadedDrawings.map((doc) => {
                const upperFormat = doc.file_format.toUpperCase()
                const isCad = upperFormat === 'DWG' || upperFormat === 'DXF'
                const isRasterImage =
                  upperFormat === 'PNG' || upperFormat === 'JPG' || upperFormat === 'JPEG'
                const formatBadge = doc.dwg_version
                  ? `${doc.file_format} (${doc.dwg_version})`
                  : doc.file_format

                return (
                  <li
                    key={doc.id}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 transition hover:border-slate-300"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex min-w-0 items-start gap-3">
                        <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#0f2952]/10 text-[#0f2952]">
                          {isCad ? (
                            <FileCode2 className="h-4 w-4" />
                          ) : isRasterImage ? (
                            <ImageIcon className="h-4 w-4" />
                          ) : (
                            <FileText className="h-4 w-4" />
                          )}
                        </div>
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <p className="truncate text-xs font-bold text-slate-900">
                              {doc.original_filename}
                            </p>
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                              <CheckCircle2 className="h-3 w-3" />
                              Uploaded &amp; Verified
                            </span>
                          </div>

                          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
                            <span className="rounded bg-[#0f2952] px-1.5 py-0.5 font-mono font-bold text-white">
                              {formatBadge}
                            </span>
                            <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono font-semibold text-slate-700">
                              {formatFileSize(doc.file_size_bytes)}
                            </span>
                            {doc.integrity_verified ? (
                              <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-1.5 py-0.5 font-semibold text-emerald-800 ring-1 ring-emerald-200">
                                <ShieldCheck className="h-3 w-3" />
                                1:1 Lossless Verified
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-1.5 py-0.5 font-semibold text-amber-900 ring-1 ring-amber-300">
                                <ShieldAlert className="h-3 w-3" />
                                Read-Only Fallback
                              </span>
                            )}
                            {doc.page_count !== null && (
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-600">
                                {doc.page_count} pg
                              </span>
                            )}
                          </div>

                          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-500">
                            {doc.sha256_checksum && (
                              <button
                                type="button"
                                onClick={() => void handleCopyChecksum(doc)}
                                title={`Full SHA-256: ${doc.sha256_checksum} (click to copy)`}
                                className="inline-flex items-center gap-1 font-mono text-[10px] text-slate-600 hover:text-[#0f2952]"
                              >
                                <span>SHA-256: {formatShortHash(doc.sha256_checksum)}</span>
                                {copiedHashId === doc.id ? (
                                  <Check className="h-3 w-3 text-emerald-600" />
                                ) : (
                                  <Copy className="h-3 w-3 text-slate-400" />
                                )}
                              </button>
                            )}
                            <span className="inline-flex items-center gap-1 text-[10px] text-slate-500">
                              <Clock className="h-3 w-3 text-slate-400" />
                              {formatUploadTimestamp(doc.uploaded_at)}
                            </span>
                          </div>

                          {doc.integrity_notes && (
                            <p className="mt-1.5 text-[11px] text-slate-600">
                              {doc.integrity_notes}
                            </p>
                          )}
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-1">
                        {plotPreviewUrl && (
                          <button
                            type="button"
                            onClick={() => setIsPreviewModalOpen(true)}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
                            title="Open Plot Preview & Crop Modal"
                          >
                            <Eye className="h-3.5 w-3.5 text-[#0f2952]" />
                            Preview
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={busy || deletingDocId === doc.id}
                          onClick={() => void handleDeleteUploaded(doc)}
                          className="rounded p-1.5 text-slate-400 transition hover:bg-red-50 hover:text-red-600 disabled:opacity-50"
                          title="Delete uploaded drawing"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </div>
                  </li>
                )
              })}
            </ul>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                <ImageIcon className="h-3.5 w-3.5" />
                Rendered Plot Base (`plot_base.png`)
              </h3>
              {plotPreviewUrl && (
                <button
                  type="button"
                  onClick={() => setIsPreviewModalOpen(true)}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-[#0f2952] hover:underline"
                >
                  <Eye className="h-3.5 w-3.5" />
                  Expand / Crop
                </button>
              )}
            </div>
            {plotPreviewUrl ? (
              <button
                type="button"
                onClick={() => setIsPreviewModalOpen(true)}
                className="mt-3 block w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-50 transition hover:border-[#0f2952]/50"
              >
                <img
                  src={plotPreviewUrl}
                  alt="Primary Plot Drawing Preview"
                  className="max-h-60 w-full object-contain"
                />
              </button>
            ) : (
              <p className="mt-4 rounded-lg border border-dashed border-slate-200 py-10 text-center text-xs text-slate-400">
                Upload a Plot or Structural Drawing (PDF / DXF / DWG / PNG / JPG) to generate the
                verified base preview.
              </p>
            )}
          </div>
        </div>
      )}

      <PlotPreviewModal
        isOpen={isPreviewModalOpen}
        estimationId={estimationId}
        plotPreviewUrl={plotPreviewUrl}
        primaryDocument={primaryDrawingDoc}
        plotCropBox={plotCropBox}
        hasRightSideNotes={hasRightSideNotes}
        plotImageWidthPx={plotImageWidthPx}
        plotImageHeightPx={plotImageHeightPx}
        onWorkspaceUpdated={(updated) => {
          setPreviewNonce(Date.now())
          onWorkspaceUpdated(updated)
        }}
        onClose={() => setIsPreviewModalOpen(false)}
      />
    </div>
  )
}
