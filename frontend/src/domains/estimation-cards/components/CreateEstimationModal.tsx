import { useEffect, useState, type ChangeEvent, type FormEvent } from 'react'
import {
  Building2,
  Calendar,
  CheckCircle2,
  FileText,
  HardHat,
  Lock,
  ShieldCheck,
  Stamp,
  Upload,
  X,
} from 'lucide-react'
import { extractApiErrorMessage, resolveApiAssetUrl } from '../../../shared/apiClient'
import {
  DEFAULT_SUB_CONTRACTOR,
  type EstimationCard,
  type EstimationCreatePayload,
} from '../../../shared/types/estimation'
import { createEstimation, uploadEstimationStamp } from '../api'

interface CreateEstimationModalProps {
  isOpen: boolean
  suggestedNumber: string
  onClose: () => void
  onCreated: (card: EstimationCard) => void
}

function getTodayIsoDate(): string {
  const now = new Date()
  const year = now.getFullYear()
  const month = String(now.getMonth() + 1).padStart(2, '0')
  const day = String(now.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

export function CreateEstimationModal({
  isOpen,
  suggestedNumber,
  onClose,
  onCreated,
}: CreateEstimationModalProps) {
  const [estimationNumber, setEstimationNumber] = useState(suggestedNumber)
  const [estimationDate, setEstimationDate] = useState(getTodayIsoDate())
  const [clientName, setClientName] = useState('')
  const [projectTitle, setProjectTitle] = useState('')
  const [consultant, setConsultant] = useState('')
  const [shoringContractor, setShoringContractor] = useState('')
  const [signAndStampEnabled, setSignAndStampEnabled] = useState(true)
  const [stampMode, setStampMode] = useState<'default' | 'custom'>('default')
  const [customStampFile, setCustomStampFile] = useState<File | null>(null)
  const [customStampPreview, setCustomStampPreview] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  useEffect(() => {
    if (isOpen) {
      setEstimationNumber(suggestedNumber)
      setEstimationDate(getTodayIsoDate())
      setClientName('')
      setProjectTitle('')
      setConsultant('')
      setShoringContractor('')
      setSignAndStampEnabled(true)
      setStampMode('default')
      setCustomStampFile(null)
      setCustomStampPreview(null)
      setErrorMessage(null)
    }
  }, [isOpen, suggestedNumber])

  useEffect(() => {
    return () => {
      if (customStampPreview) {
        URL.revokeObjectURL(customStampPreview)
      }
    }
  }, [customStampPreview])

  if (!isOpen) {
    return null
  }

  const defaultStampUrl = resolveApiAssetUrl('/api/estimations/assets/default-stamp')

  function handleStampFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    if (!file) {
      return
    }
    if (!['image/png', 'image/jpeg'].includes(file.type)) {
      setErrorMessage('Only PNG or JPG images are accepted for the DWEX Sign & Stamp block.')
      return
    }
    if (file.size > 5 * 1024 * 1024) {
      setErrorMessage('Stamp image must be 5 MB or smaller.')
      return
    }
    if (customStampPreview) {
      URL.revokeObjectURL(customStampPreview)
    }
    setErrorMessage(null)
    setCustomStampFile(file)
    setCustomStampPreview(URL.createObjectURL(file))
    setStampMode('custom')
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setErrorMessage(null)

    if (signAndStampEnabled && stampMode === 'custom' && !customStampFile) {
      setErrorMessage('Please upload a PNG/JPG stamp file or switch to the Built-in DWEX Seal.')
      return
    }

    setSubmitting(true)
    try {
      const payload: EstimationCreatePayload = {
        estimation_number: estimationNumber.trim(),
        estimation_date: estimationDate,
        client_name: clientName.trim(),
        project_title: projectTitle.trim(),
        consultant: consultant.trim(),
        shoring_contractor: shoringContractor.trim(),
        sub_contractor: DEFAULT_SUB_CONTRACTOR,
        sign_and_stamp_enabled: signAndStampEnabled,
        use_default_stamp: stampMode === 'default',
      }

      let created = await createEstimation(payload)

      if (signAndStampEnabled && stampMode === 'custom' && customStampFile) {
        created = await uploadEstimationStamp(created.id, customStampFile)
      }

      onCreated(created)
      onClose()
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to create estimation project card.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-labelledby="create-estimation-title"
    >
      <div className="flex max-h-[92vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xl">
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-slate-200 bg-[#0f2952] px-6 py-4 text-white">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-white/10">
              <FileText className="h-5 w-5 text-sky-200" />
            </div>
            <div>
              <h2 id="create-estimation-title" className="text-base font-semibold tracking-tight">
                Create New Estimation Project Card
              </h2>
              <p className="text-xs text-sky-200/90">
                Stage 0 — Lock DWEX sheet title block metadata before document ingestion
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={submitting}
            className="rounded-lg p-1.5 text-sky-100/80 transition hover:bg-white/10 hover:text-white disabled:opacity-50"
            aria-label="Close modal"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Modal Form Body */}
        <form onSubmit={handleSubmit} className="flex flex-1 flex-col overflow-y-auto">
          <div className="space-y-5 px-6 py-5">
            {errorMessage && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
                {errorMessage}
              </div>
            )}

            {/* Row 1: Estimation Number & Date */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="estimation_number"
                  className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600"
                >
                  Estimation No. <span className="text-red-500">*</span>
                </label>
                <input
                  id="estimation_number"
                  type="text"
                  required
                  value={estimationNumber}
                  onChange={(e) => setEstimationNumber(e.target.value)}
                  placeholder="EST-2026-042"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 font-mono text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="estimation_date"
                  className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-600"
                >
                  <Calendar className="h-3.5 w-3.5 text-slate-400" />
                  Date <span className="text-red-500">*</span>
                </label>
                <input
                  id="estimation_date"
                  type="date"
                  required
                  value={estimationDate}
                  onChange={(e) => setEstimationDate(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
                />
              </div>
            </div>

            {/* Row 2: Client & Project Title */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="client_name"
                  className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-600"
                >
                  <Building2 className="h-3.5 w-3.5 text-slate-400" />
                  Client <span className="text-red-500">*</span>
                </label>
                <input
                  id="client_name"
                  type="text"
                  required
                  value={clientName}
                  onChange={(e) => setClientName(e.target.value)}
                  placeholder="e.g., Emaar Development PJSC"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="consultant"
                  className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600"
                >
                  Consultant <span className="text-red-500">*</span>
                </label>
                <input
                  id="consultant"
                  type="text"
                  required
                  value={consultant}
                  onChange={(e) => setConsultant(e.target.value)}
                  placeholder="e.g., Khatib & Alami / DAR"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="project_title"
                className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                Project Title <span className="text-red-500">*</span>
              </label>
              <input
                id="project_title"
                type="text"
                required
                value={projectTitle}
                onChange={(e) => setProjectTitle(e.target.value)}
                placeholder="e.g., Proposed 2B + G + 18 Residential Tower on Plot No. 345-812, Business Bay, Dubai"
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="shoring_contractor"
                className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                <HardHat className="h-3.5 w-3.5 text-slate-400" />
                Shoring Contractor <span className="text-red-500">*</span>
              </label>
              <input
                id="shoring_contractor"
                type="text"
                required
                value={shoringContractor}
                onChange={(e) => setShoringContractor(e.target.value)}
                placeholder="e.g., Bauer International / Dutch Foundation"
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
              />
            </div>

            {/* Locked DWEX Sub-Contractor */}
            <div>
              <label
                htmlFor="sub_contractor"
                className="mb-1.5 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                <span className="flex items-center gap-1.5">
                  <Lock className="h-3.5 w-3.5 text-amber-600" />
                  Sub-Contractor (Locked Default)
                </span>
                <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-500">
                  DWEX OFFICIAL TITLE BLOCK
                </span>
              </label>
              <input
                id="sub_contractor"
                type="text"
                readOnly
                value={DEFAULT_SUB_CONTRACTOR}
                className="w-full cursor-not-allowed rounded-lg border border-slate-200 bg-slate-100 px-3.5 py-2 text-sm font-medium text-slate-700"
              />
            </div>

            {/* Sign & Stamp Block Configuration */}
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <div className="flex items-center justify-between gap-4">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#0f2952]/10 text-[#0f2952]">
                    <Stamp className="h-4 w-4" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-slate-900">
                      Sign &amp; Stamp Block
                    </p>
                    <p className="text-xs text-slate-500">
                      Include DWEX company seal &amp; geotechnical engineer signature on layout sheets
                    </p>
                  </div>
                </div>
                <label className="relative inline-flex cursor-pointer items-center">
                  <input
                    type="checkbox"
                    checked={signAndStampEnabled}
                    onChange={(e) => setSignAndStampEnabled(e.target.checked)}
                    className="peer sr-only"
                  />
                  <div className="h-6 w-11 rounded-full bg-slate-300 transition peer-checked:bg-[#0f2952] after:absolute after:top-0.5 after:left-0.5 after:h-5 after:w-5 after:rounded-full after:bg-white after:transition-all peer-checked:after:translate-x-5" />
                </label>
              </div>

              {signAndStampEnabled && (
                <div className="mt-4 space-y-3 border-t border-slate-200 pt-4">
                  <div className="grid grid-cols-2 gap-2.5">
                    <button
                      type="button"
                      onClick={() => setStampMode('default')}
                      className={`flex items-center justify-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold transition ${
                        stampMode === 'default'
                          ? 'border-[#0f2952] bg-[#0f2952] text-white'
                          : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <ShieldCheck className="h-4 w-4" />
                      Built-in DWEX Seal &amp; Sign
                    </button>

                    <label
                      className={`flex cursor-pointer items-center justify-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold transition ${
                        stampMode === 'custom'
                          ? 'border-[#0f2952] bg-[#0f2952] text-white'
                          : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <Upload className="h-4 w-4" />
                      {customStampFile ? 'Change Custom PNG' : 'Upload Custom PNG/JPG'}
                      <input
                        type="file"
                        accept="image/png,image/jpeg"
                        onChange={handleStampFileChange}
                        className="sr-only"
                      />
                    </label>
                  </div>

                  {/* Live Stamp Preview */}
                  <div className="flex items-center justify-between gap-4 rounded-lg border border-dashed border-slate-300 bg-white p-3">
                    <div className="min-w-0 flex-1">
                      <p className="flex items-center gap-1.5 text-xs font-semibold text-slate-700">
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                        {stampMode === 'default'
                          ? 'Built-in DWEX Official Seal Active'
                          : customStampFile
                            ? `Custom Stamp: ${customStampFile.name}`
                            : 'Awaiting PNG/JPG selection'}
                      </p>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        Rendered identically in Stage 4 Landscape Sheet and Stage 5 PDF export.
                      </p>
                    </div>
                    <div className="flex h-16 w-40 shrink-0 items-center justify-center overflow-hidden rounded border border-slate-200 bg-slate-50 p-1">
                      {stampMode === 'custom' && customStampPreview ? (
                        <img
                          src={customStampPreview}
                          alt="Custom DWEX Stamp Preview"
                          className="max-h-full max-w-full object-contain"
                        />
                      ) : defaultStampUrl ? (
                        <img
                          src={defaultStampUrl}
                          alt="Built-in DWEX Company Seal"
                          className="max-h-full max-w-full object-contain"
                        />
                      ) : null}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Modal Footer */}
          <div className="flex items-center justify-end gap-3 border-t border-slate-200 bg-slate-50 px-6 py-4">
            <button
              type="button"
              onClick={onClose}
              disabled={submitting}
              className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100 disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-5 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-[#163a72] disabled:opacity-60"
            >
              {submitting ? 'Creating Card...' : 'Create & Open Workspace'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
