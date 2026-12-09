import { useCallback, useEffect, useState } from 'react'
import {
  ArrowRight,
  Building2,
  Calendar,
  Droplets,
  FolderKanban,
  HardHat,
  Plus,
  Search,
  Stamp,
  Trash2,
} from 'lucide-react'
import { extractApiErrorMessage } from '../../../shared/apiClient'
import type { EstimationCard, EstimationStage } from '../../../shared/types/estimation'
import { checkBackendHealth, deleteEstimation, fetchEstimations } from '../api'
import { CreateEstimationModal } from './CreateEstimationModal'

interface EstimationDashboardProps {
  onOpenEstimation: (card: EstimationCard) => void
}

const STAGE_BADGE_MAP: Record<EstimationStage, { label: string; classes: string }> = {
  STAGE_0_METADATA: {
    label: 'Stage 0 · Metadata Ready',
    classes: 'bg-sky-50 text-sky-800 ring-sky-200',
  },
  STAGE_1_UPLOAD: {
    label: 'Stage 1 · Files Uploaded',
    classes: 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  },
  STAGE_2_EXTRACTED: {
    label: 'Stage 2 · Levels Extracted',
    classes: 'bg-amber-50 text-amber-800 ring-amber-200',
  },
  STAGE_3_VERIFIED: {
    label: 'Stage 3 · Engineer Verified',
    classes: 'bg-emerald-50 text-emerald-800 ring-emerald-200',
  },
  STAGE_4_SHEET_READY: {
    label: 'Stage 4 · Sheet Rendered',
    classes: 'bg-teal-50 text-teal-800 ring-teal-200',
  },
  STAGE_5_EXPORTED: {
    label: 'Stage 5 · Completed',
    classes: 'bg-emerald-100 text-emerald-900 ring-emerald-300',
  },
}

export function EstimationDashboard({ onOpenEstimation }: EstimationDashboardProps) {
  const [cards, setCards] = useState<EstimationCard[]>([])
  const [suggestedNextNumber, setSuggestedNextNumber] = useState('EST-2026-001')
  const [searchQuery, setSearchQuery] = useState('')
  const [loading, setLoading] = useState(true)
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [isModalOpen, setIsModalOpen] = useState(false)
  const [deletingId, setDeletingId] = useState<string | null>(null)

  const loadCards = useCallback(async (query?: string) => {
    setLoading(true)
    setErrorMessage(null)
    try {
      const response = await fetchEstimations(query)
      setCards(response.items)
      setSuggestedNextNumber(response.suggested_next_number)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Unable to load estimation project cards.'))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void checkBackendHealth()
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false))
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadCards(searchQuery)
    }, 180)
    return () => window.clearTimeout(timer)
  }, [searchQuery, loadCards])

  function handleCreated(card: EstimationCard) {
    setCards((prev) => [card, ...prev])
    onOpenEstimation(card)
  }

  async function handleDelete(event: React.MouseEvent, card: EstimationCard) {
    event.stopPropagation()
    const confirmed = window.confirm(
      `Delete estimation ${card.estimation_number} (${card.project_title}) and its stored files?`,
    )
    if (!confirmed) {
      return
    }
    setDeletingId(card.id)
    setErrorMessage(null)
    try {
      await deleteEstimation(card.id)
      setCards((prev) => prev.filter((item) => item.id !== card.id))
      const refreshed = await fetchEstimations(searchQuery)
      setSuggestedNextNumber(refreshed.suggested_next_number)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to delete estimation card.'))
    } finally {
      setDeletingId(null)
    }
  }

  const stampedCount = cards.filter((c) => c.sign_and_stamp_enabled).length
  const verifiedCount = cards.filter((c) =>
    ['STAGE_3_VERIFIED', 'STAGE_4_SHEET_READY', 'STAGE_5_EXPORTED'].includes(c.current_stage),
  ).length

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      {/* DWEX Executive Header */}
      <header className="border-b border-slate-200 bg-[#0f2952] text-white shadow-sm">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3.5">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-400/15 ring-1 ring-sky-300/30">
              <Droplets className="h-6 w-6 text-sky-300" />
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-lg font-bold tracking-tight">DWEX Dewatering Estimator</h1>
                <span className="hidden rounded bg-white/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-200 sm:inline-block">
                  DUBAI, UAE
                </span>
              </div>
              <p className="text-xs text-sky-200/90">
                Estimation &amp; Geotechnical Engineering Department — Automated Plot Color-Mapping
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ${
                apiOnline === true
                  ? 'bg-emerald-500/15 text-emerald-200 ring-emerald-400/30'
                  : apiOnline === false
                    ? 'bg-red-500/15 text-red-200 ring-red-400/30'
                    : 'bg-white/10 text-sky-100 ring-white/20'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  apiOnline === true
                    ? 'bg-emerald-400'
                    : apiOnline === false
                      ? 'bg-red-400'
                      : 'bg-sky-300'
                }`}
              />
              {apiOnline === true
                ? 'API Connected'
                : apiOnline === false
                  ? 'API Offline'
                  : 'Checking API...'}
            </span>

            <button
              type="button"
              onClick={() => setIsModalOpen(true)}
              className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-4 py-2 text-sm font-bold text-slate-950 shadow-xs transition hover:bg-amber-300"
            >
              <Plus className="h-4 w-4 stroke-[2.5]" />
              Create New Estimation
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {/* Metrics & Search Bar */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-2xs">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Total Estimation Cards
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-slate-900">{cards.length}</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-2xs">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              DWEX Seal &amp; Stamp Enabled
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#0f2952]">{stampedCount}</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-2xs">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Engineer Verified / Exported
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-emerald-700">{verifiedCount}</p>
          </div>
        </div>

        {/* Search & Filter Row */}
        <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Estimation Project Cards</h2>
            <p className="text-xs text-slate-500">
              Select a card to open its 5-stage Geotechnical Estimation Workspace
            </p>
          </div>
          <div className="relative w-full sm:w-80">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search estimation no, client, project..."
              className="w-full rounded-lg border border-slate-300 bg-white py-2 pr-3 pl-9 text-sm text-slate-900 shadow-2xs focus:border-[#0f2952] focus:ring-2 focus:ring-[#0f2952]/15 focus:outline-none"
            />
          </div>
        </div>

        {errorMessage && (
          <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            {errorMessage}
          </div>
        )}

        {/* Cards Grid */}
        {loading ? (
          <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            {[1, 2, 3].map((idx) => (
              <div
                key={idx}
                className="h-52 animate-pulse rounded-xl border border-slate-200 bg-white p-5"
              />
            ))}
          </div>
        ) : cards.length === 0 ? (
          <div className="mt-6 flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white px-6 py-16 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#0f2952]/10 text-[#0f2952]">
              <FolderKanban className="h-7 w-7" />
            </div>
            <h3 className="mt-4 text-base font-semibold text-slate-900">
              {searchQuery
                ? 'No estimation cards match your search'
                : 'No Estimation Project Cards yet'}
            </h3>
            <p className="mt-1 max-w-md text-sm text-slate-500">
              {searchQuery
                ? 'Try clearing your search filter or create a new estimation card.'
                : 'Create your first DWEX Estimation Project Card to lock title block metadata and begin dewatering level analysis.'}
            </p>
            <button
              type="button"
              onClick={() => setIsModalOpen(true)}
              className="mt-5 inline-flex items-center gap-2 rounded-lg bg-[#0f2952] px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-[#163a72]"
            >
              <Plus className="h-4 w-4" />
              Create New Estimation
            </button>
          </div>
        ) : (
          <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            {cards.map((card) => {
              const stageBadge = STAGE_BADGE_MAP[card.current_stage]
              return (
                <article
                  key={card.id}
                  onClick={() => onOpenEstimation(card)}
                  className="group flex cursor-pointer flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-2xs transition hover:border-[#0f2952]/50 hover:shadow-md"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <span className="rounded bg-[#0f2952] px-2.5 py-1 font-mono text-xs font-bold text-white">
                        {card.estimation_number}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ${stageBadge.classes}`}
                        >
                          {stageBadge.label}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => void handleDelete(e, card)}
                          disabled={deletingId === card.id}
                          title="Delete estimation card"
                          className="rounded p-1 text-slate-400 transition hover:bg-red-50 hover:text-red-600 disabled:opacity-50"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </div>

                    <h3 className="mt-3 line-clamp-2 text-sm font-semibold text-slate-900 group-hover:text-[#0f2952]">
                      {card.project_title}
                    </h3>

                    <dl className="mt-3.5 space-y-1.5 text-xs text-slate-600">
                      <div className="flex items-center gap-2">
                        <Building2 className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                        <dt className="sr-only">Client</dt>
                        <dd className="truncate font-medium text-slate-800">{card.client_name}</dd>
                      </div>
                      <div className="flex items-center gap-2">
                        <HardHat className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                        <dt className="sr-only">Shoring Contractor</dt>
                        <dd className="truncate">
                          <span className="text-slate-400">Shoring:</span> {card.shoring_contractor}
                        </dd>
                      </div>
                      <div className="flex items-center gap-2">
                        <Calendar className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                        <dt className="sr-only">Date</dt>
                        <dd className="font-mono text-slate-500">{card.estimation_date}</dd>
                      </div>
                    </dl>
                  </div>

                  <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3">
                    <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
                      <Stamp
                        className={`h-3.5 w-3.5 ${
                          card.sign_and_stamp_enabled ? 'text-emerald-600' : 'text-slate-300'
                        }`}
                      />
                      {card.sign_and_stamp_enabled
                        ? card.use_default_stamp
                          ? 'DWEX Built-in Seal'
                          : 'Custom Stamp Attached'
                        : 'Stamp Disabled'}
                    </span>

                    <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#0f2952] transition group-hover:translate-x-0.5">
                      Open Workspace
                      <ArrowRight className="h-3.5 w-3.5" />
                    </span>
                  </div>
                </article>
              )
            })}
          </div>
        )}
      </main>

      <CreateEstimationModal
        isOpen={isModalOpen}
        suggestedNumber={suggestedNextNumber}
        onClose={() => setIsModalOpen(false)}
        onCreated={handleCreated}
      />
    </div>
  )
}
