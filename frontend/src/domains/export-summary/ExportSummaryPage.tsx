import { useCallback, useEffect, useState } from 'react'
import {
  CheckCircle2,
  Coins,
  Droplets,
  FileDown,
  FileSpreadsheet,
  Maximize,
  Wrench,
} from 'lucide-react'
import { extractApiErrorMessage } from '../../shared/apiClient'
import type { BoqSummaryResponse, EstimationWorkspace } from '../../shared/types/estimation'
import { downloadBoqExcel, downloadLandscapePdf, fetchBoqSummary } from './api'
import { BoqSummaryTable } from './components/BoqSummaryTable'

interface ExportSummaryPageProps {
  workspace: EstimationWorkspace
  onExportCompleted: () => void
  onBackToSheet: () => void
}

function formatNumber(value: string): string {
  const num = Number.parseFloat(value)
  if (!Number.isFinite(num)) {
    return value
  }
  return num.toLocaleString('en-AE', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })
}

export function ExportSummaryPage({
  workspace,
  onExportCompleted,
  onBackToSheet,
}: ExportSummaryPageProps) {
  const [summary, setSummary] = useState<BoqSummaryResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [downloadingPdf, setDownloadingPdf] = useState(false)
  const [downloadingExcel, setDownloadingExcel] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [successMessage, setSuccessMessage] = useState<string | null>(null)

  const loadSummary = useCallback(async () => {
    setLoading(true)
    setErrorMessage(null)
    try {
      const data = await fetchBoqSummary(workspace.estimation.id)
      setSummary(data)
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to compute BOQ summary.'))
    } finally {
      setLoading(false)
    }
  }, [workspace.estimation.id])

  useEffect(() => {
    void loadSummary()
  }, [loadSummary])

  async function handleDownloadPdf() {
    setDownloadingPdf(true)
    setErrorMessage(null)
    setSuccessMessage(null)
    try {
      await downloadLandscapePdf(
        workspace.estimation.id,
        workspace.estimation.estimation_number,
      )
      setSuccessMessage('A3 Horizontal Landscape PDF exported and workflow marked COMPLETED.')
      onExportCompleted()
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to export Landscape PDF.'))
    } finally {
      setDownloadingPdf(false)
    }
  }

  async function handleDownloadExcel() {
    setDownloadingExcel(true)
    setErrorMessage(null)
    setSuccessMessage(null)
    try {
      await downloadBoqExcel(
        workspace.estimation.id,
        workspace.estimation.estimation_number,
      )
      setSuccessMessage('Excel BOQ (.xlsx) exported and workflow marked COMPLETED.')
      onExportCompleted()
    } catch (error) {
      setErrorMessage(extractApiErrorMessage(error, 'Failed to export Excel BOQ.'))
    } finally {
      setDownloadingExcel(false)
    }
  }

  if (loading && !summary) {
    return <div className="h-72 animate-pulse rounded-xl border border-slate-200 bg-white" />
  }

  return (
    <div className="space-y-5">
      {errorMessage && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {errorMessage}
        </div>
      )}
      {successMessage && (
        <div className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>{successMessage}</span>
        </div>
      )}

      {/* Primary Download Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#0f2952]/20 bg-[#0f2952] px-6 py-5 text-white shadow-sm">
        <div>
          <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-amber-300">
            Stage 5 · Client-Ready Deliverables
          </span>
          <h2 className="mt-1 text-lg font-semibold">
            DWEX Estimation Export Center — {workspace.estimation.estimation_number}
          </h2>
          <p className="mt-0.5 text-xs text-sky-200">
            1:1 ISO A3 Horizontal Landscape PDF (78% Color-Coded Plot | 22% Legend &amp; DWEX Stamp)
            + Multi-Sheet Excel BOQ
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onBackToSheet}
            className="rounded-lg border border-white/25 bg-white/10 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-white/20"
          >
            ← Back to Sheet
          </button>
          <button
            type="button"
            disabled={downloadingPdf}
            onClick={() => void handleDownloadPdf()}
            className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-4 py-2.5 text-xs font-bold text-slate-950 shadow-xs transition hover:bg-amber-300 disabled:opacity-60"
          >
            <FileDown className="h-4 w-4" />
            {downloadingPdf
              ? 'Generating A3 PDF...'
              : 'Download Horizontal Color-Coded Plot (A3 Landscape PDF)'}
          </button>
          <button
            type="button"
            disabled={downloadingExcel}
            onClick={() => void handleDownloadExcel()}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2.5 text-xs font-bold text-white shadow-xs transition hover:bg-emerald-400 disabled:opacity-60"
          >
            <FileSpreadsheet className="h-4 w-4" />
            {downloadingExcel
              ? 'Generating Excel...'
              : 'Download Area & Cost BOQ Breakdown (Excel .xlsx)'}
          </button>
        </div>
      </div>

      {/* 4 Engineering & Commercial KPI Cards */}
      {summary && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="flex items-center justify-between text-slate-500">
                <span className="text-[11px] font-bold uppercase tracking-wider">
                  Max Required Drawdown
                </span>
                <Droplets className="h-4 w-4 text-[#0f2952]" />
              </div>
              <p className="mt-2 font-mono text-2xl font-bold text-[#0f2952]">
                {summary.max_drawdown_m} m
              </p>
              <p className="mt-1 font-mono text-[11px] text-slate-500">
                GWT: {summary.natural_water_level_dmd} M DMD
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="flex items-center justify-between text-slate-500">
                <span className="text-[11px] font-bold uppercase tracking-wider">
                  Total Dewatering Net Area
                </span>
                <Maximize className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="mt-2 font-mono text-2xl font-bold text-slate-900">
                {formatNumber(summary.total_net_area_sqm)} m²
              </p>
              <p className="mt-1 font-mono text-[11px] text-slate-500">
                Active Perimeter: {formatNumber(summary.total_perimeter_m)} m
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="flex items-center justify-between text-slate-500">
                <span className="text-[11px] font-bold uppercase tracking-wider">
                  Recommended System
                </span>
                <Wrench className="h-4 w-4 text-indigo-600" />
              </div>
              <p className="mt-2 text-base font-bold leading-snug text-slate-900">
                {summary.overall_recommended_system}
              </p>
              <p className="mt-1 font-mono text-[11px] text-slate-500">
                Est. {summary.total_equipment_count} pump/well unit(s)
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="flex items-center justify-between text-slate-500">
                <span className="text-[11px] font-bold uppercase tracking-wider">
                  Tentative Total Cost
                </span>
                <Coins className="h-4 w-4 text-amber-600" />
              </div>
              <p className="mt-2 font-mono text-2xl font-bold text-emerald-700">
                AED {formatNumber(summary.total_tentative_cost_aed)}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Subject to site pump test &amp; mobilization
              </p>
            </div>
          </div>

          <BoqSummaryTable summary={summary} />
        </>
      )}
    </div>
  )
}
