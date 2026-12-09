import { useState } from 'react'
import type { BoqSummaryResponse } from '../../../shared/types/estimation'

interface BoqSummaryTableProps {
  summary: BoqSummaryResponse
}

function formatAed(value: string): string {
  const parsed = Number.parseFloat(value)
  if (!Number.isFinite(parsed)) {
    return value
  }
  return parsed.toLocaleString('en-AE', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })
}

export function BoqSummaryTable({ summary }: BoqSummaryTableProps) {
  const [activeTab, setActiveTab] = useState<'levels' | 'zones'>('levels')

  return (
    <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Dewatering Area, System Sizing &amp; Tentative BOQ Breakdown
          </h3>
          <p className="text-xs text-slate-500">
            Net areas reflect inner-zone subtraction (e.g., Lift Pits subtracted from enclosing Rafts)
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs font-semibold">
          <button
            type="button"
            onClick={() => setActiveTab('levels')}
            className={`rounded-md px-3 py-1 transition ${
              activeTab === 'levels'
                ? 'bg-white text-[#0f2952] shadow-2xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Level-by-Level BOQ ({summary.levels.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('zones')}
            className={`rounded-md px-3 py-1 transition ${
              activeTab === 'zones'
                ? 'bg-white text-[#0f2952] shadow-2xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Zone-by-Zone Schedule ({summary.zones.length})
          </button>
        </div>
      </div>

      {activeTab === 'levels' ? (
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-bold uppercase tracking-wider text-slate-600">
              <tr>
                <th className="px-4 py-3">Level ID</th>
                <th className="px-4 py-3 text-right">Elevation (M DMD)</th>
                <th className="px-4 py-3 text-right">Drawdown (m)</th>
                <th className="px-4 py-3 text-center">Zones</th>
                <th className="px-4 py-3 text-right">Net Area (m²)</th>
                <th className="px-4 py-3 text-right">Perimeter (m)</th>
                <th className="px-4 py-3">Recommended System</th>
                <th className="px-4 py-3 text-center">Est. Pumps / Wells</th>
                <th className="px-4 py-3 text-right">Tentative Cost (AED)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {summary.levels.map((row) => (
                <tr key={row.level_id} className="hover:bg-slate-50/70">
                  <td className="px-4 py-3 whitespace-nowrap">
                    <span className="inline-flex items-center gap-2 font-mono font-bold text-slate-900">
                      <span
                        className="h-3 w-3 rounded-xs border border-black/15"
                        style={{ backgroundColor: row.color_hex }}
                      />
                      {row.level_id}
                    </span>
                    <p className="mt-0.5 max-w-[160px] truncate text-[10px] text-slate-500">
                      {row.source_member_tag}
                    </p>
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-slate-800">
                    {row.excavation_level_dmd}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-bold text-[#0f2952]">
                    {row.required_drawdown_m}
                  </td>
                  <td className="px-4 py-3 text-center font-mono text-slate-700">
                    {row.zone_count}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-800">
                    {formatAed(row.net_area_sqm)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-800">
                    {formatAed(row.perimeter_m)}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        row.recommended_system === 'Deep Well System'
                          ? 'bg-indigo-50 text-indigo-800 ring-1 ring-indigo-200'
                          : row.recommended_system === 'Wellpoint System'
                            ? 'bg-sky-50 text-sky-800 ring-1 ring-sky-200'
                            : 'bg-slate-100 text-slate-600 ring-1 ring-slate-200'
                      }`}
                    >
                      {row.recommended_system}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-center font-mono text-slate-800">
                    {row.estimated_equipment_count > 0
                      ? `${row.estimated_equipment_count} ${row.equipment_unit_label}`
                      : '—'}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-bold text-slate-900">
                    {formatAed(row.tentative_cost_aed)}
                  </td>
                </tr>
              ))}
            </tbody>
            <tfoot className="border-t-2 border-[#0f2952] bg-sky-50/70 font-bold text-slate-900">
              <tr>
                <td className="px-4 py-3 font-mono">GRAND TOTAL</td>
                <td className="px-4 py-3" />
                <td className="px-4 py-3 text-right font-mono text-[#0f2952]">
                  Max {summary.max_drawdown_m} m
                </td>
                <td className="px-4 py-3 text-center font-mono">{summary.zones.length}</td>
                <td className="px-4 py-3 text-right font-mono">
                  {formatAed(summary.total_net_area_sqm)}
                </td>
                <td className="px-4 py-3 text-right font-mono">
                  {formatAed(summary.total_perimeter_m)}
                </td>
                <td className="px-4 py-3 text-xs text-[#0f2952]">
                  {summary.overall_recommended_system}
                </td>
                <td className="px-4 py-3 text-center font-mono">
                  {summary.total_equipment_count} unit(s)
                </td>
                <td className="px-4 py-3 text-right font-mono text-sm text-[#0f2952]">
                  AED {formatAed(summary.total_tentative_cost_aed)}
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-bold uppercase tracking-wider text-slate-600">
              <tr>
                <th className="px-4 py-3">Zone ID</th>
                <th className="px-4 py-3">Assigned Level</th>
                <th className="px-4 py-3">Source Tag</th>
                <th className="px-4 py-3 text-right">Gross Area (m²)</th>
                <th className="px-4 py-3 text-right">Net Area (m²)</th>
                <th className="px-4 py-3 text-right">Perimeter (m)</th>
                <th className="px-4 py-3 text-right">Drawdown (m)</th>
                <th className="px-4 py-3 text-center">Parent Zone</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {summary.zones.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-slate-500">
                    No individual plot zones recorded for this estimation.
                  </td>
                </tr>
              ) : (
                summary.zones.map((z) => (
                  <tr key={z.zone_id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-2.5 font-mono font-bold text-slate-900">{z.zone_id}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-800">{z.level_id}</td>
                    <td className="px-4 py-2.5 text-slate-700">{z.source_tag}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                      {formatAed(z.gross_area_sqm)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-slate-900">
                      {formatAed(z.net_area_sqm)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-800">
                      {formatAed(z.perimeter_m)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-[#0f2952]">
                      {z.required_drawdown_m}
                    </td>
                    <td className="px-4 py-2.5 text-center font-mono text-slate-500">
                      {z.parent_zone_id ?? '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
