import { resolveApiAssetUrl } from '../../../shared/apiClient'
import type { EstimationCard } from '../../../shared/types/estimation'

interface DwexTitleBlockProps {
  estimation: EstimationCard
}

export function DwexTitleBlock({ estimation }: DwexTitleBlockProps) {
  const stampSrc = estimation.sign_and_stamp_enabled
    ? resolveApiAssetUrl(
        estimation.stamp_url ?? `/api/estimations/${estimation.id}/stamp`,
      )
    : null

  return (
    <div className="divide-y divide-slate-900 border-t-2 border-slate-900 bg-white text-[10px] leading-tight">
      <div className="px-2 py-1.5">
        <p className="text-[8px] font-bold tracking-wider text-slate-500 uppercase">Client</p>
        <p className="mt-0.5 line-clamp-2 font-bold text-slate-900">{estimation.client_name}</p>
      </div>

      <div className="px-2 py-1.5">
        <p className="text-[8px] font-bold tracking-wider text-slate-500 uppercase">
          Project Title
        </p>
        <p className="mt-0.5 line-clamp-3 font-bold text-slate-900">{estimation.project_title}</p>
      </div>

      <div className="px-2 py-1.5">
        <p className="text-[8px] font-bold tracking-wider text-slate-500 uppercase">Consultant</p>
        <p className="mt-0.5 truncate font-semibold text-slate-800">{estimation.consultant}</p>
      </div>

      <div className="px-2 py-1.5">
        <p className="text-[8px] font-bold tracking-wider text-slate-500 uppercase">
          Shoring Contractor
        </p>
        <p className="mt-0.5 truncate font-semibold text-slate-800">
          {estimation.shoring_contractor}
        </p>
      </div>

      <div className="bg-slate-50 px-2 py-1.5">
        <p className="text-[8px] font-bold tracking-wider text-slate-500 uppercase">
          Sub-Contractor
        </p>
        <p className="mt-0.5 font-bold text-[#0f2952]">{estimation.sub_contractor}</p>
      </div>

      <div className="px-2 py-1.5">
        <p className="text-[8px] font-bold tracking-wider text-slate-500 uppercase">
          Sign &amp; Stamp
        </p>
        {estimation.sign_and_stamp_enabled && stampSrc ? (
          <div className="mt-1 flex h-14 items-center justify-center overflow-hidden">
            <img
              src={stampSrc}
              alt="DWEX Company Seal and Engineer Signature"
              className="max-h-full max-w-full object-contain"
            />
          </div>
        ) : (
          <p className="py-3 text-center text-[9px] text-slate-400 italic">Not Included</p>
        )}
      </div>

      <div className="grid grid-cols-12 divide-x divide-slate-900 bg-slate-100">
        <div className="col-span-7 px-2 py-1.5">
          <p className="text-[7px] font-bold tracking-wider text-slate-500 uppercase">
            Estimation No.
          </p>
          <p className="mt-0.5 truncate font-mono text-[10px] font-bold text-slate-900">
            {estimation.estimation_number}
          </p>
        </div>
        <div className="col-span-5 px-2 py-1.5">
          <p className="text-[7px] font-bold tracking-wider text-slate-500 uppercase">Date</p>
          <p className="mt-0.5 font-mono text-[10px] font-semibold text-slate-900">
            {estimation.estimation_date}
          </p>
        </div>
      </div>
    </div>
  )
}
