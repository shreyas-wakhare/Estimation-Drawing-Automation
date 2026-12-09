import { apiClient } from '../../shared/apiClient'
import type {
  ApplyDatumOffsetRequest,
  ApproveLevelsPayload,
  EstimationWorkspace,
} from '../../shared/types/estimation'

export async function fetchWorkspace(estimationId: string): Promise<EstimationWorkspace> {
  const { data } = await apiClient.get<EstimationWorkspace>(
    `/api/estimations/${estimationId}/workspace`,
  )
  return data
}

export async function applyDatumOffset(
  estimationId: string,
  payload: ApplyDatumOffsetRequest,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.post<EstimationWorkspace>(
    `/api/estimations/${estimationId}/apply-datum-offset`,
    payload,
  )
  return data
}

export async function approveLevels(
  estimationId: string,
  payload: ApproveLevelsPayload,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.put<EstimationWorkspace>(
    `/api/estimations/${estimationId}/approve-levels`,
    payload,
  )
  return data
}
