import { apiClient } from '../../shared/apiClient'
import type {
  ApplyDatumOffsetRequest,
  ApproveLevelsPayload,
  Condition2DefaultsUpdateRequest,
  CreatePileItemRequest,
  EstimationWorkspace,
  UpdatePileItemRequest,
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

export async function updateCondition2Defaults(
  estimationId: string,
  payload: Condition2DefaultsUpdateRequest,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.put<EstimationWorkspace>(
    `/api/estimations/${estimationId}/pile-defaults`,
    payload,
  )
  return data
}

export async function createCondition2Pile(
  estimationId: string,
  payload: CreatePileItemRequest,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.post<EstimationWorkspace>(
    `/api/estimations/${estimationId}/piles`,
    payload,
  )
  return data
}

export async function updateCondition2Pile(
  estimationId: string,
  pileId: string,
  payload: UpdatePileItemRequest,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.patch<EstimationWorkspace>(
    `/api/estimations/${estimationId}/piles/${pileId}`,
    payload,
  )
  return data
}

export async function deleteCondition2Pile(
  estimationId: string,
  pileId: string,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.delete<EstimationWorkspace>(
    `/api/estimations/${estimationId}/piles/${pileId}`,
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
