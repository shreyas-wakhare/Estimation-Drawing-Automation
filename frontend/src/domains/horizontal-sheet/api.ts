import { apiClient } from '../../shared/apiClient'
import type { EstimationWorkspace, NormalizedPoint } from '../../shared/types/estimation'

export interface CreatePlotZonePayload {
  level_id: string
  points: NormalizedPoint[]
  source_tag?: string
}

export interface UpdatePlotZonePayload {
  target_level_id?: string
  label_x?: number
  label_y?: number
  polygon_points?: NormalizedPoint[]
  reset_label_position?: boolean
}

export async function createPlotZone(
  estimationId: string,
  payload: CreatePlotZonePayload,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.post<EstimationWorkspace>(
    `/api/estimations/${estimationId}/zones`,
    payload,
  )
  return data
}

export async function updatePlotZone(
  estimationId: string,
  zoneId: string,
  payload: UpdatePlotZonePayload,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.patch<EstimationWorkspace>(
    `/api/estimations/${estimationId}/zones/${zoneId}`,
    payload,
  )
  return data
}

export async function reassignZoneLevel(
  estimationId: string,
  zoneId: string,
  targetLevelId: string,
): Promise<EstimationWorkspace> {
  return updatePlotZone(estimationId, zoneId, { target_level_id: targetLevelId })
}

export async function deletePlotZone(
  estimationId: string,
  zoneId: string,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.delete<EstimationWorkspace>(
    `/api/estimations/${estimationId}/zones/${zoneId}`,
  )
  return data
}

export async function autoArrangeLabels(estimationId: string): Promise<EstimationWorkspace> {
  const { data } = await apiClient.post<EstimationWorkspace>(
    `/api/estimations/${estimationId}/zones/auto-arrange-labels`,
  )
  return data
}
