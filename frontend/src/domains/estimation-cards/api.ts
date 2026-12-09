import { apiClient } from '../../shared/apiClient'
import type {
  EstimationCard,
  EstimationCreatePayload,
  EstimationListResponse,
  EstimationUpdatePayload,
} from '../../shared/types/estimation'

export interface HealthResponse {
  status: string
  service: string
}

export async function checkBackendHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>('/health')
  return data
}

export async function fetchEstimations(search?: string): Promise<EstimationListResponse> {
  const params = search && search.trim() ? { search: search.trim() } : undefined
  const { data } = await apiClient.get<EstimationListResponse>('/api/estimations', { params })
  return data
}

export async function fetchEstimationById(estimationId: string): Promise<EstimationCard> {
  const { data } = await apiClient.get<EstimationCard>(`/api/estimations/${estimationId}`)
  return data
}

export async function createEstimation(payload: EstimationCreatePayload): Promise<EstimationCard> {
  const { data } = await apiClient.post<EstimationCard>('/api/estimations', payload)
  return data
}

export async function updateEstimation(
  estimationId: string,
  payload: EstimationUpdatePayload,
): Promise<EstimationCard> {
  const { data } = await apiClient.patch<EstimationCard>(
    `/api/estimations/${estimationId}`,
    payload,
  )
  return data
}

export async function uploadEstimationStamp(
  estimationId: string,
  file: File,
): Promise<EstimationCard> {
  const formData = new FormData()
  formData.append('file', file)
  const { data } = await apiClient.post<EstimationCard>(
    `/api/estimations/${estimationId}/stamp`,
    formData,
    {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    },
  )
  return data
}

export async function deleteEstimation(estimationId: string): Promise<void> {
  await apiClient.delete(`/api/estimations/${estimationId}`)
}
