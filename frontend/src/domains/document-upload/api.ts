import { apiClient } from '../../shared/apiClient'
import type {
  Condition1SubMode,
  CropPlotRequest,
  DocumentListResponse,
  DrawingExtractionMode,
  EstimationWorkspace,
  ExtractionRequest,
  SiteParametersRequest,
} from '../../shared/types/estimation'

export async function saveSiteParameters(
  estimationId: string,
  payload: SiteParametersRequest,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.put<EstimationWorkspace>(
    `/api/estimations/${estimationId}/site-parameters`,
    payload,
  )
  return data
}

export async function fetchDocuments(estimationId: string): Promise<DocumentListResponse> {
  const { data } = await apiClient.get<DocumentListResponse>(
    `/api/estimations/${estimationId}/documents`,
  )
  return data
}

export async function uploadDocuments(
  estimationId: string,
  params: {
    soilReport: File | null
    structuralDrawings: File[]
    extractionMode: DrawingExtractionMode
    onProgress?: (percent: number) => void
  },
): Promise<DocumentListResponse> {
  const formData = new FormData()
  formData.append('extraction_mode', params.extractionMode)

  if (params.soilReport) {
    formData.append('soil_report', params.soilReport)
  }
  for (const file of params.structuralDrawings) {
    formData.append('structural_drawings', file)
  }

  const { data } = await apiClient.post<DocumentListResponse>(
    `/api/estimations/${estimationId}/documents`,
    formData,
    {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 300_000,
      onUploadProgress: (progressEvent) => {
        if (!params.onProgress) {
          return
        }
        const total = progressEvent.total ?? 0
        if (total > 0) {
          const pct = Math.min(99, Math.round((progressEvent.loaded * 100) / total))
          params.onProgress(pct)
        }
      },
    },
  )
  params.onProgress?.(100)
  return data
}

export async function deleteDocument(
  estimationId: string,
  documentId: string,
): Promise<DocumentListResponse> {
  const { data } = await apiClient.delete<DocumentListResponse>(
    `/api/estimations/${estimationId}/documents/${documentId}`,
  )
  return data
}

export async function runExtraction(
  estimationId: string,
  extractionMode?: DrawingExtractionMode,
  condition1SubMode?: Condition1SubMode,
): Promise<EstimationWorkspace> {
  const payload: ExtractionRequest = {}
  if (extractionMode) {
    payload.extraction_mode = extractionMode
  }
  if (condition1SubMode) {
    payload.condition1_sub_mode = condition1SubMode
  }
  const { data } = await apiClient.post<EstimationWorkspace>(
    `/api/estimations/${estimationId}/extract`,
    payload,
    { timeout: 300_000 },
  )
  return data
}

export async function cropPlotArea(
  estimationId: string,
  payload: CropPlotRequest,
): Promise<EstimationWorkspace> {
  const { data } = await apiClient.post<EstimationWorkspace>(
    `/api/estimations/${estimationId}/crop-plot`,
    payload,
    { timeout: 300_000 },
  )
  return data
}
