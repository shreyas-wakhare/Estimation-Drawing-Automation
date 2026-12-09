import { apiClient } from '../../shared/apiClient'
import type { BoqSummaryResponse } from '../../shared/types/estimation'

export async function fetchBoqSummary(estimationId: string): Promise<BoqSummaryResponse> {
  const { data } = await apiClient.get<BoqSummaryResponse>(
    `/api/estimations/${estimationId}/summary`,
  )
  return data
}

async function triggerBinaryDownload(url: string, fallbackFilename: string): Promise<void> {
  const response = await apiClient.get<Blob>(url, {
    responseType: 'blob',
    timeout: 120_000,
  })
  const disposition = String(response.headers['content-disposition'] ?? '')
  const match = /filename="?([^"]+)"?/i.exec(disposition)
  const filename = match?.[1] ?? fallbackFilename

  const blobUrl = URL.createObjectURL(response.data)
  const anchor = document.createElement('a')
  anchor.href = blobUrl
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(blobUrl), 2_000)
}

export async function downloadLandscapePdf(
  estimationId: string,
  estimationNumber: string,
): Promise<void> {
  await triggerBinaryDownload(
    `/api/estimations/${estimationId}/export/pdf`,
    `${estimationNumber}_Landscape_Plot.pdf`,
  )
}

export async function downloadBoqExcel(
  estimationId: string,
  estimationNumber: string,
): Promise<void> {
  await triggerBinaryDownload(
    `/api/estimations/${estimationId}/export/excel`,
    `${estimationNumber}_Dewatering_BOQ.xlsx`,
  )
}
