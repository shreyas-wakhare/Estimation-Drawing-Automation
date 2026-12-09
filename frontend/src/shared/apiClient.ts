import axios from 'axios'

export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL?.trim() || 'http://127.0.0.1:8000'

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30_000,
  headers: {
    Accept: 'application/json',
  },
})

export function resolveApiAssetUrl(relativePath: string | null): string | null {
  if (!relativePath) {
    return null
  }
  if (relativePath.startsWith('http://') || relativePath.startsWith('https://')) {
    return relativePath
  }
  const base = API_BASE_URL.replace(/\/+$/, '')
  const path = relativePath.startsWith('/') ? relativePath : `/${relativePath}`
  return `${base}${path}`
}

interface FastApiErrorBody {
  detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>
}

export function extractApiErrorMessage(error: unknown, fallback: string): string {
  if (axios.isAxiosError<FastApiErrorBody>(error)) {
    const detail = error.response?.data?.detail
    if (typeof detail === 'string' && detail.trim()) {
      return detail
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0]
      if (first?.msg) {
        const field = first.loc?.[first.loc.length - 1]
        return field ? `${String(field)}: ${first.msg}` : first.msg
      }
    }
    if (error.message) {
      return error.message
    }
  }
  if (error instanceof Error && error.message) {
    return error.message
  }
  return fallback
}
