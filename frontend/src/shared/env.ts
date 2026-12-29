/**
 * Centralized, validated public frontend environment configuration.
 *
 * Security rules:
 * - Reads `import.meta.env.VITE_*` exclusively inside this module.
 * - Never exposes secrets, private keys, or credentials in the browser bundle.
 * - Fails fast in production builds (`import.meta.env.PROD`) when `VITE_API_BASE_URL`
 *   is missing, malformed, or contains embedded credentials.
 */

const DEV_DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000'

function resolveApiBaseUrl(): string {
  const rawValue = import.meta.env.VITE_API_BASE_URL?.trim() ?? ''

  if (!rawValue) {
    if (import.meta.env.PROD) {
      throw new Error(
        'Missing required frontend environment variable VITE_API_BASE_URL for production build. ' +
          'Configure VITE_API_BASE_URL (e.g., https://api.example.com) before building.',
      )
    }
    return DEV_DEFAULT_API_BASE_URL
  }

  let parsed: URL
  try {
    parsed = new URL(rawValue)
  } catch {
    throw new Error(
      `Invalid VITE_API_BASE_URL value "${rawValue}": must be a valid http:// or https:// URL.`,
    )
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(
      `Invalid VITE_API_BASE_URL protocol "${parsed.protocol}": only http: and https: are allowed.`,
    )
  }

  if (parsed.username || parsed.password) {
    throw new Error(
      'VITE_API_BASE_URL must not contain embedded credentials (username/password).',
    )
  }

  return rawValue.replace(/\/+$/, '')
}

export const clientEnv = Object.freeze({
  apiBaseUrl: resolveApiBaseUrl(),
})

export const API_BASE_URL: string = clientEnv.apiBaseUrl
