/// <reference types="vite/client" />

/**
 * Strictly typed public client environment variables exposed by Vite.
 *
 * SECURITY RULE: Only intentionally public, non-secret `VITE_*` variables may be declared here.
 * Never add API keys, private keys, database credentials, or bearer tokens to `frontend/`.
 */
interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
