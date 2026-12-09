import { useState, type ChangeEvent, type DragEvent } from 'react'
import { FileText, UploadCloud, X } from 'lucide-react'

interface FileDropzoneProps {
  id: string
  title: string
  subtitle: string
  accept: string
  allowedExtensions: string[]
  multiple?: boolean
  stagedFiles: File[]
  onFilesSelected: (files: File[]) => void
  onRemoveStaged: (index: number) => void
  disabled?: boolean
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function FileDropzone({
  id,
  title,
  subtitle,
  accept,
  allowedExtensions,
  multiple = false,
  stagedFiles,
  onFilesSelected,
  onRemoveStaged,
  disabled = false,
}: FileDropzoneProps) {
  const [isDragging, setIsDragging] = useState(false)
  const [localError, setLocalError] = useState<string | null>(null)

  function filterAndAccept(rawList: FileList | null) {
    if (!rawList || rawList.length === 0) {
      return
    }
    const valid: File[] = []
    const rejected: string[] = []
    for (const file of Array.from(rawList)) {
      const lower = file.name.toLowerCase()
      const ok = allowedExtensions.some((ext) => lower.endsWith(ext))
      if (ok) {
        valid.push(file)
      } else {
        rejected.push(file.name)
      }
    }
    if (rejected.length > 0) {
      setLocalError(
        `Rejected unsupported file(s): ${rejected.join(', ')}. Allowed: ${allowedExtensions.join(', ')}.`,
      )
    } else {
      setLocalError(null)
    }
    if (valid.length > 0) {
      onFilesSelected(multiple ? valid : [valid[0]])
    }
  }

  function handleDragOver(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    if (!disabled) {
      setIsDragging(true)
    }
  }

  function handleDragLeave(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setIsDragging(false)
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setIsDragging(false)
    if (!disabled) {
      filterAndAccept(event.dataTransfer.files)
    }
  }

  function handleInputChange(event: ChangeEvent<HTMLInputElement>) {
    filterAndAccept(event.target.files)
    event.target.value = ''
  }

  return (
    <div className="space-y-2.5">
      <label
        htmlFor={id}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-5 py-6 text-center transition ${
          disabled
            ? 'cursor-not-allowed border-slate-200 bg-slate-50 opacity-60'
            : isDragging
              ? 'border-[#0f2952] bg-sky-50'
              : 'border-slate-300 bg-slate-50/70 hover:border-[#0f2952]/60 hover:bg-slate-50'
        }`}
      >
        <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#0f2952]/10 text-[#0f2952]">
          <UploadCloud className="h-5 w-5" />
        </div>
        <p className="mt-3 text-sm font-semibold text-slate-900">{title}</p>
        <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
        <span className="mt-3 inline-flex items-center rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-slate-700 shadow-2xs">
          Browse {multiple ? 'Files' : 'File'} or Drag &amp; Drop
        </span>
        <input
          id={id}
          type="file"
          accept={accept}
          multiple={multiple}
          disabled={disabled}
          onChange={handleInputChange}
          className="sr-only"
        />
      </label>

      {localError && (
        <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {localError}
        </p>
      )}

      {stagedFiles.length > 0 && (
        <ul className="space-y-1.5">
          {stagedFiles.map((file, idx) => (
            <li
              key={`${file.name}-${file.size}-${idx}`}
              className="flex items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs"
            >
              <div className="flex min-w-0 items-center gap-2">
                <FileText className="h-4 w-4 shrink-0 text-amber-700" />
                <span className="truncate font-medium text-slate-800">{file.name}</span>
                <span className="shrink-0 font-mono text-[11px] text-slate-500">
                  ({formatFileSize(file.size)})
                </span>
                <span className="shrink-0 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                  Queued
                </span>
              </div>
              <button
                type="button"
                disabled={disabled}
                onClick={() => onRemoveStaged(idx)}
                className="rounded p-1 text-slate-400 hover:bg-amber-100 hover:text-slate-700 disabled:opacity-50"
                aria-label={`Remove ${file.name}`}
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
