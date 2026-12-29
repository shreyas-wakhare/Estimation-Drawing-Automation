/**
 * Shared numeric parsing, formatting, and geotechnical elevation calculation helpers.
 * Reused across Stage 1A (`SiteParametersForm`), Stage 3 (`EngineerReviewPage`,
 * `LevelsReviewTable`, `PileVerificationTable`, `Condition2DefaultsStrip`), so Condition 1
 * and Condition 2 never drift in decimal validation or display precision.
 */

const STRICT_DECIMAL_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/

/**
 * Safely parse a raw decimal draft string to a finite number without mutating input state.
 * Returns `null` for incomplete or non-numeric strings (`""`, `"-"`, `"+"`, `"."`, `"abc"`).
 */
export function parseFiniteNumber(raw: string | null | undefined): number | null {
  if (raw == null) {
    return null
  }
  const trimmed = raw.trim()
  if (!trimmed || !STRICT_DECIMAL_RE.test(trimmed)) {
    return null
  }
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}

/**
 * Normalize a valid decimal string to 2 fixed decimal places on input blur,
 * leaving empty or invalid drafts untouched so inline error feedback stays visible.
 */
export function formatBlurDecimal(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) {
    return ''
  }
  const parsed = parseFiniteNumber(trimmed)
  return parsed !== null ? parsed.toFixed(2) : raw
}

/** Format a signed metric value (e.g., `+2.00 M DMD` or `-3.60 M DMD`). */
export function formatSignedMeter(
  value: string | number | null | undefined,
  unit = 'M DMD',
): string {
  if (value === null || value === undefined || value === '') {
    return '—'
  }
  const num = typeof value === 'number' ? value : parseFiniteNumber(value)
  if (num === null) {
    return unit ? `${value} ${unit}` : String(value)
  }
  const sign = num >= 0 ? '+' : ''
  return unit ? `${sign}${num.toFixed(2)} ${unit}` : `${sign}${num.toFixed(2)}`
}

/** Compute live required dewatering drawdown `max(0, GWT - Excavation Level)` in meters. */
export function computeLiveDrawdown(gwtText: string, levelText: string): string {
  const gwt = parseFiniteNumber(gwtText)
  const lvl = parseFiniteNumber(levelText)
  if (gwt === null || lvl === null) {
    return '—'
  }
  const diff = Math.max(0, gwt - lvl)
  return diff.toFixed(2)
}

export interface PileExcavationPreviewInput {
  topText: string
  thicknessText: string
  pccText: string
  roadbaseText: string
  offsetText: string
  explicitDmd?: boolean
}

export interface PileExcavationPreviewResult {
  computedDmd: string | null
  formulaText: string
}

/**
 * Live client-side preview matching backend `compute_condition2_excavation_level`:
 *   Excavation Level (DMD) = Top Level - |Thickness| - |PCC| - |Roadbase| (+ Offset if local)
 */
export function computePileExcavationPreview(
  input: PileExcavationPreviewInput,
): PileExcavationPreviewResult {
  const top = parseFiniteNumber(input.topText)
  const thk = parseFiniteNumber(input.thicknessText)
  const pcc = parseFiniteNumber(input.pccText) ?? 0
  const rb = parseFiniteNumber(input.roadbaseText) ?? 0
  const offset = input.explicitDmd ? 0 : (parseFiniteNumber(input.offsetText) ?? 0)

  if (top === null || thk === null || thk < 0 || pcc < 0 || rb < 0) {
    return {
      computedDmd: null,
      formulaText: 'Enter valid Top Level & Thickness (and non-negative PCC/Roadbase) to compute DMD.',
    }
  }

  const rawExc = top - Math.abs(thk) - Math.abs(pcc) - Math.abs(rb)
  const dmdExc = rawExc + offset
  const dmdStr = dmdExc.toFixed(2)
  const rbPart = rb > 0 ? ` − RB (${rb.toFixed(2)})` : ''
  const offPart =
    !input.explicitDmd && Math.abs(offset) >= 0.005
      ? ` + Offset (${offset >= 0 ? '+' : ''}${offset.toFixed(2)})`
      : ''
  return {
    computedDmd: dmdStr,
    formulaText: `Top (${top >= 0 ? '+' : ''}${top.toFixed(2)}) − Thk (${thk.toFixed(2)}) − PCC (${pcc.toFixed(2)})${rbPart}${offPart} = ${dmdExc >= 0 ? '+' : ''}${dmdStr} M DMD`,
  }
}
