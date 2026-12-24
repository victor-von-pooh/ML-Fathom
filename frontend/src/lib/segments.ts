import { formatNumber } from './format'
import { SEGMENTS_COLUMN } from './targetSteps'

/** 区間の列の 1 つの区間 (音声の先頭からの秒と種類) */
export interface Segment {
  start: number
  end: number
  label: string
}

/** 要約に並べる区間の数 (残りは数だけ書く) */
const SHOWN_SEGMENTS = 3

/**
 * 区間の列の値 (ML-EDA が書く JSON の文字 `[{"start": 0.5, "end": 1.2, "label": "speech"}]`) を
 * 区間の並びに読む. 区間の並びとして読めなければ null
 */
export function parseSegments(value: unknown): Segment[] | null {
  if (typeof value !== 'string') return null
  let parsed: unknown
  try {
    parsed = JSON.parse(value)
  } catch {
    return null
  }
  if (!Array.isArray(parsed)) return null
  const segments: Segment[] = []
  for (const item of parsed) {
    if (typeof item !== 'object' || item === null) return null
    const { start, end, label } = item as Record<string, unknown>
    if (typeof start !== 'number' || typeof end !== 'number' || typeof label !== 'string') {
      return null
    }
    segments.push({ start, end, label })
  }
  return segments
}

/** 1 つの区間を「speech 0.5–1.2 秒」の形にする */
export function segmentText(segment: Segment): string {
  return `${segment.label} ${formatNumber(segment.start)}–${formatNumber(segment.end)} 秒`
}

/**
 * 区間の並びの短い要約. 区間が無ければ「区間なし」, あれば「2 区間: speech 0.1–0.8 秒、…」
 * (先頭の 3 つまで. 残りは数だけ)
 */
export function segmentsSummary(segments: Segment[]): string {
  if (segments.length === 0) return '区間なし'
  const shown = segments.slice(0, SHOWN_SEGMENTS).map(segmentText).join('、')
  const rest = segments.length - SHOWN_SEGMENTS
  return `${segments.length} 区間: ${shown}${rest > 0 ? ` ほか ${rest} 区間` : ''}`
}

/**
 * 表の 1 つの値を, 区間の列なら読める形にする (音声のデータの列 segments で, 区間の並びとして
 * 読めるときだけ). text は表に出す要約, title は全ての区間を 1 行ずつ並べたもの. 区間の列で
 * なければ null
 */
export function segmentsCell(
  kind: string,
  column: string,
  value: unknown,
): { text: string; title: string } | null {
  if (kind !== 'audio' || column !== SEGMENTS_COLUMN) return null
  const segments = parseSegments(value)
  if (!segments) return null
  return {
    text: segmentsSummary(segments),
    title: segments.length === 0 ? '区間なし' : segments.map(segmentText).join('\n'),
  }
}
