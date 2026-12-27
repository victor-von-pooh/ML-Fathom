import type { Shape } from '../api/types'
import { initialDraft, isShaped, namesFrom, widthOf } from './shape'

// 表に整える設定のキー (lib/shape.ts は写しなので, そちらは直さずにここに持つ)
const SHAPE_KEYS = new Set(['header_row', 'data_start', 'columns', 'names', 'headers', 'derive'])

// 「読み方」で選ぶ列 (時刻の列と文の列)
const READ_AS_COLUMNS = ['time_column', 'text_column']

/** 作る列の名前 */
function madeNames(options: Record<string, unknown>): string[] {
  const derive = Array.isArray(options.derive) ? options.derive : []
  return derive.flatMap((rule: unknown) =>
    typeof rule === 'object' && rule !== null && 'name' in rule && typeof rule.name === 'string'
      ? [rule.name]
      : [],
  )
}

/** 読み方の設定が作る列の名前 (使う列の名前と作る列の名前) */
function shapedNames(options: Record<string, unknown>): string[] {
  const names = Array.isArray(options.names) ? options.names : []
  return [
    ...names.filter((name): name is string => typeof name === 'string'),
    ...madeNames(options),
  ]
}

/** 今の読み方で読んだ表の, 列の位置ごとの名前 (使っていない列は空の文字) */
function currentNames(shape: Shape, current: Record<string, unknown>): string[] {
  if (isShaped(current)) {
    const draft = initialDraft(shape, current)
    return draft.names.map((name, position) => (draft.used[position] ? name : ''))
  }
  // 表に整える設定が無ければ, 名前は header の行 (空行は数えない. 既定は先頭の行) の文字か,
  // 列の番号 (null)
  if (current.header === null)
    return Array.from({ length: widthOf(shape) }, (_, position) => String(position))
  const lines = shape.rows.flatMap((row, i) => (row.length > 0 ? [i] : []))
  return namesFrom(shape, lines[typeof current.header === 'number' ? current.header : 0] ?? null)
}

/**
 * 文字のまま読む列 (as_written) の名前を, 選んだ読み方の名前に付け替える.
 * 位置で対応させるので, 2 つの列の名前を入れ替えても取り違えない
 */
export function movedWritten(
  current: Record<string, unknown>,
  chosen: Record<string, unknown>,
  shape: Shape,
): { kept: string[]; dropped: string[] } {
  const before = currentNames(shape, current)
  const columns: unknown[] = Array.isArray(chosen.columns) ? chosen.columns : []
  const names: unknown[] = Array.isArray(chosen.names) ? chosen.names : []
  const made = madeNames(chosen)
  // 画面の欄に書いた文字は, 1 つの列の名前か, カンマで区切った名前 (ML-EDA と同じ読み方)
  const value = current.as_written
  const written: unknown[] = Array.isArray(value)
    ? value
    : typeof value !== 'string'
      ? []
      : before.includes(value)
        ? [value]
        : value.split(',').map((name) => name.trim())
  const kept: string[] = []
  const dropped: string[] = []
  for (const name of written) {
    if (typeof name !== 'string' || name === '') continue
    const position = before.indexOf(name)
    const moved = names[columns.indexOf(position)]
    if (typeof moved === 'string') kept.push(moved)
    // 作る列は位置が無いので, 名前で見る
    else if (position < 0 && made.includes(name)) kept.push(name)
    else dropped.push(name)
  }
  return { kept, dropped }
}

/**
 * 今の読み込みの設定から, 表に整える設定と header を外して選んだ読み方を足す
 * (区切り文字や文字コードなどの他の設定は残す. header は表に整える設定と一緒に使えない).
 * 「読み方」で選んだ時刻の列か文の列が新しい列の名前に無ければ, その列と kind を外して
 * 自動に戻す (前の名前を指したままでは読めず, ダイアログの中では直せないため).
 * 文字のまま読む列は, 新しい列の名前に付け替える
 */
export function reshapedOptions(
  current: Record<string, unknown>,
  chosen: Record<string, unknown>,
  shape: Shape,
): Record<string, unknown> {
  const options: Record<string, unknown> = {
    ...Object.fromEntries(
      Object.entries(current).filter(([key]) => key !== 'header' && !SHAPE_KEYS.has(key)),
    ),
    ...chosen,
  }
  const names = shapedNames(chosen)
  for (const key of READ_AS_COLUMNS) {
    const column = options[key]
    if (typeof column === 'string' && !names.includes(column)) {
      delete options[key]
      delete options.kind
    }
  }
  const { kept } = movedWritten(current, chosen, shape)
  if (kept.length > 0) options.as_written = kept
  else delete options.as_written
  return options
}

// ML-EDA が表に整える読み方で読む設定 (shape_given と同じ. derive は入らない)
const GIVEN_KEYS = ['header_row', 'data_start', 'columns', 'names', 'headers']

/** ML-EDA の shape_given と同じく, 表に整える設定があるか (null, 空の文字, 空の並びは無いもの) */
export function shapeGiven(options: Record<string, unknown>): boolean {
  return GIVEN_KEYS.some((key) => {
    const value = options[key]
    return (
      value !== undefined &&
      value !== null &&
      value !== '' &&
      !(Array.isArray(value) && value.length === 0)
    )
  })
}

/**
 * 表に整える設定と一緒に残っている header (無ければ null). blocks は ML-EDA で読めなくなるか
 * (null と infer は指定なしと同じで読める. それ以外は一緒に使えないエラー)
 */
export function strayHeader(
  options: Record<string, unknown>,
): { value: unknown; blocks: boolean } | null {
  if (!Object.hasOwn(options, 'header') || !shapeGiven(options)) return null
  const value = options.header
  return { value, blocks: value !== null && value !== 'infer' }
}
