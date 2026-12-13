// 表に整える設定のキー (lib/shape.ts は写しなので, そちらは直さずにここに持つ)
const SHAPE_KEYS = new Set(['header_row', 'data_start', 'columns', 'names', 'headers', 'derive'])

// 「読み方」で選ぶ列 (時刻の列と文の列)
const READ_AS_COLUMNS = ['time_column', 'text_column']

/** 読み方の設定が作る列の名前 (使う列の名前と作る列の名前) */
function shapedNames(options: Record<string, unknown>): string[] {
  const names = Array.isArray(options.names) ? options.names : []
  const derive = Array.isArray(options.derive) ? options.derive : []
  return [
    ...names.filter((name): name is string => typeof name === 'string'),
    ...derive.flatMap((rule: unknown) =>
      typeof rule === 'object' && rule !== null && 'name' in rule && typeof rule.name === 'string'
        ? [rule.name]
        : [],
    ),
  ]
}

/**
 * 今の読み込みの設定から, 表に整える設定と header を外して選んだ読み方を足す
 * (区切り文字や文字コードなどの他の設定は残す. header は表に整える設定と一緒に使えない).
 * 「読み方」で選んだ時刻の列か文の列が新しい列の名前に無ければ, その列と kind を外して
 * 自動に戻す (前の名前を指したままでは読めず, ダイアログの中では直せないため)
 */
export function reshapedOptions(
  current: Record<string, unknown>,
  chosen: Record<string, unknown>,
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
