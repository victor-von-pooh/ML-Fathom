// 画像や音声と一緒に置いた表の列と, その音声のレシピの見本
import type { BesideColumn, ColumnInfo, Recipe } from '../api/types'

/** 列の分析 (数の列. 文字で読むので, 型の変換が要る) */
export function column(
  name: string,
  info: Partial<ColumnInfo> = {},
  rest: Partial<BesideColumn> = {},
) {
  return {
    name,
    info: {
      type: 'numeric',
      dtype: 'float64',
      count: 80,
      missing: 0,
      missing_ratio: 0,
      unique: 60,
      min: 0,
      max: 10,
      ...info,
    } as ColumnInfo,
    uses: ['number'],
    cast: { op: 'cast', columns: [name], to: 'float' },
    text_steps: [],
    findings: [],
    notes: [],
    reason: null,
    ...rest,
  } as BesideColumn
}

export const PITCH = column('声の高さ')
export const SHAKE = column('揺れ', { missing: 12, missing_ratio: 0.15 })
export const ROOM = column(
  '部屋',
  { type: 'categorical', dtype: 'str', unique: 3 },
  { uses: ['category'], cast: null },
)
export const NOTE = column(
  '感想',
  { type: 'text', dtype: 'str', unique: 80 },
  { uses: ['text'], cast: null, text_steps: [{ op: 'vocabulary', length: 8 }] },
)
export const DAY = column(
  '録音日',
  { type: 'datetime', dtype: 'datetime64[ns]', missing: 2 },
  { cast: { op: 'cast', columns: ['録音日'], to: 'datetime', format: 'ISO8601' } },
)
/** 値の種類の少ない整数の列 (数としても種類としても使える) */
export const STAGE = column('段階', { unique: 3, missing: 4 }, { uses: ['number', 'category'] })
export const COLUMNS = [PITCH, SHAKE, STAGE, ROOM, NOTE, DAY]

/** 問題から始めた音声の初めのレシピ */
export const RECIPE: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [
    { op: 'drop_columns', columns: ['path'] },
    { op: 'standardize', columns: 'auto' },
  ],
  item_steps: [{ op: 'fix_length', seconds: 1 }],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
}
