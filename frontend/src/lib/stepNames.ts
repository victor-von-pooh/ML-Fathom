import YAML from 'yaml'

import type { RecipeStep } from '../api/types'

/**
 * 画面に出す手順の日本語の名前 (キーは ML-EDA の手順の名前 op)
 *
 * 保存するレシピの op は変えない. 名前はこの表の 1 か所にだけ置く
 */
export const STEP_NAMES: Readonly<Record<string, string>> = {
  // 表の手順
  drop_columns: '列の削除',
  drop_missing: '欠損のある行の削除',
  drop_duplicates: '重複した行の削除',
  normalize_text: '表記ゆれの統一',
  filter_rows: '行の絞り込み',
  cast: '型の変換',
  impute: '欠損の補完',
  clip: '外れ値の切り詰め',
  log: '対数変換',
  standardize: '標準化',
  minmax: '最小最大正規化',
  one_hot: 'ワンホットエンコード',
  label_encode: 'ラベルエンコード',
  datetime_parts: '日時の分解',
  lag: 'ラグと移動平均',
  // 1 件ごとの前処理
  resize: '画像のリサイズ',
  grayscale: 'グレースケール化',
  rgb: 'RGB への変換',
  normalize: '画素の正規化',
  vocabulary: '語彙の作成とトークン化',
  resize_mask: 'マスクのリサイズ',
  sample_points: '点の数の統一',
  normalize_cloud: '点群の正規化',
  resample: 'リサンプリング',
  mix_channels: 'チャンネル数の統一',
  fix_length: '長さの統一',
}

/** 手順の日本語の名前 (表に無い手順は op のまま) */
export function stepName(op: string): string {
  return Object.hasOwn(STEP_NAMES, op) ? STEP_NAMES[op]! : op
}

/** 列を省くと全ての列を見る手順 */
const ROW_DROPS = new Set(['drop_missing', 'drop_duplicates'])

/** 引数の値を 1 行の文字にする */
function valueText(value: unknown): string {
  if (Array.isArray(value)) return value.map(valueText).join(', ')
  if (typeof value === 'string') return value
  return YAML.stringify(value, { flow: true } as never).trim()
}

/**
 * 手順の中身 (どの列に, どの引数でかけるか) の 1 行
 *
 * 列 (columns, column) を先に出し, 他の引数を「名前 値」で括弧に入れる.
 * 当てはめた値 (state) は出さない. 引数が無ければ空の文字
 */
export function stepSummary(step: RecipeStep): string {
  const { op: _op, state: _state, columns, column, ...rest } = step as Record<string, unknown>
  const target = columns ?? column
  const head =
    target === undefined
      ? // 列を省いた行の削除は全ての列を見る
        ROW_DROPS.has(step.op)
        ? '全ての列'
        : ''
      : target === 'auto'
        ? '型から選んだ列'
        : valueText(target)
  const others = Object.entries(rest)
    .filter(([, value]) => value !== undefined && value !== null)
    .map(([name, value]) => `${name} ${valueText(value)}`)
    .join(', ')
  if (!head) return others
  return others ? `${head} (${others})` : head
}
