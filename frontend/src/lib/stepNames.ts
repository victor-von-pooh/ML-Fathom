import YAML from 'yaml'

import type { RecipeStep } from '../api/types'
import { paramName } from './names'
import { choiceName } from './stepChoices'

// 手順と引数, 読み込みと読み込みの設定の名前はバックエンドが返す表から引く (names.ts). 呼ぶ側は
// ここから読んでよい
export { loaderName, optionName, paramName, stepName } from './names'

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
 * 列 (columns, column) を先に出し, 他の引数を「日本語の名前 値」で括弧に入れる.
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
    .map(
      ([name, value]) =>
        `${paramName(name, step.op)} ${choiceName(step.op, name, value) ?? valueText(value)}`,
    )
    .join(', ')
  if (!head) return others
  return others ? `${head} (${others})` : head
}
