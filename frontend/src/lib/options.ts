import type { Source } from '../api/types'
import { sameContent } from './same'

// 書いた値の形まで読み方に効く設定 (見出しの行が無いことを表す null と, 数の名前のシート)
const EXACT = new Set(['header', 'sheet'])

/** 読み込みの設定の 1 項目が, 同じ読み方になるか (空と未指定, 数と同じ数の文字は同じ読み方になる) */
function sameOption(key: string, left: unknown, right: unknown): boolean {
  if (EXACT.has(key)) return JSON.stringify(left) === JSON.stringify(right)
  const [a, b] = [left, right].map((value) => (value === '' ? null : (value ?? null)))
  // 空白だけの文字は数の 0 と同じにしない
  if (typeof a === 'number' && typeof b === 'string') return b.trim() !== '' && a === Number(b)
  if (typeof a === 'string' && typeof b === 'number') return sameOption(key, b, a)
  return sameContent(a, b)
}

/** 読み方の違う項目の数 */
function countChanged(options: Record<string, unknown>, base: Record<string, unknown>): number {
  const keys = new Set([...Object.keys(options), ...Object.keys(base)])
  return [...keys].filter((key) => !sameOption(key, options[key], base[key])).length
}

/**
 * 読み込みの設定のうち, ユーザーが既定から変えた項目の数 (データの画面の「調整する」の要約に出す).
 * 問題の設定から始めたデータは, 問題の設定の読み方 (`problem_load.options`) を既定と見て, それと違う項目だけを数える.
 * 問題の設定の読み方は始めたときに入るので, 触っていない項目を「変えた」と数えないため.
 * 記録の無いデータ (問題から始めていないか, 記録を持つ前に始めた) は, 入っている項目を全て数える
 *
 * @param source - 登録したデータ
 */
export function changedOptions(source: Pick<Source, 'options' | 'problem_load'>): number {
  const base = source.problem_load?.options
  if (!base) return Object.keys(source.options).length
  return countChanged(source.options, base)
}

/**
 * 始めたときの通知を求めた後に, データの分析の画面で読み方を変えたか.
 * 問題の設定から読み直すと通知も求め直すので, 変えて残した設定があっても古くならない.
 * 読み方の記録が無いデータは比べられないので, 変えていないとする
 *
 * @param source - 登録したデータ
 */
export function notesOutdated(
  source: Pick<Source, 'loader' | 'options' | 'problem_load'>,
): boolean {
  const load = source.problem_load
  const noted = load?.noted ?? { loader: load?.used_loader, options: load?.options }
  if (!noted.options) return false
  return (
    (noted.loader !== undefined && noted.loader !== source.loader) ||
    countChanged(source.options, noted.options) > 0
  )
}
