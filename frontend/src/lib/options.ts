import type { Source } from '../api/types'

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
  const keys = new Set([...Object.keys(source.options), ...Object.keys(base)])
  let count = 0
  for (const key of keys) {
    if (JSON.stringify(source.options[key] ?? null) !== JSON.stringify(base[key] ?? null))
      count += 1
  }
  return count
}
