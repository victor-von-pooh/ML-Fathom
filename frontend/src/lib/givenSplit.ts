import type { Profile, Recipe, TrainPart, WrittenSplit } from '../api/types'

/** 列に書いた分け方で分ける分割 (ML-EDA の split.method) */
export const GIVEN = 'given'

/** 分割の名前の, 画面での呼び方 */
const SIDES: Record<string, string> = { train: '学習用', valid: '検証用', test: 'テスト用' }

/** 分け方を書いた列の候補 (目的変数の列は除く) */
export function writtenSplits(profile: Profile, target: string | null | undefined): WrittenSplit[] {
  return (profile.splits ?? []).filter((item) => item.column !== target)
}

/**
 * 分け方の列で分ける分割. 書いてある分け方に検証用が無ければ, 学習用から取る取り方も入れる
 *
 * @param split - 今の分割 (割合, 乱数の種, 正解の無い行の扱いは残す)
 * @param item - 選んだ分け方の列
 */
export function givenSplit(split: Recipe['split'], item: WrittenSplit): Recipe['split'] {
  const { time: _time, from_train: _part, ...rest } = split
  return { ...rest, ...item.split }
}

/**
 * 学習用から検証用に取るときの, 同じ側に入れるまとまりの列を替えた取り方
 *
 * @param part - 今の取り方
 * @param column - まとまりの列 (空なら, まとまりを考えない取り方に戻す)
 * @param draft - 分析の下書きの取り方
 */
export function groupedPart(part: TrainPart, column: string, draft?: TrainPart): TrainPart {
  const { method: _method, column: _column, time: _time, ...rest } = part
  if (column) return { method: 'group', ...rest, column }
  return draft && draft.method !== 'group' ? { ...draft, ...rest } : { method: 'random', ...rest }
}

/** 書いてある分け方の件の数 (例: 学習用 400 件、テスト用 100 件) */
export function sidesText({ counts }: WrittenSplit): string {
  return Object.entries(counts)
    .map(([name, count]) => `${SIDES[name] ?? name} ${count.toLocaleString('ja-JP')} 件`)
    .join('、')
}
