import type { Source } from '../api/types'

/**
 * 登録したデータを, 登録した日時の新しい順に並べる. 日時が同じ物は元の順 (バックエンドの新しい順)
 * のまま
 */
export function newestFirst(sources: Source[]): Source[] {
  // 日時の無い古い登録は最も古いものとして扱う (並びを決まった形にするため)
  return [...sources].sort((a, b) => {
    const left = a.created_at ?? ''
    const right = b.created_at ?? ''
    return left === right ? 0 : left < right ? 1 : -1
  })
}

/**
 * 一覧に出す段 (「2 段目「傘」」. 名前が既定の「N 段目」なら「1 段目」のように番号だけ). ML-Studio の
 * 段の欄, ML-Pathfinder の partTitle, ML-Provide の partTitleOf と同じ形. 段の順が分からなければ
 * (問題が読めないか段が無くなった) 名前だけ. 段に分けた問題から始めていなければ null
 */
export function partTitleOf(source: Source): string | null {
  const name = source.problem_part
  if (!name) return null
  const index = source.problem_part_index
  if (index == null) return name
  const order = `${index + 1} 段目`
  return name === order ? order : `${order}「${name}」`
}

/** 同じ問題の同じ段から始めた登録をまとめる鍵 (問題から始めていなければ null) */
function problemKey(source: Source): string | null {
  if (!source.problem) return null
  return `${source.problem}\u0000${source.problem_part ?? ''}`
}

/**
 * 同じ問題の同じ段から始めた登録が 2 つ以上あるとき, 最も新しいもの以外の ID を返す
 * (一覧で「前に始めた登録」と出すため). 比べるのは渡した全ての登録
 */
export function olderStarts(sources: Source[]): Set<string> {
  const seen = new Set<string>()
  const older = new Set<string>()
  for (const source of newestFirst(sources)) {
    const key = problemKey(source)
    if (key === null) continue
    if (seen.has(key)) older.add(source.id)
    else seen.add(key)
  }
  return older
}

/**
 * 学習のプロジェクトへ書き出した登録のうち, 同じ書き出し先 (project_dataset) を持つものの中で最も
 * 新しい登録の ID を返す (一覧で「書き出し済み」と出すため). 上書きして書き出すと, 書き出し先の
 * 中身は新しい方のレシピで書き換わるので, 古い登録には出さない
 */
export function exportedSources(sources: Source[]): Set<string> {
  const seen = new Set<string>()
  const exported = new Set<string>()
  for (const source of newestFirst(sources)) {
    if (!source.project_dataset || seen.has(source.project_dataset)) continue
    seen.add(source.project_dataset)
    exported.add(source.id)
  }
  return exported
}

/**
 * 登録した日時を「12/14 03:32」の形にする. 今年でなければ「2025/12/14 03:32」. 読めない値は
 * そのまま返し, 無ければ空を返す (created_at は時差の無いその場の時刻)
 */
export function registeredAt(createdAt: string | undefined, now: Date = new Date()): string {
  // 日時の無い古い登録は空 (画面は日時を出さない)
  if (!createdAt) return ''
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(createdAt)
  if (!match) return createdAt
  const [, year, month, day, hour, minute] = match
  const date = `${Number(month)}/${Number(day)} ${hour}:${minute}`
  return Number(year) === now.getFullYear() ? date : `${year}/${date}`
}
