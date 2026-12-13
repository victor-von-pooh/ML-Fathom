import type { Source } from '../api/types'

/**
 * 登録したデータを, 登録した日時の新しい順に並べる. 日時が同じ物は元の順 (バックエンドの新しい順)
 * のまま
 */
export function newestFirst(sources: Source[]): Source[] {
  return [...sources].sort((a, b) =>
    a.created_at === b.created_at ? 0 : a.created_at < b.created_at ? 1 : -1,
  )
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
 * 登録した日時を「12/14 03:32」の形にする. 今年でなければ「2025/12/14 03:32」. 読めない値は
 * そのまま返す (created_at は時差の無いその場の時刻)
 */
export function registeredAt(createdAt: string, now: Date = new Date()): string {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(createdAt)
  if (!match) return createdAt
  const [, year, month, day, hour, minute] = match
  const date = `${Number(month)}/${Number(day)} ${hour}:${minute}`
  return Number(year) === now.getFullYear() ? date : `${year}/${date}`
}
