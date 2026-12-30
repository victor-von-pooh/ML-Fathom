import type { ColumnMark, ColumnMarks } from './besideEdit'

// データごとの, 表の列を足したときに手順を変えた所 (ページを読み込み直した後に列を外しても, 元のレシ
// ピに戻るように, 編集中のレシピと同じくブラウザに保存する. 保存できない環境では開いている間だけ)
const opened = new Map<string, ColumnMarks>()

/** ブラウザに保存する鍵 */
function storageKey(id: string): string {
  return `ml-fathom:beside:${id}`
}

/** ブラウザに保存した記録を消す */
function removeSaved(id: string): void {
  try {
    window.localStorage.removeItem(storageKey(id))
  } catch {
    // 保存できない環境では, 残っているものも無い
  }
}

/** 1 列の記録の形か */
function isMark(value: unknown): value is ColumnMark {
  const mark = value as ColumnMark | null
  return (
    Array.isArray(mark?.put) &&
    Array.isArray(mark.taken) &&
    mark.put.every((item) => typeof item?.step?.op === 'string') &&
    mark.taken.every((item) => typeof item?.at === 'number' && typeof item.step?.op === 'string')
  )
}

/** データの, 表の列を足したときに手順を変えた所を読む (形が違うものは捨てる) */
export function readMarks(id: string): ColumnMarks {
  try {
    const text = window.localStorage.getItem(storageKey(id))
    // 別のタブで足した列も外せるように, 保存したものを毎回読む
    const found = Object.entries((text ? JSON.parse(text) : {}) as object)
    return text
      ? Object.fromEntries(found.filter(([, mark]) => isMark(mark)))
      : (opened.get(id) ?? {})
  } catch {
    return opened.get(id) ?? {}
  }
}

/** データの, 表の列を足したときに手順を変えた所を保存する */
export function writeMarks(id: string, marks: ColumnMarks): void {
  opened.set(id, marks)
  try {
    window.localStorage.setItem(storageKey(id), JSON.stringify(marks))
  } catch {
    // 保存できなくても, 開いている間は残る. 前に保存した記録は, 今の記録より先に読まれるので消す
    removeSaved(id)
  }
}

/** データの登録を外したときに, 保存した記録も捨てる */
export function clearMarks(id: string): void {
  opened.delete(id)
  removeSaved(id)
}
