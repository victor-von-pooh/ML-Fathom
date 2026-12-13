/**
 * 画面に出す日本語の名前 (バックエンドの `/api/names` が返す表)
 *
 * 名前は値を決めているライブラリが持つ (タスクは ML-Quest, 前処理の手順と列の型とデータの種類は
 * ML-EDA). 画面は名前の表を持たず, 起動のときに 1 回読んだ表から引く. 読み込む前と, 表に無い
 * キーは, キーをそのまま出す
 */
export interface Names {
  /** タスクの名前 (キーは問題の設定とレシピの task) */
  tasks: Record<string, string>
  /** 前処理の手順の名前 (キーは ML-EDA の手順の名前 op) */
  steps: Record<string, string>
  /** 列の型の名前 (キーは分析の結果の列の type) */
  types: Record<string, string>
  /** データの種類の名前 (キーはデータの kind) */
  kinds: Record<string, string>
}

/** 読み込む前の空の表 */
const EMPTY: Names = { tasks: {}, steps: {}, types: {}, kinds: {} }

let current: Names = EMPTY
const listeners = new Set<() => void>()

/** 読んだ名前の表を置き, 描き直すように通知する (欠けた表は空のまま) */
export function setNames(next: Partial<Names>): void {
  current = { ...EMPTY, ...next }
  for (const listener of listeners) listener()
}

/** 今の名前の表 (useSyncExternalStore で描き直すため, 置き直すまで同じもの) */
export function getNames(): Names {
  return current
}

/** 名前の表が置き直されたときに呼ぶ関数を足す (戻り値で外す) */
export function subscribeNames(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** 表からキーの名前を引く (表に無いキーはそのまま) */
function lookup(table: Record<string, string>, key: string): string {
  return Object.hasOwn(table, key) ? table[key]! : key
}

/** 前処理の手順の日本語の名前 */
export function stepName(op: string): string {
  return lookup(current.steps, op)
}

/** タスクの日本語の名前 */
export function taskName(task: string): string {
  return lookup(current.tasks, task)
}

/** 列の型の日本語の名前 */
export function typeName(type: string): string {
  return lookup(current.types, type)
}

/** データの種類の日本語の名前 */
export function kindName(kind: string): string {
  return lookup(current.kinds, kind)
}
