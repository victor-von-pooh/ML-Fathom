/**
 * 画面に出す日本語の名前 (バックエンドの `/api/names` が返す表)
 *
 * 名前は値を決めているライブラリが持つ (タスク, 役割, 指標, 効果の見積もりの結果の種類, 評価の列, 良し悪しのバッジの語は ML-Quest,
 * 前処理の手順と引数, 列の型, データの種類, 項目の種類, データセットの形, 読み込みと読み込みの設定, 分割のしかた,
 * 正解の欠けた行の扱い, 異常の検知の行の分け方, 正解の出どころ, エピソードの終わり方, 安全上の
 * 制約の結果は ML-EDA). 画面は名前の表を持たず, 起動のときに 1 回読んだ表から引く. 読み込む前と,
 * 表に無いキーは, キーをそのまま出す
 */
export interface Names {
  /** タスクの名前 (キーは問題の設定とレシピの task) */
  tasks: Record<string, string>
  /** 前処理の手順の名前 (キーは ML-EDA の手順の名前 op) */
  steps: Record<string, string>
  /** 前処理の手順の引数の名前 (キーは ML-EDA の引数の名前) */
  params: Record<string, string>
  /** 手順ごとに意味の違う引数の名前 (キーは手順の名前 op. params より先に引く) */
  step_params: Record<string, Record<string, string>>
  /** 列の型の名前 (キーは分析の結果の列の type) */
  types: Record<string, string>
  /** データの種類の名前 (キーはデータの kind) */
  kinds: Record<string, string>
  /** 項目の種類の名前 (キーはデータセットの説明の entries の kind) */
  entries: Record<string, string>
  /** データセットの形の名前 (キーは table, items, group. 書き出したデータセットのバージョンと役割で決まる) */
  dataset_forms: Record<string, string>
  /** 役割の名前 (キーは問題の設定とデータセットの説明の role) */
  roles: Record<string, string>
  /** 正解の出どころの名前 (キーはデータセットの説明の target.origin.type) */
  origins: Record<string, string>
  /** エピソードの終わり方の名前 (キーは記録した軌跡の要約の ends) */
  ends: Record<string, string>
  /** 安全上の制約の結果の名前 (キーは記録した軌跡の guard の値) */
  guards: Record<string, string>
  /** 読み込みの名前 (キーは ML-EDA の読み込みの名前) */
  loaders: Record<string, string>
  /** 読み込みの設定の名前 (キーは読み込みに渡す options の名前) */
  options: Record<string, string>
  /** 分割のしかたの名前 (キーはレシピの split.method) */
  splits: Record<string, string>
  /** 正解の欠けた行の扱いの名前 (キーはレシピの split.unlabeled) */
  unlabeled: Record<string, string>
  /** 異常の検知の行の分け方の名前 (キーはデータセットの説明の anomaly.rows の分割ごとの鍵) */
  anomaly_rows: Record<string, string>
  /** 指標の名前 (キーは問題の設定の evaluation.metric と, 群分けの要約の指標) */
  metrics: Record<string, string>
  /** 効果の見積もりの結果の種類の言葉 (キーはレシピの outcome) */
  outcomes: Record<string, string>
  /** 評価の種類ごとの列の名前 (キーは評価の種類と列. 群分けの group_summary と group_stability など) */
  evaluation_columns: Record<string, Record<string, string>>
  /** 良し悪しのバッジの語 (キーは good, unclear, bad, unknown) */
  level_badges: Record<string, string>
}

/** 読み込む前の空の表 */
const EMPTY: Names = {
  tasks: {},
  steps: {},
  params: {},
  step_params: {},
  types: {},
  kinds: {},
  entries: {},
  dataset_forms: {},
  roles: {},
  origins: {},
  ends: {},
  guards: {},
  loaders: {},
  options: {},
  splits: {},
  unlabeled: {},
  anomaly_rows: {},
  metrics: {},
  outcomes: {},
  evaluation_columns: {},
  level_badges: {},
}

let current: Names = EMPTY
let failed = false
const listeners = new Set<() => void>()

/** 読んだ名前の表を置き, 描き直すように通知する (欠けた表は空のまま) */
export function setNames(next: Partial<Names>): void {
  current = { ...EMPTY, ...next }
  failed = false
  for (const listener of listeners) listener()
}

/** 名前の表を読み込めなかったことを置き, 描き直すように通知する (表は前のまま) */
export function setNamesFailed(): void {
  failed = true
  for (const listener of listeners) listener()
}

/** 名前の表を読み込めなかったか */
export function namesFailed(): boolean {
  return failed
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

/** 表からキーの名前を引く (表に無いキーは other. 省くとキーのまま) */
function lookup(table: Record<string, string>, key: string, other: string = key): string {
  return Object.hasOwn(table, key) ? table[key]! : other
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

/** 項目の種類の日本語の名前 (表に無い種類は other. 省くと種類の値のまま) */
export function entryName(kind: string, other: string = kind): string {
  return lookup(current.entries, kind, other)
}

/**
 * データセットの形の日本語の名前 (table はバージョン 1 の表, items はバージョン 2 と 3 のファイルの組,
 * group は role: group のクラスタリングの表)
 */
export function datasetFormName(form: string): string {
  return lookup(current.dataset_forms, form)
}

/** 役割の日本語の名前 (表に無い値はそのまま) */
export function roleName(role: string): string {
  return lookup(current.roles, role)
}

/** 正解の出どころの日本語の名前 (表に無い値はそのまま) */
export function originName(value: string): string {
  return lookup(current.origins, value)
}

/** エピソードの終わり方の日本語の名前 (表に無い値はそのまま) */
export function endName(value: string): string {
  return lookup(current.ends, value)
}

/** 読み込みの日本語の名前 (表に無い値はそのまま) */
export function loaderName(value: string): string {
  return lookup(current.loaders, value)
}

/** 指標の日本語の名前 (表に無い値はそのまま) */
export function metricName(value: string): string {
  return lookup(current.metrics, value)
}

/** 効果の見積もりの結果の種類の言葉 (表に無い値はそのまま) */
export function outcomeName(value: string): string {
  return lookup(current.outcomes, value)
}

/** 前処理の手順の引数の日本語の名前 (手順を渡せば手順ごとの名前を先に引く. 表に無い引数はキーのまま) */
export function paramName(name: string, op?: string): string {
  const own =
    op !== undefined && Object.hasOwn(current.step_params, op) ? current.step_params[op]! : {}
  return lookup(own, name, lookup(current.params, name))
}

/** 読み込みの設定の日本語の名前 (表に無い設定はキーのまま) */
export function optionName(name: string): string {
  return lookup(current.options, name)
}

/** 分割のしかたの日本語の名前 (表に無い値はそのまま) */
export function splitMethodName(method: string): string {
  return lookup(current.splits, method)
}

/** 正解の欠けた行の扱いの日本語の名前 (表に無い値はそのまま) */
export function unlabeledName(mode: string): string {
  return lookup(current.unlabeled, mode)
}

/** 異常の検知の行の分け方の日本語の名前 (表に無い値はそのまま) */
export function anomalyRowName(key: string): string {
  return lookup(current.anomaly_rows, key)
}

/** 評価の列の日本語の名前 (評価の種類ごとに引く. 表に無い列はキーのまま) */
export function evaluationColumnName(kind: string, column: string): string {
  const columns = Object.hasOwn(current.evaluation_columns, kind)
    ? current.evaluation_columns[kind]!
    : {}
  return lookup(columns, column)
}

/** 良し悪しのバッジの語 (キーは good, unclear, bad, unknown. 表に無いキーはそのまま) */
export function levelBadgeName(level: string): string {
  return lookup(current.level_badges, level)
}
