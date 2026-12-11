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
  lead: '目的変数を先へずらす',
  condition: '条件で列を作る',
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

/**
 * 画面に出す手順の引数の日本語の名前 (キーは ML-EDA の引数の名前. 表の手順と 1 件ごとの前処理)
 *
 * 保存するレシピのキーは変えない. 表に無い引数はキーのまま出す
 */
export const PARAM_NAMES: Readonly<Record<string, string>> = {
  // 表の手順
  columns: '列',
  column: '列',
  by: '系列を分ける列',
  compare: '比べ方',
  value: '比べる値',
  drop: '元の列を削除する',
  factor: '四分位範囲の倍率',
  freq: 'ずらす間隔',
  gap: '移動平均の始まり',
  horizon: '何期先',
  indicator: '欠損を示す列を加える',
  lags: 'ラグ幅',
  windows: '移動平均の幅',
  lowercase: '小文字にする',
  match: '時刻の合わせ方',
  max_categories: 'カテゴリの上限',
  mode: '正解の作り方',
  name: '作る列の名前',
  positive: '合う行の値',
  negative: '合わない行の値',
  parts: '取り出す部分',
  strategy: '埋め方',
  time: '時刻の列',
  to: '変換後の型',
  // 1 件ごとの前処理
  width: '幅',
  height: '高さ',
  points: '点の数',
  seed: '乱数のシード',
  rate: '標本化の周波数',
  method: '補間の方法',
  channels: 'チャンネルの数',
  seconds: '長さの秒数',
  align: '残す位置',
  max_tokens: '語彙の上限',
  min_count: '最小の出現数',
  length: '並びの長さ',
  unit: '区切りの単位',
}

/**
 * 手順ごとに意味の違う引数の名前 (キーは手順の名前 op. PARAM_NAMES より先に引く)
 *
 * value は行の絞り込みと条件で列を作るでは比べる値, 欠損の補完では埋める定数の値
 */
export const STEP_PARAM_NAMES: Readonly<Record<string, Readonly<Record<string, string>>>> = {
  impute: { value: '定数の値' },
}

/** 引数の日本語の名前 (手順を渡せば手順ごとの名前を先に引く. 表に無い引数はキーのまま) */
export function paramName(name: string, op?: string): string {
  const own = op !== undefined && Object.hasOwn(STEP_PARAM_NAMES, op) ? STEP_PARAM_NAMES[op]! : {}
  if (Object.hasOwn(own, name)) return own[name]!
  return Object.hasOwn(PARAM_NAMES, name) ? PARAM_NAMES[name]! : name
}

/**
 * 画面に出す読み込みの日本語の名前 (キーは ML-EDA の読み込みの名前)
 *
 * 保存する読み込みの名前は変えない. 表に無い読み込みは名前のまま出す
 */
export const LOADER_NAMES: Readonly<Record<string, string>> = {
  csv: 'CSV',
  json: 'JSON',
  parquet: 'Parquet',
  excel: 'Excel',
  npy: 'NumPy の配列',
  image_folder: '画像のフォルダ',
  text_lines: '文のファイル',
  pointcloud: '点群のファイル',
  capture: '多視点の撮影のフォルダ',
  audio_folder: '音声のフォルダ',
}

/** 読み込みの日本語の名前 (表に無い読み込みは名前のまま) */
export function loaderName(name: string): string {
  return Object.hasOwn(LOADER_NAMES, name) ? LOADER_NAMES[name]! : name
}

/**
 * 画面に出す読み込みの設定の日本語の名前 (キーは ML-EDA の読み込みの設定の名前)
 *
 * 保存する設定のキーは変えない. 表に無い設定はキーのまま出す
 */
export const OPTION_NAMES: Readonly<Record<string, string>> = {
  sep: '区切り文字',
  encoding: '文字コード',
  header: '列の名前の行',
  sheet: 'シート',
  records: 'レコードの鍵',
  key: '配列の名前',
  columns: '列の名前',
  digest: '中身のハッシュを求める',
  follow_links: '外を指すリンクの先も読む',
  min_confidence: '深度の信頼度の下限',
}

/** 読み込みの設定の日本語の名前 (表に無い設定はキーのまま) */
export function optionName(name: string): string {
  return Object.hasOwn(OPTION_NAMES, name) ? OPTION_NAMES[name]! : name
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
    .map(([name, value]) => `${paramName(name, step.op)} ${valueText(value)}`)
    .join(', ')
  if (!head) return others
  return others ? `${head} (${others})` : head
}
