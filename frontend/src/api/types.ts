// API の応答の型 (バックエンドは ML-EDA の辞書をそのまま返すので, 画面で使う形を書く)
import type { ArrayViewData } from '../components/array-view-utils'

export interface Source {
  id: string
  name: string
  path: string
  loader: string
  kind: string
  options: Record<string, unknown>
  target: string | null
  created_at: string
  exists: boolean
  /** 問題の設定から始めた場合の problem.yaml の場所 */
  problem?: string | null
  /** 段に分けた問題から始めた場合の段の名前 */
  problem_part?: string | null
  /** 始めた問題の設定での段の順 (0 から. 分からなければ null) */
  problem_part_index?: number | null
  /** 始めた問題 (段に分けた問題なら, その段) が正解が文の問題か */
  problem_text?: boolean
  /** 始めた問題 (段に分けた問題なら, その段) が式で組み立てる問題か (目的変数を決めずに書き出す) */
  problem_formula?: boolean
  /** 問題の設定から始めたときの ML-Quest の通知 (作るものの落とす列, 画像の大きさなど) */
  problem_notes?: string[]
  /** プロジェクトへ書き出した場所 */
  project_dataset?: string | null
  /**
   * 問題の設定から始めたときの, 問題の設定の読み方 (options は問題の設定の読み込みの設定). noted は
   * 通知 (problem_notes) を求めたときに登録した読み方 (前に始めたデータには無い)
   */
  problem_load?: {
    options?: Record<string, unknown>
    used_loader?: string
    noted?: { loader?: string; options?: Record<string, unknown> }
  } | null
}

/** 問題の設定でデータの読み方が変わったか */
export interface ProblemReading {
  changed: boolean
}

/** 問題の設定で変わった読み方で読み直した結果 */
export interface ProblemReread {
  source: Source
  /** 始めたときの通知を求め直したもの */
  notes: string[]
  /** 録音を区間に分けるかが変わって替えた, 保存したレシピの分割と, 画面の文 (替えなければ null) */
  split: { before: Recipe['split']; after: Recipe['split']; note: string } | null
}

/** ML-Quest がプロジェクトを作ったときの記録 (問題の設定の project) */
export interface ProjectRecord {
  path?: string
  dataset?: string
  model_spec?: string
}

/** ML-Pathfinder の保存場所の問題の設定の 1 件 */
export interface StoredProblem {
  path: string
  name: string
  created_at: string | null
  updated_at: string | null
  /** 始められるか (列の予測で, データを入れてある) */
  startable: boolean
  /** 始められない理由 */
  reason: string | null
  project: ProjectRecord | null
}

/** ML-Pathfinder の保存場所の問題の設定の一覧 */
export interface ProblemList {
  /** 保存場所の problems の場所 */
  root: string
  problems: StoredProblem[]
  /** 保存場所を読めない場合の理由 */
  error: string | null
}

/** 問題の単位のデータの分析の段階の進み (`GET /progress`) */
export interface StageProgress {
  state: 'skip' | 'blocked' | 'stale' | 'done' | 'none'
  /** 短い文 (blocked は足りない物) */
  summary: string
  /** 戻る段階の鍵 (blocked と stale では problem. 他は null) */
  back: string | null
  /** 次にすること (ML-Studio の「次にすること」. none と stale のほかは null) */
  next?: StageNext | null
}

/** 段階の中でユーザーが次に押す物 (ML-Studio へ渡す. 画面では使わない) */
export interface StageNext {
  /** 押すボタンの文 */
  label: string
  /** 理由の 1 行 */
  detail: string
  /** 段階のパスの頭からの行き先 (`/` から始める). 段階の頭なら null */
  path: string | null
}

/** 始めた問題の設定のプロジェクトの書き出し先と, その場所の様子 */
export interface ProjectPlace {
  project: string | null
  dataset: string | null
  /**
   * missing は無い, dataset は前に書き出したもの, occupied はデータセットでないもの.
   * ランキングの反応の表とクラスタリングの表 (ファイル 1 つ) では dataset の代わりに file (前に置いたファイル) で,
   * occupied はファイルでないもの
   */
  state: 'missing' | 'dataset' | 'file' | 'occupied' | null
  ready: boolean
  reason: string | null
  /** 書き出した後に問題の答えが変わったか (GET /progress の stale と同じ判定) */
  stale: boolean
  /** 古いときの文 (何が変わったかと, 上書きして書き出し直すこと. 他は null) */
  stale_summary: string | null
  /**
   * 前に書き出した学習のコード (written) と, 反映したレシピ (reflected) が, 足した入力データを使うか.
   * 比べられないか, 比べなくてよい問題では無い
   */
  code?: { written: boolean; reflected: boolean }
}

/** 問題の設定の確認 (ML-Quest の check の形) */
export interface ProblemFinding {
  level: 'error' | 'warning' | 'info'
  id: string
  message: string
}

/**
 * 反映でユーザーが選ぶ問い. 分からない列をレシピで使った (known か drop), 分かる列を
 * レシピで削除した (use か unknown. use はその場で編集中のレシピから削除を外す)
 */
export interface ProblemChoice {
  column: string
  options: ('known' | 'drop' | 'use' | 'unknown')[]
  message: string
}

/** 編集中のレシピを問題の設定に試しに反映した結果 */
export interface ProblemCheck {
  name: string | null
  path: string
  /** 反映するときに送り返す, 問題の設定のファイルの中身の目印 */
  version: string
  changes: string[]
  conflicts: ProblemFinding[]
  choices: ProblemChoice[]
  /** 反映すると問題の設定が変わるか (始めたままのレシピと, 反映した後の同じレシピは偽) */
  differs?: boolean
  /** 正解が文の問題の, 正解の文の様子 (他の役割では無い) */
  target_text?: TargetTextCard
  /** 正解が時間の区間の問題の, 区間の正解の様子 (他の役割では無い) */
  target_segments?: TargetSegmentsCard
  /** 正解が音声の問題の, 正解の音声の様子 (他の役割では無い) */
  target_audio?: TargetAudioCard
  /** 正解が数値の配列の問題の, 正解の配列の様子 (他の役割では無い) */
  target_array?: TargetArrayCard
}

/** 正解の文の手順の引数 (レシピの target_steps の pretrained_tokenizer) */
export interface TargetTextPlan {
  model: string | null
  revision: string | null
  length: number | null
  language: string | null
  task: string | null
  /** モデルが手元のディレクトリか (リビジョンを持たない) */
  local?: boolean
}

/** 正解の文の手順で書き出したデータセットの, 文の正解の様子 */
export interface TargetText {
  /** 正解の文の列 */
  column: string | null
  /** 正解の文を番号にした tokenizer の名前とリビジョン (当てはめた値) */
  model: string | null
  revision: string | null
  /** tokenizer のモデルが手元のディレクトリか */
  local: boolean
  /** 番号の並びの長さ */
  length: number | null
  /** 全ての件の先頭に付く特別な番号 (生成の始まり) */
  prefix: number[] | null
  language: string | null
  task: string | null
  /** 語彙の数 (文を出すモデルの出力の幅) */
  vocabulary: number | null
}

/** 区間の正解の手順で書き出したデータセットの, 区間の正解の様子 */
export interface TargetSegments {
  /** 区間の列 (音声ごとの区間の JSON) */
  column: string | null
  /** 区間のクラス (番号の順) */
  classes: string[]
  /** 刻みの秒 (当てはめた値. 読めなければ null) */
  step: number | null
  /** 音声をそろえた秒数 (読めなければ null) */
  seconds: number | null
  /** 1 件の刻みの数 (読めなければ null) */
  frames: number | null
}

/** 正解の音声の手順で書き出したデータセットの, 正解の音声の様子 (正解は入力と同じ形) */
export interface TargetAudio {
  /** 正解の音声の列 (正解の音声のフォルダからの場所) */
  column: string | null
  /** チャンネル数 (入力にそろう波形を出すモデルの出力の幅. 読めなければ null) */
  channels: number | null
  /** 1 件の標本の数 (読めなければ null) */
  samples: number | null
}

/** 正解の配列の手順で書き出したデータセットの, 正解の配列の様子 */
export interface TargetArray {
  /** 正解の配列を指す列 */
  column: string | null
  /** 1 件の正解の形 (チャンネル, 空間の軸.... 読めなければ null) */
  shape: number[] | null
  /** チャンネル数 (配列を出すモデルの出力の幅. 読めなければ null) */
  channels: number | null
  /** 入力の標準化の値 (チャンネルごと. 標準化していなければ null) */
  input_scale: { center: number[]; scale: number[] } | null
  /** 正解と入力の値の型 (複素数の配列は complex64, 他は float32) */
  dtype: string
  input_dtype: string
}

/** 問題のカードの正解の配列の様子 */
export interface TargetArrayCard {
  /** 編集中のレシピの目的の列 (正解の配列を指す列) */
  column: string | null
  /** 学習のプロジェクトに書き出したデータセットの様子 (書き出していなければ null) */
  exported: TargetArray | null
}

/** 問題のカードの正解の文の様子 */
export interface TargetTextCard {
  /** 編集中のレシピの正解の文の列 */
  column: string | null
  /** 編集中のレシピの正解の文の手順 (無ければ null) */
  planned: TargetTextPlan | null
  /** 学習のプロジェクトに書き出したデータセットの様子 (書き出していなければ null) */
  exported: TargetText | null
}

/**
 * 問題のカードの区間の正解の様子. 編集中のレシピで書き出すもの (刻みの秒と刻みの数) は,
 * 区間の正解の手順の欄と同じく画面がレシピから数える
 */
export interface TargetSegmentsCard {
  /** 編集中のレシピの区間の列 */
  column: string | null
  /** 学習のプロジェクトに書き出したデータセットの様子 (書き出していなければ null) */
  exported: TargetSegments | null
}

/**
 * 問題のカードの正解の音声の様子. 編集中のレシピで書き出すもの (そろえる秒とチャンネル数) は,
 * 正解の音声の手順の欄と同じく画面がレシピから数える
 */
export interface TargetAudioCard {
  /** 編集中のレシピの目的の列 (正解の音声の列) */
  column: string | null
  /** 入力の件から外した正解の音声の数 (読めなければ null) */
  files: number | null
  /** 見つからない音声を指す行の数 (読めなければ null) */
  missing: number | null
  /** 学習のプロジェクトに書き出したデータセットの様子 (書き出していなければ null) */
  exported: TargetAudio | null
}

/** 正解の文から勧める並びの長さ (ML-EDA の suggest_target_length) */
export interface TargetLength {
  /** 数えた文の数 */
  count: number
  /** 最も長い文のトークンの数 */
  longest: number
  /** 学習済みのモデルの上限 (分からなければ null) */
  limit: number | null
  /** 上限を超える文の数 */
  over: number
  /** 勧める長さ */
  length: number
}

/** 問題の設定に反映した結果 */
export interface ProblemWritten {
  changes: string[]
  recipe: Recipe
  path: string
}

export interface LoaderInfo {
  name: string
  kind: string
  extensions: string[]
  options: Record<string, string>
  description: string
}

export interface StepInfo {
  op: string
  params: Record<string, string>
  description: string
  fits: boolean
}

export interface ItemStepInfo extends StepInfo {
  kind: string
  /** 引数の上限 (画像の辺, 点の数, 音声の周波数など. 上限の無い引数は無い) */
  limits: Record<string, number>
}

/** ファイルの組の書き出しの項目で選べる中身の手順 (省けない引数付き) */
export interface PairStepInfo extends ItemStepInfo {
  required: string[]
}

/** ファイルの組の書き出しの種類から, 項目の名前から選べる中身の手順 */
export type PairSteps = Record<'image_masks' | 'capture_clouds', Record<string, PairStepInfo[]>>

/** 正解の手順 (レシピの target_steps. 正解の文の手順と区間の正解の手順) の一覧の 1 つ */
export interface TargetStepInfo {
  op: string
  /** 書けるデータの種類 */
  kinds: string[]
  params: Record<string, string>
  description: string
  required: string[]
  /** 引数の上限 */
  limits: Record<string, number>
  /** 引数の下限 (区間の正解の手順の刻みの秒. ML-EDA の SEGMENT_MIN_STEP. 下限の無い引数は無い) */
  minimums?: Record<string, number>
}

export interface Info {
  loaders: LoaderInfo[]
  steps: StepInfo[]
  item_steps: ItemStepInfo[]
  target_steps: TargetStepInfo[]
  pair_steps: PairSteps
  kinds: string[]
  version: string
  /** このアプリを動かしているユーザーのホーム (場所を ~ から書くため) */
  home: string
}

/** 「読み方を決める」の列ごとの案 (ML-EDA の suggest_shape の columns) */
export interface ShapeColumn {
  /** 左端を 0 とする列の位置 */
  position: number
  /** 列の名前の行の文字 */
  header: string
  /** 補足の行の文字 (気象庁の品質情報など) */
  note: string
  /** 見本の値 */
  values: string[]
  /** 案で使うか */
  used: boolean
}

/** 読み方の案 (ML-EDA の suggest_shape の戻り値) */
export interface Shape {
  encoding: string
  sep: string
  /** 先頭の行をセルに分けたもの (空行は空の並び) */
  rows: string[][]
  /** おすすめの設定 (header_row, data_start, columns, names, headers) */
  options: Record<string, unknown>
  /** 設定なしでは読めないか, 読み違えるか */
  needed: boolean
  columns: ShapeColumn[]
}

/** 読み方の案 */
export interface ShapeResult {
  /** CSV でないか, 表の形の行が見つからなければ null */
  shape: Shape | null
}

/** 登録する前の確認 (読み込みはせずに, 拡張子, ファイルの数, 先頭の数行から決める) */
export interface DataCheck {
  /** 読めそうか */
  readable: boolean
  /** 読めない理由と直し方 (読めるなら null) */
  reason: string | null
  /** 読めても使わないものなどの通知の文 */
  notes: string[]
  /** 大きさの合計 (バイト) */
  bytes: number
  /** ファイルの数 */
  files: number
  /** ファイルが多く, 数え切らなかったか */
  truncated: boolean
  /** 登録にかかる秒の目安 [短い, 長い] (読めなければ null) */
  seconds: [number, number] | null
  /** 表を読むのに使うメモリのバイトの目安 [少ない, 多い] (表でなければ null) */
  memory: [number, number] | null
}

export interface Candidate {
  loader: string
  kind: string
  score: number
}

export interface BrowseEntry {
  name: string
  path: string
  is_dir: boolean
  size: number | null
}

export interface Listing {
  path: string
  parent: string | null
  home: string
  entries: BrowseEntry[]
  truncated?: boolean
}

/** Finder のダイアログで選ぶ種類 */
export type FinderKind = 'file' | 'folder'

/** Finder のダイアログを使えるか (macOS で osascript があり, 手元の画面から開いたとき) */
export interface FinderInfo {
  available: boolean
}

/** Finder のダイアログで選んだ場所 (選ばずに閉じたら null) */
export interface FinderResult {
  path: string | null
}

export interface Histogram {
  counts: number[]
  edges: number[]
}

export interface ValueCount {
  value: string
  count: number
}

export interface ColumnInfo {
  type: string
  dtype: string
  count: number
  missing: number
  missing_ratio: number
  unique: number
  mean?: number
  std?: number
  min?: number | string
  q1?: number
  median?: number
  q3?: number
  max?: number | string
  skew?: number
  zeros?: number
  outliers?: number
  histogram?: Histogram
  top?: ValueCount[]
  other_count?: number
  top_ratio?: number
  length_mean?: number
  length_min?: number
  length_max?: number
  words_mean?: number
  vocabulary?: number
  length_histogram?: Histogram
  top_words?: ValueCount[]
  interval_seconds?: number | null
}

/** 表の列の使い方 (数, 種類, 文) */
export type ColumnUse = 'number' | 'category' | 'text'

/** 画像や音声と一緒に置いた表の列の, 入力データとしての使い方 (GET /sources/{id}/beside の 1 列) */
export interface BesideColumn {
  name: string
  /** 数と日時を読み直して, 表のデータと同じ決まりで分析した結果 */
  info: ColumnInfo
  /** 選べる使い方 (初めの値が先. 足せない列では空) */
  uses: ColumnUse[]
  /** 文字で読んだ値を数か日時にする手順 (要らなければ null) */
  cast: RecipeStep | null
  /** 文として使うときの 1 件ごとの前処理 */
  text_steps: RecipeStep[]
  /** 初めの手順を決める気付き (値の偏りと, 表記のゆれ) */
  findings: Finding[]
  /** 足す前に読む知らせ */
  notes: { code: string; message: string }[]
  /** 足せない理由 (足せるなら null) */
  reason: string | null
}

export interface Finding {
  severity: 'warning' | 'info'
  code: string
  message: string
  columns: string[]
}

export interface Overview {
  kind: string
  rows: number
  columns: number
  memory_bytes: number
  duplicate_rows: number
  missing_cells: number
  sampled: boolean
  sample_rows: number
  /** Excel の全てのシートの名前と, 読んだシート */
  sheets?: string[]
  sheet?: string | null
  roles: Record<string, string>
}

export interface TargetInfo {
  column: string
  task: string
  type: string
  classes?: ValueCount[]
  associations: { column: string; strength: number }[]
}

export interface TimeSeriesInfo {
  time_column: string
  series_by?: string | null
  series_count?: number
  interval_seconds: number | null
  gaps: number
  duplicates: number
  start: string | null
  end: string | null
  columns: Record<string, { acf: number[]; period: number | null }>
  series: { time: string[]; values: Record<string, (number | null)[]> }
}

/** ロボットの実演の記録の要約 (読み込みが lerobot のデータだけ) */
export interface DemonstrationsInfo {
  /** 実演の数 */
  episodes: number
  /** 使うカメラの列 (使わなければ空) */
  cameras: string[]
  /** 状態の列 */
  state: string[]
  /** 1 歩の行動の名前と, 1 回でまとめて出す歩数 */
  action: { names: string[]; steps: number }
  /** 初めのレシピにする下書き (正解は targets に行動の列を並べたもの) */
  recommended: Partial<Recipe>
}

/** グラフごとの, 頂点か辺の数の広がり */
export interface Spread {
  min: number
  median: number
  mean: number
  max: number
  total: number
}

/** 頂点と辺の表の分析 (ML-EDA の describe_graphs のうち, 画面で使うもの) */
export interface GraphsInfo {
  /** グラフの枚数 */
  count: number
  /** 全てのグラフが同じ表を使うもの (total はグラフの枚数だけ重ねて数えた数) */
  shared: ('nodes' | 'edges')[]
  nodes: Spread
  edges: Spread
  /** 頂点と辺の値の列ごとの統計. 行が多いと見本で求め, count が見本の行の数になる */
  node_columns: Record<string, ColumnInfo>
  edge_columns: Record<string, ColumnInfo>
  /** 同じ 2 つの頂点を同じ向きに結ぶ辺の, 余分な行の数と, うち値も同じ行の数 */
  repeated_edges: { rows: number; same_values: number }
}

/** 書いてある分け方に検証用が無いとき, 学習用から検証用に取る取り方 */
export interface TrainPart {
  method?: 'random' | 'group' | 'time'
  /** 学習用のうち, 検証用にする割合 */
  valid?: number
  seed?: number
  /** 同じ側に入れるまとまりの列 (method が group のとき) */
  column?: string
  /** 時刻の列 (method が time のとき) */
  time?: string
}

/** 分け方を書いた列と, 分割の名前 (train, valid, test) から件の数と, その列で分ける下書き */
export interface WrittenSplit {
  column: string
  counts: Record<string, number>
  split: { method: string; column: string; from_train?: TrainPart }
}

export interface Profile {
  summary: {
    kind: string
    rows: number
    roles: Record<string, string>
    has_items: boolean
    /** 読み込みの記録. metadata は, 画像や音声と一緒に置いた表 (metadata.csv) から読んだ列 */
    source?: { metadata?: { columns?: string[] } | null }
    /**
     * 音声のフォルダの区間の表 (segments.csv) から読んだ区間の列の名前 (ML-EDA の
     * SEGMENTS_COLUMN). 区間の表の無いデータは null. 画面は列の名前を文字で書かずにこれで見分ける
     */
    segments_column?: string | null
    /**
     * 音声のフォルダの正解の表 (metadata.csv) のうち, 正解の音声を指す列の名前 (ML-EDA が値で
     * 見分けたもの). 正解の音声の無いデータは空. 画面は列の名前を文字で書かずにこれで見分ける
     */
    target_audio_columns?: string[]
    /**
     * 1 件に 2 種類以上の配列がそろう組として読んだ, 数値の配列 (フォルダか, 1 つの .npz) の種類の
     * 名前と, 種類と件を入れ替えて読む設定 (入れ替えては読めなければ null). 組として読んでいない
     * データは null
     */
    array_kinds?: { names: string[]; swap: Record<string, string> | null } | null
  }
  overview: Overview
  columns: Record<string, ColumnInfo>
  /** 学習用とテスト用などの分け方を書いた列 (古い ML-EDA は返さない) */
  splits?: WrittenSplit[]
  correlations: { columns: string[]; pearson: (number | null)[][]; spearman: (number | null)[][] }
  associations: { columns: string[]; cramers_v: (number | null)[][] }
  target: TargetInfo | null
  timeseries: TimeSeriesInfo | null
  items?: ItemsInfo | null
  demonstrations?: DemonstrationsInfo | null
  /** 頂点と辺の表の分析 (グラフのデータだけ) */
  graphs?: GraphsInfo
  /** 異常の正解の数 (task に anomaly を渡した表と時系列だけ. 他は null) */
  anomaly?: AnomalyProfile | null
  findings: Finding[]
}

/** 点の色分け (ML-EDA の place_points の color). クラスの色か, 数の濃さ */
export type PointColor =
  | { column: string; kind: 'category'; classes: ValueCount[] }
  | { column: string; kind: 'number'; min: number | null; max: number | null }

/** 1 つの点. [横, 縦, 色] で, 色はクラスの値か数 (色分けしないか欠けた値なら null) */
export type PlotPoint = [number, number, string | number | null]

/** 描く点の並び (ML-EDA の place_points の形に, 行の数を足したもの) */
export interface PlacedPoints {
  points: PlotPoint[]
  color: PointColor | null
  /** 全ての行の数 */
  rows: number
  /** 使った行の数 */
  used: number
  /** 欠けた値で除いた行の数 */
  missing: number
  /** 描いた点の数 */
  shown: number
  /** 使った行から抜き出したか */
  sampled: boolean
}

/** 2 つの列の散布図 (ML-EDA の describe_scatter) */
export interface Scatter extends PlacedPoints {
  x: string
  y: string
}

/** 最初に開く散布図の列の組 (ML-EDA の suggest_pair) */
export interface PairSuggestion {
  x: string | null
  y: string | null
  color: string | null
  reason: string
}

/** GET /api/sources/{id}/scatter の応答 */
export interface ScatterResult {
  /** 列を省いたときに選んだ組 (列を渡したときは null) */
  suggestion: PairSuggestion | null
  /** 組を選べなかったときは null */
  scatter: Scatter | null
}

/** 表の 1 行を 2 次元に縮めた図 (ML-EDA の describe_projection) */
export interface Projection extends PlacedPoints {
  columns: string[]
  dropped: { column: string; reason: 'missing' | 'constant' }[]
  axes: { explained: number; loadings: { column: string; weight: number }[] }[]
  notes: string[]
}

/** 分析で全ての行から数えた異常の正解の数 (ML-EDA の profile の anomaly) */
export interface AnomalyProfile {
  column: string | null
  labeled: boolean
  rows: number
  labeled_rows: number
  missing: number
  presumed: number
  normal: number
  anomaly: number
  ratio: number | null
  presumed_ratio: number | null
  valid: boolean
  invalid: number
  invalid_examples: string[]
}

export interface ItemsInfo {
  kind: string
  count: number
  sizes?: { width: number; height: number; count: number }[]
  modes?: Record<string, number>
  brightness?: number
  unreadable?: number
  /** 文を区切る単位の比較 (文だけ) */
  tokenizers?: TokenizerComparison
  /** 多視点の撮影の枚数, 深度の割合 (中央値), 撮影距離の範囲 (メートル) */
  frames?: { min: number; median: number; max: number } | null
  depth?: { valid: number | null; confident: number | null }
  distance?: { min: number | null; max: number | null }
  /** 音声の標本化の周波数 (Hz) とチャンネルの数ごとの件数, 長さ (秒) */
  sample_rates?: Record<string, number>
  channels?: Record<string, number>
  duration?: { min: number; median: number; max: number; total: number } | null
  /** 数値の配列の入力と正解の読み方 (正解の配列が無ければ target は null) */
  input?: ArraySide
  target?: ArraySide | null
  /** チャンネルごとの値の要約を数えた件数 (無作為に選んだ件) */
  stat_items?: number
  /** 読み込みの設定の input と target で選べる配列の名前 */
  candidates?: string[]
  /** 件を同じグループにまとめられる列 (同じ計算や同じ対象から取った件の印) */
  groups?: string[]
  /** 既定の前処理 (レシピにそのまま足せる. 数値の配列で正解の配列が無ければ null) */
  recommended?: {
    task?: string
    target?: string
    item_steps?: RecipeStep[]
    target_steps?: RecipeStep[]
    /** 画像か音声の 1 件ごとに組にしたもの (相手の画像と音声, 数値の配列) と, 欠けた件を除く手順 */
    materials?: Material[]
    steps?: RecipeStep[]
  } | null
  /** 既定の前処理には入れていないが, 選べば書き出せる組の配列と, それの無い件を除く手順 */
  optional?: { materials: Material[]; steps?: RecipeStep[] }
}

/** 数値の配列の入力か正解の読み方 (ML-EDA の profile の items の input と target) */
export interface ArraySide {
  name: string
  /** 1 件の形 (チャンネル, 空間の軸...) */
  shape: number[]
  /** 元のファイルでチャンネルが入っていた軸 (無ければ null) */
  channel_axis: number | null
  channels: string[]
  /** 値の型 (複素数の配列だけにあり, complex64) */
  dtype?: string
  /**
   * チャンネルごとの値の要約. 複素数の配列では mean, std, min, max は大きさの値で, 位相の平均
   * (phase_mean. -π から π) とそろい方 (phase_alignment. 1 は全ての位置で同じ位相, 0 はばらばら) が
   * 付く
   */
  stats: {
    name: string
    mean: number
    std: number
    min: number
    max: number
    phase_mean?: number | null
    phase_alignment?: number | null
  }[]
}

/** 文を区切る単位 (文字, 語, 部分語) ごとの測った値 */
export interface TokenizerCandidate {
  unit: string
  vocabulary: number
  tokens_mean: number
  tokens_p95: number
  unknown_rate: number
  length: number
  truncated_rate: number
  max_tokens: number
}

export interface TokenizerComparison {
  candidates: TokenizerCandidate[]
  recommended: RecipeStep | null
  reason: string
  notes: string[]
}

export interface Rows {
  total: number
  offset: number
  columns: { name: string; dtype: string }[]
  rows: unknown[][]
  index: number[]
}

export interface RecipeStep {
  op: string
  [key: string]: unknown
}

/** 1 件の中身の他に書き出すもの (ML-EDA のレシピの materials) */
export interface Material {
  /** 学習のコードに届く名前 */
  name: string
  kind: string
  /** 中身か, ファイルの場所を持つ列 (表の列の入力データには無い) */
  column?: string
  /** 大きさをそろえる 1 件ごとの前処理を, 件と同じ値でかけるか */
  align?: boolean
  item_steps?: RecipeStep[]
  [key: string]: unknown
}

export interface Recipe {
  format_version: number
  target: string | null
  /** 1 回でまとめて出す正解の列の並び (ロボットの実演の何歩分かの行動). target は無し */
  targets?: string[]
  /**
   * 1 件の中身の他に書き出すもの (組の相手の画像や音声, 数値の配列, 状態の列, 2 台目からのカメラ,
   * 指示の文)
   */
  materials?: Material[]
  task: string
  /**
   * 異常の検知 (task: anomaly), 効果を見積もる (task: uplift) と価格の最適化 (task: price) の
   * 行の id の列 (無ければ ML-EDA が行の位置の row_id を置く)
   */
  id?: string
  /** 効果を見積もる (task: uplift) の処置の列 (処置の群は 1 か真, 対照の群は 0 か偽) */
  treatment?: string
  /** 効果の見積もりの結果の種類 (無ければ ML-EDA が値から決める) */
  outcome?: UpliftOutcome
  /** 価格の最適化 (task: price) の値段の列 (0 より大きい数. 学習に使う列の最後に残る) */
  price?: string
  /** 価格の最適化の原価の列 (任意. 学習に使う列から除き, 元の値で残る) */
  cost?: string
  /**
   * 価格の最適化の商品の id の列 (任意) と, 需要の予測と発注 (task: demand) の商品の id の列
   * (必ず. 学習に使う列から除き, そのまま残る)
   */
  product?: string
  /** 需要の予測と発注の日付の列 (日ごと. 学習に使う列から除き, 発注を決める日で残る) */
  date?: string
  /** 需要の予測と発注の在庫の数の列 (任意. 学習に使う列から除き, 元の値で残る) */
  stock?: string
  /** 需要の予測と発注の先の期間の日数 (無ければ ML-EDA の既定の 7) */
  horizon?: number
  /** 需要の予測と発注の発注を決める日の間隔の日数 (無ければ先の期間の日数) */
  interval?: number
  steps: RecipeStep[]
  item_steps?: RecipeStep[]
  /**
   * 正解の手順 (task: none だけ). 正解の文の手順は目的変数の文を学習済みのモデルの tokenizer で番号の
   * 並びに, 区間の正解の手順は音声ごとの区間を刻みごとのクラスの並びにする
   */
  target_steps?: RecipeStep[]
  split: {
    method: string
    valid?: number
    test?: number
    seed?: number
    column?: string
    /** 時刻の順に分ける日時の列 (時系列として読まない表と文で, 時刻で分けるときに使う) */
    time?: string
    /** 列に書いた分け方に検証用が無いとき, 学習用から検証用に取る取り方 (無ければ取らない) */
    from_train?: TrainPart
    /**
     * 目的の列の欠けた行を落とすか, unlabeled の分割に残すか, 正常と見なすか (無ければ落とす.
     * normal は異常の検知だけ)
     */
    unlabeled?: 'drop' | 'keep' | 'normal'
  }
}

/** 効果の見積もりの結果の種類 (起きたかの 0 と 1 か, 量) */
export type UpliftOutcome = 'binary' | 'amount'

/** 効果の見積もりの分割 1 つの群の数と結果の平均 (ML-EDA の説明の uplift.splits の 1 つ) */
export interface UpliftSplit {
  /** 処置の群の行の数 */
  treated: number
  /** 対照の群の行の数 */
  control: number
  /** 群ごとの結果の平均 (unlabeled の分割と行の無い群は null) */
  treated_mean: number | null
  control_mean: number | null
  /** 結果の平均の差 (処置の群 − 対照の群) */
  effect: number | null
}

/** 効果の見積もりの処置の列, 結果の種類と分割ごとの群の数 (ML-EDA の説明の uplift) */
export interface UpliftSplits {
  /** 行の id の列の名前 */
  id: string
  /** 処置の列の名前 */
  treatment: string
  /** 結果の種類 (値から決めた場合も) */
  outcome: UpliftOutcome
  /** 結果の欠けた行の扱い */
  unlabeled: 'drop' | 'keep'
  splits: Record<string, UpliftSplit>
}

/** 介入の記録の要約の釣り合いの 1 列 (ML-EDA の describe_uplift の balance の 1 つ) */
export interface UpliftBalance {
  column: string
  /** 分析の型 */
  type: string
  /** 標準化した平均の差 (求められなければ null) */
  smd: number | null
  /** カテゴリの列で差の最も大きい値 (他は null) */
  value: string | null
}

/** 介入の記録の要約 (ML-EDA の describe_uplift の結果) */
export interface UpliftSummary {
  treatment: string
  outcome: string
  outcome_kind: UpliftOutcome
  /** 処置と結果の両方が分かる行の数 */
  rows: number
  /** 欠けた行の数 */
  missing: { treatment: number; outcome: number }
  groups: {
    treated: { rows: number; mean: number | null }
    control: { rows: number; mean: number | null }
  }
  /** 処置の割合 */
  treated_rate: number | null
  /** 結果の平均の差 (全体の効果) */
  effect: number | null
  balance: UpliftBalance[]
  findings: Finding[]
}

/** 介入の記録の要約を求める欄 */
export interface UpliftRequest {
  treatment: string
  outcome: string
  outcome_kind?: UpliftOutcome
  id?: string
}

/** 価格の最適化の分割 1 つの数 (ML-EDA の説明の price.splits の 1 つ) */
export interface PriceSplit {
  rows: number
  /** 商品の数 (商品の id の列が無ければ null) */
  products: number | null
  /** 元の値段の範囲 */
  price_min: number | null
  price_max: number | null
  /** 元の値段の種類の数 */
  prices: number
  /** 売れた数の平均 (unlabeled は null) */
  units_mean: number | null
  /** 原価の平均 (原価の列が無ければ null) */
  cost_mean: number | null
}

/** 価格の最適化の列と分割ごとの値段の範囲 (ML-EDA の説明の price) */
export interface PriceSplits {
  /** 行の id の列の名前 */
  id: string
  /** 値段の列 */
  price: string
  /** 元の値段の列 (price_raw) */
  raw: string
  cost: string | null
  product: string | null
  /** 売れた数の欠けた行の扱い */
  unlabeled: 'drop' | 'keep'
  /** 値段の列にかけた値段の手順の名前 (順のとおり) */
  steps: string[]
  splits: Record<string, PriceSplit>
}

/** 値段を変えた記録の要約の値段の段 1 つ (ML-EDA の describe_price の relation.bins の 1 つ) */
export interface PriceBin {
  bin: number
  rows: number
  price_min: number | null
  price_max: number | null
  price_mean: number | null
  units_mean: number | null
}

/** 値段を変えた記録の要約の商品 1 つ (ML-EDA の describe_price の products.rows の 1 つ) */
export interface PriceProduct {
  product: string
  rows: number
  /** 試した値段の数 */
  prices: number
  price_min: number | null
  price_max: number | null
  units_mean: number | null
}

/** 値段を変えた記録の要約 (ML-EDA の describe_price の結果) */
export interface PriceSummary {
  price: string
  units: string
  cost: string | null
  product: string | null
  /** 使う行の数 */
  rows: number
  missing: {
    price: number
    units: number
    cost: number | null
    product: number | null
  }
  invalid: { price: number; units: number; cost: number | null }
  price_stats: {
    min: number | null
    max: number | null
    median: number | null
    mean: number | null
    distinct: number
    width: number | null
  }
  unit_stats: {
    min: number | null
    max: number | null
    mean: number | null
    zero_rate: number | null
  }
  relation: {
    correlation: number | null
    elasticity: number | null
    bins: PriceBin[]
  }
  products: {
    count: number
    single_price: number
    width: number | null
    rows: PriceProduct[]
  } | null
  cost_stats: {
    rows: number
    mean: number | null
    margin: number | null
    below: number
  } | null
  /** 値段と他の列の関わり (強さの大きい順) */
  confounding: { column: string; type: string; strength: number | null }[]
  /** 関わりの列から除いた列 (価格の最適化の問題で予測に使う列に選ばなかった列) */
  excluded: string[]
  findings: Finding[]
}

/** 値段を変えた記録の要約を求める欄 */
export interface PriceRequest {
  price: string
  units: string
  cost?: string
  product?: string
  id?: string
}

/** 需要の予測と発注の分割 1 つの数 (ML-EDA の説明の demand.splits の 1 つ) */
export interface DemandSplit {
  rows: number
  /** 商品の数 */
  products: number
  /** 発注を決める日の範囲 (YYYY-MM-DD) */
  date_min: string | null
  date_max: string | null
  /** 先の期間の合計の平均 (unlabeled は null) */
  demand_mean: number | null
  /** 前の期間の合計の平均 */
  previous_mean: number | null
  /** 先の期間に在庫が 0 の日を含む行の数 (在庫の数の列が無ければ null) */
  stockout: number | null
}

/** 需要の予測と発注の列と期間と分割ごとの日の範囲 (ML-EDA の説明の demand) */
export interface DemandSplits {
  /** 行の id の列の名前 */
  id: string
  product: string
  date: string
  /** 日ごとの売れた数の列 */
  units: string
  stock: string | null
  /** 目的の値の列 (demand) */
  target: string
  /** 比べる相手の列 (demand_previous) */
  previous: string
  horizon: number
  interval: number
  /** 先の期間の合計の分からない行の扱い */
  unlabeled: 'drop' | 'keep'
  /** 落とした行の数 (前の期間が揃わない行と, 先の期間が分割の境目をまたぐ行) */
  skipped: { previous: number; boundary: number }
  splits: Record<string, DemandSplit>
}

/** 需要の記録の要約の曜日 1 つ (ML-EDA の describe_demand の weekdays の 1 つ. 0 が月曜) */
export interface DemandWeekday {
  weekday: number
  rows: number
  units_mean: number | null
}

/** 需要の記録の要約の商品 1 つ (ML-EDA の describe_demand の products.rows の 1 つ) */
export interface DemandProduct {
  product: string
  /** 使う行のある日の数 */
  days: number
  first: string
  last: string
  /** 抜けの日の数 */
  gaps: number
  /** 在庫が 0 の日の数 (在庫の数の列が無ければ null) */
  stockout: number | null
  units_mean: number | null
}

/** 需要の記録の要約 (ML-EDA の describe_demand の結果) */
export interface DemandSummary {
  product: string
  date: string
  units: string
  stock: string | null
  horizon: number
  /** 使う行の数 */
  rows: number
  missing: { product: number; date: number; units: number; stock: number | null }
  invalid: { date: number; units: number; stock: number | null }
  /** 同じ商品の同じ日の, 2 つ目より後の行の数 */
  duplicates: number
  dates: { min: string | null; max: string | null; days: number | null }
  unit_stats: {
    min: number | null
    max: number | null
    mean: number | null
    zero_rate: number | null
  }
  weekdays: DemandWeekday[]
  products: {
    count: number
    short: number
    gaps: number
    missing_days: number
    rows: DemandProduct[]
  }
  stockout: { rows: number; products: number; rate: number | null } | null
  findings: Finding[]
}

/** 需要の記録の要約を求める欄 */
export interface DemandRequest {
  product: string
  date: string
  units: string
  stock?: string
  horizon?: number
}

/** 異常の検知の分割 1 つの行の数 (ML-EDA の説明の anomaly.rows の 1 つ) */
export interface AnomalySplitRows {
  /** 正解が正常 */
  normal: number
  /** 正解が無く正常と見なした行 */
  presumed: number
  /** 正解が異常 */
  anomaly: number
  /** unlabeled の分割の行 */
  unlabeled: number
}

/** 異常の検知の正解の有る無しと分割ごとの行の数 (ML-EDA の説明の anomaly) */
export interface AnomalySummary {
  /** 行の id の列の名前 */
  id: string
  /** 正解の列があるか */
  labeled: boolean
  /** 正解の欠けた行の扱い */
  unlabeled: 'drop' | 'keep' | 'normal'
  rows: Record<string, AnomalySplitRows>
}

/** 目的変数を決める列 (rain が 1 以上なら umbrella が 1 など) */
export interface DecisiveColumn {
  column: string
  /** 決まりと, 一致する行の数の文 */
  rule: string
  /** 目的変数をその列から作ったと推す文 (手順で作ったと分かるときは空) */
  guess?: string
  /** 学習に使うとまずい理由と, すること */
  message: string
  /**
   * 決まりの種類. range (数の列の値の範囲), value (文字列とカテゴリの列の値ごと), group (同じ値の
   * 行ごと. 顧客の ID など), made (レシピの手順で目的変数を作る元の列)
   */
  kind?: 'range' | 'value' | 'group' | 'made'
}

export interface FrameView {
  rows: number
  columns: { name: string; dtype: string }[]
  head: unknown[][]
}

/** どの列で系列を分けるかの問い (同じ時刻の行が何行もあるのに, 過去の値と正解の手順で分けていないとき) */
export interface SeriesQuestion {
  /** 時刻の列 */
  time: string
  /** 決めるまで書き出しを止めるか (行の並びの順にずらす手順は, 正しいこともあるので聞くだけ) */
  refused: boolean
  message: string
  /** 分ける列と, それで直したレシピ (勧める順. 見つからなければ空) */
  choices: { by: string[]; recipe: Recipe }[]
}

export interface PreviewResult {
  before: FrameView
  after: FrameView
  added: string[]
  removed: string[]
  features?: string[]
  notes?: string[]
  /** 学習に使う列に残る数値でない列 (全ての手順の後だけ. 残る間は学習のプロジェクトへ書き出せない) */
  text_columns?: string[]
  /** 学習に使う列に欠損の残る数値の列 (全ての手順の後だけ. 残る間は学習のプロジェクトへ書き出せない) */
  missing_columns?: string[]
  /** 式で組み立てる問題の, 文として学ぶ列 (欠けた値の補完を勧めない. 全ての手順の後だけ) */
  written_columns?: string[]
  /** 式で組み立てる問題の, 式で使う値の単位を変える手順と, 変えた列か中身の名前 (全ての手順の後だけ) */
  unit_changes?: { op: string; names: string[] }[]
  /** 学習に使う列のうち, 目的変数を決める列 (全ての手順の後だけ. 残る間は学習のプロジェクトへ書き出せない) */
  decisive_columns?: DecisiveColumn[]
  /** 問題から始めたデータの, 問題の相手をまとめる列 (決めていなければ null. 問題から始めていなければ無い) */
  problem_group?: string | null
  /** 系列を分ける列の問い (全ての手順の後だけ. 聞くことが無ければ null) */
  series?: SeriesQuestion | null
  /** 分割の後に分かる気付き (分割をまたぐグループや画像の重なり. 文は notes にも入る) */
  findings?: Finding[]
  splits?: Record<string, number>
  classes?: string[]
  /** 異常の検知の行の数 (他のタスクは null) */
  anomaly?: AnomalySummary | null
  /** 効果の見積もりの分割ごとの群の数 (他のタスクは null) */
  uplift?: UpliftSplits | null
  /** 価格の最適化の分割ごとの値段の範囲 (他のタスクは null) */
  price?: PriceSplits | null
  /** 需要の予測と発注の分割ごとの発注を決める日の範囲と期間の合計 (他のタスクは null) */
  demand?: DemandSplits | null
}

/** 書き出したデータセットに合わせてモデルを組むときの数 */
export interface ModelHints {
  input_shape: number[]
  input_dtype: string
  /** 出力の幅 (目的の無いデータセットは null) */
  outputs: number | null
  /** 文の語彙の大きさ (埋め草と語彙に無い語を含む. 文だけ) */
  vocabulary?: number
  /** 入力ごとの形 (学習済みのモデルの tokenizer の文は input_ids と attention_mask の 2 つ. input_shape などは先頭の入力のもの) */
  inputs?: ModelHintInput[]
  /** 正解の文の手順で書き出したものの, 文の正解の様子 */
  target_text?: TargetText
  /** 区間の正解の手順で書き出したものの, 区間の正解の様子 */
  target_segments?: TargetSegments
  /** 正解の音声の手順で書き出したものの, 正解の音声の様子 */
  target_audio?: TargetAudio
  /** 正解の配列の手順で書き出したものの, 正解の配列の様子 */
  target_array?: TargetArray
}

/** モデルを組むときの入力の 1 つ (形はバッチの次元を除く) */
export interface ModelHintInput {
  name: string
  shape: number[]
  dtype: string
  /** 文の語彙の大きさ (自前の語彙の文だけ) */
  vocabulary?: number
  /** 中身の配列 (件数, 2, 長さ) のどの行か (学習済みの tokenizer で番号にした文と, 注意のマスクも書いた音声だけ) */
  row?: number
  /** 番号にした学習済みのモデルの tokenizer (input_ids だけ) */
  tokenizer?: PretrainedSource
  /** 特徴を取り出した学習済みのモデルの feature extractor (最初の入力だけ) */
  feature_extractor?: PretrainedSource
  /** 画像を前処理した学習済みのモデルの image processor (最初の入力だけ) */
  image_processor?: PretrainedSource
  /** tokenizer, feature extractor, image processor のモデルが手元のディレクトリか (そうなら true. リビジョンを持たない) */
  local?: boolean
}

/** 学習済みのモデルの名前とリビジョン (リビジョンはハッシュに固定したもの. 固定できなければ書いたリビジョンか null) */
export interface PretrainedSource {
  model: string
  revision: string | null
}

/** モデルの入力の 1 つ (ML-EDA の model_inputs. 形の null はバッチの次元) */
export interface ModelInput {
  name: string
  shape: (number | null)[]
  dtype: string
  /** 文の語の番号の入力の語彙の大きさ (埋め込みの数. 文でなければ無い) */
  vocabulary?: number
  /** 中身の配列のどの行か (学習済みの tokenizer で番号にした文と, 注意のマスクも書いた音声だけ) */
  row?: number
  /** 番号にした学習済みのモデルの tokenizer (input_ids だけ) */
  tokenizer?: PretrainedSource
  /** 特徴を取り出した学習済みのモデルの feature extractor (最初の入力だけ) */
  feature_extractor?: PretrainedSource
  /** 画像を前処理した学習済みのモデルの image processor (最初の入力だけ) */
  image_processor?: PretrainedSource
  /** tokenizer, feature extractor, image processor のモデルが手元のディレクトリか (そうなら true. リビジョンを持たない) */
  local?: boolean
}

/** データセットからモデルに要るもの (ML-EDA の model_inputs) */
export interface ModelInputs {
  inputs: ModelInput[]
  task: string | null
  target: string | null
  classes: unknown[] | null
  /** 正解の種類 (バージョン 2 とバージョン 3 の mask, point_cloud, 数値の配列の array. バージョン 1 の他は null) */
  target_kind?: string | null
  /** 数値の配列の 1 件の正解の形 (チャンネル, 空間の軸...) */
  target_shape?: number[] | null
  /** 1 件に出す値の数 (分類はクラスの数, 回帰と時系列の予測は予測する列の数, 領域は背景を含むクラスの数, 点群は出す点の数) */
  outputs: number | null
}

export interface ExportResult {
  path: string
  info: Record<string, unknown>
  /** 書き出しの注意 (手順で失ったもの, 除いた行など. 無ければ空) */
  notes?: string[]
  /** モデルを組むときの数 (文として学ぶ列のある式の問題は null) */
  hints?: ModelHints | null
}

interface DatasetBase {
  name: string
  path: string
  /** dataset.yaml のバージョン (読めないものは書かれた値のまま) */
  format_version: unknown
  created_at: string | null
  /** プロジェクトへ書き出したもの (書き出したデータか問題の設定の名前. 空のこともある) */
  project?: string
  /** project の元 (登録したデータか, ML-Pathfinder の保存場所の問題の設定) */
  project_from?: 'source' | 'problem'
}

/** バージョン 1 と 4 (1 件 = 1 行の表. 4 は 1 件に複数の入力がある. load_dataset で読む) */
export interface TableDataset extends DatasetBase {
  form: 'table'
  kind: string
  task: string
  target: string | null
  /** 正解の列の数 (2 列以上なら target は最初の列) */
  target_count?: number
  splits: Record<string, number>
  features: number
  /** モデルに要るもの */
  model: ModelInputs
  /** 異常の検知の説明 (他のタスクは null) */
  anomaly?: AnomalySummary | null
  /** 効果の見積もりの説明 (他のタスクは null) */
  uplift?: UpliftSplits | null
  /** 価格の最適化の説明 (他のタスクは null) */
  price?: PriceSplits | null
  /** 需要の予測と発注の説明 (他のタスクは null) */
  demand?: DemandSplits | null
}

/** 正解の出どころ (ML-EDA の target.origin) */
export interface PairOrigin {
  type: string
  name?: string | null
  settings?: Record<string, unknown>
}

/** バージョン 2 の項目 (入力か正解) */
export interface ItemEntry {
  name: string
  kind: string
  role: string
  units: string | null
  convention: Record<string, unknown> | null
  shape: (number | null)[] | null
  formats: string[] | null
  /** 書き出しでかけた中身の手順 (バージョン 3 の手順をかけた項目だけ) */
  steps: RecipeStep[] | null
}

/** バージョン 2 とバージョン 3 (入力と正解がファイルの組. load_items で読む. バージョン 3 は中身の手順付き) */
export interface ItemsDataset extends DatasetBase {
  form: 'items'
  role: string | null
  target: { kind: string | null; entries: string[]; origin: PairOrigin }
  entries: ItemEntry[]
  splits: Record<string, number>
  items: number
  /** 座標の正規化の方法 (かけた場合だけ) */
  normalization: string | null
  notes: string[]
  /** モデルに要るもの (求められないもの (群分けの表など) は null) */
  model: ModelInputs | null
  /** モデルに要るものを求められない理由 */
  model_error: string | null
}

/** バージョン 5 (頂点と辺でできたグラフ. load_dataset で読む) */
export interface GraphDataset extends DatasetBase {
  form: 'graph'
  /** 1 件が何か (グラフ 1 枚か, 分けない 1 枚の全体) */
  unit: 'graph' | 'whole'
  /** 分割ごとのグラフの枚数 (分けないなら空) */
  splits: Record<string, number>
  /** 1 枚の頂点と辺の数の, 最小と最大 */
  nodes: [number, number]
  edges: [number, number]
  /** 書き出した列の名前 (頂点, 辺, グラフごと) */
  columns: { node: string[]; edge: string[]; graph: string[] }
  notes: string[]
}

/** 読めないデータセット (知らないバージョン, 壊れたもの) */
export interface UnreadableDataset extends DatasetBase {
  form: 'unreadable'
  /** ML-EDA が読めるバージョンの他のバージョン */
  unknown_version: boolean
  error: string
}

export type DatasetSummary = TableDataset | ItemsDataset | GraphDataset | UnreadableDataset

/** ファイルの組の書き出しに共通の設定 */
export interface PairExportBase {
  name: string
  overwrite: boolean
  split: {
    method?: 'random' | 'group' | 'none'
    /** 正解の無い件を unlabeled の分割に書くなら keep (除くなら省く) */
    unlabeled?: 'drop' | 'keep'
    valid: number
    test: number
    seed: number
  }
  groups?: Record<string, string>
  origin: PairOrigin
  /** 項目の名前から中身の手順の並び (渡すとバージョン 3 で書き出す) */
  item_steps?: Record<string, RecipeStep[]>
  /** 入力と正解のディレクトリの外を指すリンクの先も写すか (無ければコピーしない) */
  follow_links?: boolean
}

export interface ImageMaskExport extends PairExportBase {
  images: string
  masks: string
  classes?: Record<string, string>
  mask_suffix: string
}

export interface CaptureCloudExport extends PairExportBase {
  captures: string
  clouds: string
  cloud_units: string
}

/** ML-EDA のファイルの組の書き出しの注意の目印 (code は ML-EDA の NOTICE_CODES) */
export interface ExportNotice {
  code: string
  count: number
  message: string
  /** ファイルの呼び名 (画像, 領域, 撮影, 点群) */
  label?: string
  /** 分割の名前 */
  split?: string
}

export interface PairExportResult {
  path: string
  info: Record<string, unknown>
  notes: string[]
  /** 注意の目印 (notes と同じ順. 種類で案内を出し分ける. ファイルの組の書き出しだけ) */
  notices?: ExportNotice[]
  /** モデルに要るもの (一覧と同じ. 求められなければ null) */
  model?: ModelInputs | null
  /** モデルに要るものを求められない理由 */
  model_error?: string | null
}

/** ML-Quest のファイルの組の書き出しの設定 (問題の設定の data.export) */
export interface PairSettings {
  function: 'export_image_masks' | 'export_capture_clouds'
  inputs: string | null
  targets: string | null
  split: {
    method?: 'random' | 'group' | 'none'
    unlabeled?: 'drop' | 'keep'
    valid?: number
    test?: number
    seed?: number
  }
  groups: Record<string, string> | null
  origin: Partial<PairOrigin>
  options: {
    classes?: Record<string, string>
    mask_suffix?: string
    cloud_units?: string
    /** 項目の名前から中身の手順の並び (手順が無ければ無い) */
    item_steps?: Record<string, RecipeStep[]>
  }
}

/** ファイルの組の役割の問題の設定から始めたときの下書きと書き出し先 */
export interface ProblemPairs {
  name: string | null
  path: string
  /** 書き出すときに送り返す, 問題の設定のファイルの中身の目印 */
  version: string
  form: 'image_masks' | 'capture_clouds'
  export: PairSettings
  notes: string[]
  project: ProjectPlace
}

/** 問題の設定のプロジェクトへ書き出して反映した結果 */
export interface ProblemPairsResult extends PairExportResult {
  changes: string[]
  conflicts: ProblemFinding[]
  version: string
}

/** 問題の設定から始めた結果 (ファイルの組の役割は source が null で form を持つ) */
export interface ProblemStarted {
  source: Source | null
  problem: string
  form: 'image_masks' | 'capture_clouds' | null
  notes: string[]
  /** 開くタブ (クラスタリングは ① の書き出しを指す export. 他は null) */
  tab: 'export' | null
}

/** 多視点の撮影の 1 件 (各枚と上から見たカメラの配置) */
export interface CaptureItem {
  frames: {
    index: number
    tracking: string | null
    image: boolean
    depth: boolean
    confidence: boolean
  }[]
  layout: {
    /** 物の周りを回った撮影か (違えば位置は null) */
    orbit: boolean
    cameras: { frame: number; x: number | null; y: number | null; tracked: boolean }[]
    /** 最も大きい方位の隙間 (度) と, その始まりの方位 (度. 上から見て反時計回り) */
    gap: number | null
    gap_from: number | null
  }
  intrinsics: Record<string, number | null>
  point_cloud: boolean
}

/** 音声の 1 件 (先頭の決まった秒まで). 波形はチャンネルを平均した振幅の区間ごとの最小と最大 */
export interface AudioItem {
  sample_rate: number
  channels: number
  /** 全体の長さ (秒. 分からなければ null) */
  duration: number | null
  /** 再生と波形に使う長さ (秒) */
  seconds: number
  /** 先頭だけを読んだか */
  truncated: boolean
  waveform: { min: number[]; max: number[] }
}

export interface PointsItem {
  count: number
  points: number[]
  colors: number[] | null
  /** 色分けに使う, 点と同じ順の値 (選んだときだけ. 数でなければ null) */
  values?: (number | null)[]
  /** 全ての点の値の最小と最大 (数の値が無ければ null) */
  low?: number | null
  high?: number | null
  /** 種類の番号とみなせる値の, 番号ごとの点の数 (大きさのある値では null) */
  labels?: { label: number; count: number }[] | null
  /** 1 点の値の軸 (1 つの数なら空, 3 つの値なら [3], 行列なら [3, 3]) */
  shape?: number[]
}

/** 中身の手順の前と後の音声 (先頭の決まった秒の波形と, 再生用の WAVE の data URL) */
export interface AudioPreviewItem extends AudioItem {
  src: string
}

/** 学習済みのモデルの特徴の抽出をかけた後の 1 件 (音声ではないので鳴らさない) */
export interface FeaturePreviewItem {
  /** 使ったモデルの名前, リビジョン, 標本化の周波数, 手元のディレクトリのモデルか */
  features: PretrainedSource & { sampling_rate: number; local: boolean }
  /** 2 次元の特徴の灰色の画像 (長い軸が横, 0 行目が下) */
  image?: string
  /** 波形のまま受けるモデルの, 振幅の最大を 1 にそろえた波形 */
  waveform?: Omit<AudioItem, 'duration' | 'truncated'>
  /** 注意のマスクが 1 の秒 (パディングでない長さ. マスクを書いたときだけ) */
  valid_seconds?: number
}

/** 中身の手順の前と後の 1 件 (画像は PNG の data URL, 文は文字と [番号, 語], 点群は点, 音声は波形と音, 数値の配列は選んだチャンネルと切り口の値, 学習済みのモデルの特徴の抽出の後は特徴) */
export interface ItemPreviewItem {
  index: number
  label: string | null
  shape: number[]
  before: string | PointsItem | AudioPreviewItem | ArrayViewData
  after:
    string | [number, string][] | PointsItem | AudioPreviewItem | FeaturePreviewItem | ArrayViewData
}

export interface ItemPreview {
  items: ItemPreviewItem[]
  fit_rows: number
}

/** 記録した軌跡の値の要約 (ML-EDA の describe_trajectory の length, return) */
export interface TrajectoryStats {
  min: number | null
  max: number | null
  mean: number | null
  std: number | null
  median: number | null
}

/** 記録した軌跡の観測か行動の 1 つの要素 */
export interface TrajectoryElement {
  name: string
  type: string
  /** 空の数 (nan は値なので含まない) */
  missing: number
  nan: number
  infinite: number
  min: number | null
  max: number | null
  mean: number | null
  std: number | null
  median: number | null
  /** 整数の列で, 異なる値が 50 以下なら値ごとの数 */
  counts: { value: number; count: number }[] | null
}

/** 記録した軌跡のエピソードの終わり方 */
export type TrajectoryEnd = 'terminated' | 'truncated' | 'stop' | 'handover' | 'open'

/** 記録した軌跡の 1 つのエピソード */
export interface TrajectoryEpisode {
  episode: number
  rows: number
  length: number
  /** 報酬の和 (有限でなければ null) */
  return: number | null
  end: TrajectoryEnd
  seed: number | null
}

/** 記録した軌跡の要約 (ML-EDA の describe_trajectory) */
export interface TrajectorySummary {
  name: string
  format: string
  described: boolean
  format_version: number | null
  source: string | null
  env: unknown
  epoch: number | null
  description: string | null
  complete: boolean | null
  dropped_episodes: number | null
  observation_space: Record<string, unknown> | null
  action_space: Record<string, unknown> | null
  rows: number
  episodes: number
  steps: number
  columns: { name: string; type: string }[]
  observation_columns: string[]
  action_columns: string[]
  extra_columns: string[]
  guarded: boolean
  /** 行動を選んだ確率の列 (action_prob) があるか */
  with_action_prob: boolean
  length: TrajectoryStats
  return: TrajectoryStats
  unknown_returns: number
  ends: Record<TrajectoryEnd, number>
  observations: TrajectoryElement[]
  actions: TrajectoryElement[]
  guard: {
    results: Record<string, number>
    /**
     * 守りが働いた理由の型ごとの行の数 (多い順). reason は観測や行動の値と例外の文を除いた型
     * (例: 観測の要素 0 が範囲の外) で, example はその型の最初の理由の文 (値を含む)
     */
    reasons: { reason: string; count: number; example: string }[]
  } | null
  /** 確率の列の空の数, 範囲 (0 より大きく 1 以下) の外の数と, 範囲の中の値の要約 */
  action_prob: (TrajectoryStats & { missing: number; out_of_range: number }) | null
  per_episode: TrajectoryEpisode[]
  per_episode_truncated: boolean
  notes: string[]
}

/** ユーザーごとか品物ごとの反応の数の要約 (ML-EDA の describe_reactions の per_user, per_item) */
export interface ReactionCounts {
  min: number | null
  max: number | null
  mean: number | null
  std: number | null
  median: number | null
  /** 1 回だけの数 */
  once: number
  /** 区切りごとの数 (to は含み, 最後は null) */
  bins: { from: number; to: number | null; count: number }[]
}

/** ランキングの反応の表の要約 (ML-EDA の describe_reactions) */
export interface ReactionsSummary {
  columns: {
    user: string
    item: string
    time: string
    reaction: string | null
    /** 表示だけのフラグの列 */
    shown: string | null
    /** 提示の列 (フラグの列があるときだけ) */
    presentation: string | null
  }
  source: Record<string, unknown>
  /** 除く前の行の数 */
  rows: number
  /** 残した反応の数 */
  reactions: number
  dropped: {
    missing: number
    unreadable_time: number
    not_positive: number
    /** 表示だけのフラグを読めない行 */
    unreadable_shown: number
    /** 選んだ行と同じ提示の同じ品物の表示だけの行 */
    conflict: number
    /** 同じ提示の同じ品物の表示だけの行の 2 行目から */
    duplicate_shown: number
    total: number
  }
  users: number
  items: number
  pairs: number
  repeated: number
  density: number | null
  per_user: ReactionCounts
  per_item: ReactionCounts
  popularity: {
    top_items: number
    top_share: number | null
    gini: number | null
    popular: { item: string | number | boolean; reactions: number }[]
  }
  time: {
    kind: 'number' | 'datetime'
    min: number | string | null
    max: number | string | null
    distinct: number
  }
  reaction: {
    min: number | null
    max: number | null
    mean: number | null
    std: number | null
    median: number | null
  } | null
  /** 表示だけの記録の要約 (フラグの列が無ければ null) */
  shown: {
    /** 残した表示だけの行 (学習の負の例) */
    negatives: number
    users: number
    items: number
    /** 1 回の提示の決め方 (ユーザーと提示の列か, ユーザーと時刻の組) */
    by: 'presentation' | 'time'
    presentations: number
    /** 選んだ反応のある提示の数 */
    chosen_presentations: number
    /** 反応の表に無い品物の表示だけの行 */
    unseen_items: number
  } | null
  notes: string[]
}

/** ランキングの問題の設定の列で読んだ反応の表 */
export interface ReactionsResult {
  /** 問題の設定の名前 */
  name: string | null
  /** problem.yaml の場所 */
  path: string
  /** ユーザーごとに並べる件数の答え */
  k: number | null
  summary: ReactionsSummary
}

/** 反応の表をプロジェクトへ写した結果 */
export interface ReactionsExportResult {
  path: string
  /** 写したか (書き出し先が登録した表そのものなら false) */
  copied: boolean
  /** 骨組みが反応とみなす行の数 */
  reactions: number
  /** 骨組みが除く行の数 */
  dropped: number
}

/**
 * 群の要約の 1 行 (ML-EDA の describe_groups の groups. ML-Quest のクラスタリングの骨組みの
 * evaluations/group_summary.json の行と同じ形). 群を作った列ごとの要約は列の名前の鍵で,
 * 数の列は平均, 他の列は最も多い値と割合の文 (行の無い群は null)
 */
export interface GroupRow {
  /** k-means では 0 から始まる群の番号. 最後の全ての行の行は「全体」 */
  group: number | string
  rows: number
  share: number | null
  /** 作り直した群のうち最も重なる群との Jaccard 係数の平均 (全体と行の無い群は null) */
  stability: number | null
  [column: string]: number | string | null
}

/** 学習に通さずに作った群の要約 (ML-EDA の describe_groups) */
export interface GroupSummary {
  method: 'kmeans' | 'labels'
  k: number
  rows: number
  columns: { numeric: string[]; categorical: string[] }
  /** 符号化した行の幅 */
  width: number
  seed: number | null
  groups: GroupRow[]
  /**
   * 作り直した群との調整ランド指数の平均と最も低い値. method は数え方 (seed は種を変えて,
   * sample は種を変えて行の fraction の割合を引き直して作り直す. seed では fraction は null)
   */
  stability: {
    method: 'seed' | 'sample'
    repeats: number
    fraction: number | null
    ari: number | null
    ari_min: number | null
  } | null
  silhouette: number | null
  source: Record<string, unknown>
  notes: string[]
}

/** 群を作る要求 */
export interface GroupRequest {
  columns: string[]
  k: number
  seed: number
  /** 安定性の数え方 (問題の設定の答え. 無ければ seed) */
  stability: 'seed' | 'sample'
}

/** 群分けの表の書き出しの要求 (ML-EDA の export_group_rows) */
export interface GroupExport {
  columns: string[]
  /** 行を見分ける列 (無ければ行の位置) */
  id: string | null
  split: { method: 'random' | 'none'; valid: number; test: number; seed: number }
  name: string
  overwrite: boolean
}

/** クラスタリングの問題の設定の答え (ML-Quest の ml.parts.<n>.group) */
export interface GroupAnswers {
  /** 群を作る列 (答えていなければ空) */
  columns: string[]
  /** 行を見分ける列 */
  id: string | null
  /** 群の数の答え (答えていなければ null) */
  k: number | null
  /** 安定性の数え方 (種を変えるか標本を変えるか) と, その言葉 */
  stability: 'seed' | 'sample' | null
  stability_label: string | null
}

/** 群分けのタブが読む, 始めた問題の設定の答えとプロジェクトの書き出し先 */
export interface GroupProblem {
  name: string | null
  /** problem.yaml の場所 */
  path: string
  /** クラスタリングで学習する役割でなければ null */
  group: GroupAnswers | null
  project: ProjectPlace | null
}

/** 群分けのタブから問題の設定に反映する選び方 (書いた欄だけを反映する) */
export interface GroupChoice {
  columns: string[]
  /** 行を見分ける列 (null は外す) */
  id: string | null
  k: number
}

/** 群分けのタブの選び方を問題の設定に試しに反映した結果 */
export interface GroupCheck {
  name: string | null
  path: string
  /** 反映するときに送り返す, 問題の設定のファイルの中身の目印 */
  version: string
  /** 反映すると変わる点 (同じ値は出さない) */
  changes: string[]
}

/** 群分けのタブの選び方を問題の設定に反映した結果 */
export interface GroupWritten {
  changes: string[]
  /** 反映した後の答え */
  group: Omit<GroupAnswers, 'stability_label'>
  path: string
  version: string
}

/** クラスタリングの表をプロジェクトへ写した結果 */
export interface GroupProjectResult {
  path: string
  /** 写したか (書き出し先が登録した表そのものなら false) */
  copied: boolean
  rows: number
  /** 骨組みが群を作る列と, 行を見分ける列 */
  columns: string[]
  id: string | null
}
