import type {
  ColumnInfo,
  DecisiveColumn,
  Finding,
  Profile,
  Recipe,
  RecipeStep,
  SeriesQuestion,
  WrittenSplit,
} from '../api/types'
import { GIVEN, givenSplit, sidesText, writtenSplits } from './givenSplit'
import { hasPartner, keepsValues, plainPair } from './materials'
import { looksLikeDatetime } from './recipe'
import { autoItemSteps, autoRecipe, ITEM_KINDS, unreadableFilter } from './suggest'
import { STAGE_NAMES } from './stage'

/** 選んだときにすること (レシピを置き換える, データの設定を変える, このままにする) */
export type DecisionAction =
  | { kind: 'recipe'; recipe: Recipe }
  | { kind: 'source'; target?: string | null; options?: Record<string, unknown> }
  | { kind: 'dismiss' }

export interface DecisionChoice {
  label: string
  action: DecisionAction
  /** 勧める選択肢 (目印を付ける) */
  primary?: boolean
  /**
   * 選んだことをブラウザに保存し, 次から出さない. 「このまま」 (dismiss) は
   * いつも保存する. 他は, 選んだ結果で当てはまらなくなれば消える
   */
  remember?: boolean
}

/** 自動では決めきれず, ユーザーに選んでもらうこと */
export interface Decision {
  id: string
  title: string
  message: string
  choices: DecisionChoice[]
}

// 読み方を選べる表の読み込み
const TABLE_LOADERS = new Set(['csv', 'json', 'parquet', 'excel'])

// 目的の列によく使う名前
const TARGET_NAMES =
  /^(label|labels|target|y|class|category|sentiment|price|sales|churn|survived)$/i

const UNITS: Record<string, string> = { char: '文字', word: '語', subword: 'サブワード' }

/** 中身の手順を分析から作り, 読めない件を除く手順を先頭に足したレシピ */
export function withAutoItems(recipe: Recipe, kind: string, profile: Profile): Recipe {
  const filter = unreadableFilter(kind, profile)
  const has = recipe.steps.some((step) => JSON.stringify(step) === JSON.stringify(filter))
  return {
    ...recipe,
    steps: filter && !has ? [filter, ...recipe.steps] : recipe.steps,
    // 組の画像では, 値をそのままにする (片方だけを正規化すると, 組どうしの値を比べられないため)
    item_steps: autoItemSteps(kind, profile).filter(
      (step) => step.op !== 'normalize' || !keepsValues(recipe, kind, profile),
    ),
  }
}

/** 時刻の間隔 (秒) を lag の freq にする (1D, 1h, 30min, 15s) */
export function toFreq(seconds: number): string {
  if (seconds % 86400 === 0) return `${seconds / 86400}D`
  if (seconds % 3600 === 0) return `${seconds / 3600}h`
  if (seconds % 60 === 0) return `${seconds / 60}min`
  if (Number.isInteger(seconds)) return `${seconds}s`
  // 1 秒の端数はミリ秒 (それより細かければマイクロ秒) で
  const ms = seconds * 1000
  return Number.isInteger(ms) ? `${ms}ms` : `${Math.max(1, Math.round(ms * 1000))}us`
}

// 長さの変わる間隔 (月や年. 28 日以上) は日付でずらせない
const MONTHLY = 28 * 86400

/** 時刻の間隔 (秒) を画面の言葉にする */
function freqLabel(seconds: number): string {
  if (seconds % 86400 === 0) return `${seconds / 86400} 日`
  if (seconds % 3600 === 0) return `${seconds / 3600} 時間`
  if (seconds % 60 === 0) return `${seconds / 60} 分`
  return `${seconds} 秒`
}

/** 手順が列を, 列の並びでない引数 (condition の column, lag の time と by など) で使うか */
function usesDirectly(step: RecipeStep, column: string): boolean {
  if (step.op === 'drop_columns') return false
  if ([step.column, step.time, step.columns, step.by].includes(column)) return true
  return Array.isArray(step.by) && (step.by as unknown[]).includes(column)
}

/**
 * 列を落とす手順に列を足す
 *
 * 列の並びでない引数で列を使う手順 (目的変数を作る condition など) があれば, その最後の手順の直後に
 * 落とす手順を作る (使う前に消すと前処理が失敗するため). そうした手順が無ければ, 最初の落とす手順に
 * 足すか, 先頭に手順を作る. 落とした後の手順の列の並び (`one_hot` の `columns` など) からも列を外し,
 * 空になった手順は消す. 消した列を後の手順が指すと, 前処理が失敗するため
 */
export function addDrop(recipe: Recipe, column: string): Recipe {
  let last = -1
  recipe.steps.forEach((step, index) => {
    if (usesDirectly(step, column)) last = index
  })
  const found = last < 0 ? recipe.steps.findIndex((step) => step.op === 'drop_columns') : -1
  const index = found < 0 ? last + 1 : found
  const steps: RecipeStep[] = [...recipe.steps]
  if (found < 0) steps.splice(index, 0, { op: 'drop_columns', columns: [] })
  const step = steps[index]!
  const columns = Array.isArray(step.columns) ? (step.columns as string[]) : []
  if (columns.includes(column)) return recipe
  steps[index] = { ...step, columns: [...columns, column] }
  const tail = steps.slice(index + 1).flatMap((later) => {
    if (!Array.isArray(later.columns) || !(later.columns as string[]).includes(column)) {
      return [later]
    }
    const rest = (later.columns as string[]).filter((name) => name !== column)
    return rest.length ? [{ ...later, columns: rest }] : []
  })
  return { ...recipe, steps: [...steps.slice(0, index + 1), ...tail] }
}

/** 列の値がそのまま入力になる種類 (ほかの種類は 1 件ごとの中身が入力で, 列は使わない) */
const COLUMN_KINDS = ['table', 'timeseries']

/**
 * 列に書いた分け方で分けるレシピ
 *
 * 表と時系列では, 分け方の列が入力に残らないように, 列を削除する手順も足す
 *
 * @param recipe - 今のレシピ
 * @param kind - データの種類
 * @param item - 分け方を書いた列
 */
export function withGivenSplit(recipe: Recipe, kind: string, item: WrittenSplit): Recipe {
  const next = { ...recipe, split: givenSplit(recipe.split, item) }
  return COLUMN_KINDS.includes(kind) ? addDrop(next, item.column) : next
}

/** 列を足してよい同じ種類の手順か (columns の他の引数が全て同じものだけ) */
function sameKind(left: RecipeStep, right: RecipeStep): boolean {
  const { columns: _left, ...leftRest } = left
  const { columns: _right, ...rightRest } = right
  return (
    JSON.stringify(Object.entries(leftRest).sort()) ===
    JSON.stringify(Object.entries(rightRest).sort())
  )
}

/**
 * 戻した列の手順は, この中で一番前の手順の前に置く (欠損を埋めてから符号化し, 最後に標準化するため).
 * 時系列の自動の手順は, 欠損を埋める手順の後に過去の値 (lag) と列を指定しない欠損のある行の削除を置くので,
 * その前にも置く (後ろだと, 埋める前に欠損のある行が全て落ちるため)
 */
function isLater(step: RecipeStep): boolean {
  if (step.op === 'drop_missing') return step.columns === undefined
  return LATER_OPS.has(step.op)
}
const LATER_OPS = new Set(['one_hot', 'label_encode', 'standardize', 'lag'])

/**
 * 外した列を, 列の型から作る手順に通す手順を返す
 *
 * 前の扱いではなく, 今の型から作り直す (偏った数値の列の対数も). 型で落とす列は通さない. ただし文字列の
 * ID の列は, 符号化しないと学習で止まるので番号にする
 */
function remakeSteps(column: string, info: ColumnInfo, findings: Finding[]): RecipeStep[] {
  const skewed = findings.filter((item) => item.code === 'skewed' && item.columns.includes(column))
  const made = autoRecipe({ [column]: info }, null, skewed, {})
  if (!made.some((step) => step.op === 'drop_columns')) return made
  const stringLike = !/int|float|bool/.test(info.dtype)
  return info.type === 'id' && stringLike ? [{ op: 'label_encode', columns: [column] }] : []
}

/**
 * 列の型から作る手順の, 過去の値の手順 (時系列でなければ null)
 *
 * 画面の「列の型から手順を作る」と同じ引数で作る. 数の列を戻すときに, 列の並びのある過去の値の手順が
 * 1 つも無ければ (列が 1 つだけで, 削除で手順ごと消えたなど), これを作り直して足す
 */
export function autoLag(profile: Profile, recipe: Recipe): RecipeStep | null {
  const target = recipe.target
  const made = autoRecipe(
    profile.columns,
    target,
    profile.findings,
    profile.overview.roles ?? {},
    target ? (profile.timeseries?.columns[target]?.period ?? null) : null,
    profile.timeseries?.series_by ?? null,
    profile.timeseries?.interval_seconds ?? null,
    recipe.task,
  )
  return made.find((step) => step.op === 'lag') ?? null
}

/**
 * 列を落とす手順から列を外す (空になった手順は消す)
 *
 * 列の情報を渡すと, 外した列を列の型から作る手順に通し直す (`remakeSteps`). 落とすときに後の手順の列の
 * 並びから外しているので, 戻すだけでは文字列のカテゴリが符号化されずに残るため. 同じ種類の手順が
 * あれば列の並びに足し (引数まで同じ手順の並びが auto なら足さない), 無ければ `isLater` の手順の前
 * (無ければ最後) に置く. 数の列は過去の値の手順にも足す
 *
 * @param findings - 分析の気付き (偏った数値の列に対数を取り直すため)
 * @param lag - 列の型から作る過去の値の手順 (`autoLag`. 列の並びのある過去の値の手順が無いときに作り直す)
 */
export function removeDrop(
  recipe: Recipe,
  column: string,
  info?: ColumnInfo,
  findings: Finding[] = [],
  lag: RecipeStep | null = null,
): Recipe {
  const steps: RecipeStep[] = []
  let removed = false
  for (const step of recipe.steps) {
    if (step.op !== 'drop_columns' || !Array.isArray(step.columns)) {
      steps.push(step)
      continue
    }
    const columns = (step.columns as string[]).filter((name) => name !== column)
    removed ||= columns.length !== step.columns.length
    if (columns.length) steps.push({ ...step, columns })
  }
  if (!removed || !info) return { ...recipe, steps }
  for (const step of remakeSteps(column, info, findings)) {
    if (!Array.isArray(step.columns) || !(step.columns as string[]).includes(column)) continue
    // 引数まで同じ手順が型から列を選ぶ (auto) なら, その手順が拾う
    if (steps.some((current) => current.columns === 'auto' && sameKind(current, step))) continue
    const same = steps.findIndex(
      (current) => sameKind(current, step) && Array.isArray(current.columns),
    )
    if (same >= 0) {
      const current = steps[same]!
      const columns = current.columns as string[]
      if (!columns.includes(column)) steps[same] = { ...current, columns: [...columns, column] }
      continue
    }
    const before = steps.findIndex(isLater)
    steps.splice(before < 0 ? steps.length : before, 0, { ...step, columns: [column] })
  }
  // 数の列は, 列の並びのある過去の値の手順の全てにも足す. 時系列の自動の手順は数の列の過去の値を
  // 作るので, 型から作り直すと過去の値の列も戻る. そうした手順が無ければ作り直す
  if (info.type === 'numeric') {
    const lagged = steps.some((current) => current.op === 'lag' && Array.isArray(current.columns))
    if (!lagged && lag) {
      const before = steps.findIndex(isLater)
      steps.splice(before < 0 ? steps.length : before, 0, { ...lag, columns: [column] })
    }
    steps.forEach((current, index) => {
      const columns = current.columns
      if (current.op !== 'lag' || !Array.isArray(columns) || columns.includes(column)) return
      steps[index] = { ...current, columns: [...(columns as string[]), column] }
    })
  }
  return { ...recipe, steps }
}

/** グループで分ける分割 (相手をまとめる列で分ける) */
const GROUP_SPLITS = ['group', 'group_time', 'stratified_group']

/**
 * 同じ値の行ごとに決まる列を, グループの列にできるか
 *
 * 問題から始めたデータで問題の相手をまとめる列が別の列に決まっているときと, レシピが既に別の列で
 * グループに分けているときは, 決まった分割を上書きしないので出さず, 文で知らせる. 既にその列で
 * 分けているときと, 分けない分割 (`none`) にも出さない
 *
 * @param problemGroup - 問題の相手をまとめる列 (問題から始めていなければ undefined, 決めていなければ null)
 * @returns 出せるか (ok) と, カードの文に足す文 (note)
 */
function groupable(
  recipe: Recipe,
  column: string,
  problemGroup: string | null | undefined,
): { ok: boolean; note: string } {
  const { method, column: current } = recipe.split
  if (problemGroup && problemGroup !== column) {
    return {
      ok: false,
      note: `問題で相手をまとめる列が ${problemGroup} に決まっているので、グループの列は変えません。`,
    }
  }
  if (GROUP_SPLITS.includes(method) && current && current !== column) {
    return {
      ok: false,
      note: `分割は既に ${current} でグループに分けているので、グループの列は変えません。`,
    }
  }
  const already = GROUP_SPLITS.includes(method) && current === column
  return { ok: !already && method !== 'none', note: '' }
}

/**
 * 列をグループの列にして, 学習に使う列から削除する
 *
 * 同じ値の行が学習用と検証用に分かれると答えが漏れるので, 同じ値の行を同じ分割に入れる. グループの
 * 分割はそのまま列だけを替え, 時刻の順に分けていればグループと時刻の組にし, 他は層化したグループに
 * する (目的変数を決める列は分類で出るため). 列を削除しても, 分割は削除する前の表の列で分ける.
 * 問題から始めたデータでは, 反映するときにバックエンドが同じ列を問題の相手をまとめる列に答える
 */
function groupAndDrop(recipe: Recipe, column: string): Recipe {
  const { method: current } = recipe.split
  const method = GROUP_SPLITS.includes(current)
    ? current
    : current === 'time'
      ? 'group_time'
      : 'stratified_group'
  return { ...addDrop(recipe, column), split: { ...recipe.split, method, column } }
}

/**
 * 目的の列の候補 (よくある名前, 無ければ後ろの方の数値かカテゴリの列). 正解の文を選ぶ
 * とき (中身のあるデータでタスクを決めないレシピ) は, 文の列を先に, 次にカテゴリの列
 * (短い文の少ない件は, 文の列でもカテゴリと推定されるため). 学習用とテスト用などの分け方を
 * 書いた列は, 当てる値ではないので出さない
 */
function targetCandidates(profile: Profile, sentences = false): string[] {
  const reserved = new Set([
    ...Object.values(profile.overview.roles ?? {}),
    ...(profile.splits ?? []).map(({ column }) => column),
  ])
  if (sentences) {
    const pick = (type: string) =>
      Object.entries(profile.columns)
        .filter(([name, info]) => !reserved.has(name) && info.type === type)
        .map(([name]) => name)
    return [...pick('text'), ...pick('categorical')].slice(0, 3)
  }
  const usable = Object.entries(profile.columns).filter(
    ([name, info]) =>
      !reserved.has(name) && ['numeric', 'categorical', 'boolean'].includes(info.type),
  )
  const named = usable.filter(([name]) => TARGET_NAMES.test(name)).map(([name]) => name)
  const rest = usable
    .map(([name]) => name)
    .filter((name) => !named.includes(name))
    .reverse()
  return [...named, ...rest].slice(0, 3)
}

/**
 * 分析とレシピから, ユーザーに決めてほしいことを挙げる
 *
 * 既に決めたもの (decided) と, 状況が変わって当てはまらないものは出さない
 */
export function findDecisions({
  profile,
  recipe,
  kind,
  target,
  loader,
  options,
  decided,
  decisive = [],
  problemGroup,
  series = null,
  textTarget = false,
  noTarget = false,
  formula = false,
}: {
  profile: Profile
  recipe: Recipe
  kind: string
  target: string | null
  loader: string
  options: Record<string, unknown>
  decided: ReadonlySet<string>
  /** 学習に使う列のうち, 目的変数を決める列 (全ての手順の後の様子から. 届くまでは空) */
  decisive?: DecisiveColumn[]
  /** 問題の相手をまとめる列 (問題から始めていなければ undefined, 決めていなければ null) */
  problemGroup?: string | null
  /** どの列で系列を分けるかの問い (全ての手順の後の様子から. 届くまでは null) */
  series?: SeriesQuestion | null
  /** 始めた問題が正解が文の問題か (目的変数のカードで正解の文の列を選ぶ) */
  textTarget?: boolean
  /** 目的変数を使わない問題から始めたか (目的変数を選ぶカードを出さない) */
  noTarget?: boolean
  /**
   * 式で組み立てる問題から始めたか. 式は書き出した値をそのまま使うので, 値, 列, 行の分け方を
   * 変える選択を勧めない
   */
  formula?: boolean
}): Decision[] {
  const found: Decision[] = []
  // 全ての行で 1 つの答えを決める式の問題か (分けると, 残りの行を使わない答えになる)
  const undivided = formula && recipe.split.method === 'none'
  const codes = (code: string) => profile.findings.filter((item) => item.code === code)
  const keep: DecisionChoice = { label: 'このまま', action: { kind: 'dismiss' } }

  // Excel の他のシート (読み込みの設定でシートを選んでいない場合. 他の
  // 判断が全て変わるので先頭)
  const sheets = profile.overview.sheets ?? []
  if (sheets.length > 1 && options.sheet === undefined) {
    const current = profile.overview.sheet ?? sheets[0]!
    found.push({
      id: `sheet:${sheets.join('|')}`,
      title: `シートが ${sheets.length} 枚あります`,
      message: `今は最初のシート ${current} を読んでいます。分析したいデータが別のシートにあれば選びます (読み込みの設定の sheet と同じ).${sheets.length > 7 ? ` ここには 6 枚まで出すので、他のシートは「読み込みの設定」の sheet に名前を書きます。` : ''}`,
      choices: [
        { label: `${current} (このまま)`, primary: true, action: { kind: 'dismiss' } },
        ...sheets
          .filter((name) => name !== current)
          .slice(0, 6)
          .map((name) => ({
            label: name,
            action: { kind: 'source' as const, options: { ...options, sheet: name } },
          })),
      ],
    })
  }

  // クラスとして読んだが, 同じ名前どうしの中身が似ていて, 組にも見える画像か音声のフォルダ (件数と
  // 列が全て変わるので先頭). 似ていないものは, クラスごとのフォルダに同じ番号を付けただけのことが
  // 多いので, 気付きに出すだけにして聞かない
  const pairable = codes('pairable_files').find((item) => item.severity === 'warning')
  if (pairable) {
    found.push({
      id: 'folders',
      title: 'フォルダの分け方が、クラスか組か分かりません',
      message: pairable.message,
      choices: [
        {
          label: '組として読み直す',
          primary: true,
          action: { kind: 'source', options: { ...options, folders: 'pair' } },
        },
        {
          label: 'クラスのままにする',
          action: { kind: 'source', options: { ...options, folders: 'class' } },
        },
      ],
    })
  }

  // 組として読んだ画像か音声に, 種類の違うファイル (左右の写真と点群など) も並ぶが, 読んでいないとき.
  // 組にするかをまだ選んでいないもの (info) は, 気付きに出すだけにして聞かない
  const unread = codes('unread_partners').find((item) => item.severity === 'warning')
  if (unread) {
    found.push({
      id: 'folders:all',
      title: '読んでいない種類のファイルがあります',
      message: unread.message,
      choices: [
        {
          label: '全て 1 件にまとめて読み直す',
          primary: true,
          action: { kind: 'source', options: { ...options, folders: 'pair_all' } },
        },
        { label: 'このまま使う', action: { kind: 'dismiss' } },
      ],
    })
  }

  // 組として読んだ配列のフォルダの, 種類の名前と件の名前が, 名前と値からは決まらず, 件の多さだけで
  // 選んだもの. 取り違えると 1 件の中身が全て変わるので先に聞く. 選んであった入力と正解の種類の名前は,
  // 読み直した後には無いので外す
  const swapped = codes('array_kinds_swapped').find((item) => item.severity === 'warning')
  const swap = profile.summary.array_kinds?.swap
  if (swapped && swap) {
    const rest = Object.fromEntries(
      Object.entries(options).filter(([key]) => key !== 'input' && key !== 'target'),
    )
    found.push({
      id: `array_kinds:${profile.summary.array_kinds!.names.join('|')}`,
      title: '配列の種類の名前と、件の名前を取り違えているかもしれません',
      message: swapped.message,
      choices: [
        {
          label: '種類と件を入れ替えて読み直す',
          action: { kind: 'source', options: { ...rest, ...swap } },
        },
        keep,
      ],
    })
  }

  // 選んであった目的変数の列が, もう無いとき. 表を直したときと, 部品が新しくなって列の読み方が変わった
  // とき (学習用とテスト用のフォルダの名前を, クラスでなく分け方として読むなど). 分析は, 無い目的変数を
  // 無しとして返す
  if (
    target &&
    profile.target === null &&
    !(target in profile.columns) &&
    !recipe.targets &&
    kind !== 'array'
  ) {
    found.push({
      id: `target:lost:${target}`,
      title: `目的変数の列「${target}」がありません`,
      message: `前に選んだ列「${target}」が、今のデータにありません。ファイルを直したか、アプリの更新で読み方が変わったためです。外すまで書き出せません。`,
      choices: [
        {
          label: '今の目的変数を外す',
          primary: true,
          action: { kind: 'source', target: null },
        },
      ],
    })
  }

  // 目的の列 (数値の配列は列を選ばない. 正解の配列は読み込みの設定で選ぶ. ロボットの実演のように
  // レシピが正解の列の並びを持つときも選ばない. 別の列を選ぶと ML-EDA がエラーにする)
  // 組の相手 (きれいな画像や元の音) を書き出すときも, 相手が正解になるので選ばない
  if (
    !noTarget &&
    !target &&
    !recipe.targets &&
    kind !== 'array' &&
    !hasPartner(recipe, kind, profile)
  ) {
    // 正解が文の問題では, 正解の文の列を選ぶ (正解の文の手順で番号にする). 区間の表のある音声の
    // フォルダでは, 区間の列を先に挙げる (区間の正解の手順で刻みごとのクラスにする). 正解の表に
    // 正解の音声の列のある音声のフォルダでは, その列を先に挙げる (正解の音声の手順でそろえる)
    const sentences = textTarget
    const segmentsColumn = profile.summary.segments_column
    const segments =
      !sentences && !!segmentsColumn && segmentsColumn in profile.columns ? segmentsColumn : null
    const sounds =
      !sentences && !segments
        ? (profile.summary.target_audio_columns ?? []).filter((name) => name in profile.columns)
        : []
    const first = segments ?? sounds[0] ?? null
    const candidates = first
      ? [first, ...targetCandidates(profile).filter((name) => name !== first)].slice(0, 3)
      : targetCandidates(profile, sentences)
    found.push({
      id: 'target',
      title: sentences ? '正解の文の列を選んでください' : '目的変数を選んでください',
      message: sentences
        ? '正解の文の列 (目的変数) が決まっていません。文を出すモデルの正解にする列を選びます。候補に無ければ、上の「目的変数」で選びます。'
        : segments
          ? `予測する列 (正解) が決まっていません。区間の表から読んだ列 ${segments} を選ぶと、時間の区間を出すモデルの正解にできます。候補に無ければ、上の「目的変数」で選びます。`
          : sounds.length > 0
            ? `予測する列 (正解) が決まっていません。正解の音声を指す列 ${sounds[0]} を選ぶと、雑音を除くように音声を出すモデルの正解にできます。候補に無ければ、上の「目的変数」で選びます。`
            : '予測する列 (正解) が決まっていません。決めると、列との関係の分析と、分類か回帰かの推定、層別の分割が使えます。候補に無ければ、上の「目的変数」で選びます。',
      choices: [
        ...candidates.map((name, index) => ({
          label: name,
          primary: index === 0,
          action: { kind: 'source' as const, target: name },
        })),
        { label: '目的なしで進める', action: { kind: 'dismiss' } },
      ],
    })
  }

  // 系列を分ける列. 決めないと過去の値と正解に別の系列の値が入るので, 止めるときは残す選択肢を
  // 出さない. 聞くだけのときと目印を分けるのは, 「このまま」にした後で止める理由が出ても隠さないため
  if (series) {
    found.push({
      id: `series:${series.refused ? 'refused:' : ''}${series.time}`,
      title: `同じ ${series.time} の行が何行もあります。どの列で分かれていますか`,
      message: series.message,
      choices: [
        ...series.choices.map((choice, index): DecisionChoice => ({
          label: `${choice.by.join(' と ')} で分ける`,
          primary: index === 0,
          action: { kind: 'recipe', recipe: choice.recipe },
        })),
        ...(series.refused
          ? []
          : [{ label: '分けない (1 つの系列です)', action: { kind: 'dismiss' } as const }]),
      ],
    })
  }

  // 表の中の文の列 (表のままでは学習できる形にする手順で落とす)
  if (!formula && (kind === 'table' || kind === 'timeseries') && TABLE_LOADERS.has(loader)) {
    const roles = new Set(Object.values(profile.overview.roles ?? {}))
    for (const [name, info] of Object.entries(profile.columns)) {
      if (info.type !== 'text' || roles.has(name) || name === target) continue
      const rest = Object.fromEntries(
        Object.entries(options).filter(
          ([key]) => !['kind', 'text_column', 'time_column'].includes(key),
        ),
      )
      found.push({
        id: `text_column:${name}`,
        title: `列 ${name} は文です`,
        message:
          '表のままでは、学習できる形にする手順で削除します。文として読むと、区切り方 (文字、語、サブワード) を比べて番号の並びにし、文のモデルで学習できます。他の列は表に残りますが、学習に使うのは文と目的変数だけになり、時刻の順の並べ替えもしません。',
        choices: [
          {
            label: '文として読む',
            primary: true,
            action: { kind: 'source', options: { ...rest, text_column: name } },
          },
          { label: '削除してよい', action: { kind: 'dismiss' } },
        ],
      })
    }
  }

  // 目的の列を決める列 (rain が 1 以上なら umbrella が 1 など). 答えそのものなので,
  // 残す選択肢を出さず, 保存もしない (削除すると, 全ての手順の後の様子から消える)
  if (target) {
    for (const item of decisive) {
      const group =
        item.kind === 'group'
          ? groupable(recipe, item.column, problemGroup)
          : { ok: false, note: '' }
      found.push({
        id: `decisive:${target}:${item.column}`,
        title: `${item.column} の値で目的変数 ${target} が決まります`,
        message: item.message + group.note,
        choices: [
          // 同じ値の行ごとに決まる列は, 行が分かれないグループの分割を先に勧める (削除しても,
          // 同じ値の行ごとに同じ値の列が残れば漏れるため)
          ...(group.ok
            ? [
                {
                  label: `${item.column} をグループの列にして削除する`,
                  primary: true,
                  action: { kind: 'recipe', recipe: groupAndDrop(recipe, item.column) } as const,
                },
              ]
            : []),
          {
            label: `${item.column} を削除する`,
            primary: !group.ok,
            action: { kind: 'recipe', recipe: addDrop(recipe, item.column) },
          },
        ],
      })
    }
  }
  const deciding = new Set(decisive.map((item) => item.column))

  // 目的の列とほぼ同じ情報を持つ列 (今の目的の列についての気付きだけ.
  // 時刻や系列のような役割の列は落とせないので出さない). どちらを選んでも
  // 目的の列ごとに保存する (自動の手順は疑いの列を落とすので, 条件では消せない)
  if (target) {
    const roles = new Set(Object.values(profile.overview.roles ?? {}))
    // レシピで既に削除している列 (問題のテンプレートが削除する列など) は聞き直さない
    const dropped = new Set(
      recipe.steps.flatMap((step) =>
        step.op === 'drop_columns' && Array.isArray(step.columns) ? (step.columns as string[]) : [],
      ),
    )
    for (const item of codes('target_leak')) {
      if (!item.columns.includes(target)) continue
      for (const name of item.columns) {
        // 目的の列を決める列は上のカードで聞く
        if (name === target || roles.has(name) || deciding.has(name) || dropped.has(name)) continue
        found.push({
          id: `leak:${target}:${name}`,
          title: `列 ${name} は目的変数とほぼ同じです`,
          message: `${item.message.replace(/[.。]?$/, '。')}予測のときに使えない (正解の後に決まる) 列なら削除し、使える列なら残します。`,
          choices: [
            {
              label: '削除する',
              primary: true,
              remember: true,
              action: { kind: 'recipe', recipe: addDrop(recipe, name) },
            },
            {
              label: '残す',
              remember: true,
              action: {
                kind: 'recipe',
                recipe: removeDrop(
                  recipe,
                  name,
                  profile.columns[name],
                  profile.findings,
                  autoLag(profile, recipe),
                ),
              },
            },
          ],
        })
      }
    }
  }

  // 分割の方法
  const split = (method: string): Recipe => ({ ...recipe, split: { ...recipe.split, method } })
  // 分け方が列に書いてあるのに, 別の分け方をしているとき (論文の結果と比べられなくなる). 分割の方法が
  // 決まっているタスクでは使えない
  const written = writtenSplits(profile, target)
  if (
    written.length > 0 &&
    !formula &&
    recipe.split.method !== GIVEN &&
    !['anomaly', 'uplift', 'price', 'demand'].includes(recipe.task)
  ) {
    found.push({
      id: 'split:given',
      title: '分け方を書いた列があります',
      message: `${written
        .slice(0, 3)
        .map((item) => `列「${item.column}」 (${sidesText(item)})`)
        .join(
          ' と',
        )} に、分け方が書いてあります。書いてあるとおりに分けると、同じ分け方をした論文の結果と比べられます。${
        written.some((item) => item.split.from_train)
          ? '検証用が無いので、学習用の一部を検証用にします。テスト用の行はそのままです。'
          : ''
      }`,
      choices: [
        ...written.slice(0, 3).map((item, at): DecisionChoice => ({
          label: `${item.column} のとおりに分ける`,
          primary: at === 0,
          action: { kind: 'recipe', recipe: withGivenSplit(recipe, kind, item) },
        })),
        keep,
      ],
    })
  }
  // グループと時刻の組も時刻の順に分ける (後から現れた相手を検証用に) ので勧めない.
  // 異常の検知は無作為だけ, 効果を見積もると価格の最適化は層化だけ (ML-EDA の決まり) なので
  // 勧めない
  if (
    kind === 'timeseries' &&
    !undivided &&
    !['anomaly', 'uplift', 'price'].includes(recipe.task) &&
    !['time', 'group_time', GIVEN].includes(recipe.split.method)
  ) {
    found.push({
      id: 'split:time',
      title: '時系列の分割が時刻の順ではありません',
      message:
        '無作為に分けると、検証用の期間の前後が学習用に入り、未来の値で学ぶので、検証の誤差が実際より小さく出ます。',
      choices: [
        {
          label: '時刻の順にする',
          primary: true,
          action: { kind: 'recipe', recipe: split('time') },
        },
        keep,
      ],
    })
  }
  if (
    recipe.task === 'classification' &&
    recipe.split.method === 'random' &&
    codes('class_imbalance').length > 0
  ) {
    found.push({
      id: 'split:stratified',
      title: 'クラスが偏っているのに無作為に分けています',
      message:
        '少ないクラスが検証用やテスト用でさらに少なくなり、評価がぶれます。層別にすると、分割ごとのクラスの割合がそろいます。',
      choices: [
        {
          label: '層別にする',
          primary: true,
          action: { kind: 'recipe', recipe: split('stratified') },
        },
        keep,
      ],
    })
  }

  // 数値の配列で, 同じ計算や同じ対象から取った件を示す列があるとき. 無作為に分けると, よく似た件が
  // 学習用とテスト用の両方に入る. グループの列は ML-EDA が件ごとの列から見つける
  const groupColumns = profile.items?.groups ?? []
  if (
    kind === 'array' &&
    !undivided &&
    groupColumns.length > 0 &&
    !['group', 'group_time', 'stratified_group', GIVEN].includes(recipe.split.method)
  ) {
    found.push({
      id: 'split:array_group',
      title: '同じ計算や同じ対象から取った件はありますか',
      message: `ある場合に無作為に分けると、よく似た件が学習用とテスト用の両方に入り、RMSE が実際より小さく出ます。グループの列 (${groupColumns.join('、')}) で分けると、同じグループの件は同じ分割に入ります。`,
      choices: [
        ...groupColumns.slice(0, 3).map((column, at): DecisionChoice => ({
          label: `${column} でグループごとに分ける`,
          primary: at === 0,
          action: {
            kind: 'recipe',
            recipe: { ...recipe, split: { ...recipe.split, method: 'group', column } },
          },
        })),
        { label: '無作為のまま (同じ計算の件はありません)', action: { kind: 'dismiss' } },
      ],
    })
  }

  // 時刻の抜けと, 行でずらす過去の値の列 (時刻でずらす lag は除く)
  const rowLags = recipe.steps.filter((step) => step.op === 'lag' && !step.time)
  const timeColumn = profile.overview.roles?.time
  const step = profile.timeseries?.interval_seconds ?? null
  if (kind === 'timeseries' && rowLags.length > 0 && codes('irregular_interval').length > 0) {
    const choices: DecisionChoice[] = [
      { label: 'このまま (行でずらす)', primary: true, action: { kind: 'dismiss' } },
    ]
    if (timeColumn && step && step > 0 && step < MONTHLY) {
      choices.push({
        label: `日付でずらす (1 つ = ${freqLabel(step)})`,
        action: {
          kind: 'recipe',
          recipe: {
            ...recipe,
            steps: recipe.steps.map((item) =>
              item.op === 'lag' && !item.time
                ? { ...item, time: timeColumn, freq: toFreq(step) }
                : item,
            ),
          },
        },
      })
    }
    choices.push({
      label: '過去の値の列を外す',
      action: {
        kind: 'recipe',
        recipe: {
          ...recipe,
          steps: recipe.steps.filter((item) => item.op !== 'lag' || item.time),
        },
      },
    })
    found.push({
      id: 'gaps',
      title: '時刻の欠損があり、過去の値の列は行でずらします',
      message:
        '過去の値の列 (「ラグと移動平均」の手順) は行でずらすので、休みの日のような欠損を挟むと「7 つ前」が暦の 7 日前になりません。日付でずらすと暦どおりの過去 (その日が無ければ前で最も近い日) を使います。どちらが良いかはデータによります (欠損が少なければ差は小さいです)。書き出して学習で比べるのが確かです。',
      choices,
    })
  }

  // 画像, 文, 点群, 音声, 数値の配列の中身の手順
  const items = recipe.item_steps ?? []
  // (分析が手順を勧めない数値の配列, 文の他の式の問題, 大きさのそろった組の画像と音声は, 手順が無くても
  // 書き出せるので出さない)
  if (
    ITEM_KINDS.includes(kind) &&
    (!formula || kind === 'text') &&
    items.length === 0 &&
    !(kind === 'array' && autoItemSteps(kind, profile).length === 0) &&
    !plainPair(recipe, kind, profile)
  ) {
    found.push({
      id: 'items',
      title: '中身を配列にする手順がありません',
      message:
        '画像、文、点群、音声、数値の配列は、1 件ずつの中身を同じ形の配列にしないと書き出せません。分析 (大きさ、文の区切り方、点の数、音声の周波数とチャンネルと長さ、配列のチャンネルごとの値の範囲) から作れます。',
      choices: [
        {
          label: '分析から作る',
          primary: true,
          action: { kind: 'recipe', recipe: withAutoItems(recipe, kind, profile) },
        },
      ],
    })
  }

  // 文の区切り方 (分析が比べて勧めたものと違う場合)
  const comparison = profile.items?.tokenizers
  const recommended = comparison?.recommended
  const index = items.findIndex((step) => step.op === 'vocabulary')
  if (kind === 'text' && recommended && index >= 0) {
    const current = String(items[index]!.unit ?? 'word')
    const wanted = String(recommended.unit)
    if (current !== wanted) {
      const next = [...items]
      next[index] = {
        ...items[index]!,
        unit: wanted,
        length: recommended.length,
        max_tokens: recommended.max_tokens,
      }
      found.push({
        id: `tokenizer:${current}->${wanted}`,
        title: `文の区切り方は${UNITS[wanted] ?? wanted}を勧めます`,
        message: `今の手順は${UNITS[current] ?? current}で区切ります。${comparison.reason.replace(/[。.]$/, '')}。`,
        choices: [
          {
            label: `${UNITS[wanted] ?? wanted}にする`,
            primary: true,
            action: { kind: 'recipe', recipe: { ...recipe, item_steps: next } },
          },
          keep,
        ],
      })
    }
  }

  return found.filter((item) => !decided.has(item.id))
}

/**
 * 決めていないことが残るときに, 書き出す前に決めてほしい旨の文 (残らなければ null)
 *
 * 保存の後の文と, 書き出しの欄の文で同じ文を使う (欄ごとに言うことが違うと迷うため)
 */
export function undecidedNote(count: number): string | null {
  if (count === 0) return null
  return `決めてほしいことが ${count} 件残っています。「決めてほしいこと」で決めてから書き出してください。`
}

/**
 * backend に送る, 残っている件の目印と題. backend の上限 (100 件, 目印 200 字, 題 500 字) に
 * 切り詰める. シートの多い Excel (目印が全てのシート名をつなぐ) や文の列が多い表でも, 送る
 * 処理と書き出しを失敗させないため. 進捗は件の有無と数しか使わないので, 切り詰めても困らない
 */
export function undecidedRecords(decisions: Decision[]): { id: string; title: string }[] {
  return decisions
    .slice(0, 100)
    .map((item) => ({ id: item.id.slice(0, 200), title: item.title.slice(0, 500) }))
}

/**
 * 書き出す前に, 決めていないことの題を並べて確認する. 残らないか, 書き出してよければ true
 *
 * 止めずに確認するのは, 「このまま」で済むものもあり, 決めるのはユーザーだから. 確認するのは,
 * 自動で作った手順 (文の列の削除など) が気付かれないまま学習に使われないようにするため
 */
export function confirmUndecided(decisions: Decision[]): boolean {
  if (decisions.length === 0) return true
  const titles = decisions.map((item) => `・${item.title}`).join('\n')
  return window.confirm(
    `決めてほしいことが ${decisions.length} 件残っています。\n\n${titles}\n\n` +
      `決めないまま書き出すと、今のレシピのまま${STAGE_NAMES.train}の段階で使われます。このまま書き出しますか。`,
  )
}

/**
 * 学習用のデータの注意のうち, ML-EDA の「列 <列> は数値ではありません (…)」を, 列の種類と
 * 決めてほしいことに合わせて言い換える
 *
 * ML-EDA の文は列の種類によらず, エンコードと日時の分解の 3 つを勧める. 文の列には合わず,
 * 「決めてほしいこと」で聞いている列に別の手順を勧めると, どちらに従えばよいか迷うため.
 * 分析に無い列 (手順で作った列) と, 種類から勧める手順が決まらない列は, 元の文のまま
 */
export function adviseNotes(
  notes: string[],
  columns: Profile['columns'],
  decisions: Decision[],
): string[] {
  const pending = new Set(decisions.map((item) => item.id))
  return notes.map((note) => {
    const name = Object.keys(columns).find((column) =>
      note.startsWith(`列 ${column} は数値ではありません (`),
    )
    if (name === undefined) return note
    if (pending.has(`text_column:${name}`)) {
      return `列 ${name} は文です。どう使うかは、「決めてほしいこと」で決めてください。`
    }
    const info = columns[name]!
    const type = info.type
    if (type === 'text') {
      return `列 ${name} は文なので、このままでは学習に使えません。「列の削除」の手順を足して、削除してください。`
    }
    if (looksLikeDatetime(info)) {
      return `列 ${name} は日時です。「日時の分解」の手順を足してください。`
    }
    if (type === 'categorical' || type === 'boolean') {
      return `列 ${name} は数値ではありません。「ワンホットエンコード」か「ラベルエンコード」の手順を足してください。`
    }
    return note
  })
}
