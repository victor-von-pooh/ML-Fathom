import type { BesideColumn, ColumnUse, Material, Profile, Recipe, RecipeStep } from '../api/types'
import { autoRecipe } from './suggest'

/** 欠けた値の扱い (数を埋める 2 つ, 種類を埋める 1 つ, 件を除く) */
export type MissingChoice = 'median' | 'mean' | 'most_frequent' | 'drop'

/** 数の列の値のそろえ方 */
export type ScaleChoice = 'standardize' | 'log' | 'minmax' | 'none'

// 日時の列から作る部分. 作った列を標準化するので, 手順に書いて名前をそろえる
export const DATE_PARTS = ['year', 'month', 'day', 'weekday', 'hour']

/**
 * 画像か音声と一緒に置いた表に, 正解のほかの列があるか (無ければ, 列の分析を取りにいかない)
 *
 * @param kind - データの種類
 * @param profile - 分析の結果
 * @param target - 正解の列 (ファイルの名前と正解だけの表は多く, 選べる列の無い欄を出さないため)
 */
export function hasBeside(kind: string, profile: Profile, target: string | null): boolean {
  const placed = profile.summary.source?.metadata?.columns ?? []
  return ['image', 'audio'].includes(kind) && placed.some((name) => name !== target)
}

/** 数の列と種類の列をまとめた入力データ (無ければ undefined) */
export function tableMaterial(recipe: Recipe): Material | undefined {
  return recipe.materials?.find((item) => item.kind === 'table')
}

/** 表の入力データに選んでいる列 */
export function tableColumns(recipe: Recipe): string[] {
  return (tableMaterial(recipe)?.columns as string[] | undefined) ?? []
}

/** 文の列を中身にした入力データ (無ければ undefined) */
export function textMaterial(recipe: Recipe, name: string): Material | undefined {
  return recipe.materials?.find((item) => item.kind === 'text' && item.column === name)
}

/**
 * 入力データに足した後に, 表から無くなった列
 *
 * @param kind - データの種類
 * @param profile - 分析の結果 (ロボットの実演の入力データは, 一緒に置いた表の列ではないので見ない)
 * @param recipe - 今のレシピ
 */
export function lostColumns(kind: string, profile: Profile, recipe: Recipe): string[] {
  if (!['image', 'audio'].includes(kind) || profile.demonstrations) return []
  const texts = (recipe.materials ?? []).flatMap((item) =>
    item.kind === 'text' && item.column ? [item.column] : [],
  )
  return [...tableColumns(recipe), ...texts].filter((name) => !(name in profile.columns))
}

/** 手順が見る列の名前 (型から選ぶ auto と, 列の無い手順では空) */
export function columnsOf(step: RecipeStep): string[] {
  return Array.isArray(step.columns) ? (step.columns as string[]) : []
}

/** 列の値の無い件を除く手順か (式で組み立てる問題の初めのレシピは, 行の絞り込みで除く) */
export function isFilter(step: RecipeStep, name: string): boolean {
  return step.op === 'filter_rows' && step.column === name && step.compare === 'notna'
}

/** 列を今どう使っているか (足していなければ null) */
export function columnUse(recipe: Recipe, name: string): ColumnUse | null {
  if (textMaterial(recipe, name)) return 'text'
  if (!tableColumns(recipe).includes(name)) return null
  const encoded = recipe.steps.some(
    (step) => ['one_hot', 'label_encode'].includes(step.op) && columnsOf(step).includes(name),
  )
  return encoded ? 'category' : 'number'
}

/** 列の欠けた値を今どう扱っているか (扱う手順が無ければ null) */
export function missingOf(recipe: Recipe, name: string): MissingChoice | null {
  const step = recipe.steps.find(
    (item) =>
      isFilter(item, name) ||
      (['impute', 'drop_missing'].includes(item.op) && columnsOf(item).includes(name)),
  )
  if (!step) return null
  return step.op === 'impute' ? (step.strategy as MissingChoice) : 'drop'
}

/** 欠けていたことを表す列も, 手順で足しているか */
export function marksMissing(recipe: Recipe, name: string): boolean {
  return recipe.steps.some(
    (step) => step.op === 'impute' && step.indicator === true && columnsOf(step).includes(name),
  )
}

/** 数の列の値を今どうそろえているか */
export function scaleOf(recipe: Recipe, name: string): ScaleChoice {
  const has = (op: string) =>
    recipe.steps.some((step) => step.op === op && columnsOf(step).includes(name))
  if (has('log')) return 'log'
  if (has('standardize')) return 'standardize'
  return has('minmax') ? 'minmax' : 'none'
}

/** 日時の列か (部分に分けて使うので, 値のそろえ方は選ばない) */
export function isDate(column: BesideColumn): boolean {
  return column.info.type === 'datetime'
}

/** 選べる, 欠けた値の扱い (先頭が初めの値. 文は選ばなければ空の文として書き出す) */
export function missingChoices(column: BesideColumn, use: ColumnUse): MissingChoice[] {
  // 日時は, 平均の日付に意味が無いので埋めない
  if (use === 'text' || (use === 'number' && isDate(column))) return ['drop']
  return use === 'category' ? ['most_frequent', 'drop'] : ['median', 'mean', 'drop']
}

/** 対数を取れる列か (0 より小さい値があると, 対数の手順が失敗する) */
export function canLog(column: BesideColumn): boolean {
  return typeof column.info.min === 'number' && column.info.min >= 0
}

/** 欠けた値を扱う手順 (marked なら, 欠けていたことを表す列も足す) */
function missingStep(name: string, choice: MissingChoice, marked: boolean): RecipeStep {
  if (choice === 'drop') return { op: 'drop_missing', columns: [name] }
  return { op: 'impute', columns: [name], strategy: choice, ...(marked && { indicator: true }) }
}

/** 列の手順を作るときの選び */
export interface StepChoices {
  /** 値の単位を変えないか (式で組み立てる問題は, 書き出した値をそのまま式で使う) */
  plain?: boolean
  /** 欠けた値の扱い (書かなければ, 使い方ごとの初めの値) */
  missing?: MissingChoice | null
  /** 値のそろえ方 (書かなければ, 表のデータの下書きと同じ) */
  scale?: ScaleChoice
  /** 表にある列の名前. 手順が作る列の名前が重なると, 元からある列の値が消えるので避ける */
  names?: string[]
}

/** 列を学習に使える数にする手順. 選んでいない所は, 表のデータの下書き (autoRecipe) と同じにする */
export function columnSteps(
  column: BesideColumn,
  use: ColumnUse,
  { plain = false, missing, scale, names = [] }: StepChoices = {},
): RecipeStep[] {
  const { name, info } = column
  // 欠けた文は空の文として書き出せるので, 選んだときだけ件を除く
  if (use === 'text') return missing && info.missing ? [missingStep(name, missing, false)] : []

  // 表の下書きは識別子と文の列を落とすので, 使うと決めた型にして 1 列だけの下書きを作る
  const typed =
    use === 'category'
      ? { ...info, type: 'categorical', dtype: 'str' }
      : { ...info, type: isDate(column) ? 'datetime' : 'numeric' }
  const drafted = autoRecipe({ [name]: typed }, null, column.findings, {})
  const ops = (op: string) => drafted.filter((step) => step.op === op)
  const cast = use === 'number' && column.cast ? [column.cast] : []
  // 数を埋めるときは, 表の下書きと同じく, 欠けていたことを表す列も足す. 式で組み立てる問題は, 式に書いた
  // 列だけを受け取るので足さない
  const marked = use === 'number' && !plain && !names.includes(`${name}_missing`)
  const filled = info.missing
    ? [missingStep(name, missing ?? missingChoices(column, use)[0]!, marked)]
    : []
  const standardized = (columns: string[]): RecipeStep[] =>
    plain ? [] : [{ op: 'standardize', columns }]

  if (use === 'category') {
    const encoded = ops('label_encode')
    // 値ごとに分けた列は 0 と 1 で大きさがそろっているので, 番号にした列だけを標準化する
    return [
      ...ops('normalize_text'),
      ...filled,
      ...encoded,
      ...ops('one_hot'),
      ...(encoded.length > 0 ? standardized([name]) : []),
    ]
  }
  if (isDate(column)) {
    const parts = DATE_PARTS.filter((part) => !names.includes(`${name}_${part}`))
    return [
      ...cast,
      ...filled,
      { op: 'datetime_parts', columns: [name], parts },
      ...standardized(parts.map((part) => `${name}_${part}`)),
    ]
  }
  const way = plain ? 'none' : (scale ?? (ops('log').length > 0 ? 'log' : 'standardize'))
  return [
    ...cast,
    ...filled,
    ...(way === 'log' ? [{ op: 'log', columns: [name] }] : []),
    ...(way === 'minmax' ? [{ op: 'minmax', columns: [name] }] : []),
    ...(['log', 'standardize'].includes(way) ? standardized([name]) : []),
  ]
}

/** 初めのレシピで削除している列か (問題の設定で, 使うと決めていない列) */
export function isDropped(draft: Recipe | null, name: string): boolean {
  return (draft?.steps ?? []).some(
    (step) => step.op === 'drop_columns' && columnsOf(step).includes(name),
  )
}
