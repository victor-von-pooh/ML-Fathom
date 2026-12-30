import type { BesideColumn, ColumnUse, Material, Profile, Recipe, RecipeStep } from '../api/types'
import { autoRecipe } from './suggest'

/** 欠けた値の扱い (数を埋める 2 つ, 種類を埋める 1 つ, 件を除く) */
export type MissingChoice = 'median' | 'mean' | 'most_frequent' | 'drop'

/** 数の列の値のそろえ方 */
export type ScaleChoice = 'standardize' | 'log' | 'minmax' | 'none'

// 数の列と種類の列をまとめる材料の名前と, 文の材料の名前. 式で組み立てる問題で ML-Quest が付ける
// 名前と同じ (列の名前は日本語のことがあり, 学習のコードの名前に使えない)
const TABLE_NAME = 'columns'
const TEXT_NAME = 'text'

// 日時の列から作る部分. 作った列を標準化するので, 手順に書いて名前をそろえる
const DATE_PARTS = ['year', 'month', 'day', 'weekday', 'hour']

// 列を足すときに入れる手順の種類. 列を外すと, この種類の手順から列を抜く
const COLUMN_OPS = [
  'cast',
  'normalize_text',
  'drop_missing',
  'impute',
  'datetime_parts',
  'log',
  'standardize',
  'minmax',
  'label_encode',
  'one_hot',
]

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

/** 数の列と種類の列をまとめた材料 (無ければ undefined) */
export function tableMaterial(recipe: Recipe): Material | undefined {
  return recipe.materials?.find((item) => item.kind === 'table')
}

/** 表の材料に選んでいる列 */
export function tableColumns(recipe: Recipe): string[] {
  return (tableMaterial(recipe)?.columns as string[] | undefined) ?? []
}

/** 文の列を中身にした材料 (無ければ undefined) */
export function textMaterial(recipe: Recipe, name: string): Material | undefined {
  return recipe.materials?.find((item) => item.kind === 'text' && item.column === name)
}

/** 手順が見る列の名前 (型から選ぶ auto と, 列の無い手順では空) */
function columnsOf(step: RecipeStep): string[] {
  return Array.isArray(step.columns) ? (step.columns as string[]) : []
}

/** 列と, その列から手順が作る列の名前 */
function madeFrom(name: string): string[] {
  return [name, `${name}_missing`, ...DATE_PARTS.map((part) => `${name}_${part}`)]
}

/** 列の値の無い件を除く手順か (式で組み立てる問題の初めのレシピは, 行の絞り込みで除く) */
function isFilter(step: RecipeStep, name: string): boolean {
  return step.op === 'filter_rows' && step.column === name && step.compare === 'notna'
}

/** 列を足すときに入れた手順か (ほかの列もまとめて書いた手順も) */
function isOwn(step: RecipeStep, name: string): boolean {
  if (isFilter(step, name)) return true
  return COLUMN_OPS.includes(step.op) && columnsOf(step).some((one) => madeFrom(name).includes(one))
}

/** 列のための手順を外した手順の並び. ほかの列にもかける手順からは, 列の名前だけを抜く */
function withoutSteps(steps: RecipeStep[], name: string): RecipeStep[] {
  return steps.flatMap((step) => {
    if (!isOwn(step, name)) return [step]
    const rest = columnsOf(step).filter((one) => !madeFrom(name).includes(one))
    return rest.length > 0 ? [{ ...step, columns: rest }] : []
  })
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

/**
 * 列を学習に使える数にする手順. 選んでいない所は, 表のデータの下書き (autoRecipe) と同じにする
 *
 * @param column - 列の分析
 * @param use - 使い方
 * @param plain - 値の単位を変えないか (式で組み立てる問題は, 書き出した値をそのまま式で使う)
 * @param missing - 欠けた値の扱い
 * @param scale - 値のそろえ方
 */
export function columnSteps(
  column: BesideColumn,
  use: ColumnUse,
  plain = false,
  missing?: MissingChoice | null,
  scale?: ScaleChoice,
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
  const marked = use === 'number' && !plain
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
    return [
      ...cast,
      ...filled,
      { op: 'datetime_parts', columns: [name], parts: DATE_PARTS },
      ...standardized(DATE_PARTS.map((part) => `${name}_${part}`)),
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

/** ほかの材料と重ならない名前 (重なるときだけ番号を付ける. 大文字と小文字は区別しない) */
function freeName(materials: Material[], base: string): string {
  const taken = materials.map((item) => item.name.toLowerCase())
  let name = base
  for (let number = 2; taken.includes(name); number += 1) name = `${base}${number}`
  return name
}

/** 初めのレシピで削除している列か (問題の設定で, 使うと決めていない列) */
export function isDropped(draft: Recipe | null, name: string): boolean {
  return (draft?.steps ?? []).some(
    (step) => step.op === 'drop_columns' && columnsOf(step).includes(name),
  )
}

/** 列を削除しないようにした手順の並び */
function withoutDrop(steps: RecipeStep[], name: string): RecipeStep[] {
  return steps.flatMap((step) => {
    if (step.op !== 'drop_columns' || !columnsOf(step).includes(name)) return [step]
    const rest = columnsOf(step).filter((one) => one !== name)
    return rest.length > 0 ? [{ ...step, columns: rest }] : []
  })
}

/**
 * 初めのレシピで削除している列を, 初めと同じ並びの削除に戻した手順. 戻さないと, 問題の設定で使わ
 * ないと決めた列を使うレシピと見なされて, 反映できない
 */
function withDrop(steps: RecipeStep[], name: string, draft: Recipe | null): RecipeStep[] {
  if (!isDropped(draft, name) || isDropped({ steps } as Recipe, name)) return steps
  const drafted = draft!.steps.find(
    (step) => step.op === 'drop_columns' && columnsOf(step).includes(name),
  )!
  const place = steps.findIndex((step) => step.op === 'drop_columns')
  if (place < 0)
    return steps.toSpliced(draft!.steps.indexOf(drafted), 0, { ...drafted, columns: [name] })
  const listed = [...columnsOf(steps[place]!), name]
  const order = columnsOf(drafted)
  const columns = [
    ...order.filter((one) => listed.includes(one)),
    ...listed.filter((one) => !order.includes(one)),
  ]
  return steps.map((step, at) => (at === place ? { ...step, columns } : step))
}

/**
 * 表の列を書き出す材料に足すか, 材料から外したレシピ. 外すと, 足したときに入れた手順も外れる
 *
 * @param recipe - 今のレシピ
 * @param columns - 表の列の分析 (並びは表の順)
 * @param name - 足すか外す列
 * @param use - 使い方 (null なら外す)
 * @param draft - 初めのレシピ (問題から始めていなければ null)
 * @param plain - 式で組み立てる問題か (材料と手順は, 初めのレシピのものに戻す)
 */
export function withColumn(
  recipe: Recipe,
  columns: BesideColumn[],
  name: string,
  use: ColumnUse | null,
  draft: Recipe | null = null,
  plain = false,
): Recipe {
  const column = columns.find((item) => item.name === name)!
  const bare = withoutSteps(recipe.steps, name)
  const kept = use === null ? withDrop(bare, name, draft) : withoutDrop(bare, name)
  const table = tableMaterial(recipe)
  const order = [
    ...(plain && draft ? tableColumns(draft) : []),
    ...columns.map((item) => item.name),
  ]
  const chosen = [
    ...tableColumns(recipe).filter((one) => one !== name),
    ...(use === 'number' || use === 'category' ? [name] : []),
  ].sort((a, b) => order.indexOf(a) - order.indexOf(b))
  const others = (recipe.materials ?? []).filter(
    (item) => item !== table && !(item.kind === 'text' && item.column === name),
  )

  // 式で組み立てる問題は, 式が名前で受け取るので, 初めのレシピの名前と手順をそのまま使う
  const drafted = plain && draft ? draft : null
  const made: Material[] = [...others]
  if (chosen.length > 0) {
    const base = table ?? (drafted && tableMaterial(drafted))
    made.push({
      ...(base ?? { name: freeName(others, TABLE_NAME), kind: 'table' }),
      columns: chosen,
    })
  }
  if (use === 'text') {
    made.push(
      (drafted && textMaterial(drafted, name)) ?? {
        name: freeName(made, TEXT_NAME),
        kind: 'text',
        column: name,
        item_steps: column.text_steps,
      },
    )
  }
  // 並びは, 前からある材料はそのまま, 新しい材料は後ろ
  const place = (item: Material) => {
    const at = (recipe.materials ?? []).findIndex(
      (one) => one.name === item.name && one.kind === item.kind,
    )
    return at < 0 ? made.length : at
  }
  made.sort((a, b) => place(a) - place(b))

  const own = drafted
    ? drafted.steps
        .filter((step) => isOwn(step, name))
        .map((step) => (isFilter(step, name) ? step : { ...step, columns: [name] }))
    : []
  const steps =
    use === null ? kept : [...kept, ...(own.length > 0 ? own : columnSteps(column, use, plain))]
  const { materials: _materials, ...rest } = recipe
  return { ...rest, steps, ...(made.length > 0 && { materials: made }) }
}

/** 足した列の, 欠けた値の扱いか値のそろえ方を変えたレシピ (手順の位置は変えない) */
export function withColumnChoice(
  recipe: Recipe,
  column: BesideColumn,
  change: { missing?: MissingChoice | null; scale?: ScaleChoice },
  plain = false,
): Recipe {
  const { name } = column
  const missing = change.missing === undefined ? missingOf(recipe, name) : change.missing
  const steps = columnSteps(
    column,
    columnUse(recipe, name)!,
    plain,
    missing,
    change.scale ?? scaleOf(recipe, name),
  )
  const first = recipe.steps.findIndex((step) => isOwn(step, name))
  const before = first < 0 ? recipe.steps : recipe.steps.slice(0, first)
  const after = first < 0 ? [] : withoutSteps(recipe.steps.slice(first), name)
  return { ...recipe, steps: [...before, ...steps, ...after] }
}

/**
 * 材料の名前を変えたレシピ
 *
 * @param recipe - 今のレシピ
 * @param column - 文の材料の列 (null なら, 数と種類の列をまとめた材料). 名前を打つ途中は, ほかの材
 *   料と同じ名前になることがあるので, 名前では見分けない
 * @param name - 新しい名前
 */
export function withMaterialName(recipe: Recipe, column: string | null, name: string): Recipe {
  const target = column === null ? tableMaterial(recipe) : textMaterial(recipe, column)
  const materials = (recipe.materials ?? []).map((item) =>
    item === target ? { ...item, name } : item,
  )
  return { ...recipe, materials }
}
