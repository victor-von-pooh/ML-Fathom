import type { BesideColumn, ColumnUse, Material, Recipe, RecipeStep } from '../api/types'
import {
  columnSteps,
  columnsOf,
  columnUse,
  DATE_PARTS,
  isDropped,
  isFilter,
  missingChoices,
  missingOf,
  scaleOf,
  tableColumns,
  tableMaterial,
  textMaterial,
  type MissingChoice,
  type ScaleChoice,
} from './beside'
import { sameContent } from './same'

/**
 * 列を足したときに, 手順を変えた所
 *
 * 手で書いた手順と, 列を足したときに入れた手順は, 同じ中身のことがあり, レシピだけでは見分けられない
 */
export interface ColumnMark {
  /**
   * 入れた手順. 読み込みの設定を変えると, 編集中のレシピを捨てて保存したレシピに戻るので, 選び直す前
   * の手順も残す. early は, 前からあるその列の手順より前に入れたか (元からその手順なしで動いていたので,
   * 後の手順が使っていても外せる)
   */
  put: { step: RecipeStep; early: boolean }[]
  /**
   * 列を抜いた, 前からある手順. at は, 入れた手順を数えない並びの中の番号 (列を抜いて無くなった手順
   * も数える. 足した順と違う順に外しても, 元の並びに戻すため)
   */
  taken: { at: number; step: RecipeStep }[]
}

/** 足した列の名前から, 手順を変えた所 */
export type ColumnMarks = Record<string, ColumnMark>

/** 表の列を足したり外したりした後の, レシピと, 手順を変えた所 */
export interface Edited {
  recipe: Recipe
  marks: ColumnMarks
}

// 数の列と種類の列をまとめる入力データの名前と, 文の入力データの名前. 式で組み立てる問題で ML-Quest が付ける
// 名前と同じ (列の名前は日本語のことがあり, 学習のコードの名前に使えない)
const TABLE_NAME = 'columns'
const TEXT_NAME = 'text'

// 列を学習に使える数にする手順の種類と, その役割. 前からある手順と役割が同じものは入れない
const ROLES: Record<string, string> = {
  cast: 'cast',
  normalize_text: 'text',
  drop_missing: 'missing',
  impute: 'missing',
  datetime_parts: 'parts',
  log: 'scale',
  standardize: 'scale',
  minmax: 'scale',
  label_encode: 'encode',
  one_hot: 'encode',
}

/** 列を名指しした手順の役割 (ほかの列の手順か, 列を学習に使える数にする手順でなければ null) */
function roleOf(step: RecipeStep, name: string): string | null {
  if (isFilter(step, name)) return 'missing'
  return columnsOf(step).includes(name) ? (ROLES[step.op] ?? null) : null
}

/** 手順が名指しする列 */
function namedBy(step: RecipeStep): string[] {
  return step.op === 'filter_rows' ? [step.column as string] : columnsOf(step)
}

/** 手順から列を抜く (その列だけの手順なら, 手順ごと無くなる) */
function withoutName(step: RecipeStep, name: string): RecipeStep[] {
  const rest = columnsOf(step).filter((one) => one !== name)
  return rest.length > 0 ? [{ ...step, columns: rest }] : []
}

/** かける列のほかは, 同じ手順か */
function sameApart(left: RecipeStep, right: RecipeStep): boolean {
  return sameContent({ ...left, columns: null }, { ...right, columns: null })
}

/** 列を名指しした手順が, 並びの中のどれかと (ほかにかける列のほかは) 同じか */
function isAmong(step: RecipeStep, among: RecipeStep[], name: string): boolean {
  return namedBy(step).includes(name) && among.some((one) => sameApart(one, step))
}

/** 列の名前か, その列から手順が作った列の名前か (表に元からある列の名前は除く) */
function madeFrom(value: unknown, name: string, names: string[]): boolean {
  if (value === name) return true
  if (typeof value !== 'string' || names.includes(value)) return false
  return (
    value.startsWith(`${name}=`) ||
    ['missing', ...DATE_PARTS].some((suffix) => value === `${name}_${suffix}`)
  )
}

/** 手順から, 列と, その列から作った列を抜く (残る列が無ければ, 手順ごと無くなる) */
function withoutMade(step: RecipeStep, name: string, names: string[]): RecipeStep[] {
  const rest = columnsOf(step).filter((one) => !madeFrom(one, name, names))
  return rest.length > 0 ? [{ ...step, columns: rest }] : []
}

/** 手順が, 列か, その列から作った列を名指しするか (列の削除は値を見ないので, 作った列だけを数える) */
function usesColumn(step: RecipeStep, name: string, names: string[]): boolean {
  if (step.op === 'drop_columns')
    return columnsOf(step).some((one) => one !== name && madeFrom(one, name, names))
  return Object.entries(step).some(
    ([key, value]) => key !== 'op' && [value].flat().some((one) => madeFrom(one, name, names)),
  )
}

/** 入れた手順の位置. 同じ手順が 2 つあれば後ろのもの (前からある手順より後ろに入れるため) */
function placesOf(steps: RecipeStep[], put: ColumnMark['put']): Set<number> {
  const places = put.map((one) => steps.findLastIndex((step) => sameContent(step, one.step)))
  return new Set(places.filter((at) => at >= 0))
}

/** 入力データに足している列だけの, 手順を変えた所 (保存したレシピに戻って, 抜く前の手順がある所は除く) */
function activeMarks({ recipe, marks }: Edited): ColumnMarks {
  const used = Object.entries(marks).filter(([name]) => columnUse(recipe, name) !== null)
  const own = placesOf(
    recipe.steps,
    used.flatMap(([, mark]) => mark.put),
  )
  const hand = recipe.steps.filter((_, at) => !own.has(at))
  return Object.fromEntries(
    used.map(([name, { put, taken }]) => {
      const gone = taken.filter(
        ({ step }) => !hand.some((one) => sameApart(one, step) && namedBy(one).includes(name)),
      )
      return [name, { put, taken: gone }]
    }),
  )
}

/** 前からある手順の全ての列が抜かれて, 手順ごと無くなっているか */
function isEmptied({ at, step }: ColumnMark['taken'][number], marks: ColumnMarks): boolean {
  return namedBy(step).every((name) => marks[name]?.taken.some((item) => item.at === at))
}

/** 前からある手順の番号ごとの, 今の位置 (列を抜いて無くなった手順は -1) */
function handPlaces(steps: RecipeStep[], marks: ColumnMarks): number[] {
  const all = Object.values(marks)
  const own = placesOf(
    steps,
    all.flatMap((mark) => mark.put),
  )
  const places = steps.map((_, at) => at).filter((at) => !own.has(at))
  const gone = all.flatMap((mark) => mark.taken).filter((item) => isEmptied(item, marks))
  const numbers = [...new Set(gone.map((item) => item.at))].sort((a, b) => a - b)
  for (const at of numbers) places.splice(at, 0, -1)
  return places
}

/** 前からある手順のうち, 合うものから列を抜く. 元に戻せるように, 抜いた手順の番号と形を marks に足す */
function takeSteps(
  steps: RecipeStep[],
  marks: ColumnMarks,
  name: string,
  match: (step: RecipeStep) => boolean,
): { steps: RecipeStep[]; marks: ColumnMarks } {
  const places = handPlaces(steps, marks)
  const others = Object.values(marks).flatMap((mark) => mark.taken)
  const taken: ColumnMark['taken'] = []
  const rest = steps.flatMap((step, index) => {
    const at = places.indexOf(index)
    if (at < 0 || !namedBy(step).includes(name) || !match(step)) return [step]
    // ほかの列を先に抜いた手順は, 抜く前の形を引き継ぐ (列の並びも元に戻すため)
    const first = others.find((item) => item.at === at && namedBy(item.step).includes(name))
    taken.push({ at, step: first?.step ?? step })
    return withoutName(step, name)
  })
  const mark = marks[name]!
  return {
    steps: rest,
    marks: { ...marks, [name]: { ...mark, taken: [...mark.taken, ...taken] } },
  }
}

/**
 * 抜いた列を手順に戻す
 *
 * @param steps - 今の手順
 * @param place - 残っている手順の位置. 手順ごと無くなっていれば, 1 つ前の手順の位置
 * @param emptied - 手順ごと無くなっているか
 * @param step - 列を抜く前の手順
 */
function withName(
  steps: RecipeStep[],
  place: number,
  emptied: boolean,
  step: RecipeStep,
  name: string,
  names: string[],
): RecipeStep[] {
  const alone = { ...step, ...(step.columns !== undefined && { columns: [name] }) }
  const last = steps.findLastIndex((one) => usesColumn(one, name, names))
  // 残した手順が使い終わる前に, 列を削除しない
  if (step.op === 'drop_columns' && last > place) return steps.toSpliced(last + 1, 0, alone)
  const found = steps[place]
  // 列を書かない手順 (全ての列にかける) に列を足すと, その列だけの手順に変わる
  const listing = found?.op === step.op && Array.isArray(found.columns)
  if (emptied || !listing) return steps.toSpliced(place + 1, 0, alone)
  const listed = [...columnsOf(found), name]
  const order = columnsOf(step)
  const columns = [
    ...order.filter((one) => listed.includes(one)),
    ...listed.filter((one) => !order.includes(one)),
  ]
  return steps.with(place, { ...found, columns })
}

/** 列を抜いた手順を, 元の位置と並びに戻す */
function restoreSteps(
  steps: RecipeStep[],
  marks: ColumnMarks,
  name: string,
  names: string[],
): RecipeStep[] {
  const { [name]: mark, ...others } = marks
  return mark!.taken
    .toSorted((a, b) => a.at - b.at)
    .reduce((now, item) => {
      const places = handPlaces(now, others)
      const emptied = isEmptied(item, marks)
      const before = places.slice(0, item.at).findLast((one) => one >= 0) ?? -1
      const place = emptied ? before : (places[item.at] ?? now.length - 1)
      return withName(now, place, emptied, item.step, name, names)
    }, steps)
}

/**
 * 入れた手順を外す. 残る手順 (行の絞り込みなど) がその列を使っていれば, そこまでの手順は残す (型の変
 * 換や標準化が無くなると, 絞り込みで残る件が変わるため)
 *
 * @param mark - 足したときに手順を変えた所
 * @param drafted - 式で組み立てる問題の初めのレシピにある, 列の手順 (入れた手順と同じに外す)
 */
function withoutOwn(
  steps: RecipeStep[],
  mark: ColumnMark,
  drafted: RecipeStep[],
  name: string,
  names: string[],
): RecipeStep[] {
  const own = placesOf(steps, mark.put)
  const early = placesOf(
    steps,
    mark.put.filter((item) => item.early),
  )
  const goes = (step: RecipeStep, at: number) => own.has(at) || isAmong(step, drafted, name)
  const last = steps.findLastIndex((step, at) => !goes(step, at) && usesColumn(step, name, names))
  return steps.flatMap((step, at) => {
    if (!goes(step, at) || (at < last && !early.has(at))) return [step]
    if (!own.has(at)) return withoutName(step, name)
    // 手順の一覧で, ほかの列も足してあれば, その列のために残す
    return withoutMade(step, name, names)
  })
}

/**
 * 足した記録の無い列 (別のブラウザで足したなど) の, 入れたと見なす手順の位置
 *
 * 今の選びから作る手順と, 後ろから順に, 続けて同じ所だけにする. 手で書いた手順と見分けられない所と, 件
 * の数を変える「欠損のある行を除く」は残す
 */
function guessedPlaces(steps: RecipeStep[], made: RecipeStep[]): Set<number> {
  const found = new Set<number>()
  let end = steps.length
  for (const step of made.toReversed()) {
    const place = steps.slice(0, end).findLastIndex((one) => sameContent(one, step))
    if (step.op === 'drop_missing' || place < 0 || (found.size > 0 && place !== end - 1)) break
    found.add(place)
    end = place
  }
  return found
}

/** 列を学習に使える数にする手順のうち, 前からある手順に無いもの */
function lackingSteps(steps: RecipeStep[], made: RecipeStep[], name: string): RecipeStep[] {
  const has = (role: string) => steps.some((step) => roleOf(step, name) === role)
  const cast = steps.findLast((step) => step.op === 'cast' && columnsOf(step).includes(name))
  const split = steps.find((step) => step.op === 'datetime_parts' && columnsOf(step).includes(name))
  // 型を書かない型の変換は, 小数にする
  const kindOf = (step: RecipeStep) =>
    ['float', 'int', undefined].includes(step.to as string | undefined) ? 'number' : step.to
  // 値ごとに分けた後には, 元の列が無い
  if (steps.some((step) => step.op === 'one_hot' && columnsOf(step).includes(name))) return []
  return made.flatMap((step) => {
    const role = roleOf(step, name)
    // 日時を分けた部分の標準化は, 列の名前でなく部分の名前にかかる
    if (role === 'scale' || role === null) {
      const parts = (split?.parts as string[] | undefined) ?? DATE_PARTS
      const targets = split ? parts.map((part) => `${name}_${part}`) : columnsOf(step)
      const rest = targets.filter(
        (one) =>
          !steps.some(
            (item) =>
              ['standardize', 'minmax', step.op].includes(item.op) && columnsOf(item).includes(one),
          ),
      )
      return rest.length > 0 ? [{ ...step, columns: rest }] : []
    }
    if (has('encode') || split) return []
    if (role === 'cast') return cast && kindOf(cast) === kindOf(step) ? [] : [step]
    return has(role) ? [] : [step]
  })
}

/**
 * 足りない手順を入れる位置. 前からある行の絞り込みで残る件を変えないように, 後ろに入れる
 *
 * ただし, 列を書かずに全ての列にかける手順のうち, 次のものよりは前に入れる
 *
 * - 種類の列を番号にする手順: 表の値は全て文字で読むので, 数の列まで, 文字の順の番号になる
 * - 欠損のある行を除く手順 (削除していた列を足すときだけ): 削除していたときには除かなかった件を除く
 */
function placeFor(steps: RecipeStep[], marks: ColumnMarks, name: string, names: string[]): number {
  const last = steps.findLastIndex((step) => usesColumn(step, name, names))
  const dropped = marks[name]!.taken.filter((item) => item.step.op === 'drop_columns')
  const from = dropped.length > 0 ? Math.max(...dropped.map((item) => item.at)) : Infinity
  const place = handPlaces(steps, marks).find((index, at) => {
    const step = steps[index]
    if (!step || index <= last || Array.isArray(step.columns)) return false
    return ROLES[step.op] === 'encode' || (step.op === 'drop_missing' && at > from)
  })
  return place ?? steps.length
}

/** 式で組み立てる問題の, 初めのレシピにある列の手順 (式で組み立てる問題でなければ空) */
function draftedSteps(draft: Recipe | null, plain: boolean, name: string): RecipeStep[] {
  if (!plain || !draft) return []
  return draft.steps.filter((step) => roleOf(step, name) !== null)
}

/** 表に無くなった列を, 名指しした手順から抜く (残すと, 列が無くて手順が失敗する) */
function withoutLost(steps: RecipeStep[], name: string, names: string[]): RecipeStep[] {
  return steps.flatMap((step) => {
    const named = columnsOf(step).some((one) => madeFrom(one, name, names))
    if (!isFilter(step, name) && !(step.op in ROLES && named)) return [step]
    return withoutMade(step, name, names)
  })
}

/** ほかの入力データと重ならない名前 (重なるときだけ番号を付ける. 大文字と小文字は区別しない) */
function freeName(materials: Material[], base: string): string {
  const taken = materials.map((item) => item.name.toLowerCase())
  let name = base
  for (let number = 2; taken.includes(name); number += 1) name = `${base}${number}`
  return name
}

/**
 * 列を足したか外した入力データの並び
 *
 * @param order - 表の列の並び (足す列を入れる所を決める. 前からある列の並びは変えない)
 * @param drafted - 式で組み立てる問題の初めのレシピ (式が名前で受け取るので, 入力データの名前もそのまま使う)
 */
function columnMaterials(
  recipe: Recipe,
  order: string[],
  name: string,
  use: ColumnUse | null,
  drafted: Recipe | null,
  textSteps: RecipeStep[],
): Material[] {
  const table = tableMaterial(recipe)
  const listed = tableColumns(recipe)
  const after = listed.findIndex((one) => order.indexOf(one) > order.indexOf(name))
  const inTable = use === 'number' || use === 'category'
  const chosen = !inTable
    ? listed.filter((one) => one !== name)
    : listed.includes(name)
      ? listed
      : listed.toSpliced(after < 0 ? listed.length : after, 0, name)
  const others = (recipe.materials ?? []).filter(
    (item) => item !== table && !(item.kind === 'text' && item.column === name),
  )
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
        item_steps: textSteps,
      },
    )
  }
  // 並びは, 前からある入力データはそのまま, 新しい入力データは後ろ
  const place = (item: Material) => {
    const at = (recipe.materials ?? []).findIndex(
      (one) => one.name === item.name && one.kind === item.kind,
    )
    return at < 0 ? made.length : at
  }
  return made.sort((a, b) => place(a) - place(b))
}

/**
 * 足した記録の無い列 (別のブラウザで足したなど) の, 手順を変えたと見なす所
 *
 * 初めのレシピで削除している列は, 削除する手順から抜いたと見なす. 外すときに戻さないと, 問題の設定で使
 * わないと決めた列を使うレシピと見なされて, 反映できない
 */
function guessedMark(
  recipe: Recipe,
  marks: ColumnMarks,
  column: BesideColumn,
  draft: Recipe | null,
  plain: boolean,
  names: string[],
): ColumnMark {
  const { name } = column
  const { steps } = recipe
  const missing = missingOf(recipe, name)
  const scale = scaleOf(recipe, name)
  const use = columnUse(recipe, name)!
  const places = guessedPlaces(steps, columnSteps(column, use, { plain, names, missing, scale }))
  const put = steps.filter((_, at) => places.has(at)).map((step) => ({ step, early: false }))
  if (!isDropped(draft, name) || isDropped(recipe, name)) return { put, taken: [] }

  const drops = (step: RecipeStep) => step.op === 'drop_columns'
  const first = draft!.steps.findIndex((step) => drops(step) && columnsOf(step).includes(name))
  const place = steps.findIndex(drops)
  const at = place < 0 ? first : handPlaces(steps, marks).indexOf(place)
  const step = draft!.steps[first]!
  return { put, taken: [{ at, step: place < 0 ? { ...step, columns: [name] } : step }] }
}

/** 入れた手順を記録に足す */
function withPut(mark: ColumnMark, steps: RecipeStep[], early: boolean): ColumnMark {
  const others = mark.put.filter((item) => !steps.some((step) => sameContent(item.step, step)))
  return { ...mark, put: [...others, ...steps.map((step) => ({ step, early }))] }
}

/**
 * 表の列を書き出す入力データに足すか, 使い方を変えるか, 入力データから外す
 *
 * 足すときは, 前からある手順の並びも中身も変えずに, 足りない手順だけを入れる (削除する列からは, その
 * 列を抜く). 外すと, 足す前の手順に戻る
 *
 * @param now - 今のレシピと, 手順を変えた所
 * @param columns - 表の列の分析 (並びは表の順)
 * @param name - 足すか外す列 (表に無くなった列は, 外すことだけできる)
 * @param use - 使い方 (null なら外す)
 * @param draft - 初めのレシピ (問題から始めていなければ null)
 * @param plain - 式で組み立てる問題か (入力データと手順は, 初めのレシピのものに戻す)
 */
export function withColumn(
  now: Edited,
  columns: BesideColumn[],
  name: string,
  use: ColumnUse | null,
  draft: Recipe | null = null,
  plain = false,
): Edited {
  const { recipe } = now
  const names = columns.map((item) => item.name)
  const column = columns.find((item) => item.name === name)
  const before = columnUse(recipe, name)
  const drafted = draftedSteps(draft, plain, name)
  const base = plain ? draft : null
  const order = [...(base ? tableColumns(base) : []), ...names]
  const active = activeMarks(now)
  const { materials: _materials, ...rest } = recipe
  const made = (steps: RecipeStep[], as: ColumnUse | null, marks: ColumnMarks): Edited => {
    const materials = columnMaterials(recipe, order, name, as, base, column?.text_steps ?? [])
    return { recipe: { ...rest, steps, ...(materials.length > 0 && { materials }) }, marks }
  }

  if (!column) return made(withoutLost(recipe.steps, name, names), null, now.marks)
  const mark: ColumnMark =
    before === null
      ? { put: [], taken: [] }
      : (active[name] ?? guessedMark(recipe, active, column, draft, plain, names))
  const start = { ...active, [name]: mark }
  if (use === null) {
    const kept = withoutOwn(recipe.steps, mark, drafted, name, names)
    // 保存したレシピに戻ると足した状態に戻るので, 記録は残す
    return made(restoreSteps(kept, start, name, names), null, now.marks)
  }

  // 前からある手順で種類の列にしてあれば, 種類として足す
  const encodes = (step: RecipeStep) => roleOf(step, name) === 'encode'
  const as = before === null && recipe.steps.some(encodes) ? 'category' : use
  const bare = before === null ? recipe.steps : withoutOwn(recipe.steps, mark, [], name, names)
  const { steps, marks } = takeSteps(
    bare,
    start,
    name,
    (step) => step.op === 'drop_columns' || (as !== 'category' && encodes(step)),
  )
  // 使い方を変えても, 選んだ欠けた値の扱いは, 次の使い方でも選べれば引き継ぐ
  const missing = missingOf(recipe, name)
  const chosen = before !== null && missingChoices(column, as).includes(missing as MissingChoice)
  const wanted =
    drafted.length > 0
      ? drafted.map((step) => (isFilter(step, name) ? step : { ...step, columns: [name] }))
      : columnSteps(column, as, { plain, names, ...(chosen && { missing }) })
  const added = lackingSteps(steps, wanted, name)
  return made(steps.toSpliced(placeFor(steps, marks, name, names), 0, ...added), as, {
    ...now.marks,
    [name]: withPut(marks[name]!, added, false),
  })
}

/**
 * 足した列の, 欠けた値の扱いか値のそろえ方を選び直す
 *
 * 今の扱いの手順と同じ位置で替える (前からある手順を替えたときも, 列を外すと元に戻る)
 */
export function withColumnChoice(
  now: Edited,
  columns: BesideColumn[],
  name: string,
  change: { missing: MissingChoice | null } | { scale: ScaleChoice },
  draft: Recipe | null = null,
  plain = false,
): Edited {
  const { recipe } = now
  const { steps } = recipe
  const names = columns.map((item) => item.name)
  const column = columns.find((item) => item.name === name)!
  const drafted = draftedSteps(draft, plain, name)
  const active = activeMarks(now)
  const mark = active[name] ?? guessedMark(recipe, active, column, draft, plain, names)
  const own = placesOf(steps, mark.put)
  const role = 'scale' in change ? 'scale' : 'missing'
  const handles = (step: RecipeStep) => roleOf(step, name) === role
  const made = columnSteps(column, columnUse(recipe, name)!, {
    plain,
    names,
    missing: missingOf(recipe, name),
    scale: scaleOf(recipe, name),
    ...change,
  }).filter(handles)

  // 扱う手順が無ければ, 入れた手順の中の決まった所に入れる. ただし, 前からある手順がその列を使い終わ
  // るまでは入れない. 欠けた値は, 元の列が無くなる手順 (日時を分けるなど) より前に扱う. 中央値と平均
  // は, 文字で読んだ値を数に変えた後でないと求められない
  const roles = steps.map((step) => roleOf(step, name) ?? '')
  const gone = roles.findIndex((one) => role === 'missing' && ['parts', 'encode'].includes(one))
  const anchor = roles.includes(role) ? roles.indexOf(role) : gone
  let place = anchor
  if (place < 0) {
    const used = steps.findLastIndex((step, at) => !own.has(at) && usesColumn(step, name, names))
    const last = steps.findLastIndex((_, at) => own.has(at))
    const scaled = roles.findIndex((one, at) => own.has(at) && one === 'scale')
    const usual = role === 'missing' && scaled >= 0 ? scaled : last < 0 ? steps.length : last + 1
    place = Math.max(usual, used + 1)
  }
  const measured = 'missing' in change && ['median', 'mean'].includes(change.missing ?? '')
  if (measured) place = Math.max(place, roles.lastIndexOf('cast') + 1)
  const early =
    anchor >= 0 &&
    (!own.has(anchor) ||
      mark.put.some((item) => item.early && sameContent(item.step, steps[anchor])))
  // 前からある手順から列を抜いた後に入れる. 先に入れると, 前からある同じ手順と見分けられない
  const spot = { op: 'spot' }
  const marked = [...steps, null].flatMap((step, at) => {
    const before = at === place ? [spot] : []
    if (step === null || (handles(step) && own.has(at))) return before
    return [
      ...before,
      ...(isAmong(step, drafted, name) && handles(step) ? withoutName(step, name) : [step]),
    ]
  })
  const start = { ...active, [name]: { ...mark, put: [...mark.put, { step: spot, early }] } }
  const { steps: bare, marks } = takeSteps(marked, start, name, handles)
  const { taken } = marks[name]!
  return {
    recipe: { ...recipe, steps: bare.flatMap((step) => (step === spot ? made : [step])) },
    marks: { ...now.marks, [name]: withPut({ ...mark, taken }, made, early) },
  }
}

/** 入れた手順を手順の一覧で直したときの, 手順を変えた所 (直しても, 列を外すと外れるように) */
export function followStep(now: Edited, index: number, next: RecipeStep): ColumnMarks {
  return Object.fromEntries(
    Object.entries(now.marks).map(([name, mark]) => {
      const ours = columnUse(now.recipe, name) !== null
      const item = mark.put.find((one) => ours && placesOf(now.recipe.steps, [one]).has(index))
      return [name, item ? withPut(mark, [next], item.early) : mark]
    }),
  )
}

/**
 * 入力データの名前を変えたレシピ
 *
 * @param recipe - 今のレシピ
 * @param column - 文の入力データの列 (null なら, 数と種類の列をまとめた入力データ). 名前を打つ途中は, ほかの材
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
