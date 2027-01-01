// 画像や音声と一緒に置いた表の列を, レシピの入力データに足して外す決まり
import { beforeEach, expect, test, vi } from 'vitest'

import type { BesideColumn, Recipe, RecipeStep } from '../api/types'
import { column, COLUMNS, NOTE, PITCH, RECIPE, ROOM, SHAKE } from '../test/beside'
import { columnUse, missingOf, scaleOf } from './beside'
import {
  followStep,
  withColumn,
  withColumnChoice,
  withMaterialName,
  type ColumnMarks,
  type Edited,
} from './besideEdit'
import { clearMarks, readMarks, writeMarks } from './besideMarks'

beforeEach(() => clearMarks('s1'))

/** 表の列の欄での操作. 1 つずつ, レシピと記録を保存して読み直す */
class Desk {
  recipe: Recipe
  private columns: BesideColumn[]
  private draft: Recipe | null
  private plain: boolean

  constructor(
    recipe: Recipe,
    { columns = COLUMNS, draft = null as Recipe | null, plain = false } = {},
  ) {
    this.recipe = recipe
    this.columns = columns
    this.draft = draft
    this.plain = plain
  }

  private keep(change: (now: Edited) => Edited): this {
    const next = change({ recipe: this.recipe, marks: readMarks('s1') })
    writeMarks('s1', next.marks)
    this.recipe = JSON.parse(JSON.stringify(next.recipe)) as Recipe
    return this
  }

  /** 列に印を付ける (使い方を書けば, その使い方に変える) */
  put(name: string, use = this.columns.find((item) => item.name === name)!.uses[0]!): this {
    return this.keep((now) => withColumn(now, this.columns, name, use, this.draft, this.plain))
  }

  /** 列の印を外す */
  off(name: string): this {
    return this.keep((now) => withColumn(now, this.columns, name, null, this.draft, this.plain))
  }

  /** 欠けた値の扱いか, 値のそろえ方を選ぶ */
  choose(name: string, change: Parameters<typeof withColumnChoice>[3]): this {
    return this.keep((now) =>
      withColumnChoice(now, this.columns, name, change, this.draft, this.plain),
    )
  }

  /** 手順の一覧で手順を書き直す */
  write(steps: RecipeStep[]): this {
    this.recipe = { ...this.recipe, steps }
    return this
  }

  get steps(): RecipeStep[] {
    return this.recipe.steps
  }
}

/** 手順だけを替えたレシピ */
const withSteps = (...steps: RecipeStep[]): Recipe => ({ ...RECIPE, steps })
const drop = (...columns: string[]) => ({ op: 'drop_columns', columns })
const cast = (...columns: string[]) => ({ op: 'cast', columns, to: 'float' })
const standardize = (...columns: string[]) => ({ op: 'standardize', columns })
const filter = (name: string, compare: string, value?: number) => ({
  op: 'filter_rows',
  column: name,
  compare,
  ...(value !== undefined && { value }),
})

/** 並べ方の全て */
function ordersOf<T>(items: T[]): T[][] {
  if (items.length < 2) return [items]
  return items.flatMap((item, at) =>
    ordersOf(items.toSpliced(at, 1)).map((rest) => [item, ...rest]),
  )
}

test('数の列を足すと, 型の変換と標準化の手順と, 英字の名前の入力データが後ろに付く', () => {
  const { recipe: added } = new Desk(RECIPE).put('声の高さ')
  expect(added.steps).toEqual([...RECIPE.steps, cast('声の高さ'), standardize('声の高さ')])
  expect(added.materials).toEqual([{ name: 'columns', kind: 'table', columns: ['声の高さ'] }])
  expect(columnUse(added, '声の高さ')).toBe('number')
  // 足す前のレシピは書き換えない
  expect(RECIPE.steps).toHaveLength(2)
  expect(columnUse(RECIPE, '声の高さ')).toBeNull()
})

test('種類の違う列を足して外すと, 足す順と外す順によらず, 元と同じレシピに戻る', () => {
  const desk = new Desk(RECIPE)
  COLUMNS.forEach((item) => desk.put(item.name))
  const added = desk.recipe
  expect(added.materials).toEqual([
    { name: 'columns', kind: 'table', columns: ['声の高さ', '揺れ', '段階', '部屋', '録音日'] },
    { name: 'text', kind: 'text', column: '感想', item_steps: NOTE.text_steps },
  ])
  for (const order of [COLUMNS, [...COLUMNS].reverse()]) {
    desk.recipe = added
    order.forEach((item) => desk.off(item.name))
    expect(desk.recipe).toEqual(RECIPE)
    expect('materials' in desk.recipe).toBe(false)
  }
})

// 手で作った手順のあるレシピ. 足しても, 前からある手順は同じ並びで先頭に残る
const BY_HAND: [string, RecipeStep[]][] = [
  ['型の変換と, 値の範囲の絞り込み', [cast('段階'), filter('段階', '>', 1)]],
  ['型の変換と, 1 つの値を除く絞り込み', [cast('段階'), filter('段階', '!=', 1)]],
  ['欠けた件を除く手順', [{ op: 'drop_missing', columns: ['段階', '揺れ'] }]],
  ['全ての列の欠けた件を除く手順', [cast('段階'), { op: 'drop_missing' }]],
  ['ほかの列とまとめた列の削除', [drop('path', '部屋', '段階', '揺れ')]],
  ['列ごとの削除', [drop('段階'), drop('揺れ'), drop('部屋'), { op: 'drop_missing' }]],
  ['絞り込みに使った後の削除', [cast('段階'), filter('段階', '>', 1), drop('段階')]],
  ['欠けた値を埋める手順', [cast('段階'), { op: 'impute', columns: ['段階'], strategy: 'mean' }]],
  ['決めた値で埋める手順', [{ op: 'impute', columns: ['段階'], strategy: 'constant', value: 0 }]],
  ['列を足すと入るのと同じ手順', [cast('揺れ'), standardize('揺れ'), standardize('段階')]],
  ['対数だけ', [cast('段階', '揺れ'), { op: 'log', columns: ['段階'] }]],
  ['種類の列を分ける手順', [{ op: 'one_hot', columns: ['部屋', '段階'] }]],
  ['種類の列を番号にする手順', [{ op: 'label_encode', columns: ['段階'] }]],
  ['型から選ぶ手順', [{ op: 'label_encode' }, standardize('段階')]],
  ['数にしてから文字に戻す手順', [cast('段階'), { op: 'cast', columns: ['段階'], to: 'str' }]],
]

test.each(BY_HAND)(
  '%sを手で作ってあれば, 足す順と外す順によらず, 選び直しても, 外すと元に戻る',
  (_, steps) => {
    const start = withSteps(...steps)
    const names = ['段階', '揺れ', '部屋']
    for (const adds of ordersOf(names)) {
      for (const removes of ordersOf(names)) {
        const desk = new Desk(start)
        adds.forEach((name) => desk.put(name))
        removes.forEach((name) => desk.off(name))
        expect(desk.recipe).toEqual(start)

        adds.forEach((name) => desk.put(name))
        desk.choose('段階', { missing: 'drop' }).choose('段階', { missing: 'mean' })
        if (columnUse(desk.recipe, '段階') === 'number') {
          desk.choose('段階', { scale: 'log' }).choose('段階', { scale: 'minmax' })
        }
        desk.put('段階', 'category').put('段階', 'number')
        removes.forEach((name) => desk.off(name))
        expect(desk.recipe).toEqual(start)
      }
    }
  },
)

test('足しても, 手で作った手順は動かず, 足りない手順だけが後ろに入る', () => {
  const hand = [cast('段階'), filter('段階', '!=', 1)]
  const filled = { op: 'impute', columns: ['段階'], strategy: 'median', indicator: true }
  expect(new Desk(withSteps(...hand)).put('段階').steps).toEqual([
    ...hand,
    filled,
    standardize('段階'),
  ])

  // 欠けた値とそろえ方は, 今の扱いを読む
  const done = [
    cast('段階'),
    { op: 'drop_missing', columns: ['段階'] },
    { op: 'minmax', columns: ['段階'] },
  ]
  const desk = new Desk(withSteps(...done)).put('段階')
  expect(desk.steps).toEqual(done)
  expect([missingOf(desk.recipe, '段階'), scaleOf(desk.recipe, '段階')]).toEqual(['drop', 'minmax'])

  // 型を書かない型の変換は, 小数にする. 整数にしていても数なので, 変換し直さない
  for (const to of [undefined, 'int']) {
    const written = { op: 'cast', columns: ['声の高さ'], ...(to && { to }) }
    expect(new Desk(withSteps(written)).put('声の高さ').steps).toEqual([
      written,
      standardize('声の高さ'),
    ])
  }
  // 数でない型にしてあれば, 数にする手順を足す
  const text = { op: 'cast', columns: ['声の高さ'], to: 'str' }
  expect(new Desk(withSteps(text)).put('声の高さ').steps).toEqual([
    text,
    cast('声の高さ'),
    standardize('声の高さ'),
  ])
  // 対数だけなら, 「対数にしてから標準化」になるように標準化を足す
  const log = { op: 'log', columns: ['声の高さ'] }
  expect(new Desk(withSteps(cast('声の高さ'), log)).put('声の高さ').steps).toEqual([
    cast('声の高さ'),
    log,
    standardize('声の高さ'),
  ])
})

test('全ての列にかける手順のうち, 足した列の値か件の数を変えるものよりは, 前に入れる', () => {
  // 文字のまま番号にすると, 数の大きさが失われる
  const encode = { op: 'label_encode', columns: 'auto' }
  expect(new Desk(withSteps(encode)).put('声の高さ').steps).toEqual([
    cast('声の高さ'),
    standardize('声の高さ'),
    encode,
  ])
  // 削除していた列の欠けた件は, 足しても除かない
  const all = { op: 'drop_missing' }
  const dropped = withSteps(drop('path', '部屋'), all)
  const room = { ...ROOM, info: { ...ROOM.info, missing: 3 } }
  const desk = new Desk(dropped, { columns: [room] }).put('部屋')
  expect(desk.steps.map((step) => step.op)).toEqual([
    'drop_columns',
    'impute',
    'one_hot',
    'drop_missing',
  ])
  expect(desk.off('部屋').recipe).toEqual(dropped)
  // 前から残していた列の欠けた件は, 前と同じに除く
  expect(new Desk(withSteps(all), { columns: [room] }).put('部屋').steps[0]).toEqual(all)
})

test('足した後に作った手順がその列を使うなら, そこまでの手順を残して外す', () => {
  const desk = new Desk(RECIPE).put('揺れ').put('声の高さ')
  const later = [...desk.steps.slice(0, 5), filter('揺れ', '>', 0.5), ...desk.steps.slice(5)]
  desk.write(later).off('揺れ')
  // 標準化した後の値で絞り込むので, 標準化も残す
  expect(desk.steps).toEqual(later)
  expect(columnUse(desk.recipe, '揺れ')).toBeNull()

  // 使う手順を消してから足して外しても, 残した手順は手で作った手順と同じに残る
  desk.write(later.filter((step) => step.op !== 'filter_rows'))
  const kept = desk.recipe
  expect(desk.put('揺れ').off('揺れ').recipe).toEqual(kept)
  // 使わない列の手順は残さない
  expect(desk.off('声の高さ').steps).toEqual(later.slice(0, 5))

  // 元は削除していた列なら, 残した手順が使い終わった後に削除する
  desk.recipe = withSteps(drop('path', '声の高さ'), standardize('揺れ'))
  const used = [...desk.put('声の高さ').steps, filter('声の高さ', '>', 0.5)]
  expect(desk.write(used).off('声の高さ').steps).toEqual([...used, drop('声の高さ')])
})

test('選び直した後に, 編集中の手順を捨てて保存した手順に戻しても, 外すと元に戻る', () => {
  const start = withSteps(
    cast('段階'),
    { op: 'impute', columns: ['段階'], strategy: 'mean' },
    filter('段階', '>', 1),
  )
  const desk = new Desk(start).put('段階')
  const saved = desk.recipe
  desk.choose('段階', { missing: 'drop' })
  desk.recipe = saved
  expect(desk.off('段階').recipe).toEqual(start)
})

test('手で作った手順の扱いを選び直しても, 手順は同じ位置で替わり, 外すと元に戻る', () => {
  const both = { op: 'impute', columns: ['段階', '揺れ'], strategy: 'mean' }
  const start = withSteps(cast('段階', '揺れ'), both, filter('段階', '>', 1))
  const desk = new Desk(start).put('段階').choose('段階', { missing: 'drop' })
  expect(desk.steps.slice(0, 4)).toEqual([
    cast('段階', '揺れ'),
    { op: 'drop_missing', columns: ['段階'] },
    { ...both, columns: ['揺れ'] },
    filter('段階', '>', 1),
  ])
  expect(desk.off('段階').recipe).toEqual(start)

  // 後ろの手順から先に選び直しても, 元の並びに戻る
  const apart = withSteps(
    { ...both, columns: ['段階'] },
    standardize('揺れ'),
    standardize('段階'),
    filter('部屋', 'notna'),
  )
  desk.recipe = apart
  desk.put('段階').choose('段階', { scale: 'none' }).choose('段階', { missing: 'drop' })
  expect(desk.off('段階').recipe).toEqual(apart)
})

test('中央値と平均で埋める手順は, 数に変える手順より後ろに入り, 外すと元に戻る', () => {
  const zero = { op: 'impute', columns: ['揺れ'], strategy: 'constant', value: 0 }
  const lost = { op: 'drop_missing', columns: ['揺れ'] }
  const orders = [
    ['median', 'mean'],
    ['mean', 'median'],
  ] as const
  for (const hand of [lost, zero, filter('揺れ', 'notna')]) {
    for (const order of orders) {
      const start = withSteps(hand, filter('部屋', 'notna'))
      const desk = new Desk(start).put('揺れ')
      for (const missing of order) {
        expect(desk.choose('揺れ', { missing }).steps).toEqual([
          filter('部屋', 'notna'),
          SHAKE.cast,
          { op: 'impute', columns: ['揺れ'], strategy: missing, indicator: true },
          standardize('揺れ'),
        ])
      }
      expect(desk.off('揺れ').recipe).toEqual(start)
    }
  }

  // 数に変える手順も手で作ってあり, 欠けた件を除く手順より後ろにあるとき
  const start = withSteps(lost, cast('揺れ'), standardize('揺れ'))
  const desk = new Desk(start).put('揺れ').choose('揺れ', { missing: 'median' })
  expect(desk.steps.map((step) => step.op)).toEqual(['cast', 'impute', 'standardize'])
  // 文字に変える手順を手で作ってあれば, 足したときに入れた数に変える手順より後ろ
  desk.recipe = withSteps({ ...cast('揺れ'), to: 'str' }, lost)
  desk.put('揺れ').choose('揺れ', { missing: 'mean' })
  expect(desk.steps.map((step) => step.to ?? step.op)).toEqual([
    'str',
    'float',
    'impute',
    'standardize',
  ])
  // 件を除く手順は, 数に変える前でもよいので, 位置を変えない
  desk.recipe = start
  expect(desk.put('揺れ').choose('揺れ', { missing: 'drop' }).steps).toEqual(start.steps)
})

test('列を抜いた手順を手順の一覧で消しても, 外したときに, 全ての列にかける手順は変わらない', () => {
  for (const [op, change] of [
    ['drop_missing', { missing: 'median' }],
    ['standardize', { scale: 'none' }],
  ] as const) {
    const all = op === 'standardize' ? { op, columns: 'auto' } : { op }
    const start = withSteps(cast('揺れ', '段階'), { op, columns: ['揺れ', '段階'] }, all)
    const desk = new Desk(start).put('揺れ').choose('揺れ', change)
    const rest = { op, columns: ['段階'] }
    expect(desk.steps).toContainEqual(rest)
    desk.write(desk.steps.filter((step) => JSON.stringify(step) !== JSON.stringify(rest)))
    expect(desk.off('揺れ').steps).toEqual([cast('揺れ', '段階'), all, { op, columns: ['揺れ'] }])
  }
})

test('日時を分ける手順を手で作ってあれば, 分けた部分だけをそろえ, 欠けた件は分ける前に除く', () => {
  const split = { op: 'datetime_parts', columns: ['録音日'], parts: ['month', 'hour'] }
  const start = withSteps(split)
  const desk = new Desk(start).put('録音日')
  expect(desk.steps).toEqual([split, standardize('録音日_month', '録音日_hour')])
  // 分けた後には, 元の列が無い
  desk.choose('録音日', { missing: 'drop' })
  expect(desk.steps.slice(0, 2)).toEqual([{ op: 'drop_missing', columns: ['録音日'] }, split])
  expect(desk.off('録音日').recipe).toEqual(start)
})

test('名前の重なる列は, 片方を外しても, もう片方の手順は消えない', () => {
  const marked = column('声の高さ_missing')
  const high = { ...PITCH, info: { ...PITCH.info, missing: 5 } }
  const desk = new Desk(RECIPE, { columns: [high, marked] })
  const alone = desk.put('声の高さ_missing').recipe
  desk.put('声の高さ')
  expect(desk.off('声の高さ').recipe).toEqual(alone)
  // 重なる名前の列の手順は, この列の値を使わないので, 後に足してあっても, 手順を残す理由にならない
  expect(
    new Desk(RECIPE, { columns: [high, marked] })
      .put('声の高さ')
      .put('声の高さ_missing')
      .off('声の高さ').recipe,
  ).toEqual(alone)
  // 埋めた印の列を作ると, 元からある列の値が消える
  desk.put('声の高さ')
  expect(desk.steps.some((step) => step.indicator)).toBe(false)
})

test('種類として番号にする手順を手で作った列は, 種類として足し, 数に選び直せる', () => {
  const encode = { op: 'label_encode', columns: ['声の高さ', '部屋'] }
  const start = withSteps(encode)
  const desk = new Desk(start).put('声の高さ')
  expect(columnUse(desk.recipe, '声の高さ')).toBe('category')
  expect(desk.steps).toEqual([encode, standardize('声の高さ')])
  desk.put('声の高さ', 'number')
  expect(desk.steps).toEqual([
    { ...encode, columns: ['部屋'] },
    cast('声の高さ'),
    standardize('声の高さ'),
  ])
  expect(desk.off('声の高さ').recipe).toEqual(start)

  // 番号にすると, 欠けた値は -1 になっているので, 埋める手順は足さない
  const numbered = withSteps({ op: 'label_encode', columns: ['段階'] })
  expect(new Desk(numbered).put('段階').steps).toEqual(numbered.steps)
  // 値ごとに分けた後には, 元の列が無い. 種類の数が多くても, 標準化は足さない
  const place = { ...ROOM, info: { ...ROOM.info, unique: 40 } }
  const apart = withSteps({ op: 'one_hot', columns: ['部屋'] })
  expect(new Desk(apart, { columns: [place] }).put('部屋').steps).toEqual(apart.steps)
})

test('欠けた値と値のそろえ方を選び直すと, その列の手順だけが同じ位置で替わる', () => {
  const desk = new Desk(RECIPE).put('揺れ').put('声の高さ')
  const added = desk.recipe
  expect(missingOf(added, '揺れ')).toBe('median')
  expect(scaleOf(added, '揺れ')).toBe('standardize')
  const pitch = added.steps.slice(-2)

  desk.choose('揺れ', { missing: 'drop' })
  expect(desk.steps).toEqual([
    ...RECIPE.steps,
    SHAKE.cast,
    { op: 'drop_missing', columns: ['揺れ'] },
    standardize('揺れ'),
    ...pitch,
  ])
  // 値のそろえ方を変えても, 選んだ欠けた値の扱いは残る
  desk.choose('揺れ', { scale: 'none' })
  expect([missingOf(desk.recipe, '揺れ'), scaleOf(desk.recipe, '揺れ')]).toEqual(['drop', 'none'])
  for (const scale of ['log', 'minmax', 'standardize', 'none', 'log'] as const) {
    desk.choose('揺れ', { scale })
    expect([missingOf(desk.recipe, '揺れ'), scaleOf(desk.recipe, '揺れ')]).toEqual(['drop', scale])
    expect(desk.steps.slice(-2)).toEqual(pitch)
  }
  expect(desk.off('揺れ').steps).toEqual([...RECIPE.steps, ...pitch])
})

test('使い方を変えると, 前の使い方の手順は残らず, 選んだ「その件を除く」は引き継ぐ', () => {
  const desk = new Desk(RECIPE).put('段階')
  const number = desk.recipe
  desk.put('段階', 'category')
  expect(desk.steps).toEqual([
    ...RECIPE.steps,
    { op: 'impute', columns: ['段階'], strategy: 'most_frequent' },
    { op: 'one_hot', columns: ['段階'] },
  ])
  expect(desk.put('段階', 'number').recipe).toEqual(number)

  desk.choose('段階', { missing: 'drop' }).put('段階', 'category')
  expect(missingOf(desk.recipe, '段階')).toBe('drop')
  expect(missingOf(desk.put('段階', 'number').recipe, '段階')).toBe('drop')
  expect(desk.off('段階').recipe).toEqual(RECIPE)
})

test('入れた手順を手順の一覧で直しても, 列を外すと外れる', () => {
  const desk = new Desk(RECIPE).put('揺れ')
  const at = desk.steps.findIndex((step) => step.op === 'impute')
  const fixed = { op: 'impute', columns: ['揺れ'], strategy: 'constant', value: 0 }
  writeMarks('s1', followStep({ recipe: desk.recipe, marks: readMarks('s1') }, at, fixed))
  desk.write(desk.steps.with(at, fixed))
  expect(desk.off('揺れ').recipe).toEqual(RECIPE)

  // ほかの列も足した手順は, その列のために残す
  const last = desk.put('揺れ').steps.length - 1
  const wider = standardize('揺れ', '声の高さ')
  writeMarks('s1', followStep({ recipe: desk.recipe, marks: readMarks('s1') }, last, wider))
  desk.write(desk.steps.with(last, wider))
  expect(desk.off('揺れ').steps).toEqual([...RECIPE.steps, standardize('声の高さ')])

  // 手で作った手順を直しても, 入れた手順とは見なさない
  const hand = withSteps(cast('揺れ'))
  desk.recipe = hand
  desk.put('揺れ')
  const typed = { op: 'cast', columns: ['揺れ'], to: 'int' }
  writeMarks('s1', followStep({ recipe: desk.recipe, marks: readMarks('s1') }, 0, typed))
  desk.write(desk.steps.with(0, typed))
  expect(desk.off('揺れ').steps).toEqual([typed])
})

test('足した記録の無い列は, 入れたと分かる手順だけを外し, 件の数を変える手順は残す', () => {
  const hand = [standardize('声の高さ', '揺れ'), filter('部屋', 'notna')]
  const desk = new Desk(withSteps(...hand)).put('段階').put('部屋')
  clearMarks('s1')
  expect(desk.off('段階').off('部屋').steps).toEqual(hand)

  desk.put('段階').choose('段階', { missing: 'drop' })
  clearMarks('s1')
  desk.off('段階')
  expect(desk.steps).toEqual([...hand, cast('段階'), { op: 'drop_missing', columns: ['段階'] }])

  // 入れる手順と同じ中身でも, ほかの手順をはさんで離れていれば, 手で作った手順かもしれないので残す
  const between = [cast('声の高さ'), filter('部屋', 'notna'), standardize('声の高さ')]
  const pitch = { name: 'columns', kind: 'table', columns: ['声の高さ'] }
  const alone = new Desk({ ...withSteps(...between), materials: [pitch] }).off('声の高さ')
  expect(alone.steps).toEqual(between.slice(0, 2))

  // まとめて書いた手順は, 手で作った手順なので残す
  const shared: Recipe = {
    ...withSteps(standardize('声の高さ', '揺れ')),
    materials: [{ name: 'pitch', kind: 'table', columns: ['声の高さ', '揺れ'] }],
  }
  const rest = new Desk(shared).off('声の高さ').recipe
  expect(rest.steps).toEqual(shared.steps)
  expect(rest.materials).toEqual([{ name: 'pitch', kind: 'table', columns: ['揺れ'] }])
})

test('初めのレシピで削除している列は, 記録が無くても, 外すと元の並びに戻る', () => {
  const several = withSteps(drop('path', '声の高さ', '揺れ'), ...RECIPE.steps.slice(1))
  const only = withSteps(...RECIPE.steps.slice(1), drop('揺れ'))
  for (const [start, name] of [
    [several, '声の高さ'],
    [only, '揺れ'],
  ] as const) {
    for (const forget of [false, true]) {
      const desk = new Desk(start, { draft: start }).put(name)
      expect(
        desk.steps.flatMap((step) => (step.op === 'drop_columns' ? step.columns : [])),
      ).toEqual(start === several ? ['path', '揺れ'] : [])
      if (forget) clearMarks('s1')
      expect(desk.off(name).recipe).toEqual(start)
    }
  }
  // 選び直した後に記録ができても, 削除に戻る
  const desk = new Desk(several, { draft: several }).put('揺れ')
  clearMarks('s1')
  expect(desk.choose('揺れ', { scale: 'minmax' }).off('揺れ').recipe).toEqual(several)
})

test('表に無くなった列を外すと, 列が無いと動かない手順からも抜く', () => {
  const desk = new Desk(withSteps(drop('path', '揺れ'), standardize('声の高さ', '揺れ')))
  desk.put('揺れ').put('声の高さ').put('感想')
  const rest = { ...desk.recipe }
  const { recipe } = withColumn(
    { recipe: rest, marks: readMarks('s1') },
    COLUMNS.filter((item) => item !== SHAKE),
    '揺れ',
    null,
  )
  expect(recipe.steps).toEqual([drop('path'), standardize('声の高さ'), cast('声の高さ')])
  expect(recipe.materials?.[0]?.columns).toEqual(['声の高さ'])
  const lost = withColumn({ recipe, marks: {} }, [PITCH], '感想', null).recipe
  expect(lost.materials).toHaveLength(1)
})

test('入力データの列の並びは, 手で書いた並びを変えない', () => {
  const start: Recipe = {
    ...RECIPE,
    materials: [{ name: 'columns', kind: 'table', columns: ['録音日', '声の高さ'] }],
  }
  const desk = new Desk(start).put('部屋')
  expect(desk.recipe.materials?.[0]?.columns).toEqual(['部屋', '録音日', '声の高さ'])
  expect(desk.off('部屋').recipe).toEqual(start)
})

test('入力データの名前は, 前からある入力データと重ならないように付け, 直した名前は列を足しても残る', () => {
  const taken: Recipe = {
    ...RECIPE,
    materials: [
      { name: 'Columns', kind: 'audio', column: 'clean' },
      { name: 'text', kind: 'array', column: 'pose' },
    ],
  }
  const desk = new Desk(taken).put('声の高さ').put('感想')
  expect(desk.recipe.materials?.map((item) => item.name)).toEqual([
    'Columns',
    'text',
    'columns2',
    'text2',
  ])

  desk.recipe = withMaterialName(withMaterialName(desk.recipe, null, 'pitch'), '感想', 'comment')
  expect(desk.put('揺れ').recipe.materials?.slice(2)).toEqual([
    { name: 'pitch', kind: 'table', columns: ['声の高さ', '揺れ'] },
    { name: 'comment', kind: 'text', column: '感想', item_steps: NOTE.text_steps },
  ])
  expect(desk.off('揺れ').off('声の高さ').off('感想').recipe).toEqual(taken)
})

test('名前を打つ途中でほかの入力データと同じ名前になっても, その入力データの名前は変わらない', () => {
  const both = new Desk(RECIPE).put('声の高さ').put('感想').recipe
  const same = withMaterialName(both, null, 'text')
  expect(same.materials?.map((item) => item.name)).toEqual(['text', 'text'])
  expect(withMaterialName(same, null, 'text1').materials?.map((item) => item.name)).toEqual([
    'text1',
    'text',
  ])
})

test('式で組み立てる問題では, 外した列を足し直すと, 初めのレシピの入力データと手順に戻る', () => {
  const draft: Recipe = {
    ...withSteps(filter('揺れ', 'notna'), cast('揺れ', '声の高さ')),
    target: null,
    task: 'none',
    materials: [{ name: 'columns', kind: 'table', columns: ['揺れ', '声の高さ'] }],
  }
  expect(missingOf(draft, '揺れ')).toBe('drop')
  const desk = new Desk(draft, { draft, plain: true }).off('揺れ')
  expect(desk.steps).toEqual([cast('声の高さ')])
  desk.put('揺れ')
  // 値の単位を変える手順 (標準化) も, 式が知らない列も足さない
  expect(desk.steps).toEqual([cast('声の高さ'), filter('揺れ', 'notna'), cast('揺れ')])
  expect(desk.recipe.materials).toEqual(draft.materials)
  expect(desk.off('揺れ').steps).toEqual([cast('声の高さ')])

  // 初めから入力データにある列は, 足した記録が無い
  clearMarks('s1')
  desk.recipe = draft
  desk.choose('揺れ', { missing: 'median' })
  const filled = { op: 'impute', columns: ['揺れ'], strategy: 'median' }
  expect(desk.steps).toEqual([cast('揺れ', '声の高さ'), filled])
  expect(desk.off('揺れ').steps).toEqual([cast('声の高さ')])

  // 手で足した絞り込みが使う手順は残す
  const own = [...draft.steps, filter('揺れ', '>', 0.5)]
  desk.recipe = { ...draft, steps: own }
  expect(desk.off('揺れ').steps).toEqual(own)
})

test('足した記録は, データごとにブラウザに保存し, 読めないものは無いものとして扱う', () => {
  const marks: ColumnMarks = { 揺れ: { put: [{ step: cast('揺れ'), early: false }], taken: [] } }
  writeMarks('s1', marks)
  expect(JSON.parse(window.localStorage.getItem('ml-fathom:beside:s1')!)).toEqual(marks)
  expect(readMarks('s2')).toEqual({})
  for (const [text, found] of [
    ['{"揺れ": 1, "段階": {"put": [], "taken": []}}', { 段階: { put: [], taken: [] } }],
    ['{"揺れ": {"put": [null], "taken": []}}', {}],
    ['{"揺れ": {"put": [{"step": null}], "taken": []}}', {}],
    ['{"揺れ": {"put": [], "taken": [{"at": 0, "step": null}]}}', {}],
    ['{"揺れ": {"put": [], "taken": [{"at": "0", "step": {"op": "cast"}}]}}', {}],
  ] as const) {
    window.localStorage.setItem('ml-fathom:beside:s1', text)
    expect(readMarks('s1')).toEqual(found)
  }
  clearMarks('s1')
  expect(window.localStorage.getItem('ml-fathom:beside:s1')).toBeNull()

  // 保存できない環境でも, 開いている間は残る
  const failing = () => {
    throw new Error('保存できない')
  }
  // 途中から保存できなくなっても, 前に保存した記録ではなく, 今の記録を読む
  writeMarks('s1', { 段階: { put: [], taken: [] } })
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(failing)
  writeMarks('s1', marks)
  expect(readMarks('s1')).toEqual(marks)
  vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(failing)
  vi.spyOn(Storage.prototype, 'getItem').mockImplementation(failing)
  writeMarks('s1', marks)
  expect(readMarks('s1')).toEqual(marks)
  vi.restoreAllMocks()
})
