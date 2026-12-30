// 画像や音声と一緒に置いた表の列を, レシピの材料に足して外す決まり
import { expect, test } from 'vitest'

import type { BesideColumn, ColumnInfo, Finding, Profile, Recipe } from '../api/types'
import {
  canLog,
  columnSteps,
  columnUse,
  hasBeside,
  missingOf,
  scaleOf,
  withColumn,
  withColumnChoice,
  withMaterialName,
} from './beside'
import { autoRecipe } from './suggest'

/** 列の分析 (数の列. 文字で読むので, 型の変換が要る) */
function column(name: string, info: Partial<ColumnInfo> = {}, rest: Partial<BesideColumn> = {}) {
  return {
    name,
    info: {
      type: 'numeric',
      dtype: 'float64',
      count: 80,
      missing: 0,
      missing_ratio: 0,
      unique: 60,
      min: 0,
      max: 10,
      ...info,
    } as ColumnInfo,
    uses: ['number'],
    cast: { op: 'cast', columns: [name], to: 'float' },
    text_steps: [],
    findings: [],
    notes: [],
    reason: null,
    ...rest,
  } as BesideColumn
}

const PITCH = column('声の高さ')
const SHAKE = column('揺れ', { missing: 12, missing_ratio: 0.15 })
const ROOM = column(
  '部屋',
  { type: 'categorical', dtype: 'str', unique: 3 },
  { uses: ['category'], cast: null },
)
const NOTE = column(
  '感想',
  { type: 'text', dtype: 'str', unique: 80 },
  { uses: ['text'], cast: null, text_steps: [{ op: 'vocabulary', length: 8 }] },
)
const DAY = column(
  '録音日',
  { type: 'datetime', dtype: 'datetime64[ns]', missing: 2 },
  { cast: { op: 'cast', columns: ['録音日'], to: 'datetime', format: 'ISO8601' } },
)
const COLUMNS = [PITCH, SHAKE, ROOM, NOTE, DAY]

/** 問題から始めた音声の初めのレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [
    { op: 'drop_columns', columns: ['path'] },
    { op: 'standardize', columns: 'auto' },
  ],
  item_steps: [{ op: 'fix_length', seconds: 1 }],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
}

/**
 * 列が 1 つの表のデータの下書きの手順
 *
 * auto は音声の列にもかかるので, 列の名前に替える. 値ごとに分けた 0 と 1 の列は標準化しない
 */
function drafted(info: ColumnInfo, name: string, findings: Finding[] = []) {
  const steps = autoRecipe({ [name]: info }, null, findings, {})
  const split = steps.some((step) => step.op === 'one_hot')
  return steps.flatMap((step) => {
    if (step.columns !== 'auto') return [step]
    return split ? [] : [{ ...step, columns: [name] }]
  })
}

test('数の列を足すと, 型の変換と標準化の手順と, 英字の名前の材料が後ろに付く', () => {
  const added = withColumn(RECIPE, COLUMNS, '声の高さ', 'number')
  expect(added.steps).toEqual([
    ...RECIPE.steps,
    { op: 'cast', columns: ['声の高さ'], to: 'float' },
    { op: 'standardize', columns: ['声の高さ'] },
  ])
  expect(added.materials).toEqual([{ name: 'columns', kind: 'table', columns: ['声の高さ'] }])
  expect(columnUse(added, '声の高さ')).toBe('number')
  // 足す前のレシピは書き換えない
  expect(RECIPE.steps).toHaveLength(2)
  expect(columnUse(RECIPE, '声の高さ')).toBeNull()
})

test('種類の違う列を足して外すと, 足す順と外す順によらず, 元と同じレシピに戻る', () => {
  const uses = ['number', 'number', 'category', 'text', 'number'] as const
  const added = COLUMNS.reduce(
    (recipe, item, index) => withColumn(recipe, COLUMNS, item.name, uses[index]!),
    RECIPE,
  )
  expect(added.materials).toEqual([
    { name: 'columns', kind: 'table', columns: ['声の高さ', '揺れ', '部屋', '録音日'] },
    { name: 'text', kind: 'text', column: '感想', item_steps: NOTE.text_steps },
  ])
  for (const order of [COLUMNS, [...COLUMNS].reverse()]) {
    const bare = order.reduce((recipe, item) => withColumn(recipe, COLUMNS, item.name, null), added)
    expect(bare).toEqual(RECIPE)
    expect('materials' in bare).toBe(false)
  }
})

test('1 つを外しても, ほかの列の手順と材料は残る', () => {
  const both = ['声の高さ', '揺れ'].reduce(
    (recipe, name) => withColumn(recipe, COLUMNS, name, 'number'),
    RECIPE,
  )
  expect(withColumn(both, COLUMNS, '声の高さ', null)).toEqual(
    withColumn(RECIPE, COLUMNS, '揺れ', 'number'),
  )

  // 手順の一覧で 2 つの列をまとめて書いた手順からは, 外した列の名前だけを抜く
  const shared: Recipe = {
    ...RECIPE,
    steps: [{ op: 'standardize', columns: ['声の高さ', '揺れ'] }],
    materials: [{ name: 'pitch', kind: 'table', columns: ['声の高さ', '揺れ'] }],
  }
  const rest = withColumn(shared, COLUMNS, '声の高さ', null)
  expect(rest.steps).toEqual([{ op: 'standardize', columns: ['揺れ'] }])
  expect(rest.materials).toEqual([{ name: 'pitch', kind: 'table', columns: ['揺れ'] }])
})

test('初めの手順は, 表のデータの下書きと同じ', () => {
  const skewed = { code: 'skewed', columns: ['声の高さ'] } as unknown as Finding
  const mixed = {
    code: 'mixed_forms',
    columns: ['部屋'],
    message: '大文字と小文字の違う値がある (lowercase: true)',
  } as unknown as Finding
  const many = { ...ROOM.info, unique: 50 }
  const cases: [BesideColumn, 'number' | 'category'][] = [
    [{ ...PITCH, cast: null }, 'number'],
    [{ ...SHAKE, cast: null }, 'number'],
    [{ ...PITCH, cast: null, findings: [skewed] }, 'number'],
    [ROOM, 'category'],
    [{ ...ROOM, info: { ...ROOM.info, missing: 3 } }, 'category'],
    [{ ...ROOM, findings: [mixed] }, 'category'],
    [{ ...ROOM, info: many }, 'category'],
  ]
  for (const [item, use] of cases) {
    expect(columnSteps(item, use)).toEqual(drafted(item.info, item.name, item.findings))
  }
})

test('日時の列は, 欠けた件を除いて部分に分け, 部分をそろえる', () => {
  const parts = ['year', 'month', 'day', 'weekday', 'hour']
  expect(columnSteps(DAY, 'number')).toEqual([
    DAY.cast,
    { op: 'drop_missing', columns: ['録音日'] },
    { op: 'datetime_parts', columns: ['録音日'], parts },
    { op: 'standardize', columns: parts.map((part) => `録音日_${part}`) },
  ])
})

test('欠けた値と値のそろえ方を選び直すと, その列の手順だけが同じ位置で替わる', () => {
  const added = ['揺れ', '声の高さ'].reduce(
    (recipe, name) => withColumn(recipe, COLUMNS, name, 'number'),
    RECIPE,
  )
  expect(missingOf(added, '揺れ')).toBe('median')
  expect(scaleOf(added, '揺れ')).toBe('standardize')
  const pitch = added.steps.slice(-2)

  const dropped = withColumnChoice(added, SHAKE, { missing: 'drop' })
  expect(dropped.steps).toEqual([
    ...RECIPE.steps,
    SHAKE.cast,
    { op: 'drop_missing', columns: ['揺れ'] },
    { op: 'standardize', columns: ['揺れ'] },
    ...pitch,
  ])
  // 値のそろえ方を変えても, 選んだ欠けた値の扱いは残る
  const plain = withColumnChoice(dropped, SHAKE, { scale: 'none' })
  expect([missingOf(plain, '揺れ'), scaleOf(plain, '揺れ')]).toEqual(['drop', 'none'])
  for (const scale of ['log', 'minmax', 'standardize'] as const) {
    const changed = withColumnChoice(added, SHAKE, { scale })
    expect([missingOf(changed, '揺れ'), scaleOf(changed, '揺れ')]).toEqual(['median', scale])
    expect(changed.steps.slice(-2)).toEqual(pitch)
  }
  expect(withColumn(plain, COLUMNS, '揺れ', null).steps).toEqual([...RECIPE.steps, ...pitch])
})

test('0 より小さい値のある列では, 対数を選べない', () => {
  expect(canLog(PITCH)).toBe(true)
  expect(canLog(column('差', { min: -0.1 }))).toBe(false)
  expect(canLog(column('空', { min: undefined }))).toBe(false)
})

test('使い方を変えると, 前の使い方の手順は残らない', () => {
  const stage = column('段階', { unique: 3 }, { uses: ['number', 'category'] })
  const number = withColumn(RECIPE, [stage], '段階', 'number')
  const category = withColumn(number, [stage], '段階', 'category')
  expect(category.steps).toEqual([...RECIPE.steps, { op: 'one_hot', columns: ['段階'] }])
  expect(columnUse(category, '段階')).toBe('category')
  expect(withColumn(category, [stage], '段階', 'number')).toEqual(number)
})

test('材料の名前は, 前からある材料と重ならないように付け, 直した名前は列を足しても残る', () => {
  const taken: Recipe = {
    ...RECIPE,
    materials: [
      { name: 'Columns', kind: 'audio', column: 'clean' },
      { name: 'text', kind: 'array', column: 'pose' },
    ],
  }
  const added = withColumn(
    withColumn(taken, COLUMNS, '声の高さ', 'number'),
    COLUMNS,
    '感想',
    'text',
  )
  expect(added.materials?.map((item) => item.name)).toEqual([
    'Columns',
    'text',
    'columns2',
    'text2',
  ])

  const named = withMaterialName(withMaterialName(added, null, 'pitch'), '感想', 'comment')
  const more = withColumn(named, COLUMNS, '揺れ', 'number')
  expect(more.materials?.slice(2)).toEqual([
    { name: 'pitch', kind: 'table', columns: ['声の高さ', '揺れ'] },
    { name: 'comment', kind: 'text', column: '感想', item_steps: NOTE.text_steps },
  ])
})

test('名前を打つ途中でほかの材料と同じ名前になっても, その材料の名前は変わらない', () => {
  const both = withColumn(
    withColumn(RECIPE, COLUMNS, '声の高さ', 'number'),
    COLUMNS,
    '感想',
    'text',
  )
  const same = withMaterialName(both, null, 'text')
  expect(same.materials?.map((item) => item.name)).toEqual(['text', 'text'])
  expect(withMaterialName(same, null, 'text1').materials?.map((item) => item.name)).toEqual([
    'text1',
    'text',
  ])
})

test('初めのレシピで削除している列は, 足すと削除から外れ, 外すと元の並びに戻る', () => {
  const several: Recipe = {
    ...RECIPE,
    steps: [
      { op: 'drop_columns', columns: ['path', '声の高さ', '揺れ'] },
      ...RECIPE.steps.slice(1),
    ],
  }
  const added = withColumn(several, COLUMNS, '声の高さ', 'number', several)
  expect(added.steps[0]).toEqual({ op: 'drop_columns', columns: ['path', '揺れ'] })
  expect(withColumn(added, COLUMNS, '声の高さ', null, several)).toEqual(several)

  // その列だけを削除する手順は, 手順ごと外れて, 同じ位置に戻る
  const only: Recipe = {
    ...RECIPE,
    steps: [
      { op: 'standardize', columns: 'auto' },
      { op: 'drop_columns', columns: ['揺れ'] },
    ],
  }
  const without = withColumn(only, COLUMNS, '揺れ', 'number', only)
  expect(without.steps.some((step) => step.op === 'drop_columns')).toBe(false)
  expect(withColumn(without, COLUMNS, '揺れ', null, only)).toEqual(only)
})

test('式で組み立てる問題では, 外した列を足し直すと, 初めのレシピの材料と手順に戻る', () => {
  const draft: Recipe = {
    ...RECIPE,
    target: null,
    task: 'none',
    steps: [
      { op: 'filter_rows', column: '揺れ', compare: 'notna' },
      { op: 'cast', columns: ['揺れ', '声の高さ'], to: 'float' },
    ],
    materials: [{ name: 'columns', kind: 'table', columns: ['揺れ', '声の高さ'] }],
  }
  expect(missingOf(draft, '揺れ')).toBe('drop')
  const bare = withColumn(draft, COLUMNS, '揺れ', null, draft, true)
  expect(bare.steps).toEqual([{ op: 'cast', columns: ['声の高さ'], to: 'float' }])
  const again = withColumn(bare, COLUMNS, '揺れ', 'number', draft, true)
  // 値の単位を変える手順 (標準化) も, 式が知らない列も足さない
  expect(again.steps).toEqual([
    { op: 'cast', columns: ['声の高さ'], to: 'float' },
    { op: 'filter_rows', column: '揺れ', compare: 'notna' },
    { op: 'cast', columns: ['揺れ'], to: 'float' },
  ])
  expect(again.materials).toEqual(draft.materials)

  // 一部だけ大きな値のある列でも, 対数にすると式の値が変わるので, 型の変換だけ
  const skewed = { code: 'skewed', columns: ['声の高さ'] } as unknown as Finding
  expect(columnSteps({ ...PITCH, findings: [skewed] }, 'number', true)).toEqual([PITCH.cast])
  expect(columnSteps(DAY, 'number', true).some((step) => step.op === 'standardize')).toBe(false)

  const filled = withColumnChoice(draft, SHAKE, { missing: 'median' }, true)
  expect(filled.steps).toContainEqual({ op: 'impute', columns: ['揺れ'], strategy: 'median' })
  expect(filled.steps.some((step) => step.op === 'standardize')).toBe(false)
})

test('表の列の分析を取りにいくのは, 表を一緒に置いた画像と音声だけ', () => {
  const withTable = { summary: { source: { metadata: { columns: ['声の高さ', '話し方'] } } } }
  const answerOnly = { summary: { source: { metadata: { columns: ['話し方'] } } } }
  const cases: [string, unknown, string | null, boolean][] = [
    ['audio', withTable, '話し方', true],
    ['image', withTable, null, true],
    ['table', withTable, '話し方', false],
    ['pointcloud', withTable, '話し方', false],
    // 正解だけの表では, 選べる列が無い
    ['audio', answerOnly, '話し方', false],
    ['audio', answerOnly, null, true],
    ['audio', { summary: { source: { metadata: null } } }, null, false],
    ['audio', { summary: {} }, null, false],
  ]
  for (const [kind, profile, target, expected] of cases) {
    expect(hasBeside(kind, profile as Profile, target)).toBe(expected)
  }
})
