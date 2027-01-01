// 画像や音声と一緒に置いた表の列の, 今の扱いと, 学習に使える数にする手順
import { expect, test } from 'vitest'

import type { BesideColumn, ColumnInfo, Finding, Profile, Recipe } from '../api/types'
import { column, DAY, PITCH, RECIPE, ROOM, SHAKE } from '../test/beside'
import { canLog, columnSteps, hasBeside, lostColumns, marksMissing } from './beside'
import { autoRecipe } from './suggest'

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

test('0 より小さい値のある列では, 対数を選べない', () => {
  expect(canLog(PITCH)).toBe(true)
  expect(canLog(column('差', { min: -0.1 }))).toBe(false)
  expect(canLog(column('空', { min: undefined }))).toBe(false)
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

test('手順が作る列の名前は, 表に元からある列の名前と重ねない', () => {
  // 欠けていたことを表す列を作ると, 元からある「揺れ_missing」の値が消える
  const names = ['揺れ', '揺れ_missing', '録音日', '録音日_day']
  const shake = columnSteps(SHAKE, 'number', { names })
  expect(shake).toContainEqual({ op: 'impute', columns: ['揺れ'], strategy: 'median' })
  expect(marksMissing({ ...RECIPE, steps: shake }, '揺れ')).toBe(false)
  expect(marksMissing({ ...RECIPE, steps: columnSteps(SHAKE, 'number') }, '揺れ')).toBe(true)

  const parts = ['year', 'month', 'weekday', 'hour']
  expect(columnSteps(DAY, 'number', { names }).slice(-2)).toEqual([
    { op: 'datetime_parts', columns: ['録音日'], parts },
    { op: 'standardize', columns: parts.map((part) => `録音日_${part}`) },
  ])
})

test('式で組み立てる問題では, 値の単位を変える手順も, 式が知らない列も作らない', () => {
  // 一部だけ大きな値のある列でも, 対数にすると式の値が変わる
  const skewed = { code: 'skewed', columns: ['声の高さ'] } as unknown as Finding
  const options = { plain: true }
  expect(columnSteps({ ...PITCH, findings: [skewed] }, 'number', options)).toEqual([PITCH.cast])
  expect(columnSteps(DAY, 'number', options).some((step) => step.op === 'standardize')).toBe(false)
  expect(columnSteps(SHAKE, 'number', options)).toEqual([
    SHAKE.cast,
    { op: 'impute', columns: ['揺れ'], strategy: 'median' },
  ])
})

test('表から無くなった列は, 入力データに足した表と文の列だけから見つける', () => {
  const profile = { columns: { 声の高さ: {}, 話し方: {} } } as unknown as Profile
  const recipe: Recipe = {
    ...RECIPE,
    materials: [
      { name: 'columns', kind: 'table', columns: ['声の高さ', '揺れ'] },
      { name: 'text', kind: 'text', column: '感想' },
      { name: 'clean', kind: 'audio', column: 'clean' },
    ],
  }
  expect(lostColumns('audio', profile, recipe)).toEqual(['揺れ', '感想'])
  expect(lostColumns('audio', profile, RECIPE)).toEqual([])
  // 表のデータと, ロボットの実演の入力データは, 一緒に置いた表の列ではない
  expect(lostColumns('table', profile, recipe)).toEqual([])
  expect(lostColumns('image', { ...profile, demonstrations: {} } as Profile, recipe)).toEqual([])
})
