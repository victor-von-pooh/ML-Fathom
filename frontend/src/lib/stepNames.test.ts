import { expect, test } from 'vitest'

import { loaderName, optionName, paramName, stepName, stepSummary } from './stepNames'

test('手順は日本語の名前にし, 表に無い手順は op のまま出す', () => {
  expect(stepName('one_hot')).toBe('ワンホットエンコード')
  expect(stepName('drop_columns')).toBe('列の削除')
  expect(stepName('my_step')).toBe('my_step')
  // Object の持つ名前を手順の名前と取り違えない
  expect(stepName('toString')).toBe('toString')
})

test('中身の 1 行は列を先に, 他の引数を括弧に入れ, 当てはめた値を出さない', () => {
  expect(stepSummary({ op: 'one_hot', columns: ['plan', 'contract'], max_categories: 20 })).toBe(
    'plan, contract (カテゴリの上限 20)',
  )
  expect(stepSummary({ op: 'standardize', columns: 'auto', state: { mean: 1 } })).toBe(
    '型から選んだ列',
  )
  expect(stepSummary({ op: 'filter_rows', column: 'age', compare: '>=', value: 18 })).toBe(
    'age (比べ方 >=, 比べる値 18)',
  )
  expect(stepSummary({ op: 'resize', width: 20, height: 16 })).toBe('幅 20, 高さ 16')
  expect(stepSummary({ op: 'normalize' })).toBe('')
  expect(stepSummary({ op: 'drop_missing' })).toBe('全ての列')
  expect(stepSummary({ op: 'drop_duplicates', columns: ['id'] })).toBe('id')
})

test('引数, 読み込み, 読み込みの設定は日本語の名前にし, 表に無いものはキーのまま出す', () => {
  expect(paramName('lags')).toBe('ラグ幅')
  expect(paramName('my_param')).toBe('my_param')
  expect(paramName('toString')).toBe('toString')
  expect(loaderName('pointcloud')).toBe('点群のファイル')
  expect(loaderName('my_loader')).toBe('my_loader')
  // 同じキーでも, 読み込みの設定の columns は列の名前
  expect(optionName('columns')).toBe('列の名前')
  expect(paramName('columns')).toBe('列')
  expect(optionName('follow_links')).toBe('外を指すリンクの先も読む')
})
