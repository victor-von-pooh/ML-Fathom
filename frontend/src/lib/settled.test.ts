import { expect, test } from 'vitest'

import type { Recipe } from '../api/types'
import { splitUnsettled, unsettledParts } from './settled'

/** 既定のまま済む分類のレシピ */
const BASE: Recipe = {
  format_version: 1,
  target: 'y',
  task: 'classification',
  steps: [],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
}

/** 判定の既定の引数 (手順も 1 件ごとの前処理も既定で済む) */
const args = {
  timeRole: null,
  fits: () => false,
  autoStuck: false,
  media: false,
  autoItems: 0,
}

const withSplit = (split: Partial<Recipe['split']>, rest: Partial<Recipe> = {}): Recipe => ({
  ...BASE,
  ...rest,
  split: { ...BASE.split, ...split },
})

test('無作為と層別の分割は既定で済む', () => {
  expect(unsettledParts({ recipe: BASE, ...args })).toEqual({
    split: false,
    steps: false,
    items: false,
  })
  expect(splitUnsettled(withSplit({ method: 'stratified' }), null)).toBe(false)
})

test('グループで分けるのにグループの列が無ければ済まない', () => {
  expect(splitUnsettled(withSplit({ method: 'group' }), null)).toBe(true)
  expect(splitUnsettled(withSplit({ method: 'stratified_group' }), null)).toBe(true)
  expect(splitUnsettled(withSplit({ method: 'group', column: 'user' }), null)).toBe(false)
})

test('時刻で分けるのに時刻の列が無ければ済まない (時系列として読んでいれば済む)', () => {
  expect(splitUnsettled(withSplit({ method: 'time' }), null)).toBe(true)
  expect(splitUnsettled(withSplit({ method: 'time' }), 'date')).toBe(false)
  expect(splitUnsettled(withSplit({ method: 'time', time: 'date' }), null)).toBe(false)
  expect(
    splitUnsettled(withSplit({ method: 'group_time', column: 'user', time: 'date' }), null),
  ).toBe(false)
})

test('タスクと合わない分割は済まない', () => {
  expect(splitUnsettled(withSplit({ method: 'stratified' }, { task: 'anomaly' }), null)).toBe(true)
  expect(
    splitUnsettled(withSplit({ method: 'random' }, { task: 'uplift', treatment: 't' }), null),
  ).toBe(true)
  expect(
    splitUnsettled(
      withSplit({ method: 'stratified_group', column: 'user' }, { task: 'regression' }),
      null,
    ),
  ).toBe(true)
})

test('タスクに要る列が無ければ済まない', () => {
  const uplift = withSplit({ method: 'stratified' }, { task: 'uplift' })
  expect(splitUnsettled(uplift, null)).toBe(true)
  expect(splitUnsettled({ ...uplift, treatment: 'coupon' }, null)).toBe(false)
  const price = withSplit({ method: 'stratified' }, { task: 'price' })
  expect(splitUnsettled(price, null)).toBe(true)
  expect(splitUnsettled({ ...price, price: 'yen' }, null)).toBe(false)
  const demand = withSplit({ method: 'time' }, { task: 'demand', product: 'item' })
  expect(splitUnsettled(demand, null)).toBe(true)
  expect(splitUnsettled({ ...demand, date: 'day' }, null)).toBe(false)
})

test('列の型から作った手順でも学習できる形にならなければ, 手順は済まない', () => {
  expect(unsettledParts({ recipe: BASE, ...args, autoStuck: true }).steps).toBe(true)
})

test('価格の最適化で ML-EDA が止める手順があれば, 手順は済まない', () => {
  const recipe: Recipe = {
    ...withSplit({ method: 'stratified' }, { task: 'price', price: 'yen' }),
    steps: [{ op: 'onehot', columns: ['yen'] }],
  }
  expect(unsettledParts({ recipe, ...args }).steps).toBe(true)
})

test('1 件ごとの前処理は, 分析から作れないときだけ済まない', () => {
  expect(unsettledParts({ recipe: BASE, ...args, media: true, autoItems: 0 }).items).toBe(true)
  expect(unsettledParts({ recipe: BASE, ...args, media: true, autoItems: 2 }).items).toBe(false)
  expect(
    unsettledParts({
      recipe: { ...BASE, item_steps: [{ op: 'resize' }] },
      ...args,
      media: true,
      autoItems: 0,
    }).items,
  ).toBe(false)
  expect(unsettledParts({ recipe: BASE, ...args }).items).toBe(false)
})
