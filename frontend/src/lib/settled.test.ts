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
    split: null,
    steps: null,
    items: null,
  })
  expect(splitUnsettled(withSplit({ method: 'stratified' }), null)).toBeNull()
})

test('グループで分けるのにグループの列が無ければ済まない', () => {
  expect(splitUnsettled(withSplit({ method: 'group' }), null)).not.toBeNull()
  expect(splitUnsettled(withSplit({ method: 'stratified_group' }), null)).not.toBeNull()
  expect(splitUnsettled(withSplit({ method: 'group', column: 'user' }), null)).toBeNull()
  expect(splitUnsettled(withSplit({ method: 'given' }), null)).toContain(
    'train、valid、test と書いた列',
  )
  expect(splitUnsettled(withSplit({ method: 'given', column: 'part' }), null)).toBeNull()
})

test('時刻で分けるのに時刻の列が無ければ済まない (時系列として読んでいれば済む)', () => {
  expect(splitUnsettled(withSplit({ method: 'time' }), null)).not.toBeNull()
  expect(splitUnsettled(withSplit({ method: 'time' }), 'date')).toBeNull()
  expect(splitUnsettled(withSplit({ method: 'time', time: 'date' }), null)).toBeNull()
  expect(
    splitUnsettled(withSplit({ method: 'group_time', column: 'user', time: 'date' }), null),
  ).toBeNull()
})

test('タスクと合わない分割は済まない', () => {
  expect(
    splitUnsettled(withSplit({ method: 'stratified' }, { task: 'anomaly' }), null),
  ).not.toBeNull()
  expect(
    splitUnsettled(withSplit({ method: 'random' }, { task: 'uplift', treatment: 't' }), null),
  ).not.toBeNull()
  expect(
    splitUnsettled(
      withSplit({ method: 'stratified_group', column: 'user' }, { task: 'regression' }),
      null,
    ),
  ).not.toBeNull()
})

test('タスクに要る列が無ければ済まない', () => {
  const uplift = withSplit({ method: 'stratified' }, { task: 'uplift' })
  expect(splitUnsettled(uplift, null)).not.toBeNull()
  expect(splitUnsettled({ ...uplift, treatment: 'coupon' }, null)).toBeNull()
  const price = withSplit({ method: 'stratified' }, { task: 'price' })
  expect(splitUnsettled(price, null)).not.toBeNull()
  expect(splitUnsettled({ ...price, price: 'yen' }, null)).toBeNull()
  const demand = withSplit({ method: 'time' }, { task: 'demand', product: 'item' })
  expect(splitUnsettled(demand, null)).not.toBeNull()
  expect(splitUnsettled({ ...demand, date: 'day' }, null)).toBeNull()
})

test('列の型から作った手順でも学習できる形にならなければ, 手順は済まない', () => {
  expect(unsettledParts({ recipe: BASE, ...args, autoStuck: true }).steps).not.toBeNull()
})

test('価格の最適化で ML-EDA が止める手順があれば, 手順は済まない', () => {
  const recipe: Recipe = {
    ...withSplit({ method: 'stratified' }, { task: 'price', price: 'yen' }),
    steps: [{ op: 'onehot', columns: ['yen'] }],
  }
  expect(unsettledParts({ recipe, ...args }).steps).not.toBeNull()
})

test('1 件ごとの前処理は, 分析から作れないときだけ済まない', () => {
  expect(unsettledParts({ recipe: BASE, ...args, media: true, autoItems: 0 }).items).not.toBeNull()
  expect(unsettledParts({ recipe: BASE, ...args, media: true, autoItems: 2 }).items).toBeNull()
  expect(
    unsettledParts({
      recipe: { ...BASE, item_steps: [{ op: 'resize' }] },
      ...args,
      media: true,
      autoItems: 0,
    }).items,
  ).toBeNull()
  expect(unsettledParts({ recipe: BASE, ...args }).items).toBeNull()
})

test('済まない理由ごとに, 何を決めるかの文を返す', () => {
  expect(splitUnsettled(withSplit({ method: 'group' }), null)).toBe(
    'グループごとに分けるので、同じグループの行が学習用と検証用に分かれないよう、グループの列を選んでください。',
  )
  expect(splitUnsettled(withSplit({ method: 'time' }), null)).toBe(
    '時刻の順に分けるので、日付か日時の列を選んでください。',
  )
  expect(splitUnsettled(withSplit({ method: 'time' }, { task: 'anomaly' }), 'date')).toBe(
    'このタスクでは、この分け方は使えません。分割の下の説明を見て、分け方を選び直してください。',
  )
  expect(splitUnsettled(withSplit({ method: 'stratified' }, { task: 'uplift' }), null)).toBe(
    '処置を受けた行と受けていない行を比べるので、処置の列を選んでください。',
  )
  expect(splitUnsettled(withSplit({ method: 'stratified' }, { task: 'price' }), null)).toBe(
    '値段ごとの売れ行きを学ぶので、値段の列を選んでください。',
  )
  expect(splitUnsettled(withSplit({ method: 'time' }, { task: 'demand' }), null)).toBe(
    '商品ごとに日付の順で予測するので、商品の id の列と日付の列を選んでください。',
  )
  expect(unsettledParts({ recipe: BASE, ...args, autoStuck: true }).steps).toBe(
    '列の型から作った手順では、数値でない列または欠損が残ります。手順を直してください。',
  )
  expect(unsettledParts({ recipe: BASE, ...args, media: true }).items).toBe(
    '分析から 1 件ごとの前処理を作れませんでした。「追加する 1 件ごとの前処理を選ぶ」から手で足してください。',
  )
})

test('正解の手順を組めるのに無ければ, 1 件ごとの前処理の欄は済まない', () => {
  const recipe: Recipe = { ...BASE, item_steps: [{ op: 'resample' }] }
  expect(
    unsettledParts({ recipe, ...args, media: true, autoItems: 2, targetMissing: 'text' }).items,
  ).toBe(
    '正解の文を番号の並びにする手順がありません。「正解の文の手順」で、学習済みのモデルの tokenizer を選んでください。',
  )
  expect(
    unsettledParts({ recipe, ...args, media: true, autoItems: 2, targetMissing: 'segments' }).items,
  ).toBe(
    '区間を刻みごとのクラスにする手順がありません。「区間の正解の手順」で手順を足してください。',
  )
  expect(
    unsettledParts({ recipe, ...args, media: true, autoItems: 2, targetMissing: 'audio' }).items,
  ).toBe('正解の音声を入力にそろえる手順がありません。「正解の音声の手順」で手順を足してください。')
  expect(unsettledParts({ recipe, ...args, media: true, autoItems: 2 }).items).toBeNull()
})
