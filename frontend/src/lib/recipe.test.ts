import { expect, test } from 'vitest'

import type { AnomalySummary, ColumnInfo, ItemStepInfo, Recipe } from '../api/types'
import {
  changedItems,
  anomalyOf,
  anomalyTotals,
  canKeepUnlabeled,
  demandBlockedColumns,
  demandOf,
  demandStepErrors,
  demandSteps,
  fitDemand,
  fitPrice,
  fitTreatment,
  looksLikeDatetime,
  fitUnlabeled,
  itemLimitErrors,
  splitLabel,
  untargetedDraft,
  withSplit,
  postTreatmentColumns,
  priceBlockedColumns,
  priceOf,
  priceStepErrors,
  rowIdColumns,
  upliftOf,
  graphSnippet,
  materialsSnippet,
  usageSnippet,
  withDemandPeriod,
  withItemStep,
  withDemandRole,
  withOutcome,
  withPriceRole,
  withRowId,
  withTask,
  withTreatment,
  withUnlabeled,
} from './recipe'

const recipe: Recipe = {
  format_version: 1,
  target: 'y',
  task: 'classification',
  steps: [],
  split: { method: 'stratified', valid: 0.2, column: 'member' },
}

const column = (missing: number): ColumnInfo =>
  ({
    type: 'categorical',
    dtype: 'object',
    count: 10,
    missing,
    missing_ratio: 0,
    unique: 2,
  }) as ColumnInfo

test('残すを選ぶと split.unlabeled を keep にし, 削除するで項目を消す', () => {
  const kept = withUnlabeled(recipe, 'keep')
  expect(kept.split).toEqual({ ...recipe.split, unlabeled: 'keep' })
  // 元のレシピは変えない
  expect(recipe.split.unlabeled).toBeUndefined()
  // 落とすに戻すと元のレシピと同じ (編集中の目印が消える)
  expect(withUnlabeled(kept, 'drop')).toEqual(recipe)
  // 保存したレシピに書いた drop も, 落とすを選び直すと消える (既定と同じ)
  const dropped: Recipe = { ...recipe, split: { ...recipe.split, unlabeled: 'drop' } }
  expect(withUnlabeled(dropped, 'drop').split.unlabeled).toBeUndefined()
})

test('目的変数が無いと split.unlabeled を消し, あればそのまま', () => {
  const kept = withUnlabeled(recipe, 'keep')
  expect(fitUnlabeled(kept, 'y')).toBe(kept)
  expect(fitUnlabeled(kept, null).split).toEqual(recipe.split)
  expect(fitUnlabeled(recipe, null)).toBe(recipe)
})

test('目的変数が欠けた行の無いデータでは, 残すを選べない (選んでいれば戻せる)', () => {
  expect(canKeepUnlabeled(recipe, column(3), false)).toBe(true)
  expect(canKeepUnlabeled(recipe, column(0), false)).toBe(false)
  // 間引いて分析した場合と, 列の分析が無い場合は分からないので選べる
  expect(canKeepUnlabeled(recipe, column(0), true)).toBe(true)
  expect(canKeepUnlabeled(recipe, undefined, false)).toBe(true)
  expect(canKeepUnlabeled(withUnlabeled(recipe, 'keep'), column(0), false)).toBe(true)
  expect(canKeepUnlabeled({ ...recipe, target: null }, column(3), false)).toBe(false)
})

test('分割の名前は unlabeled にだけ正解なしと添える', () => {
  expect(splitLabel('train')).toBe('train')
  expect(splitLabel('unlabeled')).toBe('unlabeled (正解なし)')
})

test('目的変数を外すと, 編集中か保存したレシピから split.unlabeled を消した下書きにする', () => {
  const kept = withUnlabeled(recipe, 'keep')
  // 編集中のレシピがあればそれから (他の編集は残す)
  const edited: Recipe = { ...kept, steps: [{ op: 'standardize', columns: 'auto' }] }
  expect(untargetedDraft(edited, kept)).toEqual({ ...edited, split: recipe.split })
  // 編集中のものが無ければ保存したものから (保存するまで編集中の目印が出る)
  expect(untargetedDraft(null, kept)).toEqual(recipe)
  // 書いた drop も消す. 指定が無ければ変えない
  const dropped: Recipe = { ...recipe, split: { ...recipe.split, unlabeled: 'drop' } }
  expect(untargetedDraft(null, dropped)).toEqual(recipe)
  expect(untargetedDraft(null, recipe)).toBeNull()
  expect(untargetedDraft(recipe, kept)).toBeNull()
  expect(untargetedDraft(null, null)).toBeNull()
})

test('保存したレシピの分割が替わっても, 使う人が編集中に選んだ分割は替えない', () => {
  const before = { method: 'random', valid: 0.2, test: 0, seed: 0 }
  const after = { method: 'group', column: 'file', valid: 0.2, test: 0, seed: 0 }
  const edited: Recipe = { ...recipe, split: { ...before, valid: 0.4, unlabeled: 'keep' } }
  expect(withSplit(edited, before, after).split).toEqual({
    method: 'group',
    column: 'file',
    valid: 0.4,
    test: 0,
    seed: 0,
    unlabeled: 'keep',
  })
  const chosen: Recipe = { ...recipe, split: { ...after, column: 'speaker' } }
  expect(withSplit(chosen, before, after)).toBe(chosen)
  // 区間に分けなくなったときも, 選んだ列でまとめる分割は残す
  expect(withSplit(chosen, after, before)).toBe(chosen)
})

test('使い方の例は, ある分割だけを読む', () => {
  const full = usageSnippet('/d', { train: {}, valid: {}, unlabeled: {} }, false)
  expect(full).toContain('dataset.tensors("valid")')
  expect(full).toContain('dataset.tensors("unlabeled")')
  expect(full).toContain('len(dataset.features)')
  // 検証用の無い (割合 0 か分けない) データセットでは valid を読まない
  const only = usageSnippet('/d', { train: {} }, true)
  expect(only).not.toContain('"valid"')
  expect(only).not.toContain('unlabeled')
  expect(only).toContain('["shape"][1:]')
  expect(only.split('\n')[3]).toBe('dataset = load_dataset("/d")')
})

test('入力データが 2 つ以上のデータセットは, 入力の組をほどいて読む例にする', () => {
  const snippet = materialsSnippet('/d', { train: {}, valid: {} }, ['x', 'sharp'], false)
  expect(snippet).toContain('inputs, *answers = dataset.tensors("train")')
  expect(snippet).toContain('valid_loader = DataLoader(TensorDataset(*inputs, *answers)')
  expect(snippet).toContain('# 1 回ごとに届く値の順: x, sharp')
  expect(snippet).not.toContain('目的の値')
  const answered = materialsSnippet('/d', { train: {} }, ['x', 'depth'], true)
  expect(answered).toContain('# 1 回ごとに届く値の順: x, depth, 目的の値')
  expect(answered).not.toContain('valid')
})

test('日時の型の列と, よく出る値が全て日付の文字の列を日時に見える列とする', () => {
  const info = (fields: Partial<ColumnInfo>): ColumnInfo =>
    ({
      type: 'categorical',
      dtype: 'object',
      count: 1,
      missing: 0,
      missing_ratio: 0,
      unique: 1,
      ...fields,
    }) as ColumnInfo
  expect(looksLikeDatetime(info({ type: 'datetime' }))).toBe(true)
  const dates = [
    { value: '2025-01-01', count: 4 },
    { value: '2025/1/2 12:30', count: 4 },
  ]
  expect(looksLikeDatetime(info({ top: dates }))).toBe(true)
  expect(looksLikeDatetime(info({ top: [...dates, { value: 'east', count: 1 }] }))).toBe(false)
  expect(looksLikeDatetime(info({ top: [] }))).toBe(false)
  expect(looksLikeDatetime(info({ type: 'numeric' }))).toBe(false)
})

test('1 件ごとの前処理の引数が上限を超えた値だけに, 手順の番号と上限を添えた理由を出す', () => {
  const info = (op: string, limits: Record<string, number>): ItemStepInfo => ({
    op,
    kind: 'audio',
    params: {},
    description: '',
    fits: false,
    limits,
  })
  const infos = [info('resample', { rate: 192000 }), info('fix_length', { seconds: 600 })]
  // 上限ちょうど, 数でない値, 上限の無い手順と知らない手順は通す
  expect(
    itemLimitErrors(
      [
        { op: 'resample', rate: 192000 },
        { op: 'fix_length', seconds: 'long' },
        { op: 'mix_channels', channels: 99 },
      ],
      infos,
    ),
  ).toEqual([])
  expect(
    itemLimitErrors(
      [
        { op: 'fix_length', seconds: 10 },
        { op: 'resample', rate: 200000 },
        { op: 'fix_length', seconds: 601 },
      ],
      infos,
    ),
  ).toEqual([
    '1 件ごとの前処理の手順 2 (リサンプリング) の標本化の周波数は 192000 以下にしてください。',
    '1 件ごとの前処理の手順 3 (長さの統一) の長さの秒数は 600 以下にしてください。',
  ])
  // 平均の縮め方は, 元の数にする手順が前にあるときだけ
  const mean = { op: 'resize', width: 8, height: 8, method: 'mean' }
  expect(itemLimitErrors([{ op: 'raw_values' }, mean], infos)).toEqual([])
  expect(itemLimitErrors([mean, { op: 'raw_values' }], infos)).toEqual([
    '1 件ごとの前処理の手順 1 (画像のリサイズ) の元の数の縮め方を選び直してください。「測れた画素だけを平均する」は、この手順より前に「元の数のまま使う」を置くと選べます。',
  ])
})

test('異常の検知でなくなると, 行の id の列と正常と見なすを消す', () => {
  const anomaly: Recipe = {
    ...recipe,
    task: 'anomaly',
    id: 'reading_id',
    split: { method: 'random', valid: 0.2, unlabeled: 'normal' },
  }
  expect(withTask(anomaly, 'anomaly')).toEqual(anomaly)
  const changed = withTask(anomaly, 'classification')
  expect(changed.id).toBeUndefined()
  expect(changed.split).toEqual({ method: 'random', valid: 0.2 })
  // 残すは他のタスクでも使えるので残す
  const kept = withTask(withUnlabeled(anomaly, 'keep'), 'regression')
  expect(kept.split.unlabeled).toBe('keep')
  // 元のレシピは変えない
  expect(anomaly.id).toBe('reading_id')
})

test('行の id の列は空なら項目を消し, 正常と見なすも選んだままにできる', () => {
  const anomaly: Recipe = { ...recipe, task: 'anomaly' }
  expect(withRowId(anomaly, 'reading_id').id).toBe('reading_id')
  expect('id' in withRowId({ ...anomaly, id: 'reading_id' }, '')).toBe(false)
  const normal = withUnlabeled(anomaly, 'normal')
  expect(normal.split.unlabeled).toBe('normal')
  expect(canKeepUnlabeled(normal, column(0), false)).toBe(true)
  expect(withUnlabeled(normal, 'drop').split.unlabeled).toBeUndefined()
})

test('異常の検知の行の数を合わせ, 正解なしの行を除いて異常の割合を求める', () => {
  const summary: AnomalySummary = {
    id: 'row_id',
    labeled: true,
    unlabeled: 'keep',
    rows: {
      train: { normal: 50, presumed: 0, anomaly: 0, unlabeled: 0 },
      valid: { normal: 10, presumed: 0, anomaly: 4, unlabeled: 0 },
      unlabeled: { normal: 0, presumed: 0, anomaly: 0, unlabeled: 30 },
    },
  }
  expect(anomalyTotals(summary)).toEqual({
    labeled: 64,
    normal: 60,
    presumed: 0,
    anomaly: 4,
    unlabeled: 30,
    ratio: 4 / 64,
  })
  expect(anomalyTotals({ ...summary, rows: {} }).ratio).toBeNull()
  expect(anomalyOf({ anomaly: summary })).toBe(summary)
  expect(anomalyOf({ anomaly: null })).toBeNull()
  expect(anomalyOf({})).toBeNull()
})

test('異常の検知の使い方の例は, 学習用が正常の行だけであることを添える', () => {
  const snippet = usageSnippet('/d', { train: {}, valid: {} }, false, true)
  expect(snippet).toContain('train は正常の行だけ')
  expect(snippet).toContain('dataset.info["anomaly"]["rows"]')
  expect(snippet).not.toContain('クラスの数')
})

test('行の id の列の候補は, 目的変数でなく欠けも同じ値も無い列だけ', () => {
  const info = (count: number, missing: number, unique: number): ColumnInfo =>
    ({ ...column(missing), count, unique }) as ColumnInfo
  const columns = {
    reading_id: info(10, 0, 10),
    temp: info(10, 0, 7),
    note: info(9, 1, 9),
    label: info(10, 0, 10),
  }
  expect(rowIdColumns(columns, 'label')).toEqual(['reading_id'])
  expect(rowIdColumns(columns, null)).toEqual(['reading_id', 'label'])
})

test('効果を見積もるでなくなると, 処置の列と結果の種類を消し, 異常の検知なら行の id を残す', () => {
  const uplift: Recipe = {
    ...recipe,
    task: 'uplift',
    treatment: 'coupon',
    outcome: 'binary',
    id: 'customer_id',
  }
  expect(withTask(uplift, 'uplift')).toEqual(uplift)
  const plain = withTask(uplift, 'classification')
  expect(plain.treatment).toBeUndefined()
  expect(plain.outcome).toBeUndefined()
  expect(plain.id).toBeUndefined()
  const anomaly = withTask(uplift, 'anomaly')
  expect(anomaly.treatment).toBeUndefined()
  expect(anomaly.id).toBe('customer_id')
  // 異常の検知から変えると正常と見なすを消す
  const normal = withTask(
    { ...recipe, task: 'anomaly', split: { method: 'random', unlabeled: 'normal' } },
    'uplift',
  )
  expect(normal.split.unlabeled).toBeUndefined()
  expect(uplift.treatment).toBe('coupon')
})

test('処置の列は行の id の列か目的変数と同じになると消す', () => {
  const uplift: Recipe = { ...recipe, task: 'uplift', treatment: 'coupon' }
  expect(withRowId(uplift, 'coupon').treatment).toBeUndefined()
  expect(withRowId(uplift, 'customer_id').treatment).toBe('coupon')
  expect(fitTreatment(uplift, 'coupon').treatment).toBeUndefined()
  expect(fitTreatment(uplift, 'y')).toBe(uplift)
  expect('treatment' in withTreatment(uplift, '')).toBe(false)
  expect(withOutcome(uplift, 'amount').outcome).toBe('amount')
  expect('outcome' in withOutcome({ ...uplift, outcome: 'binary' }, '')).toBe(false)
})

test('処置の後に決まる列のうち, まだ落としていない列だけを返す', () => {
  const findings = [
    { code: 'post_treatment', columns: ['used'] },
    { code: 'post_treatment', columns: ['redeemed'] },
    { code: 'small_group', columns: [] },
  ]
  expect(postTreatmentColumns(findings, [])).toEqual(['used', 'redeemed'])
  expect(postTreatmentColumns(findings, [{ op: 'drop_columns', columns: ['used'] }])).toEqual([
    'redeemed',
  ])
})

test('「効果を見積もる」の説明と使い方の例', () => {
  const summary = {
    id: 'row_id',
    treatment: 'coupon',
    outcome: 'binary' as const,
    unlabeled: 'drop' as const,
    splits: {},
  }
  expect(upliftOf({ uplift: summary })).toBe(summary)
  expect(upliftOf({ uplift: null })).toBeNull()
  expect(upliftOf({})).toBeNull()
  const snippet = usageSnippet('/d', { train: {}, valid: {} }, false, false, true)
  expect(snippet).toContain('dataset.treatment("train")')
  expect(snippet).toContain('dataset.info["uplift"]["splits"]')
  expect(snippet).not.toContain('クラスの数')
})

test('価格の最適化でなくなると, 値段, 原価, 商品の id の列を消し, 効果を見積もるなら行の id を残す', () => {
  const price: Recipe = {
    ...recipe,
    task: 'price',
    price: 'price',
    cost: 'unit_cost',
    product: 'product_id',
    id: 'record_id',
  }
  expect(withTask(price, 'price')).toEqual(price)
  const plain = withTask(price, 'regression')
  expect(plain.price).toBeUndefined()
  expect(plain.cost).toBeUndefined()
  expect(plain.product).toBeUndefined()
  expect(plain.id).toBeUndefined()
  const uplift = withTask(price, 'uplift')
  expect(uplift.price).toBeUndefined()
  expect(uplift.id).toBe('record_id')
})

test('価格の最適化の列は互いに違う列にし, 目的変数と同じなら消す', () => {
  const price: Recipe = { ...recipe, task: 'price', price: 'price', id: 'record_id' }
  // 原価の列を値段の列と同じにすると値段の列を消す
  const cost = withPriceRole(price, 'cost', 'price')
  expect(cost.cost).toBe('price')
  expect(cost.price).toBeUndefined()
  // 行の id の列と同じにすると行の id の列を消す
  expect(withPriceRole(price, 'product', 'record_id').id).toBeUndefined()
  expect(withRowId({ ...price, product: 'p' }, 'p').product).toBeUndefined()
  expect('price' in withPriceRole(price, 'price', '')).toBe(false)
  expect(fitPrice(price, 'price').price).toBeUndefined()
  expect(fitPrice(price, 'units')).toBe(price)
})

test('値段の列は値段の手順だけ, 原価と商品の id の列は削除する手順だけで書ける', () => {
  const price: Recipe = {
    ...recipe,
    task: 'price',
    price: 'price',
    cost: 'unit_cost',
    product: 'product_id',
    steps: [
      { op: 'impute', columns: ['price', 'age'] },
      { op: 'log', columns: ['price'] },
      { op: 'drop_columns', columns: ['unit_cost'] },
      { op: 'one_hot', columns: ['product_id'] },
      { op: 'drop_missing', columns: ['price'] },
    ],
  }
  expect(priceBlockedColumns(price, 'log')).toEqual(['unit_cost', 'product_id'])
  expect(priceBlockedColumns(price, 'drop_columns')).toEqual(['price'])
  expect(priceBlockedColumns(price, 'drop_missing')).toEqual([])
  expect(priceBlockedColumns({ ...price, task: 'regression' }, 'impute')).toEqual([])
  const errors = priceStepErrors(price)
  expect(errors).toHaveLength(2)
  expect(errors[0]).toContain('手順 1 (欠損の補完) は値段の列 price を変えられません')
  expect(errors[1]).toContain('手順 4 (ワンホットエンコード) には product_id を書けません')
})

test('価格の最適化の説明と使い方の例', () => {
  const summary = {
    id: 'row_id',
    price: 'price',
    raw: 'price_raw',
    cost: null,
    product: null,
    unlabeled: 'drop' as const,
    steps: [],
    splits: {},
  }
  expect(priceOf({ price: summary })).toBe(summary)
  expect(priceOf({ price: null })).toBeNull()
  expect(priceOf({})).toBeNull()
  const snippet = usageSnippet('/d', { train: {}, valid: {} }, false, false, false, true)
  expect(snippet).toContain('dataset.price_inputs("valid"')
  expect(snippet).toContain('dataset.cost("train")')
  expect(snippet).toContain('dataset.info["price"]["splits"]')
  expect(snippet).not.toContain('クラスの数')
})

test('需要の予測と発注でなくなると日付, 在庫の数, 期間を消し, 価格の最適化なら商品の id を残す', () => {
  const demand: Recipe = {
    ...recipe,
    task: 'demand',
    product: 'product_id',
    date: 'date',
    stock: 'stock',
    horizon: 14,
    interval: 7,
    id: 'record_id',
  }
  expect(withTask(demand, 'demand')).toEqual(demand)
  const plain = withTask(demand, 'regression')
  for (const key of ['product', 'date', 'stock', 'horizon', 'interval', 'id'] as const)
    expect(plain[key]).toBeUndefined()
  const price = withTask(demand, 'price')
  expect(price.product).toBe('product_id')
  expect(price.date).toBeUndefined()
  expect(price.id).toBe('record_id')
  // 価格の最適化から変えると, 値段と原価の列を消して商品の id を残す
  const back = withTask({ ...price, price: 'price', cost: 'cost' }, 'demand')
  expect(back.price).toBeUndefined()
  expect(back.cost).toBeUndefined()
  expect(back.product).toBe('product_id')
})

test('需要の予測と発注の列は互いに違う列にし, 期間は 1 以上の整数だけ書く', () => {
  const demand: Recipe = { ...recipe, task: 'demand', product: 'p', date: 'd', id: 'r' }
  // 在庫の数の列を商品の id と同じにすると商品の id を消す
  const stock = withDemandRole(demand, 'stock', 'p')
  expect(stock.stock).toBe('p')
  expect(stock.product).toBeUndefined()
  expect(withDemandRole(demand, 'date', 'r').id).toBeUndefined()
  expect(withRowId(demand, 'd').date).toBeUndefined()
  expect('stock' in withDemandRole({ ...demand, stock: 's' }, 'stock', '')).toBe(false)
  expect(fitDemand(demand, 'd').date).toBeUndefined()
  expect(fitDemand(demand, 'units')).toBe(demand)
  expect(fitDemand({ ...demand, task: 'price' }, 'd')).toEqual({ ...demand, task: 'price' })
  expect(withDemandPeriod(demand, 'horizon', 14).horizon).toBe(14)
  for (const value of [null, 0, 2.5]) {
    expect('horizon' in withDemandPeriod({ ...demand, horizon: 7 }, 'horizon', value)).toBe(false)
  }
})

test('需要の予測と発注の手順の決まりと, 過去の販売数の手順', () => {
  const demand: Recipe = {
    ...recipe,
    task: 'demand',
    target: 'units',
    product: 'product_id',
    date: 'date',
    stock: 'stock',
    steps: [
      { op: 'standardize', columns: 'auto' },
      { op: 'lag', columns: ['units'], lags: [1, -1], by: 'product_id', time: 'day' },
      { op: 'clip', columns: ['stock', 'units'] },
      { op: 'drop_columns', columns: ['stock'] },
    ],
  }
  expect(demandBlockedColumns(demand, 'clip')).toEqual(['product_id', 'stock'])
  expect(demandBlockedColumns(demand, 'drop_columns')).toEqual([])
  expect(demandBlockedColumns(demand, 'drop_missing')).toEqual([])
  expect(demandBlockedColumns({ ...demand, task: 'regression' }, 'clip')).toEqual([])
  const errors = demandStepErrors(demand, (op) => op === 'standardize')
  expect(errors).toHaveLength(4)
  expect(errors[0]).toContain('手順 2 (ラグと移動平均) は値を学ぶ最初の手順 (手順 1) より前')
  expect(errors[1]).toContain('ラグ幅は 1 以上の整数')
  expect(errors[2]).toContain('時刻の列に日付の列 date')
  expect(errors[3]).toContain('手順 3 (外れ値の切り詰め) には stock を書けません')
  expect(demandStepErrors({ ...demand, task: 'price' }, () => true)).toEqual([])
  const made = demandSteps(demand)
  expect(made[0]).toMatchObject({ op: 'lag', by: ['product_id'], time: 'date', freq: '1D' })
  expect(demandStepErrors({ ...demand, steps: made }, () => false)).toEqual([])
  expect(demandSteps({ ...demand, date: undefined })).toEqual([])
})

test('需要の予測と発注の説明と使い方の例', () => {
  const summary = { splits: {}, horizon: 7 }
  expect(demandOf({ demand: summary })).toBe(summary)
  expect(demandOf({ demand: null })).toBeNull()
  expect(demandOf({})).toBeNull()
  const snippet = usageSnippet('/d', { train: {}, valid: {} }, false, false, false, false, true)
  expect(snippet).toContain('dataset.previous("valid")')
  expect(snippet).toContain('dataset.stock("valid")')
  expect(snippet).toContain('dataset.info["demand"]["splits"]')
  expect(snippet).not.toContain('クラスの数')
})

test('changedItems は保存したレシピと違う頭の項目を数える', () => {
  const saved: Recipe = {
    format_version: 1,
    target: 'y',
    task: 'classification',
    steps: [],
    split: { method: 'random', valid: 0.2 },
  }
  expect(changedItems(null, saved)).toBe(0)
  expect(changedItems(saved, null)).toBe(0)
  expect(changedItems({ ...saved }, saved)).toBe(0)
  // 分割の項目の並び順だけが違っても, 変えたとは数えない
  const split = Object.fromEntries(Object.entries(saved.split).reverse()) as Recipe['split']
  expect(changedItems({ ...saved, split }, saved)).toBe(0)
  expect(
    changedItems(
      { ...saved, steps: [{ op: 'standardize' }], split: { method: 'time', valid: 0.2 } },
      saved,
    ),
  ).toBe(2)
  // 片方にだけある項目も数える
  expect(changedItems({ ...saved, id: 'row' }, saved)).toBe(1)
})

test('グラフの読み方の例は, 1 枚を 1 件にしたか, 分けないかで読む関数を変える', () => {
  expect(graphSnippet('/data/roads', 'graph')).toContain('dataset.joined("train")')
  expect(graphSnippet('/data/roads', 'whole')).toContain('dataset.whole()')
  expect(graphSnippet('/data/roads', 'whole')).not.toContain('tensors')
})

test('格子を粗くする手順は標準化の前に入れ, ほかの手順と標準化の無いレシピでは最後に足す', () => {
  const scale = { op: 'standardize_array' }
  const coarse = { op: 'coarsen_array', cells: 2 }
  expect(withItemStep([scale], 'coarsen_array')).toEqual([{ op: 'coarsen_array' }, scale])
  expect(withItemStep([], 'coarsen_array')).toEqual([{ op: 'coarsen_array' }])
  expect(withItemStep([coarse], 'standardize_array')).toEqual([coarse, scale])
  expect(withItemStep([scale, coarse], 'resize')).toEqual([scale, coarse, { op: 'resize' }])
})
