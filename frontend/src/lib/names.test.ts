import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import {
  anomalyRowName,
  datasetFormName,
  entryName,
  getNames,
  kindName,
  metricName,
  optionName,
  outcomeName,
  paramName,
  setNames,
  splitMethodName,
  stepName,
  subscribeNames,
  taskName,
  typeName,
  unlabeledName,
} from './names'

afterEach(() => {
  setNames(names)
})

test('読んだ表から名前を引き, 表に無いキーはそのまま出す', () => {
  expect(stepName('one_hot')).toBe('ワンホットエンコード')
  expect(taskName('forecasting')).toBe('時系列の予測')
  expect(typeName('numeric')).toBe('数値')
  expect(kindName('capture')).toBe('多視点の撮影')
  expect(entryName('capture')).toBe('多視点の撮影')
  expect(entryName('point_cloud')).toBe('点群')
  expect(entryName('my_kind')).toBe('my_kind')
  expect(entryName('my_kind', 'その他の値')).toBe('その他の値')
  expect(datasetFormName('items')).toBe('ファイルの組')
  expect(datasetFormName('group')).toBe('クラスタリングの表')
  expect(stepName('my_step')).toBe('my_step')
  expect(metricName('ari_min')).toBe('調整ランド指数 (ARI) の最も低い値')
  expect(metricName('my_metric')).toBe('my_metric')
  expect(outcomeName('amount')).toBe('量 (買った額。効果は値の差)')
  // Object の持つ名前も表に無いキーとして扱う
  expect(taskName('toString')).toBe('toString')
})

test('引数, 読み込みの設定, 分割のしかた, 正解の欠けた行の扱い, 異常の検知の行も表から引く', () => {
  expect(paramName('lags')).toBe('ラグ幅')
  // 手順ごとに意味の違う引数は手順の名前を渡すと先に引く
  expect(paramName('value', 'impute')).toBe('定数の値')
  expect(paramName('value', 'filter_rows')).toBe('比べる値')
  expect(paramName('my_param', 'impute')).toBe('my_param')
  expect(optionName('sep')).toBe('区切り文字')
  expect(splitMethodName('group_time')).toBe('グループと時刻の組')
  expect(unlabeledName('normal')).toBe('正常と見なす')
  expect(anomalyRowName('presumed')).toBe('正常 (見なし)')
  expect(splitMethodName('toString')).toBe('toString')
  expect(paramName('toString', 'toString')).toBe('toString')
})

test('読み込む前 (空の表) はキーをそのまま出す', () => {
  setNames({})
  expect(stepName('one_hot')).toBe('one_hot')
  expect(taskName('uplift')).toBe('uplift')
  expect(paramName('value', 'impute')).toBe('value')
  expect(optionName('sep')).toBe('sep')
  expect(splitMethodName('group')).toBe('group')
  expect(unlabeledName('keep')).toBe('keep')
  expect(anomalyRowName('normal')).toBe('normal')
})

test('表を置き直すと通知し, 外した後は通知しない', () => {
  let count = 0
  const stop = subscribeNames(() => {
    count += 1
  })
  const before = getNames()
  setNames({ tasks: { classification: '分類' } })
  expect(count).toBe(1)
  expect(getNames()).not.toBe(before)
  stop()
  setNames(names)
  expect(count).toBe(1)
})
