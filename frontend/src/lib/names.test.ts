import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import {
  entryName,
  getNames,
  kindName,
  metricName,
  outcomeName,
  setNames,
  stepName,
  subscribeNames,
  taskName,
  typeName,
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
  expect(stepName('my_step')).toBe('my_step')
  expect(metricName('ari_min')).toBe('調整ランド指数 (ARI) の最も低い値')
  expect(metricName('my_metric')).toBe('my_metric')
  expect(outcomeName('amount')).toBe('量 (買った額。効果は値の差)')
  // Object の持つ名前も表に無いキーとして扱う
  expect(taskName('toString')).toBe('toString')
})

test('読み込む前 (空の表) はキーをそのまま出す', () => {
  setNames({})
  expect(stepName('one_hot')).toBe('one_hot')
  expect(taskName('uplift')).toBe('uplift')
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
