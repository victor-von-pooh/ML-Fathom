import { describe, expect, it } from 'vitest'

import type { PlacedPoints } from '../api/types'
import { isNumberType, pointSize, pointsOption } from './points'

/** 描く点の並び (色分けは差し替えて使う) */
const PLACED: PlacedPoints = {
  points: [
    [1, 2, 'yes'],
    [3, 4, 'no'],
    [5, 6, 'yes'],
  ],
  color: {
    column: 'churn',
    kind: 'category',
    classes: [
      { value: 'yes', count: 2 },
      { value: 'no', count: 1 },
    ],
  },
  rows: 3,
  used: 3,
  missing: 0,
  shown: 3,
  sampled: false,
}

describe('pointsOption', () => {
  it('クラスの色ではクラスごとの系列にして, 色と形を変えて凡例を付ける', () => {
    const option = pointsOption(PLACED, 'tenure', 'calls')
    const series = option.series as { name: string; data: unknown[] }[]
    expect(series.map((item) => item.name)).toEqual(['yes', 'no'])
    expect(series[0]?.data).toHaveLength(2)
    expect(option.legend).toBeDefined()
    // クラスごとに点の形も変える
    expect((series as { symbol?: string }[]).map((item) => item.symbol)).toEqual(['circle', 'rect'])
  })

  it('数の色では 1 つの系列を濃さで塗り, 色分けしなければ凡例を出さない', () => {
    const number = pointsOption(
      { ...PLACED, color: { column: 'charges', kind: 'number', min: 0, max: 9 } },
      'x',
      'y',
    )
    const plain = pointsOption({ ...PLACED, color: null }, 'x', 'y')
    expect(number.visualMap).toMatchObject({ dimension: 2, min: 0, max: 9 })
    expect(number.series).toHaveLength(1)
    expect(plain.series).toHaveLength(1)
    expect(plain.legend).toBeUndefined()
  })
})

describe('isNumberType', () => {
  it('整数と浮動小数を数とし, 真偽値と文字を除く', () => {
    expect(['int64', 'float64', 'Int64', 'UInt8', 'Float32'].every(isNumberType)).toBe(true)
    expect(['bool', 'boolean', 'object', 'datetime64[ns]'].some(isNumberType)).toBe(false)
  })
})

describe('pointSize', () => {
  it('点が多いほど小さくする', () => {
    expect(pointSize(100)).toBeGreaterThan(pointSize(2000))
  })
})
