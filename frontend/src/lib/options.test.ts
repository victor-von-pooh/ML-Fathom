import { describe, expect, it } from 'vitest'

import { changedOptions } from './options'

describe('changedOptions', () => {
  it('問題の設定の読み方と同じ項目は数えない', () => {
    const options = { header_row: 3, data_start: 6, names: ['a', 'b'] }
    expect(changedOptions({ options, problem_load: { options: { ...options } } })).toBe(0)
  })

  it('問題の設定の読み方と違う項目, 足した項目, 外した項目を数える', () => {
    expect(
      changedOptions({
        options: { header_row: 3, sep: ';', encoding: 'cp932' },
        problem_load: { options: { header_row: 3, sep: ',', data_start: 6 } },
      }),
    ).toBe(3)
  })

  it('問題の設定の読み方の記録が無ければ, 入っている項目を全て数える', () => {
    expect(changedOptions({ options: { sep: ';' } })).toBe(1)
    expect(changedOptions({ options: { sep: ';' }, problem_load: null })).toBe(1)
    expect(changedOptions({ options: {} })).toBe(0)
  })
})
