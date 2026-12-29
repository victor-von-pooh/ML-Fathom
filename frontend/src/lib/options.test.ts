import { describe, expect, it } from 'vitest'

import { changedOptions, notesOutdated } from './options'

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

describe('notesOutdated', () => {
  const noted = (options: Record<string, unknown>, now: Record<string, unknown>) =>
    notesOutdated({
      loader: 'audio_folder',
      options: now,
      problem_load: { options: {}, noted: { loader: 'audio_folder', options } },
    })

  it.each([
    ['同じ値', { split_seconds: 4 }, { split_seconds: 4 }],
    ['数と, 同じ数の文字', { split_seconds: 0.25 }, { split_seconds: '0.25' }],
    ['文字と, 同じ数', { split_seconds: '2.0' }, { split_seconds: 2 }],
    ['空と未指定', { folders: 'pair', split_seconds: '' }, { folders: 'pair' }],
    ['未指定と null', { folders: 'pair' }, { folders: 'pair', split_seconds: null }],
  ])('読み方に効かない違いでは古くしない (%s)', (_, before, now) => {
    expect(noted(before, now)).toBe(false)
    expect(changedOptions({ options: now, problem_load: { options: before } })).toBe(0)
  })

  it.each([
    ['値を変えた', { split_seconds: 4 }, { split_seconds: '2' }],
    ['外した', { folders: 'pair', split_seconds: 4 }, { folders: 'pair' }],
    ['0 と未指定', {}, { header_row: 0 }],
    ['見出しの行が無い', {}, { header: null }],
    ['数の名前のシート', { sheet: 1 }, { sheet: '1' }],
    ['空と 0', { split_overlap: '' }, { split_overlap: 0 }],
    ['空白と 0', { split_overlap: ' ' }, { split_overlap: 0 }],
  ])('読み方が変われば古くする (%s)', (_, before, now) => {
    expect(noted(before, now)).toBe(true)
  })

  it('別の形式で読んだら古くする', () => {
    const load = { noted: { loader: 'csv', options: {} } }
    expect(notesOutdated({ loader: 'tsv', options: {}, problem_load: load })).toBe(true)
  })

  it('問題の設定の読み方と違っても, 通知を求め直したときの読み方と同じなら古くしない', () => {
    const source = { loader: 'csv', options: { sep: ';' } }
    const load = { options: { sep: ',' }, used_loader: 'csv' }
    expect(notesOutdated({ ...source, problem_load: { ...load, noted: source } })).toBe(false)
    // 前に始めたデータは, 問題の設定の読み方と比べる. それも無ければ比べない
    expect(notesOutdated({ ...source, problem_load: load })).toBe(true)
    expect(notesOutdated({ ...source, problem_load: null })).toBe(false)
  })
})
