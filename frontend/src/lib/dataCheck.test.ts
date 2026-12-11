import { describe, expect, it } from 'vitest'

import type { DataCheck } from '../api/types'
import { checkMessages, durationText } from './dataCheck'

const BASE: DataCheck = {
  readable: true,
  reason: null,
  notes: [],
  bytes: 1000,
  files: 1,
  truncated: false,
  seconds: [0.1, 0.5],
  memory: [2000, 4000],
}

describe('checkMessages', () => {
  it('読めない場所は理由だけを出す', () => {
    expect(
      checkMessages({ ...BASE, readable: false, reason: '読めません。', seconds: null }),
    ).toEqual([{ tone: 'error', text: '読めません。' }])
  })

  it('小さいデータは何も出さない', () => {
    expect(checkMessages(BASE)).toEqual([])
  })

  it('使わないものの通知と, 大きい表の時間とメモリの目安を出す', () => {
    const gib = 1024 ** 3
    const note = '表のファイル 1 個 (labels.csv) は使っていません。'
    const texts = checkMessages({
      ...BASE,
      notes: [note],
      bytes: gib,
      seconds: [50, 200],
      memory: [2 * gib, 4 * gib],
    }).map((message) => message.text)
    expect(texts).toEqual([
      note,
      '読むのに PC のメモリを 2.0 GB〜4.0 GB ほど使います。ほかのアプリを閉じてから登録してください。',
      'このデータは 1.0 GB あり、登録するのに 1〜4 分ほどかかります。全体を読むためです。',
    ])
  })

  it('ファイルの多いフォルダは, ファイルの数で言う', () => {
    const [message] = checkMessages({ ...BASE, files: 5000, seconds: [15, 40], memory: null })
    expect(message?.text).toBe(
      'このフォルダにはファイルが 5,000 個あり、登録するのに 1 分ほどかかります。全体を読むためです。',
    )
  })
})

describe('durationText', () => {
  it('1 分に満たなければ 1 分ほど, それ以上は分の幅', () => {
    expect(durationText([10, 40])).toBe('1 分ほど')
    expect(durationText([30, 90])).toBe('1〜2 分ほど')
  })
})
