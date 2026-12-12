import { describe, expect, it } from 'vitest'

import type { Source } from '../api/types'
import { readAsLabel } from './readAs'

const source = (loader: string, options: Record<string, unknown> = {}): Source => ({
  id: 's1',
  name: 'churn',
  path: '/data/churn.csv',
  loader,
  kind: 'table',
  options,
  target: 'churned',
  created_at: '',
  exists: true,
})

describe('readAsLabel', () => {
  it('読み方の選択肢と同じ言い方で返す', () => {
    expect(readAsLabel(source('csv'))).toBe('自動')
    expect(readAsLabel(source('csv', { kind: 'table' }))).toBe('表 (時系列にしない)')
    expect(readAsLabel(source('csv', { time_column: 'date' }))).toBe('時系列 (時刻: date)')
    expect(readAsLabel(source('parquet', { text_column: 'body' }))).toBe('文 (文の列: body)')
  })

  it('読み方を選べない読み込みでは null を返す', () => {
    expect(readAsLabel(source('image_folder'))).toBeNull()
  })
})
