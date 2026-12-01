import { describe, expect, it } from 'vitest'
import { shortPath } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ から書く', () => {
    expect(shortPath('/Users/someone/ml-projects/churn')).toBe('~/ml-projects/churn')
    expect(shortPath('/home/someone/data/a.csv')).toBe('~/data/a.csv')
    expect(shortPath('/Users/someone')).toBe('~')
  })

  it('ホームの外と相対のパスはそのまま返す', () => {
    expect(shortPath('/tmp/data/a.csv')).toBe('/tmp/data/a.csv')
    expect(shortPath('outputs/dataset')).toBe('outputs/dataset')
    expect(shortPath('/Users')).toBe('/Users')
  })
})
