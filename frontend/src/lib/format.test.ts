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

  it('空白を含む名前も 1 つの名前として扱い, 共有フォルダは縮めない', () => {
    expect(shortPath('/Users/John Doe/x')).toBe('~/x')
    expect(shortPath('/home/runner/x')).toBe('~/x')
    expect(shortPath('/Users/Shared/data')).toBe('/Users/Shared/data')
  })

  it('名前の形で決めるので, ホームでない /home/datasets も縮む (限界)', () => {
    expect(shortPath('/home/datasets/x')).toBe('~/x')
  })
})
