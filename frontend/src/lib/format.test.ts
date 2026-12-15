import { describe, expect, it } from 'vitest'
import { projectRelative, shortPath } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ にする', () => {
    expect(shortPath('/Users/alice/ml-projects/churn', '/Users/alice')).toBe('~/ml-projects/churn')
    expect(shortPath('/home/runner/work/x', '/home/runner')).toBe('~/work/x')
    expect(shortPath('/Users/alice', '/Users/alice')).toBe('~')
    expect(shortPath('/Users/John Doe/x', '/Users/John Doe')).toBe('~/x')
    expect(shortPath('/Users/alice/x', '/Users/alice/')).toBe('~/x')
  })

  it('ホームでない場所は, 名前の形が似ていても縮めない', () => {
    expect(shortPath('/home/datasets/x', '/home/runner')).toBe('/home/datasets/x')
    expect(shortPath('/Users/Shared/data', '/Users/alice')).toBe('/Users/Shared/data')
    expect(shortPath('/Users/alice2/x', '/Users/alice')).toBe('/Users/alice2/x')
  })

  it('ホームを受け取るまでと受け取れないときは, 全体のパスのまま返す', () => {
    expect(shortPath('/Users/alice/x')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', null)).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '/')).toBe('/Users/alice/x')
  })

  it('ホームの外と相対パスはそのまま返す', () => {
    expect(shortPath('/private/tmp/x', '/Users/alice')).toBe('/private/tmp/x')
    expect(shortPath('outputs/dataset', '/Users/alice')).toBe('outputs/dataset')
  })
})

describe('projectRelative', () => {
  it('学習のプロジェクトの下は, プロジェクトから見た形にする', () => {
    expect(projectRelative('/work/umbrella/outputs/dataset', '/work/umbrella')).toBe(
      'outputs/dataset',
    )
    expect(projectRelative('/work/umbrella/outputs/dataset', '/work/umbrella/')).toBe(
      'outputs/dataset',
    )
  })

  it('プロジェクトの外か, プロジェクトが分からないときは, 名前だけにする', () => {
    expect(projectRelative('/data/customers.csv', '/work/umbrella')).toBe('customers.csv')
    expect(projectRelative('/work/umbrella2/outputs/dataset', '/work/umbrella')).toBe('dataset')
    expect(projectRelative('/work/umbrella/outputs/dataset/', null)).toBe('dataset')
  })
})
