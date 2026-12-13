import { describe, expect, it } from 'vitest'
import type { Source } from '../api/types'
import { exportedSources, newestFirst, olderStarts, partTitleOf, registeredAt } from './sourceRows'

function source(id: string, createdAt: string, extra: Partial<Source> = {}): Source {
  return {
    id,
    name: '3 日後に折り畳み傘を持っていくか',
    path: '/data/weather.csv',
    loader: 'csv',
    kind: 'timeseries',
    options: {},
    target: 'umbrella',
    created_at: createdAt,
    exists: true,
    ...extra,
  }
}

describe('newestFirst', () => {
  it('登録した日時の新しい順に並べ, 同じ日時は元の順のまま', () => {
    const sources = [
      source('a', '2026-12-14T03:26:00'),
      source('b', '2026-12-14T03:32:00'),
      source('c', '2026-12-14T03:26:00'),
    ]
    expect(newestFirst(sources).map((item) => item.id)).toEqual(['b', 'a', 'c'])
  })
})

describe('newestFirst (日時の無い登録)', () => {
  it('日時の無い古い登録は最も古いものとして後ろに並べる', () => {
    const missing = { ...source('none', ''), created_at: undefined } as unknown as Source
    const sources = [
      missing,
      source('a', '2026-12-14T03:26:00'),
      source('b', '2026-12-14T03:32:00'),
    ]
    expect(newestFirst(sources).map((item) => item.id)).toEqual(['b', 'a', 'none'])
    expect(registeredAt(undefined)).toBe('')
  })
})

describe('exportedSources', () => {
  it('同じ書き出し先を持つ登録は, 最も新しい物だけを書き出し済みとする', () => {
    const sources = [
      source('old', '2026-12-14T03:26:00', { project_dataset: '/project/data/dataset' }),
      source('new', '2026-12-14T03:32:00', { project_dataset: '/project/data/dataset' }),
      source('other', '2026-12-13T10:00:00', { project_dataset: '/other/data/dataset' }),
      source('none', '2026-12-14T04:00:00'),
    ]
    expect([...exportedSources(sources)].sort()).toEqual(['new', 'other'])
  })
})

describe('olderStarts', () => {
  it('同じ問題の同じ段から始めた登録は, 最も新しいもの以外を返す', () => {
    const umbrella = { problem: '/p/umbrella/problem.yaml', problem_part: '傘' }
    const sources = [
      source('old', '2026-12-14T03:26:00', umbrella),
      source('new', '2026-12-14T03:32:00', umbrella),
      source('older', '2026-12-13T10:00:00', umbrella),
    ]
    expect([...olderStarts(sources)].sort()).toEqual(['old', 'older'])
  })

  it('段か問題が違う登録と, 問題から始めていない登録は古いとしない', () => {
    const sources = [
      source('a', '2026-12-14T03:26:00', { problem: '/p/x/problem.yaml', problem_part: '傘' }),
      source('b', '2026-12-14T03:32:00', { problem: '/p/x/problem.yaml', problem_part: '雨' }),
      source('c', '2026-12-14T03:40:00', { problem: '/p/y/problem.yaml' }),
      source('d', '2026-12-14T03:41:00'),
      source('e', '2026-12-14T03:42:00'),
    ]
    expect(olderStarts(sources).size).toBe(0)
  })
})

describe('registeredAt', () => {
  const now = new Date(2026, 11, 14, 9, 0)

  it('今年の日時は月日と時刻だけにする', () => {
    expect(registeredAt('2026-12-14T03:32:07', now)).toBe('12/14 03:32')
    expect(registeredAt('2026-01-05T23:05:00', now)).toBe('1/5 23:05')
  })

  it('今年でなければ年も出し, 読めない値はそのまま返す', () => {
    expect(registeredAt('2025-12-14T03:32:07', now)).toBe('2025/12/14 03:32')
    expect(registeredAt('不明', now)).toBe('不明')
  })
})

describe('partTitleOf', () => {
  it('段の順と名前を ML-Studio の段の欄と同じ形で書き, 既定の名前なら番号だけ', () => {
    const at = '2026-12-14T03:32:00'
    expect(partTitleOf(source('a', at, { problem_part: '傘', problem_part_index: 1 }))).toBe(
      '2 段目「傘」',
    )
    // 「1 段目「1 段目」」と番号を 2 つ並べない
    expect(partTitleOf(source('b', at, { problem_part: '1 段目', problem_part_index: 0 }))).toBe(
      '1 段目',
    )
    // 既定の名前でも, 順と番号が違えば名前を添える
    expect(partTitleOf(source('c', at, { problem_part: '1 段目', problem_part_index: 1 }))).toBe(
      '2 段目「1 段目」',
    )
    // 段の順が分からなければ名前だけ. 段に分けた問題から始めていなければ null
    expect(partTitleOf(source('d', at, { problem_part: '傘', problem_part_index: null }))).toBe(
      '傘',
    )
    expect(partTitleOf(source('e', at))).toBeNull()
  })
})
