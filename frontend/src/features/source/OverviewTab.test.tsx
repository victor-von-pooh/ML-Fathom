import { render, screen, within } from '@testing-library/react'
import { expect, test } from 'vitest'

import type { Profile, TargetInfo } from '../../api/types'
import { OverviewTab } from './OverviewTab'

/** 目的変数を渡した表の分析の結果 (sampled は見本の行で分析したか) */
function profileOf(target: TargetInfo | null, sampled = false): Profile {
  return {
    summary: { kind: 'table', rows: 100, roles: {}, has_items: false },
    overview: {
      kind: 'table',
      rows: 100,
      columns: 2,
      missing_cells: 0,
      duplicate_rows: 0,
      memory_bytes: 1000,
      sampled,
      sample_rows: sampled ? 50 : null,
      roles: {},
    },
    columns: {},
    correlations: { columns: [], pearson: [], spearman: [] },
    associations: { columns: [], cramers_v: [] },
    target,
    timeseries: null,
    findings: [
      { severity: 'info', code: 'skewed', columns: ['rain'], message: 'rain は偏っています' },
    ],
  } as unknown as Profile
}

test('分類の目的変数は, クラスの割合を気付きより先に出す', () => {
  render(
    <OverviewTab
      profile={profileOf({
        column: '傘が要る',
        task: 'classification',
        type: 'categorical',
        classes: [
          { value: 'no', count: 72 },
          { value: 'yes', count: 28 },
        ],
        associations: [],
      })}
      onColumn={() => undefined}
    />,
  )
  const card = screen.getByRole('region', { name: '目的変数のクラスの割合' })
  const items = within(card).getAllByRole('listitem')
  expect(items[0]).toHaveTextContent('no72.0% (72 行)')
  expect(items[1]).toHaveTextContent('yes28.0% (28 行)')
  expect(card).toHaveTextContent('目的変数 傘が要る の空でない 100 行を数えました。')
  // 気付きの欄より前
  const findings = screen.getByRole('region', { name: /気付き/ })
  expect(card.compareDocumentPosition(findings) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

test('クラスが多ければ残りをまとめ, 見本の行で数えたことを添える', () => {
  const classes = Array.from({ length: 12 }, (_, index) => ({ value: `c${index}`, count: 10 }))
  render(
    <OverviewTab
      profile={profileOf(
        { column: 'y', task: 'classification', type: 'categorical', classes, associations: [] },
        true,
      )}
      onColumn={() => undefined}
    />,
  )
  const card = screen.getByRole('region', { name: '目的変数のクラスの割合' })
  expect(within(card).getAllByRole('listitem')).toHaveLength(10)
  expect(card).toHaveTextContent('ほかに 2 クラス (合わせて 20 行、16.7%)。')
  expect(card).toHaveTextContent('空でない 120 行を、見本の行で数えました。')
})

test('回帰の目的変数と目的変数が無いときは, クラスの割合を出さない', () => {
  const { unmount } = render(
    <OverviewTab
      profile={profileOf({ column: 'rain', task: 'regression', type: 'numeric', associations: [] })}
      onColumn={() => undefined}
    />,
  )
  expect(screen.queryByRole('region', { name: '目的変数のクラスの割合' })).toBeNull()
  unmount()
  render(<OverviewTab profile={profileOf(null)} onColumn={() => undefined} />)
  expect(screen.queryByRole('region', { name: '目的変数のクラスの割合' })).toBeNull()
})

test('音声の区間の列は, 分析が分類と推定してもクラスの割合を出さない', () => {
  const profile = profileOf({
    column: 'segments',
    task: 'classification',
    type: 'text',
    classes: [{ value: '[{"start": 0.1, "end": 0.8, "label": "speech"}]', count: 10 }],
    associations: [],
  })
  render(
    <OverviewTab
      profile={{
        ...profile,
        summary: { ...profile.summary, kind: 'audio', segments_column: 'segments' },
      }}
      onColumn={() => undefined}
    />,
  )
  expect(screen.queryByRole('region', { name: '目的変数のクラスの割合' })).toBeNull()
})
