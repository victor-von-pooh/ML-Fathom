import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, test } from 'vitest'

import type { Profile, Source } from '../../api/types'
import { RelationsTab } from './RelationsTab'

afterEach(cleanup)

/** 数の列だけの表の分析 (目的変数は決めていない) */
const PROFILE = {
  summary: { kind: 'table', rows: 10, roles: {}, has_items: false },
  overview: { roles: {} },
  columns: {},
  correlations: { columns: [], pearson: [], spearman: [] },
  associations: { columns: [], cramers_v: [] },
  target: null,
  timeseries: null,
  findings: [],
} as unknown as Profile
const SOURCE = { id: 's1', name: '表', kind: 'table', target: null } as unknown as Source

/** タブを描く (散布図の API は答えない) */
function renderTab(noTarget: boolean) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <RelationsTab profile={PROFILE} source={SOURCE} noTarget={noTarget} />
    </QueryClientProvider>,
  )
}

test('目的変数を使わない問題から始めたデータでは, 目的変数を選ぶよう案内しない', () => {
  renderTab(false)
  expect(screen.getByText('目的変数が決まっていません')).toBeInTheDocument()
  cleanup()
  renderTab(true)
  expect(screen.queryByText('目的変数が決まっていません')).toBeNull()
  expect(screen.getByText(/目的変数を使わないので、列どうしの関係だけを出します/)).toBeVisible()
})
