import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { ColumnInfo, GraphsInfo, Info, Profile, Recipe, Source } from '../../api/types'
import { SourcePage } from './SourcePage'

// jsdom はタブを横に送る scrollIntoView を持たない
Element.prototype.scrollIntoView = () => {}

afterEach(() => {
  vi.restoreAllMocks()
})

const SOURCE: Source = {
  id: 'g1',
  name: 'towns',
  path: '/work/towns',
  loader: 'graph',
  kind: 'graph',
  options: {},
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

const INFO = {
  loaders: [],
  steps: [],
  item_steps: [],
  pair_steps: {},
  kinds: ['graph'],
  version: '0',
} as unknown as Info

const column = (count: number, missing: number): ColumnInfo =>
  ({ type: 'numeric', count, missing }) as unknown as ColumnInfo

const GRAPHS = {
  count: 2,
  shared: [],
  nodes: { min: 3, median: 4, mean: 4, max: 5, total: 8 },
  edges: { min: 4, median: 5, mean: 5, max: 6, total: 10 },
  node_columns: { 駅: column(8, 0), 道のり: column(8, 0) },
  edge_columns: { 長さ: column(10, 1) },
  repeated_edges: { rows: 0, same_values: 0 },
} as unknown as GraphsInfo

/** グラフ 1 枚を 1 行にした表には, 欠損したセルが無い分析 */
const PROFILE = {
  summary: { kind: 'graph', rows: 2, roles: {}, has_items: false },
  overview: { rows: 2, columns: 4, missing_cells: 0, duplicate_rows: 0, roles: {} },
  columns: Object.fromEntries(
    ['graph', 'nodes', 'edges', 'network'].map((name) => [name, column(2, 0)]),
  ),
  correlations: { columns: [], pearson: [], spearman: [] },
  associations: { columns: [], cramers_v: [] },
  target: null,
  timeseries: null,
  graphs: GRAPHS,
  findings: [],
} as unknown as Profile

test('グラフの要点には, 入れた表の頂点と辺の数と, 値の列の名前を出す', async () => {
  vi.spyOn(api, 'listSources').mockResolvedValue([SOURCE])
  vi.spyOn(api, 'info').mockResolvedValue(INFO)
  vi.spyOn(api, 'recipe').mockResolvedValue({
    format_version: 1,
    unit: 'graph',
    steps: [],
    split: { method: 'random', valid: 0.15, test: 0.15, seed: 0 },
  } as unknown as Recipe)
  vi.spyOn(api, 'profile').mockResolvedValue(PROFILE)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/sources/g1']}>
        <Routes>
          <Route path="/sources/:id" element={<SourcePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const card = await screen.findByRole('region', { name: '要点' })
  const cell = async (label: string) =>
    (await within(card).findByText(label)).parentElement?.textContent
  expect(await cell('頂点')).toBe('頂点8 個1 枚に 3〜5 個')
  expect(await cell('辺')).toBe('辺10 本1 枚に 4〜6 本')
  expect(await cell('欠損した値')).toBe('欠損した値1辺の「長さ」')
  expect(within(card).getByLabelText('値として読んだ列').textContent).toBe(
    '頂点の値駅、道のり辺の値長さ',
  )
  // 1 枚を 1 行にした表の数は出さない
  expect(within(card).queryByText('欠損したセル')).toBeNull()
  expect(within(card).queryByText('列')).toBeNull()
})
