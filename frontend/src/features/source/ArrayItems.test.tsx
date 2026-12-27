import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { ItemsInfo, Profile, Rows, Source } from '../../api/types'
import type { ArrayViewData } from '../../components/array-view-utils'
import { ArrayStats } from './ArrayItems'
import { SamplesTab } from './SamplesTab'

beforeEach(() => {
  // jsdom はキャンバスを描けない (描く部分は共通の部品のテストで確かめている)
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
})

afterEach(() => {
  vi.restoreAllMocks()
})

/** 入力 x (温度と速さの 2 チャンネル) と, 正解 y (温度 1 チャンネル) を持つ配列のデータの要約 */
function arrayItems(extra: Partial<ItemsInfo> = {}): ItemsInfo {
  return {
    kind: 'array',
    count: 200,
    stat_items: 200,
    input: {
      name: 'x',
      shape: [2, 32, 32],
      channel_axis: 0,
      channels: ['x0', 'x1'],
      stats: [
        { name: 'x0', mean: 300, std: 11.5, min: 230.4, max: 378.8 },
        { name: 'x1', mean: 0.01, std: 0.003, min: 0.0004, max: 0.0198 },
      ],
    },
    target: {
      name: 'y',
      shape: [1, 32, 32],
      channel_axis: 0,
      channels: ['y'],
      stats: [{ name: 'y', mean: 300, std: 8.6, min: 236.5, max: 368.6 }],
    },
    ...extra,
  }
}

/** 32×32 を 2×2 に縮めた切り口 */
function view(shape: number[], channels: string[], min: number, max: number): ArrayViewData {
  return {
    form: 'array',
    shape,
    channels,
    view: 'grid',
    slice: null,
    values: [
      [min, max],
      [max, min],
    ],
    min,
    max,
    reduced: false,
  }
}

function renderTab(items: ItemsInfo) {
  const rows: Rows = {
    total: 2,
    offset: 0,
    columns: ['path', 'target', 'min', 'max'].map((name) => ({ name, dtype: 'object' })),
    rows: [
      ['x[0]', 'y[0]', 290.8, 306.8],
      ['x[1]', 'y[1]', 286, 326.3],
    ],
    index: [0, 1],
  }
  vi.spyOn(api, 'rows').mockResolvedValue(rows)
  const source = { id: 's1', kind: 'array', options: {} } as unknown as Source
  const profile = { summary: { kind: 'array' }, items } as unknown as Profile
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <SamplesTab source={source} profile={profile} />
    </QueryClientProvider>,
  )
}

test('件数と形と, 単位の違うチャンネルごとの値の範囲を表に出す', () => {
  render(<ArrayStats items={arrayItems()} />)
  expect(screen.getByText('2×32×32')).toBeInTheDocument()
  expect(screen.getByText('1×32×32')).toBeInTheDocument()
  expect(screen.getByText('x。チャンネル、縦、横の順')).toBeInTheDocument()
  const table = screen.getByRole('table', { name: /チャンネルごとの値/ })
  const rows = within(table).getAllByRole('row')
  // 見出しと, 入力の 2 チャンネルと, 正解の 1 チャンネル
  expect(rows).toHaveLength(4)
  expect(rows[2]).toHaveTextContent('入力x14e-40.0198')
  expect(rows[3]).toHaveTextContent('正解y236.5368.6')
})

test('複素数の配列は, 大きさの値であることと, 位相の平均とそろい方を表に出す', () => {
  const items = arrayItems()
  const input = {
    ...items.input!,
    dtype: 'complex64',
    stats: [
      {
        name: 'x0',
        mean: 3,
        std: 1,
        min: 0.1,
        max: 7,
        phase_mean: -1.5,
        phase_alignment: 0.25,
      },
      { name: 'x1', mean: 0, std: 0, min: 0, max: 0, phase_mean: null, phase_alignment: null },
    ],
  }
  render(<ArrayStats items={{ ...items, input }} />)
  const table = screen.getByRole('table', { name: /チャンネルごとの値/ })
  const rows = within(table).getAllByRole('row')
  expect(rows[0]).toHaveTextContent('標準偏差位相の平均位相のそろい方')
  expect(rows[1]).toHaveTextContent('入力 (大きさ)x00.1731-1.50.25')
  expect(rows[2]).toHaveTextContent(/0--$/)
  // 実数の正解には, 位相の値も「大きさ」の断りも付けない
  expect(rows[3]).toHaveTextContent(/^正解y.*8\.6--$/)
  expect(screen.getByText(/最小、最大、平均、標準偏差は、大きさの値です/)).toBeInTheDocument()
})

test('ホログラムのように正解だけが複素数でも, 位相の列を出す', () => {
  const items = arrayItems()
  const [stat] = items.target!.stats
  const target = {
    ...items.target!,
    dtype: 'complex64',
    stats: [{ ...stat!, phase_mean: 0.5, phase_alignment: 0.75 }],
  }
  render(<ArrayStats items={{ ...items, target }} />)
  expect(screen.getByRole('columnheader', { name: '位相のそろい方' })).toBeInTheDocument()
  const rows = screen.getAllByRole('row')
  expect(rows[1]).toHaveTextContent(/^入力x0.*--$/)
  expect(rows[3]).toHaveTextContent(/^正解 \(大きさ\)y.*0\.50\.75$/)
})

test('実数だけの配列には, 位相の列も断りも出さない', () => {
  render(<ArrayStats items={arrayItems()} />)
  expect(screen.getAllByRole('columnheader')).toHaveLength(6)
  expect(screen.queryByText(/位相|大きさ/)).toBeNull()
})

test('正解の配列が無ければ, 正解の形は「-」で案内を添える', () => {
  render(<ArrayStats items={arrayItems({ target: null })} />)
  expect(screen.getByText('正解の配列がありません')).toBeInTheDocument()
  expect(within(screen.getByRole('table')).queryByText('正解')).toBeNull()
})

test('チャンネルが多いときは, 表に先頭の 8 つだけを出して伝える', () => {
  const stats = Array.from({ length: 10 }, (_, at) => ({
    name: `c${at}`,
    mean: at,
    std: 1,
    min: 0,
    max: 9,
  }))
  const items = arrayItems()
  render(<ArrayStats items={{ ...items, input: { ...items.input!, stats } }} />)
  expect(screen.getByText(/入力のチャンネルは全部で 10 個です。先頭の 8 個/)).toBeInTheDocument()
  expect(screen.queryByText('c9')).toBeNull()
})

test('配列の一覧は先頭の件を選んで入力と正解を並べ, チャンネルを替えると読み直す', async () => {
  const calls: unknown[] = []
  vi.spyOn(api, 'itemArray').mockImplementation(async (_id, index, request) => {
    calls.push([index, request.side, request.channel])
    return request.side === 'input'
      ? view([2, 32, 32], ['x0', 'x1'], 290, 307)
      : view([1, 32, 32], ['y'], 296, 305)
  })
  renderTab(arrayItems())
  // 先頭の件を初めから見せる
  expect(await screen.findByRole('group', { name: '入力 (x)の濃淡' })).toBeInTheDocument()
  expect(screen.getByRole('group', { name: '正解 (y)の濃淡' })).toBeInTheDocument()
  expect(screen.getByRole('heading', { name: '0 番目の件 (y[0])' })).toBeInTheDocument()
  expect(calls).toContainEqual([0, 'input', 0])
  expect(calls).toContainEqual([0, 'target', 0])
  // 入力のチャンネルを替える (正解は替えない)
  fireEvent.click(screen.getByRole('button', { name: 'x1' }))
  await vi.waitFor(() => expect(calls).toContainEqual([0, 'input', 1]))
  expect(calls).not.toContainEqual([0, 'target', 1])
  // 別の件を選ぶと, その件を読む (選んだチャンネルは残す)
  fireEvent.click(screen.getByRole('button', { name: /x\[1\]/ }))
  await vi.waitFor(() => expect(calls).toContainEqual([1, 'input', 1]))
  expect(await screen.findByRole('heading', { name: '1 番目の件 (y[1])' })).toBeInTheDocument()
})

test.each([
  ['complex64', '入力の大きさ 290.8 から 306.8'],
  [undefined, '入力 290.8 から 306.8'],
])('配列の一覧の値の範囲は, 複素数なら大きさの値と書く (%s)', async (dtype, text) => {
  vi.spyOn(api, 'itemArray').mockResolvedValue(view([1, 32, 32], ['x'], 1, 2))
  const items = arrayItems({ target: null })
  renderTab({ ...items, input: { ...items.input!, dtype } })
  expect(await screen.findByRole('button', { name: /^x\[0\]/ })).toHaveTextContent(text)
})

test('正解の配列が無いデータは, 入力だけを読んで案内を出す', async () => {
  const sides: string[] = []
  vi.spyOn(api, 'itemArray').mockImplementation(async (_id, _index, request) => {
    sides.push(request.side)
    return view([1, 32, 32], ['x'], 1, 2)
  })
  renderTab(arrayItems({ target: null }))
  expect(await screen.findByRole('group', { name: '入力 (x)の濃淡' })).toBeInTheDocument()
  expect(screen.getByText(/正解の配列がありません。読み込みの設定/)).toBeInTheDocument()
  expect(sides).toEqual(['input'])
})
