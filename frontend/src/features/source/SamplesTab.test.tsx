import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { Material, Profile, Rows, Source } from '../../api/types'
import { SamplesTab } from './SamplesTab'

afterEach(() => {
  vi.restoreAllMocks()
})

const REASON =
  'link.png は読み込んだディレクトリの外を指すリンクなので読みません (読むには読み込みの設定 follow_links を trueにしてください)'

function renderTab(
  kind: string,
  rows: Rows,
  segmentsColumn: string | null = null,
  materials: Material[] = [],
) {
  vi.spyOn(api, 'rows').mockResolvedValue(rows)
  const source = { id: 's1', kind, options: {} } as unknown as Source
  const profile = {
    summary: { kind, segments_column: segmentsColumn },
    items: { kind, count: rows.total, unreadable: 1, recommended: { materials } },
  } as unknown as Profile
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <SamplesTab source={source} profile={profile} />
    </QueryClientProvider>,
  )
}

test('画像の一覧で, 外を指すリンクの件は読まずに理由を出す', async () => {
  const { container } = renderTab('image', {
    total: 2,
    offset: 0,
    columns: ['path', 'width', 'height', 'error'].map((name) => ({ name, dtype: 'object' })),
    rows: [
      ['inside.png', 4, 4, null],
      ['link.png', null, null, REASON],
    ],
    index: [0, 1],
  })
  const reason = await screen.findByTitle(REASON)
  expect(reason).toHaveTextContent(`読めません: ${REASON}`)
  // 読める 1 枚だけを読み込む
  const images = container.querySelectorAll('img')
  expect(images).toHaveLength(1)
  expect(images[0]!.getAttribute('src')).toBe('/api/sources/s1/items/0?size=256')
})

test('音声の一覧で, 読めない件に理由を出す', async () => {
  renderTab('audio', {
    total: 1,
    offset: 0,
    columns: ['path', 'sample_rate', 'channels', 'duration', 'error'].map((name) => ({
      name,
      dtype: 'object',
    })),
    rows: [['link.wav', null, null, null, REASON]],
    index: [0],
  })
  expect(await screen.findByTitle(REASON)).toHaveTextContent('follow_links')
  expect(screen.queryByText(/Hz/)).not.toBeInTheDocument()
})

test('区間の表のある音声の一覧に区間の数を出し, 選んだ音声の区間を始まりの順に出す', async () => {
  vi.spyOn(api, 'item').mockReturnValue(new Promise(() => undefined))
  renderTab(
    'audio',
    {
      total: 2,
      offset: 0,
      columns: ['path', 'sample_rate', 'channels', 'duration', 'error', 'segments'].map((name) => ({
        name,
        dtype: 'object',
      })),
      rows: [
        [
          'c0.wav',
          16000,
          1,
          2,
          null,
          '[{"start": 0.5, "end": 1.2, "label": "music"}, {"start": 0.1, "end": 0.8, "label": "speech"}]',
        ],
        ['c1.wav', 16000, 1, 2, null, '[]'],
      ],
      index: [0, 1],
    },
    'segments',
  )
  const list = await screen.findByRole('list', { name: '音声' })
  const [first, second] = within(list).getAllByRole('button')
  expect(first).toHaveTextContent('2 区間 · 16,000 Hz')
  expect(second).toHaveTextContent('区間なし · 16,000 Hz')
  fireEvent.click(first!)
  const segments = within(screen.getByRole('list', { name: '区間' })).getAllByRole('listitem')
  expect(segments.map((item) => item.textContent)).toEqual([
    'speech 0.1–0.8 秒',
    'music 0.5–1.2 秒',
  ])
  fireEvent.click(second!)
  expect(screen.getByText('区間の表に、この音声の区間はありません。')).toBeInTheDocument()
})

test('組の相手の画像を件の下に並べ, 相手の無い件では無いことを出す', async () => {
  renderTab(
    'image',
    {
      total: 2,
      offset: 0,
      columns: ['path', 'width', 'height', 'sharp'].map((name) => ({ name, dtype: 'object' })),
      rows: [
        ['blur/0.png', 4, 4, 'sharp/0.png'],
        ['blur/1.png', 4, 4, null],
      ],
      index: [0, 1],
    },
    null,
    [
      { name: 'sharp', kind: 'image', column: 'sharp' },
      { name: 'depth', kind: 'array', column: 'depth' },
    ],
  )
  const partner = await screen.findByAltText('sharp: sharp/0.png')
  expect(partner).toHaveAttribute('src', '/api/sources/s1/items/0?column=sharp&size=256')
  expect(screen.getAllByText('相手がありません')).toHaveLength(1)
  expect(screen.queryByText('depth')).not.toBeInTheDocument()
})
