import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { Material, Profile, Rows, Source } from '../../api/types'
import { ThemeProvider } from '../../lib/theme'
import { SamplesTab } from './SamplesTab'

beforeAll(() => {
  // jsdom の dialog に無い開け閉めと, 大きさの変化の通知を補う
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.setAttribute('open', '')
  }
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
})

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
      <ThemeProvider>
        <SamplesTab source={source} profile={profile} />
      </ThemeProvider>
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

/** 写真と音の組の 3 件 (2 件目は相手が無い) */
function mixedRows(kind: 'image' | 'audio'): Rows {
  const main = kind === 'image' ? 'photo' : 'sound'
  const other = kind === 'image' ? 'sound' : 'photo'
  const more = kind === 'image' ? ['width', 'height'] : ['duration', 'sample_rate']
  return {
    total: 3,
    offset: 0,
    columns: ['path', ...more, other].map((name) => ({ name, dtype: 'object' })),
    rows: [
      [`${main}/0`, 4, 4, `${other}/0`],
      [`${main}/1`, 4, 4, null],
      [`${main}/2`, 4, 4, `${other}/2`],
    ],
    index: [0, 1, 2],
  }
}

test('写真の一覧で, 組の相手の音声を写真の下で聞け, 相手の無い件と再生できない件に理由を出す', async () => {
  const { container } = renderTab('image', mixedRows('image'), null, [
    { name: 'sound', kind: 'audio', column: 'sound', item_steps: [] },
  ])
  // 押すまで音を読まない
  const first = await screen.findByRole('button', { name: 'sound: sound/0 を再生' })
  expect(container.querySelector('audio')).toBeNull()
  expect(screen.getAllByText('相手がありません')).toHaveLength(1)
  fireEvent.click(first)
  const heard = () =>
    Array.from(container.querySelectorAll('audio'), (item) => item.getAttribute('src'))
  expect(heard()).toEqual(['/api/sources/s1/items/0/audio?column=sound'])

  // 別の件を鳴らすと, 前の件は止まる. 終わると, また鳴らせる
  fireEvent.click(screen.getByRole('button', { name: 'sound: sound/2 を再生' }))
  expect(heard()).toEqual(['/api/sources/s1/items/2/audio?column=sound'])
  fireEvent.ended(container.querySelector('audio')!)
  expect(heard()).toEqual([])
  fireEvent.click(first)
  fireEvent.click(screen.getByRole('button', { name: 'sound: sound/0 を停止' }))
  expect(heard()).toEqual([])

  fireEvent.click(screen.getByRole('button', { name: 'sound: sound/2 を再生' }))
  fireEvent.error(container.querySelector('audio')!)
  expect(screen.getByText('再生できません')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /sound\/2/ })).not.toBeInTheDocument()
  expect(first).toBeInTheDocument()
})

test('写真の一覧で, 組の相手の点群を押すと, 写真と並べて 3D で見せる', async () => {
  const read = vi
    .spyOn(api, 'partner')
    .mockResolvedValue({ count: 4, points: [0, 0, 0, 1, 0, 0, 0, 1, 0], colors: null })
  const rows = mixedRows('image')
  rows.columns[3]!.name = 'scan'
  renderTab('image', rows, null, [
    { name: 'scan', kind: 'pointcloud', column: 'scan', item_steps: [] },
  ])
  // 押すまで点を読まない
  const button = await screen.findByRole('button', { name: 'scan: sound/2 を 3D で見る' })
  expect(screen.getAllByText('相手がありません')).toHaveLength(1)
  expect(read).not.toHaveBeenCalled()

  fireEvent.click(button)
  const dialog = within(screen.getByRole('dialog', { name: '組の画像と点群' }))
  expect(await dialog.findByRole('img', { name: 'scan: sound/2' })).toBeInTheDocument()
  expect(read).toHaveBeenCalledWith('s1', 2, 'scan')
  expect(dialog.getByText(/^点 4 個/)).toBeInTheDocument()
  expect(dialog.getByAltText('photo/2')).toHaveAttribute('src', '/api/sources/s1/items/2')
  fireEvent.click(dialog.getByRole('button', { name: '閉じる' }))
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
})

test('点群の図を, 選んだ点ごとの値で色分けし, 1 点の値が 2 つ以上なら見せる数を選べる', async () => {
  const cloud = { count: 2, points: [0, 0, 0, 1, 0, 0], colors: null }
  const plain = vi.spyOn(api, 'item').mockResolvedValue(cloud)
  const shaded = vi
    .spyOn(api, 'shadedPoints')
    .mockImplementation((_id, _index, column) =>
      Promise.resolve(
        column === 'pressure'
          ? { ...cloud, values: [1.5, null], low: 1.5, high: 1.5, shape: [] }
          : { ...cloud, values: [0, 20], low: 0, high: 20, shape: [2, 3] },
      ),
    )
  const values = ['pressure', 'stress'].map((name) => ({
    name,
    kind: 'array',
    column: name,
    align: true,
  }))
  renderTab(
    'pointcloud',
    {
      total: 1,
      offset: 0,
      columns: ['path', 'points'].map((name) => ({ name, dtype: 'object' })),
      rows: [['shape/0.ply', 2]],
      index: [0],
    },
    null,
    values,
  )
  fireEvent.click(await screen.findByText('shape/0.ply'))
  expect(
    await screen.findByRole('img', { name: 'pressure の色。青が 1.5、赤が 1.5' }),
  ).toBeInTheDocument()
  expect(screen.getByText('灰色の点は、値が数ではありません。')).toBeInTheDocument()
  expect(shaded).toHaveBeenLastCalledWith('s1', 0, 'pressure', null)
  expect(screen.queryByLabelText('見せる数')).not.toBeInTheDocument()

  fireEvent.change(screen.getByLabelText('色で見せる値'), { target: { value: 'stress' } })
  expect(
    await screen.findByRole('img', { name: 'stress の色。青が 0、赤が 20' }),
  ).toBeInTheDocument()
  const parts = screen.getByLabelText('見せる数')
  expect(within(parts).getAllByRole('option')).toHaveLength(7)
  fireEvent.change(parts, { target: { value: '4' } })
  expect(within(parts).getByRole('option', { name: '2 行 2 列の値' })).toHaveProperty(
    'selected',
    true,
  )
  await waitFor(() => expect(shaded).toHaveBeenLastCalledWith('s1', 0, 'stress', 4))

  fireEvent.change(screen.getByLabelText('色で見せる値'), { target: { value: '' } })
  expect(await screen.findByText(/色が無い点群は高さで色付け/)).toBeInTheDocument()
  expect(plain).toHaveBeenCalledWith('s1', 0)
})

test('音声の一覧で, 選んだ音声の下に組の相手の写真を出し, 相手の無い件では無いことを出す', async () => {
  vi.spyOn(api, 'item').mockReturnValue(new Promise(() => undefined))
  renderTab('audio', mixedRows('audio'), null, [
    { name: 'photo', kind: 'image', column: 'photo', item_steps: [] },
  ])
  fireEvent.click(await screen.findByText('sound/0'))
  const picture = await screen.findByAltText('photo: photo/0')
  expect(picture).toHaveAttribute('src', '/api/sources/s1/items/0?column=photo')
  fireEvent.click(screen.getByText('sound/1'))
  expect(await screen.findByText('相手がありません')).toBeInTheDocument()
  expect(screen.queryByAltText('photo: photo/0')).not.toBeInTheDocument()
})
