import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { LoaderInfo, Source } from '../../api/types'
import { LoaderOptions } from './LoaderOptions'

afterEach(() => {
  vi.restoreAllMocks()
})

const SOURCE: Source = {
  id: 's1',
  name: 'pictures',
  path: '/data/pictures',
  loader: 'image_folder',
  kind: 'image',
  options: {},
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

const LOADER: LoaderInfo = {
  name: 'image_folder',
  kind: 'image',
  extensions: ['.png'],
  options: { digest: '中身の hash を求めるか', follow_links: '外を指すリンクの先も読むか' },
  description: '画像',
}

function renderOptions(source: Source) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <LoaderOptions source={source} loader={LOADER} />
    </QueryClientProvider>,
  )
}

test('follow_links を選んで真偽の値で読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions(SOURCE)
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByLabelText('外を指すリンクの先も読む')
  expect(field.tagName).toBe('SELECT')
  expect(field).toHaveValue('')
  expect(field).toHaveAccessibleDescription('外を指すリンクの先も読むか')
  fireEvent.change(field, { target: { value: 'true' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { follow_links: true } }),
  )
})

test('文字で保存した真偽の設定も選んだ形で出し, 既定に戻すと外す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions({ ...SOURCE, options: { follow_links: ' Yes ', digest: false } })
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('外を指すリンクの先も読む')).toHaveValue('true')
  expect(screen.getByLabelText('中身のハッシュを求める')).toHaveValue('false')
  fireEvent.change(screen.getByLabelText('外を指すリンクの先も読む'), { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() => expect(update).toHaveBeenCalledWith('s1', { options: { digest: false } }))
})

test.each([
  [true, 'true'],
  [false, 'false'],
  [' ON ', 'true'],
  ['Off', 'false'],
  ['', 'false'],
  [1, 'true'],
  [0, 'false'],
  [null, 'false'],
])('保存した %j を ML-EDA と同じく %s と出す', (value, shown) => {
  renderOptions({ ...SOURCE, options: { follow_links: value } })
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('外を指すリンクの先も読む')).toHaveValue(shown)
})

test('知らない文字は書いてある文字のまま選択肢に出し, 変えなければ送らない', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions({ ...SOURCE, options: { follow_links: 'maybe' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByLabelText('外を指すリンクの先も読む')
  expect(field).toHaveValue('maybe')
  expect(screen.getByRole('option', { name: 'maybe' })).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('中身のハッシュを求める'), { target: { value: 'false' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', {
      options: { follow_links: 'maybe', digest: false },
    }),
  )
})

test('読み方を決めた CSV は, 表に整える設定を出さずにそのまま残して読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const shaped = {
    header_row: 3,
    data_start: 6,
    columns: [0, 4],
    names: ['date', 'rain'],
    headers: ['年月日', '降水量の合計(mm)'],
    derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }],
  }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...SOURCE, loader: 'csv', kind: 'table', options: shaped }}
        loader={{
          name: 'csv',
          kind: 'table',
          extensions: ['.csv'],
          options: {
            sep: '区切り文字',
            header: 'ヘッダーの行',
            header_row: '列の名前の行',
            columns: '使う列',
            derive: '作る列',
          },
          description: '表',
        }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.queryByLabelText('header_row')).not.toBeInTheDocument()
  expect(screen.queryByLabelText('derive')).not.toBeInTheDocument()
  // 表に整える設定と一緒に使えない header も出さない
  expect(screen.queryByLabelText('header')).not.toBeInTheDocument()
  expect(screen.getByText(/「読み方を決める」で決めたまま読みます/)).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('区切り文字'), { target: { value: ';' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { ...shaped, sep: ';' } }),
  )
})

test('npy の columns は, 表に整える設定と同じ名前でも欄に出す', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...SOURCE, loader: 'npy', kind: 'table', options: { columns: ['a', 'b'] } }}
        loader={{
          name: 'npy',
          kind: 'table',
          extensions: ['.npy'],
          options: { columns: '列の名前' },
          description: '配列',
        }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('列の名前')).toHaveValue('["a","b"]')
  expect(screen.queryByText(/「読み方を決める」で決めたまま読みます/)).not.toBeInTheDocument()
})

test('作る列だけの CSV は, ML-EDA が使う header の欄を出す', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{
          ...SOURCE,
          loader: 'csv',
          kind: 'table',
          options: {
            header: 0,
            derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }],
          },
        }}
        loader={{
          name: 'csv',
          kind: 'table',
          extensions: ['.csv'],
          options: { header: 'ヘッダーの行', derive: '作る列' },
          description: '表',
        }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByTitle('header')).toBeInTheDocument()
  expect(screen.queryByTitle('derive')).not.toBeInTheDocument()
})
