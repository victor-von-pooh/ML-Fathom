import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, expect, test, vi } from 'vitest'

import { ApiError, api } from '../../api/client'
import type { Source } from '../../api/types'
import { optionName } from '../../lib/names'
import { JMA_SHAPE } from '../../test/shapeSample'
import { ReshapeSource } from './ReshapeSource'

beforeAll(() => {
  // showModal は jsdom に無いので足す
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
})

afterEach(() => {
  vi.restoreAllMocks()
})

const SOURCE: Source = {
  id: 's1',
  name: 'jma',
  path: '/data/jma.csv',
  loader: 'csv',
  kind: 'table',
  options: { ...JMA_SHAPE.options, encoding: 'shift_jis' },
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

function renderReshape(source: Source) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ReshapeSource source={source} />
    </QueryClientProvider>,
  )
}

test('今の読み方で開き, 選んだ読み方で読み直して次にすることを出す', async () => {
  vi.spyOn(api, 'shape').mockResolvedValue({ shape: JMA_SHAPE })
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderReshape(SOURCE)
  fireEvent.click(screen.getByRole('button', { name: '読み方を変える' }))
  expect(await screen.findByText(/今の読み方です。/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'この読み方で読む' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', {
      options: expect.objectContaining({ encoding: 'shift_jis', header_row: 2, data_start: 4 }),
    }),
  )
  expect(await screen.findByRole('status')).toHaveTextContent(
    '新しい読み方でデータを読み直し、分析をやり直しました。',
  )
  expect(screen.getByRole('status')).toHaveTextContent('書き出し直してください。')
})

test('列の名前を変えると文字のまま読む列も付いてきて, 使わなくした列は外したことを伝える', async () => {
  vi.spyOn(api, 'shape').mockResolvedValue({ shape: JMA_SHAPE })
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const written = ['年月日', '降水量の合計(mm)']
  renderReshape({ ...SOURCE, options: { ...SOURCE.options, as_written: written } })
  fireEvent.click(screen.getByRole('button', { name: '読み方を変える' }))
  fireEvent.change(await screen.findByDisplayValue('年月日'), { target: { value: 'day' } })
  fireEvent.click(screen.getAllByRole('checkbox', { checked: true })[1]!)
  fireEvent.click(screen.getByRole('button', { name: 'この読み方で読む' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', {
      options: expect.objectContaining({ names: ['day'], as_written: ['day'] }),
    }),
  )
  expect(await screen.findByRole('status')).toHaveTextContent(
    `新しい読み方に無い列（降水量の合計(mm)）は、「${optionName('as_written')}」から外しました。`,
  )
})

test('読めなかったエラーはダイアログの中に出し, 閉じない', async () => {
  vi.spyOn(api, 'shape').mockResolvedValue({ shape: JMA_SHAPE })
  vi.spyOn(api, 'updateSource').mockRejectedValue(new Error('列 x がありません。'))
  renderReshape(SOURCE)
  fireEvent.click(screen.getByRole('button', { name: '読み方を変える' }))
  fireEvent.click(await screen.findByRole('button', { name: 'この読み方で読む' }))
  expect(await screen.findByText('列 x がありません。')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'この読み方で読む' })).toBeInTheDocument()
})

test('読み込みの設定で選んだ区切り文字と文字コードで案を求める', async () => {
  const shape = vi.spyOn(api, 'shape').mockResolvedValue({ shape: JMA_SHAPE })
  renderReshape({ ...SOURCE, options: { ...SOURCE.options, sep: ';' } })
  fireEvent.click(screen.getByRole('button', { name: '読み方を変える' }))
  await waitFor(() =>
    expect(shape).toHaveBeenCalledWith('/data/jma.csv', { sep: ';', encoding: 'shift_jis' }),
  )
})

test('選んだ区切り文字で案を求められないときは, 選び直す案内を出して開かない', async () => {
  vi.spyOn(api, 'shape').mockRejectedValue(
    new ApiError(422, '区切り文字「\\s+」は使えません。区切り文字は 1 文字で選んでください。'),
  )
  renderReshape({ ...SOURCE, options: { ...SOURCE.options, sep: '\\s+' } })
  fireEvent.click(screen.getByRole('button', { name: '読み方を変える' }))
  expect(await screen.findByText(/区切り文字は 1 文字で選んでください/)).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'この読み方で読む' })).toBeNull()
})

test('案が無いファイルは理由を出して開かない', async () => {
  vi.spyOn(api, 'shape').mockResolvedValue({ shape: null })
  renderReshape({ ...SOURCE, options: {} })
  fireEvent.click(screen.getByRole('button', { name: '読み方を変える' }))
  expect(await screen.findByText(/表の形の行が見つからない/)).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'この読み方で読む' })).toBeNull()
})

test('問題から始めたデータと csv でないデータには出さない', () => {
  const { unmount } = renderReshape({ ...SOURCE, problem: '/work/problem.yaml' })
  expect(screen.queryByRole('button', { name: '読み方を変える' })).toBeNull()
  expect(screen.getByText(/問題の設定の段階の「読み方を変える」で変えます/)).toBeInTheDocument()
  unmount()
  renderReshape({ ...SOURCE, loader: 'parquet' })
  expect(screen.queryByRole('button', { name: '読み方を変える' })).toBeNull()
})
