import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { ApiError, api } from '../../api/client'
import type { Source } from '../../api/types'
import { ClearHeader } from './ClearHeader'

afterEach(() => {
  vi.restoreAllMocks()
})

const SHAPED = { header_row: 2, data_start: 4, columns: [0, 1], encoding: 'shift_jis' }

const SOURCE: Source = {
  id: 's1',
  name: 'jma',
  path: '/data/jma.csv',
  loader: 'csv',
  kind: 'table',
  options: { ...SHAPED, header: 0 },
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

function renderClear(source: Source) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ClearHeader source={source} />
    </QueryClientProvider>,
  )
}

test('一緒に使えない header を知らせ, header だけを外して読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue({ ...SOURCE, options: SHAPED })
  renderClear(SOURCE)
  expect(screen.getByText(/見出しの行の指定 \(header: 0\) が残っています。/)).toHaveTextContent(
    'このままでは読めません。',
  )
  fireEvent.click(screen.getByRole('button', { name: '見出しの行の指定を消す' }))
  await waitFor(() => expect(update).toHaveBeenCalledWith('s1', { options: SHAPED }))
})

test('消し終えたら次にすることを出す', async () => {
  vi.spyOn(api, 'updateSource').mockResolvedValue({ ...SOURCE, options: SHAPED })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = (source: Source) => (
    <QueryClientProvider client={client}>
      <ClearHeader source={source} />
    </QueryClientProvider>
  )
  const { rerender } = render(view(SOURCE))
  fireEvent.click(screen.getByRole('button', { name: '見出しの行の指定を消す' }))
  await waitFor(() => expect(api.updateSource).toHaveBeenCalled())
  rerender(view({ ...SOURCE, options: SHAPED }))
  expect(screen.queryByRole('button', { name: '見出しの行の指定を消す' })).not.toBeInTheDocument()
  expect(await screen.findByRole('status')).toHaveTextContent(
    '見出しの行の指定を消して、データを読み直しました。',
  )
})

test.each(['infer', null])('header が %j なら, 読めるが使わない設定と知らせる', (value) => {
  renderClear({ ...SOURCE, options: { ...SHAPED, header: value } })
  const text = screen.getByText(/が残っています。/)
  expect(text).toHaveTextContent(`(header: ${String(value)})`)
  expect(text).toHaveTextContent('決めた読み方では使わない設定です。')
  expect(screen.getByRole('button', { name: '見出しの行の指定を消す' })).toBeInTheDocument()
})

test('読めなかったエラーをボタンの下に出す', async () => {
  vi.spyOn(api, 'updateSource').mockRejectedValue(new ApiError(422, '読めません。'))
  renderClear(SOURCE)
  fireEvent.click(screen.getByRole('button', { name: '見出しの行の指定を消す' }))
  expect(await screen.findByText(/読めません。/)).toBeInTheDocument()
})

test.each([
  ['表に整える設定が無い', { header: 0 }, 'csv'],
  ['header が無い', SHAPED, 'csv'],
  ['csv でない', { ...SHAPED, header: 0 }, 'npy'],
  ['作る列と header だけの', { derive: [{ name: 'wet' }], header: 0 }, 'csv'],
  ['表に整える設定が空の', { header_row: null, columns: [], names: '', header: 0 }, 'csv'],
])('%s ときは何も出さない', (_, options, loader) => {
  const { container } = renderClear({ ...SOURCE, loader, options })
  expect(container).toBeEmptyDOMElement()
})

test('問題から始めたデータではボタンを出さず, 問題の設定で直す案内を出す', () => {
  renderClear({ ...SOURCE, options: { ...SHAPED, header: 'infer' }, problem: '/p/problem.yaml' })
  expect(
    screen.getByText(/見出しの行の指定 \(header: infer\) が残っています。/),
  ).toBeInTheDocument()
  expect(
    screen.getByText('問題の設定の段階の「読み方を変える」で読み方を決め直すと消えます。'),
  ).toBeInTheDocument()
  expect(screen.queryByRole('button')).not.toBeInTheDocument()
})
