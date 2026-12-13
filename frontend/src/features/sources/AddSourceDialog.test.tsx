import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { ApiContext, ApiError, createApi } from '../../api/client'
import type { DataCheck, Listing, Shape, Source } from '../../api/types'
import { JMA_SHAPE } from '../../test/shapeSample'
import { AddSourceDialog } from './AddSourceDialog'

beforeAll(() => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
})

afterEach(() => cleanup())

/** フォルダの一覧 (中身は空) */
const listing = (path: string): Listing => ({ path, parent: '/', home: '/home/u', entries: [] })

it('「移動」で打った場所を調べている間は, 「このフォルダを選ぶ」も「移動」も Enter も効かない', async () => {
  // 打った場所の最初の問い合わせだけを finish まで待たせる
  let finish: () => void = () => undefined
  const asked: string[] = []
  const browse = vi.fn((path: string) => {
    asked.push(path)
    if (path === '/data/sub' && asked.filter((p) => p === path).length === 1)
      return new Promise<Listing>((resolve) => {
        finish = () => resolve(listing(path))
      })
    return Promise.resolve(listing(path === '~' ? '/home/u' : path))
  })
  const api = { ...createApi('/api'), browse }
  render(
    <MemoryRouter>
      <QueryClientProvider
        client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
      >
        <ApiContext.Provider value={api}>
          <AddSourceDialog onClose={() => undefined} onAdded={() => Promise.resolve()} />
        </ApiContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>,
  )
  const here = (await screen.findByRole('button', {
    name: 'このフォルダを選ぶ',
  })) as HTMLButtonElement
  await waitFor(() => expect(here.disabled).toBe(false))

  // 待っている間は押せず, Enter でもう一度問い合わせない
  const input = screen.getByLabelText('フォルダのパス')
  fireEvent.change(input, { target: { value: '/data/sub' } })
  fireEvent.click(screen.getByRole('button', { name: '移動' }))
  await waitFor(() => expect(here.disabled).toBe(true))
  const move = screen.getByRole('button', { name: '移動' }) as HTMLButtonElement
  expect(move.disabled).toBe(true)
  fireEvent.submit(input.closest('form')!)
  expect(asked.filter((p) => p === '/data/sub')).toHaveLength(1)

  // 返ったら移った先のフォルダを選べる
  act(() => finish())
  await waitFor(() => expect(here.disabled).toBe(false))
  fireEvent.click(here)
  expect(await screen.findByLabelText('選んだ場所')).toHaveTextContent('/data/sub')
})

/** 選んだ CSV を確かめた結果 (読めそう) */
const readable: DataCheck = {
  readable: true,
  reason: null,
  notes: [],
  bytes: 100,
  files: 1,
  truncated: false,
  seconds: [0, 0],
  memory: [0, 0],
  loader: 'csv',
} as DataCheck

/**
 * /d/weather.csv だけがあるフォルダで, そのファイルを選んで「登録」を押す.
 * shape は読み方の案, create は登録の API
 */
async function register(
  shape: Shape | null,
  create: (body: unknown) => Promise<Source>,
  loader = 'csv',
) {
  const added = vi.fn(() => Promise.resolve())
  const createSource = vi.fn(create)
  const askShape = vi.fn(() => Promise.resolve({ shape }))
  const api = {
    ...createApi('/api'),
    browse: () =>
      Promise.resolve<Listing>({
        path: '/d',
        parent: '/',
        home: '/home/u',
        entries: [{ name: 'weather.csv', path: '/d/weather.csv', is_dir: false, size: 100 }],
      }),
    detect: () => Promise.resolve([{ loader, kind: 'table', score: 0.6 }]),
    check: () => Promise.resolve(readable),
    shape: askShape,
    createSource,
  }
  render(
    <MemoryRouter>
      <QueryClientProvider
        client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
      >
        <ApiContext.Provider value={api}>
          <AddSourceDialog onClose={() => undefined} onAdded={added} />
        </ApiContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>,
  )
  fireEvent.click(await screen.findByRole('button', { name: /weather\.csv/ }))
  const button = await screen.findByRole('button', { name: '登録' })
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.click(button)
  return { added, createSource, askShape }
}

/** 登録できたデータ */
const source = { id: 's1', name: 'weather.csv' } as Source

it('表として読めない形の CSV は, 読み方を決めるダイアログを出し, 決めた読み方で登録する', async () => {
  const { added, createSource } = await register(JMA_SHAPE, () => Promise.resolve(source))
  expect(await screen.findByText(/そのままでは表として読めません/)).toBeInTheDocument()
  expect(createSource).not.toHaveBeenCalled()

  // 「やめる」でファイルを選ぶダイアログに戻る
  fireEvent.click(screen.getByRole('button', { name: 'やめる' }))
  fireEvent.click(await screen.findByRole('button', { name: '登録' }))
  fireEvent.click(await screen.findByRole('button', { name: 'この読み方で読む' }))
  await waitFor(() => expect(added).toHaveBeenCalledWith(source))
  expect(createSource).toHaveBeenCalledWith({
    path: '/d/weather.csv',
    loader: 'csv',
    options: JMA_SHAPE.options,
  })
})

it('普通の CSV は, 今までどおりダイアログを出さずに登録する', async () => {
  const { added, createSource } = await register({ ...JMA_SHAPE, needed: false }, () =>
    Promise.resolve(source),
  )
  await waitFor(() => expect(added).toHaveBeenCalledWith(source))
  expect(createSource).toHaveBeenCalledWith({ path: '/d/weather.csv', loader: undefined })
  expect(screen.queryByText(/読み方を決める/)).not.toBeInTheDocument()
})

it('案が要らないはずの CSV でも, 読めなければエラーの文を添えて読み方を決めるダイアログを出す', async () => {
  let first = true
  const { added } = await register({ ...JMA_SHAPE, needed: false }, () => {
    if (!first) return Promise.resolve(source)
    first = false
    return Promise.reject(new ApiError(422, '読み込めませんでした: 列の数が合いません。'))
  })
  expect(await screen.findByText('読み込めませんでした: 列の数が合いません。')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'この読み方で読む' }))
  await waitFor(() => expect(added).toHaveBeenCalledWith(source))
})

it('csv で読まないファイルは, 読み方の案を問い合わせずに登録する', async () => {
  const { added, createSource, askShape } = await register(
    JMA_SHAPE,
    () => Promise.resolve(source),
    'parquet',
  )
  await waitFor(() => expect(added).toHaveBeenCalledWith(source))
  expect(askShape).not.toHaveBeenCalled()
  expect(createSource).toHaveBeenCalledWith({ path: '/d/weather.csv', loader: undefined })
})
