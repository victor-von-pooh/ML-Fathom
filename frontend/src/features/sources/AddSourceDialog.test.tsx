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

/** 結果を finish まで待たせる Finder のダイアログ (選んだ場所か, 選ばずに閉じたら null を返す) */
function heldFinder() {
  let finish: (path: string | null) => void = () => undefined
  const answer = vi.fn(
    () =>
      new Promise<{ path: string | null }>((resolve) => {
        finish = (path) => resolve({ path })
      }),
  )
  return { answer, finish: (path: string | null) => finish(path) }
}

/**
 * /d/a.csv だけがあるフォルダでダイアログを開く. available は Finder を使えるか, choose は
 * Finder のダイアログを開く API
 */
function renderWithFinder(
  available: boolean,
  choose: (kind: string) => Promise<{ path: string | null }>,
  mode: 'data' | 'problem' = 'data',
) {
  const stopFinder = vi.fn(() => Promise.resolve({ stopped: true }))
  const chooseInFinder = vi.fn(choose)
  const detect = vi.fn(() => Promise.resolve([{ loader: 'csv', kind: 'table', score: 0.6 }]))
  const finder = vi.fn(() => Promise.resolve({ available }))
  const api = {
    ...createApi('/api'),
    browse: () =>
      Promise.resolve<Listing>({
        path: '/d',
        parent: '/',
        home: '/home/u',
        entries: [{ name: 'a.csv', path: '/d/a.csv', is_dir: false, size: 100 }],
      }),
    problems: () => Promise.resolve({ root: '/p', problems: [], error: null }),
    detect,
    check: () => Promise.resolve(readable),
    finder,
    chooseInFinder,
    stopFinder,
  }
  const view = render(
    <MemoryRouter>
      <QueryClientProvider
        client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
      >
        <ApiContext.Provider value={api}>
          <AddSourceDialog
            onClose={() => undefined}
            onAdded={() => Promise.resolve()}
            mode={mode}
          />
        </ApiContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>,
  )
  return { ...view, finder, chooseInFinder, stopFinder, detect }
}

it('Finder を使えるときはファイルとフォルダのボタンを出し, 選んだ場所を一覧で選んだのと同じに扱う', async () => {
  const { chooseInFinder, detect } = renderWithFinder(true, () =>
    Promise.resolve({ path: '/Users/u/images' }),
  )
  expect(
    await screen.findByRole('button', { name: 'Finder で選ぶ (ファイル)' }),
  ).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'Finder で選ぶ (フォルダ)' }))
  expect(await screen.findByLabelText('選んだ場所')).toHaveTextContent('/Users/u/images')
  expect(chooseInFinder).toHaveBeenCalledWith('folder')
  await waitFor(() => expect(detect).toHaveBeenCalledWith('/Users/u/images'))
})

it('問題から始めるときも Finder のボタンを出す', async () => {
  const { chooseInFinder } = renderWithFinder(
    true,
    () => Promise.resolve({ path: '/Users/u/problem.yaml' }),
    'problem',
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Finder で選ぶ (ファイル)' }))
  expect(await screen.findByLabelText('選んだ場所')).toHaveTextContent('/Users/u/problem.yaml')
  expect(chooseInFinder).toHaveBeenCalledWith('file')
})

it('Finder のダイアログを待っている間は一覧から選べず, 「やめる」で閉じる', async () => {
  const held = heldFinder()
  const { stopFinder } = renderWithFinder(true, held.answer)
  const entry = await screen.findByRole('button', { name: /a\.csv/ })
  fireEvent.click(await screen.findByRole('button', { name: 'Finder で選ぶ (ファイル)' }))
  expect(
    await screen.findByText('Finder のダイアログが開いています。選ぶか閉じてください。'),
  ).toBeInTheDocument()
  expect(entry).toBeDisabled()
  expect(screen.getByRole('button', { name: 'このフォルダを選ぶ' })).toBeDisabled()
  expect(screen.getByRole('button', { name: '移動' })).toBeDisabled()
  fireEvent.click(entry)
  expect(screen.queryByLabelText('選んだ場所')).toBeNull()

  // 閉じると待っている呼び出しは null を返し, 選びは変わらない
  fireEvent.click(screen.getByRole('button', { name: 'やめる' }))
  await waitFor(() => expect(stopFinder).toHaveBeenCalledTimes(1))
  await act(async () => held.finish(null))
  await waitFor(() => expect(entry).toBeEnabled())
  expect(screen.queryByLabelText('選んだ場所')).toBeNull()
})

it('Finder のダイアログを待っている間は, 選んだ場所の登録も止める', async () => {
  const held = heldFinder()
  renderWithFinder(true, held.answer)
  fireEvent.click(await screen.findByRole('button', { name: /a\.csv/ }))
  const register = await screen.findByRole('button', { name: '登録' })
  await waitFor(() => expect(register).toBeEnabled())
  fireEvent.click(screen.getByRole('button', { name: 'Finder で選ぶ (ファイル)' }))
  await screen.findByText('Finder のダイアログが開いています。選ぶか閉じてください。')
  expect(register).toBeDisabled()
  await act(async () => held.finish(null))
  await waitFor(() => expect(register).toBeEnabled())
})

it('待っている間にダイアログを閉じると Finder も閉じ, 後で返った場所は使わない', async () => {
  const held = heldFinder()
  const { stopFinder, detect, unmount } = renderWithFinder(true, held.answer)
  fireEvent.click(await screen.findByRole('button', { name: 'Finder で選ぶ (ファイル)' }))
  await screen.findByText('Finder のダイアログが開いています。選ぶか閉じてください。')
  unmount()
  expect(stopFinder).toHaveBeenCalledTimes(1)
  await act(async () => held.finish('/Users/u/late.csv'))
  expect(detect).not.toHaveBeenCalled()
})

it('Finder のエラーは文をそのまま出し, 選びは変えない', async () => {
  const detail = 'Finder のダイアログがもう開いています。先にそちらで選ぶか閉じてください。'
  renderWithFinder(true, () => Promise.reject(new ApiError(409, detail)))
  fireEvent.click(await screen.findByRole('button', { name: 'Finder で選ぶ (ファイル)' }))
  expect(await screen.findByText(detail)).toBeInTheDocument()
  expect(screen.queryByLabelText('選んだ場所')).toBeNull()
})

it('Finder を使えないときはボタンを出さない', async () => {
  const { finder } = renderWithFinder(false, () => Promise.resolve({ path: null }))
  expect(await screen.findByRole('button', { name: /a\.csv/ })).toBeInTheDocument()
  await waitFor(() => expect(finder).toHaveBeenCalledTimes(1))
  await act(async () => undefined)
  expect(screen.queryByRole('button', { name: /Finder で選ぶ/ })).toBeNull()
})
