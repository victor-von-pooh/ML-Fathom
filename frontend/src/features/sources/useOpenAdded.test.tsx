import { QueryClient, QueryClientProvider, useMutation, useQuery } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { Link, MemoryRouter, Route, Routes, useLocation, useParams } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { Source } from '../../api/types'
import { useOpenAdded } from './useOpenAdded'

afterEach(() => {
  vi.restoreAllMocks()
})

const OLD = { id: 'old', name: '前からあるデータ' } as Source
const ADDED = { id: 's1', name: '足したデータ' } as Source

/** 外から解ける Promise */
function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((ok, ng) => {
    resolve = ok
    reject = ng
  })
  return { promise, resolve, reject }
}

/** データの一覧 (一覧を読めたら, 登録のボタンで ADDED を登録して開く) */
function List() {
  const sources = useQuery({ queryKey: ['sources'], queryFn: api.listSources })
  const open = useOpenAdded()
  const add = useMutation({
    mutationFn: () => Promise.resolve(ADDED),
    onSuccess: (source) => open(source),
  })
  if (!sources.data) return null
  return (
    <>
      <button disabled={add.isPending} onClick={() => add.mutate()}>
        {add.isPending ? '読み込み中…' : '登録'}
      </button>
      {/* 一覧に留まったままパスだけを変える (絞り込みの検索の引数などに当たる) */}
      <Link to="/?other">同じ画面の別のパス</Link>
      <Link to="/datasets">データセット</Link>
    </>
  )
}

/** 今のパスを出す */
function Where() {
  const { pathname, search } = useLocation()
  return <output aria-label="パス">{pathname + search}</output>
}

/** データの画面の代わり (データの画面と同じく, 最初に描いたときの一覧から開くデータを探す) */
function Opened({ seen }: { seen: string[] }) {
  const { id = '' } = useParams()
  const sources = useQuery({ queryKey: ['sources'], queryFn: api.listSources })
  const found = sources.data?.some((item) => item.id === id) ?? false
  seen.push(found ? 'found' : 'missing')
  return <p>{found ? 'データの画面' : 'データを開けません'}</p>
}

function renderList(seen: string[]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <Routes>
          <Route path="/" element={<List />} />
          <Route path="/datasets" element={<p>データセットの画面</p>} />
          <Route path="/sources/:id" element={<Opened seen={seen} />} />
        </Routes>
        <Where />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

test('一覧を読み直してから移り, 移った先で「データを開けません」を出さない', async () => {
  const reload = deferred<Source[]>()
  const list = vi
    .spyOn(api, 'listSources')
    .mockResolvedValueOnce([OLD])
    .mockReturnValueOnce(reload.promise)
    .mockResolvedValue([ADDED, OLD])
  const seen: string[] = []
  renderList(seen)
  fireEvent.click(await screen.findByRole('button', { name: '登録' }))
  // 読み直す間は移らず, 登録のボタンは読み込み中のまま (二度押しできない)
  await waitFor(() => expect(list).toHaveBeenCalledTimes(2))
  const button = screen.getByRole('button', { name: '読み込み中…' })
  expect(button).toBeDisabled()
  expect(seen).toEqual([])
  await act(async () => reload.resolve([ADDED, OLD]))
  expect(await screen.findByText('データの画面')).toBeInTheDocument()
  expect(seen).not.toContain('missing')
})

test('読み直しに失敗しても, 足したデータを一覧に入れて移る', async () => {
  vi.spyOn(api, 'listSources')
    .mockResolvedValueOnce([OLD])
    .mockRejectedValue(new Error('読めません'))
  const seen: string[] = []
  renderList(seen)
  fireEvent.click(await screen.findByRole('button', { name: '登録' }))
  expect(await screen.findByText('データの画面')).toBeInTheDocument()
  expect(seen).not.toContain('missing')
})

test.each([
  ['画面を離れたら (部品が外れたら)', 'データセット', '/datasets'],
  ['同じ画面のままパスが変わったら', '同じ画面の別のパス', '/?other'],
])('読み直しを待つ間に%s, 待った後に移らない', async (_, link, path) => {
  const reload = deferred<Source[]>()
  const list = vi
    .spyOn(api, 'listSources')
    .mockResolvedValueOnce([OLD])
    .mockReturnValueOnce(reload.promise)
    .mockResolvedValue([ADDED, OLD])
  const seen: string[] = []
  renderList(seen)
  fireEvent.click(await screen.findByRole('button', { name: '登録' }))
  await waitFor(() => expect(list).toHaveBeenCalledTimes(2))
  fireEvent.click(screen.getByRole('link', { name: link }))
  expect(screen.getByRole('status', { name: 'パス' })).toHaveTextContent(path)
  await act(async () => reload.resolve([ADDED, OLD]))
  // 読み直しが終わった後も, 移った先に留まる
  await act(async () => {})
  expect(screen.getByRole('status', { name: 'パス' })).toHaveTextContent(path)
  expect(seen).toEqual([])
})
