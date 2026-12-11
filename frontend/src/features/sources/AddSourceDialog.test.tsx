import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { ApiContext, createApi } from '../../api/client'
import type { Listing } from '../../api/types'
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
