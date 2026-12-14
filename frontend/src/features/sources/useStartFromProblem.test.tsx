import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { ProblemStarted, Source } from '../../api/types'
import { Shell } from '../../test/stage'
import { useStartFromProblem } from './useStartFromProblem'

afterEach(() => {
  vi.restoreAllMocks()
})

/** ML-Studio に載せたとき hook を動かす (ML-Studio への通知を受け取る) */
function renderStart(onProgressChange: () => void, onAdded: () => Promise<void>) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <Shell onProgressChange={onProgressChange}>{children}</Shell>
      </MemoryRouter>
    </QueryClientProvider>
  )
  return renderHook(() => useStartFromProblem({ onAdded }), { wrapper })
}

test('始められたら onProgressChange を呼び, 失敗したら呼ばない', async () => {
  const started: ProblemStarted = {
    source: { id: 's1' } as Source,
    problem: '/work/problem/problem.yaml',
    form: null,
    notes: [],
    tab: null,
  }
  const start = vi
    .spyOn(api, 'startFromProblem')
    .mockRejectedValueOnce(new Error('始められません'))
    .mockResolvedValue(started)
  const onProgressChange = vi.fn()
  const onAdded = vi.fn(() => Promise.resolve())
  const { result } = renderStart(onProgressChange, onAdded)
  act(() => result.current.mutate('/work/problem/problem.yaml'))
  await waitFor(() => expect(result.current.isError).toBe(true))
  expect(onProgressChange).not.toHaveBeenCalled()
  act(() => result.current.mutate('/work/problem/problem.yaml'))
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  expect(start).toHaveBeenCalledTimes(2)
  // 開くタブが無ければ, 進捗の次にすることが指す recipe (② 調整する欄) で開く
  expect(onAdded).toHaveBeenCalledWith(started.source, 'recipe')
})

test('ランキングの反応の表は, 調整する欄の代わりに書き出しのタブを開く', async () => {
  vi.spyOn(api, 'startFromProblem').mockResolvedValue({
    source: { id: 's2', kind: 'reactions' } as Source,
    problem: '/work/problem/problem.yaml',
    form: null,
    notes: [],
    tab: null,
  })
  const onAdded = vi.fn(() => Promise.resolve())
  const { result } = renderStart(() => {}, onAdded)
  act(() => result.current.mutate('/work/problem/problem.yaml'))
  await waitFor(() => expect(onAdded).toHaveBeenCalledTimes(1))
  expect(onAdded).toHaveBeenCalledWith({ id: 's2', kind: 'reactions' }, 'export')
})

test('データの画面へ移るまで (onAdded が解けるまで) isPending のままにする', async () => {
  vi.spyOn(api, 'startFromProblem').mockResolvedValue({
    source: { id: 's1' } as Source,
    problem: '/work/problem/problem.yaml',
    form: null,
    notes: [],
    tab: null,
  })
  let opened!: () => void
  const onAdded = vi.fn(() => new Promise<void>((resolve) => (opened = resolve)))
  const { result } = renderStart(() => {}, onAdded)
  act(() => result.current.mutate('/work/problem/problem.yaml'))
  await waitFor(() => expect(onAdded).toHaveBeenCalledTimes(1))
  expect(result.current.isPending).toBe(true)
  act(() => opened())
  await waitFor(() => expect(result.current.isSuccess).toBe(true))
})
