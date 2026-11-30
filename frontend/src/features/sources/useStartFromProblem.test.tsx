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

/** 殻の下で hook を動かす (殻への知らせを受け取る) */
function renderStart(onProgressChange: () => void, onAdded: () => void) {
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
  const onAdded = vi.fn()
  const { result } = renderStart(onProgressChange, onAdded)
  act(() => result.current.mutate('/work/problem/problem.yaml'))
  await waitFor(() => expect(result.current.isError).toBe(true))
  expect(onProgressChange).not.toHaveBeenCalled()
  act(() => result.current.mutate('/work/problem/problem.yaml'))
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  expect(start).toHaveBeenCalledTimes(2)
  expect(onAdded).toHaveBeenCalledWith(started.source, null)
})
