import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { api } from '../api/client'
import type { StageProgress } from '../api/types'
import { Shell } from '../test/stage'
import { EXPORT_LABEL, isSamePlace, useExportVariant } from './exportVariant'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 進捗を返す API と, ML-Studio で問題を選んだ状態で hook を描く */
function renderVariant(
  next: StageProgress['next'],
  project: string | null = 'p1',
  at = '/sources/s1?tab=recipe&project=p1',
) {
  const progress = vi.spyOn(api, 'progress').mockResolvedValue({
    state: 'none',
    summary: '',
    back: null,
    next,
  } as StageProgress)
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[at]}>
        <Shell project={project}>{children}</Shell>
      </MemoryRouter>
    </QueryClientProvider>
  )
  return { progress, ...renderHook(() => useExportVariant('s1'), { wrapper }) }
}

describe('useExportVariant', () => {
  it('次にすることがこのデータの書き出しなら緑にする (バーがボタンを出さないため)', async () => {
    const { result } = renderVariant({
      label: EXPORT_LABEL,
      detail: '',
      path: '/sources/s1?tab=recipe',
    })
    await waitFor(() => expect(result.current).toBe('primary'))
  })

  it('行き先と違うタブにいるときは, バーが緑のボタンを出すので緑にしない', async () => {
    const { result, progress } = renderVariant(
      { label: EXPORT_LABEL, detail: '', path: '/sources/s1?tab=recipe' },
      'p1',
      '/sources/s1?tab=columns&project=p1',
    )
    await waitFor(() => expect(progress).toHaveBeenCalled())
    expect(result.current).toBe('secondary')
  })

  it('次にすることが別のデータか別の操作なら, ほかの操作の見た目にする', async () => {
    const other = renderVariant({ label: EXPORT_LABEL, detail: '', path: '/sources/s2?tab=recipe' })
    await waitFor(() => expect(other.progress).toHaveBeenCalled())
    expect(other.result.current).toBe('secondary')
    other.unmount()
    const step = renderVariant({
      label: '学習できる形にする手順を作る',
      detail: '',
      path: '/sources/s1?tab=recipe',
    })
    await waitFor(() => expect(step.progress).toHaveBeenCalled())
    expect(step.result.current).toBe('secondary')
  })

  it('問題を選んでいないときは進捗を読まずに緑にする', () => {
    const { result, progress } = renderVariant(null, null)
    expect(result.current).toBe('primary')
    expect(progress).not.toHaveBeenCalled()
  })
})

describe('isSamePlace', () => {
  it('ML-Studio と同じく, 見ない引数と書き順と末尾の / を除いて比べる', () => {
    expect(isSamePlace('/sources/s1/', '?project=p1&tab=recipe', '/sources/s1?tab=recipe')).toBe(
      true,
    )
    expect(isSamePlace('/sources/s1', '?b=2&a=1&part=x', '/sources/s1?a=1&b=2')).toBe(true)
    expect(isSamePlace('/sources/s1', '?tab=columns', '/sources/s1?tab=recipe')).toBe(false)
    expect(isSamePlace('/sources/s1', '?tab=recipe&run=1', '/sources/s1?tab=recipe')).toBe(false)
  })
})
