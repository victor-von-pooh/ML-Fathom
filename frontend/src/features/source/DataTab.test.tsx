import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { Rows } from '../../api/types'
import { DataTab } from './DataTab'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 区間の列のある音声の表 */
const ROWS: Rows = {
  total: 2,
  offset: 0,
  columns: [
    { name: 'path', dtype: 'str' },
    { name: 'segments', dtype: 'str' },
  ],
  rows: [
    [
      'c0.wav',
      '[{"start": 0.1, "end": 0.8, "label": "speech"}, {"start": 0.5, "end": 1.2, "label": "music"}]',
    ],
    ['c1.wav', '[]'],
  ],
  index: [0, 1],
}

function renderTab(segmentsColumn: string | null) {
  vi.spyOn(api, 'rows').mockResolvedValue(ROWS)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <DataTab sourceId="s1" segmentsColumn={segmentsColumn} />
    </QueryClientProvider>,
  )
}

test('音声の区間の列は, JSON の文字でなく区間の数と区間の要約で出し, 全ての区間を title に出す', async () => {
  renderTab('segments')
  const cell = await screen.findByText('2 区間: speech 0.1–0.8 秒、music 0.5–1.2 秒')
  expect(cell).toHaveAttribute('title', 'speech 0.1–0.8 秒\nmusic 0.5–1.2 秒')
  expect(screen.getByText('区間なし')).toBeInTheDocument()
  expect(screen.queryByText(/"start"/)).toBeNull()
})

test('区間の表を読んでいなければ, 同じ名前の列も文字のまま出す', async () => {
  renderTab(null)
  expect(await screen.findByText('[]')).toBeInTheDocument()
})
