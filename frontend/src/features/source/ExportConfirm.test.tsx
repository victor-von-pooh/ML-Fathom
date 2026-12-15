import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { api } from '../../api/client'
import type { ProjectPlace } from '../../api/types'
import type { Decision } from '../../lib/decisions'
import { Shell } from '../../test/stage'
import { ProjectExport } from './ProjectExport'

beforeAll(() => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

/** 書き出し先 (state が dataset なら前に書き出したデータセットがある) */
const place = (state: ProjectPlace['state']): ProjectPlace => ({
  project: '/work/project',
  dataset: '/work/project/data/dataset',
  state,
  ready: true,
  reason: null,
  stale: false,
  stale_summary: null,
})

/** 残っている決めてほしいこと */
const DECISIONS: Decision[] = [
  { id: 'target', title: '目的変数を選んでください', message: '', choices: [] },
  { id: 'drop:memo', title: 'memo を削除しますか', message: '', choices: [] },
]

/** 書き出しの欄を描いて「学習のプロジェクトへ書き出す」を押す */
async function press(state: ProjectPlace['state'], decisions: Decision[]) {
  vi.spyOn(api, 'project').mockResolvedValue(place(state))
  const exporter = vi.spyOn(api, 'exportProject').mockResolvedValue({
    path: '/work/project/data/dataset',
    info: { format_version: 2, splits: {}, entries: {} },
    hints: null,
  } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <Shell>
          <ProjectExport
            sourceId="s1"
            recipe={{ steps: [] } as never}
            onExported={() => undefined}
            decisions={decisions}
          />
        </Shell>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  return exporter
}

describe('学習のプロジェクトへ書き出す前の確認', () => {
  it('決めてほしいことが残り, 前のデータセットもあるときは, 1 回のダイアログで両方を聞く', async () => {
    const exporter = await press('dataset', DECISIONS)
    const dialog = await screen.findByRole('dialog', { name: '学習のプロジェクトへ書き出す' })
    expect(within(dialog).getByText('決めてほしいことが 2 件残っています')).toBeInTheDocument()
    expect(within(dialog).getByText('目的変数を選んでください')).toBeInTheDocument()
    expect(within(dialog).getByText('memo を削除しますか')).toBeInTheDocument()
    expect(within(dialog).getByText('前に書き出したデータセットを上書きします')).toBeInTheDocument()
    expect(within(dialog).getByText('/work/project/data/dataset')).toBeInTheDocument()

    // 1 回答えれば, 上書きして書き出す (続けて聞かない)
    fireEvent.click(within(dialog).getByRole('button', { name: '上書きして書き出す' }))
    await waitFor(() => expect(exporter).toHaveBeenCalledTimes(1))
    expect(exporter).toHaveBeenCalledWith('s1', expect.anything(), true, [
      { id: 'target', title: '目的変数を選んでください' },
      { id: 'drop:memo', title: 'memo を削除しますか' },
    ])
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('決めてほしいことだけが残るときは, 上書きのことを書かずに「このまま書き出す」で聞く', async () => {
    const exporter = await press('missing', DECISIONS)
    const dialog = await screen.findByRole('dialog', { name: '学習のプロジェクトへ書き出す' })
    expect(within(dialog).getByText('決めてほしいことが 2 件残っています')).toBeInTheDocument()
    expect(within(dialog).queryByText(/上書き/)).not.toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole('button', { name: 'このまま書き出す' }))
    await waitFor(() => expect(exporter).toHaveBeenCalledTimes(1))
    expect(exporter.mock.calls[0]![2]).toBe(false)
  })

  it('前のデータセットだけがあるときは, 上書きだけを聞き, やめると書き出さない', async () => {
    const exporter = await press('dataset', [])
    const dialog = await screen.findByRole('dialog', { name: '学習のプロジェクトへ書き出す' })
    expect(within(dialog).getByText('前に書き出したデータセットを上書きします')).toBeInTheDocument()
    expect(within(dialog).queryByText(/決めてほしいこと/)).not.toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole('button', { name: 'やめる' }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(exporter).not.toHaveBeenCalled()
  })

  it('どちらも当てはまらないときは, ダイアログを出さずに書き出す', async () => {
    const exporter = await press('missing', [])
    await waitFor(() => expect(exporter).toHaveBeenCalledTimes(1))
    expect(exporter.mock.calls[0]![2]).toBe(false)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })
})
