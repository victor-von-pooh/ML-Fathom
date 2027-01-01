// 学習のコードが古いことの知らせを, 問題の設定のカードと書き出す欄で, 同じに出して同じに消すこと
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { ProblemCheck, ProjectPlace, Recipe } from '../../api/types'
import { ProblemCard } from './ProblemCard'
import { ProjectExport } from './ProjectExport'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

/** 表の列を入力データに足した, 音声のレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [{ op: 'standardize', columns: ['声の高さ'] }],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
  materials: [{ name: 'columns', kind: 'table', columns: ['声の高さ'] }],
}

const CHECKED: ProblemCheck = {
  name: '声',
  path: '/work/problem/problem.yaml',
  version: 'abc',
  changes: [],
  conflicts: [],
  choices: [],
}

/** 入力データを反映した後で, 学習のコードはまだ入力データを使わない */
const PLACE: ProjectPlace = {
  project: '/work/project',
  dataset: '/work/project/data/dataset',
  state: 'missing',
  ready: true,
  reason: null,
  stale: false,
  stale_summary: null,
  code: { written: false, reflected: true },
}

/** 書き出し直すように案内する文 */
const ADVICE = /書き出し直してください/
/** 書き出し先と, 食い違いの確認の答え */
const answer = () => ({
  place: vi.spyOn(api, 'project').mockResolvedValue(PLACE),
  check: vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED),
})

/** 画面と同じ設定 (画面に戻っても, 既定では読み直さない) で, カードか書き出す欄を描く */
function show(...parts: ('card' | 'export')[]) {
  vi.spyOn(api, 'exportProject').mockResolvedValue({
    path: PLACE.dataset!,
    info: { format_version: 2, splits: {}, entries: {} },
    hints: null,
  } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  const queries = { refetchOnWindowFocus: false }
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries } })}>
      <MemoryRouter>
        {parts.includes('card') && (
          <ProblemCard
            sourceId="s1"
            recipe={RECIPE}
            latest={RECIPE}
            onRecipe={() => undefined}
            onWritten={() => undefined}
          />
        )}
        {parts.includes('export') && (
          <ProjectExport sourceId="s1" recipe={RECIPE} onExported={() => undefined} />
        )}
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** 書き出して, 結果が出るまで待つ (書き出す欄の案内は, 書き出した後に出る) */
async function exportNow() {
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await screen.findByText(/^学習のプロジェクトへ書き出しました/)
}

/** 届いた答えが画面に出るまで待つ (出ないことを確かめる前に使う) */
const settle = () => act(() => new Promise((resolve) => setTimeout(resolve, 20)))

test.each(['card', 'export'] as const)(
  '別の画面で学習のコードを書き出し直して戻ると, 古い知らせは消える (%s)',
  async (part) => {
    const { place } = answer()
    show(part)
    if (part === 'export') await exportNow()
    expect(await screen.findByText(ADVICE)).toBeInTheDocument()

    place.mockResolvedValue({ ...PLACE, code: { written: true, reflected: true } })
    fireEvent(window, new Event('visibilitychange'))
    await waitFor(() => expect(screen.queryByText(ADVICE)).toBeNull())
  },
)

test('コードを書き出せないレシピでは, カードも書き出す欄も, 書き出し直すようには案内しない', async () => {
  const { check } = answer()
  const message = 'このレシピでは、学習のコードを書き出せません。'
  check.mockResolvedValue({
    ...CHECKED,
    conflicts: [{ level: 'warning', id: 'data.code', message }],
  })
  show('card', 'export')
  await exportNow()
  await settle()
  expect(screen.getByText(message)).toBeInTheDocument()
  expect(screen.queryByText(ADVICE)).toBeNull()
  // 同じレシピの確認は 1 回で足りる
  expect(check).toHaveBeenCalledTimes(1)
})

test('コードを書き出せるかが分かるまでは案内せず, 確かめられなければ案内する', async () => {
  const { check } = answer()
  let refuse: (reason: Error) => void = () => undefined
  check.mockReturnValue(new Promise((_, reject) => (refuse = reject)))
  show('export')
  await exportNow()
  await settle()
  expect(check).toHaveBeenCalled()
  expect(screen.queryByText(ADVICE)).toBeNull()
  refuse(new Error('確かめられない'))
  expect(await screen.findByText(ADVICE)).toBeInTheDocument()
})

test('コードが今の入力データに合っていれば, 書き出す欄は食い違いを確かめない', async () => {
  const { place, check } = answer()
  place.mockResolvedValue({ ...PLACE, code: { written: true, reflected: true } })
  show('export')
  await exportNow()
  await settle()
  expect(check).not.toHaveBeenCalled()
})
