import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { api, ApiError } from '../../api/client'
import type { ColumnInfo, GroupProblem, Profile, ProjectPlace, Recipe } from '../../api/types'
import type { StageValue } from '../../lib/stage'
import { Shell } from '../../test/stage'
import { RecipeTab } from './RecipeTab'

beforeEach(() => {
  window.localStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
})

/** 問題の設定から始めた, 目的の列の無い表のレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: null,
  task: 'none',
  steps: [],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
}

/** 数の列 2 つの表の分析 */
const PROFILE = {
  summary: { kind: 'table', rows: 10, roles: {}, has_items: false },
  overview: { roles: {} },
  columns: {
    spend: { dtype: 'float64', kind: 'numeric' } as unknown as ColumnInfo,
    visits: { dtype: 'float64', kind: 'numeric' } as unknown as ColumnInfo,
  },
  correlations: { columns: [], pearson: [], spearman: [] },
  associations: { columns: [], cramers_v: [] },
  target: null,
  timeseries: null,
  findings: [],
} as unknown as Profile

const PLACE: ProjectPlace = {
  project: '/work/project',
  dataset: '/work/project/data/dataset',
  state: 'missing',
  ready: true,
  reason: null,
  stale: false,
  stale_summary: null,
}

/** 群分けのタブが読む答え (group が null ならまとめるでない) */
function linked(group: GroupProblem['group']): GroupProblem {
  return { name: '問題', path: '/work/problem/problem.yaml', group, project: null }
}

/** 他の API は答えずに待たせ, 前処理のタブを描く */
function renderTab(shell: Partial<StageValue> = {}) {
  vi.spyOn(api, 'recipe').mockResolvedValue(RECIPE)
  vi.spyOn(api, 'preview').mockReturnValue(new Promise(() => undefined))
  // 書き出し先の様子を決めたテストはそのまま使う
  if (!vi.isMockFunction(api.project)) vi.spyOn(api, 'project').mockResolvedValue(PLACE)
  const check = vi.spyOn(api, 'checkProblem').mockResolvedValue({
    name: '問題',
    path: '/work/problem/problem.yaml',
    version: 'abc',
    changes: [],
    conflicts: [],
    choices: [],
  })
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/sources/s1?tab=recipe']}>
        <Shell {...shell}>
          <RecipeTab
            sourceId="s1"
            sourceName="表"
            sourcePath="/work/table.csv"
            profile={PROFILE}
            target={null}
            steps={[]}
            kind="table"
            itemSteps={[]}
            loader="csv"
            options={{}}
            problem="/work/problem/problem.yaml"
          />
        </Shell>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return check
}

test('受け持ちを読み込む間は, 確かめのカードも学習のプロジェクトへの書き出しも出さず確かめない', async () => {
  vi.spyOn(api, 'groupProblem').mockReturnValue(new Promise(() => undefined))
  const check = renderTab()
  expect(await screen.findByText('問題を読んでいます')).toBeTruthy()
  expect(screen.queryByText('問題との食い違いはありません.')).toBeNull()
  expect(screen.queryByRole('button', { name: '問題に書き戻す' })).toBeNull()
  expect(screen.queryByText('学習のプロジェクトへ書き出す')).toBeNull()
  expect(check).not.toHaveBeenCalled()
})

test('まとめるなら, 確かめずに案内を出し, 学習のプロジェクトへの書き出しを出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(
    linked({
      columns: ['spend'],
      id: null,
      k: 3,
      stability: 'seed',
      stability_label: '種を変えて作り直す',
    }),
  )
  const check = renderTab()
  expect(await screen.findByRole('link', { name: '群分けのタブへ移る' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: '問題に書き戻す' })).toBeNull()
  expect(screen.queryByText('学習のプロジェクトへ書き出す')).toBeNull()
  expect(check).not.toHaveBeenCalled()
})

test('まとめるでなければ, 今までどおり確かめのカードと学習のプロジェクトへの書き出しを出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const check = renderTab()
  expect(await screen.findByText('問題との食い違いはありません.')).toBeTruthy()
  expect(check).toHaveBeenCalled()
  expect(screen.getByRole('button', { name: '問題に書き戻す' })).toBeTruthy()
  expect(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeTruthy()
  expect(screen.queryByRole('link', { name: '群分けのタブへ移る' })).toBeNull()
})

test('受け持ちを読めなければ, 今までどおり確かめのカードが理由を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockRejectedValue(new ApiError(422, '問題を読めません'))
  const check = renderTab()
  // 確かめも同じ理由で断る (カードが理由を出す)
  check.mockRejectedValue(new ApiError(422, '問題を読めません'))
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(screen.getByRole('alert').textContent).toContain('問題を読めません')
  expect(check).toHaveBeenCalled()
  expect(screen.queryByRole('link', { name: '群分けのタブへ移る' })).toBeNull()
})

test('学習のプロジェクトへ書き出した後に, 次の段階へのボタンを出し, 進みを知らせ, 失敗では知らせない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const exporter = vi
    .spyOn(api, 'exportProject')
    .mockRejectedValueOnce(new ApiError(500, '書けません'))
    .mockResolvedValue({
      path: PLACE.dataset!,
      info: { format_version: 2, splits: {}, entries: {} },
      hints: null,
    } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  const onStageChange = vi.fn()
  const onProgressChange = vi.fn()
  renderTab({ onStageChange, nextStage: 'model', onProgressChange })
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()

  fireEvent.click(button)
  await screen.findAllByRole('alert')
  expect(exporter).toHaveBeenCalledTimes(1)
  expect(onProgressChange).not.toHaveBeenCalled()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()

  fireEvent.click(button)
  fireEvent.click(await screen.findByRole('button', { name: 'モデルの作成・選定の段階へ' }))
  expect(onProgressChange).toHaveBeenCalledTimes(1)
  expect(onStageChange).toHaveBeenCalledWith('model')
})

test('書き出した後は, nextStage が null ならボタンを出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  vi.spyOn(api, 'exportProject').mockResolvedValue({
    path: PLACE.dataset!,
    info: { format_version: 2, splits: {}, entries: {} },
    hints: null,
  } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  renderTab({ onStageChange: () => {}, nextStage: null })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await screen.findByText(/学習のプロジェクトへ書き出しました/)
  expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
})

test('書き出した後に答えが変わっていれば古い旨を出し, 書き出し直すと消え, 読み直しの失敗では出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const stale = '書き出した後に問題の答えが変わりました (上書きして書き出し直してください)'
  const read = vi
    .spyOn(api, 'project')
    .mockResolvedValue({ ...PLACE, state: 'dataset', stale: true, stale_summary: stale })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  vi.spyOn(api, 'exportProject').mockResolvedValue({
    path: PLACE.dataset!,
    info: { format_version: 2, splits: {}, entries: {} },
    hints: null,
  } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  const onProgressChange = vi.fn()
  renderTab({ onProgressChange })
  expect(await screen.findByText(stale)).toBeInTheDocument()

  // 書き出し直すと読み直した様子から消える
  read.mockResolvedValue({ ...PLACE, state: 'dataset' })
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(screen.queryByText(stale)).not.toBeInTheDocument())
  expect(onProgressChange).toHaveBeenCalledTimes(1)
})

test('書き出し先の様子を読めない間は, 前に読んだ古い旨を出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const stale = '書き出した後に問題の答えが変わりました (上書きして書き出し直してください)'
  const read = vi
    .spyOn(api, 'project')
    .mockResolvedValue({ ...PLACE, state: 'dataset', stale: true, stale_summary: stale })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  vi.spyOn(api, 'exportProject').mockResolvedValue({
    path: PLACE.dataset!,
    info: { format_version: 2, splits: {}, entries: {} },
    hints: null,
  } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  renderTab()
  expect(await screen.findByText(stale)).toBeInTheDocument()

  // 書き出した後の読み直しが失敗すると, 前の data が残っても文は出さない
  read.mockRejectedValue(new ApiError(500, '読めません'))
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(screen.queryByText(stale)).not.toBeInTheDocument())
  expect(await screen.findAllByRole('alert')).not.toHaveLength(0)
})
