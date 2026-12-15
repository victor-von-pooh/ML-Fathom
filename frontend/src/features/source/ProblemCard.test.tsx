import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import { Shell } from '../../test/stage'
import type { GroupProblem, ProblemCheck, Recipe } from '../../api/types'
import { GroupProblemNote, ProblemCard } from './ProblemCard'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 作るものが表の問題の設定から始めた, 目的の列の無いレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: null,
  task: 'none',
  steps: [{ op: 'drop_columns', columns: ['id'] }],
  split: { method: 'random', valid: 0.15, test: 0.15, seed: 0 },
}

const CHECKED: ProblemCheck = {
  name: '顧客の表',
  path: '/work/problem/problem.yaml',
  version: 'abc',
  changes: [],
  conflicts: [],
  choices: [],
}

/** カードを描く */
function renderCard(notes?: string[], onRecipe: (recipe: Recipe) => void = () => undefined) {
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <ProblemCard
        sourceId="s1"
        notes={notes}
        recipe={RECIPE}
        latest={RECIPE}
        onRecipe={onRecipe}
        onWritten={() => undefined}
      />
    </QueryClientProvider>,
  )
}

test('始めたときの通知を並べ, 食い違いが無ければ反映できる', async () => {
  const call = vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  renderCard(['書き出した列を全て作ります。ID のような列は drop_columns で削除してください'])
  const notes = screen.getByRole('region', { name: '始めたときの通知' })
  expect(within(notes).getByText(/ID のような列は drop_columns/)).toBeTruthy()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(call).toHaveBeenCalledWith('s1', RECIPE)
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  expect((button as HTMLButtonElement).disabled).toBe(false)
})

test('問題の設定の場所は, たたんだ「問題の設定の場所」の中に出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  renderCard()
  const summary = await screen.findByText('問題の設定の場所')
  const details = summary.closest('details')
  expect(details).toBeTruthy()
  expect(details?.open).toBe(false)
  expect(within(details as HTMLElement).getByText(CHECKED.path)).toBeTruthy()
})

test('反映する差が無ければ, 食い違いが無いことだけを出し, 反映のボタンを出さない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ ...CHECKED, differs: false })
  renderCard()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(screen.queryByRole('button', { name: '問題の設定に反映する' })).toBeNull()
})

test('差が無くても, エラーの食い違いがあれば反映のボタンを押せないまま出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    differs: false,
    conflicts: [{ level: 'error', id: 'x', message: '使ってはいけない列を使っています' }],
  })
  renderCard()
  const button = await screen.findByRole('button', { name: '問題の設定に反映する' })
  expect((button as HTMLButtonElement).disabled).toBe(true)
  expect(screen.getByText('エラーの食い違いを直すと反映できます。')).toBeTruthy()
})

test('通知が無ければ通知の欄を出さない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  renderCard()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(screen.queryByRole('region', { name: '始めたときの通知' })).toBeNull()
})

test('分かる列をレシピで削除していれば, 食い違いとして聞き, レシピで使うはその場で削除を外す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    choices: [
      {
        column: 'id',
        options: ['use', 'unknown'],
        message:
          'id は問題では予測の時点で分かる列ですが、レシピで削除しているので、学習に使いません。',
      },
    ],
  })
  const onRecipe = vi.fn()
  renderCard(undefined, onRecipe)
  expect(await screen.findByText(/レシピで削除しているので/)).toBeTruthy()
  expect(screen.queryByText('問題との食い違いはありません。')).toBeNull()
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  expect((button as HTMLButtonElement).disabled).toBe(true)

  // レシピで使うは編集中のレシピから削除を外す (答えとしては記録しない)
  fireEvent.click(screen.getByRole('button', { name: 'レシピで使う' }))
  expect(onRecipe).toHaveBeenCalledWith({ ...RECIPE, steps: [] })
  expect((button as HTMLButtonElement).disabled).toBe(true)

  // 分からない列にするは答えとして選び, 反映できるようになる
  fireEvent.click(screen.getByRole('button', { name: '予測の時点で分からない列にする' }))
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
})

/** クラスタリングの問題の設定 (群分けのタブが読むもの) */
const GROUPED: GroupProblem = {
  name: '客のグループ',
  path: '/work/group/problem.yaml',
  group: {
    columns: ['spend', 'visits'],
    id: 'member',
    k: 3,
    stability: 'seed',
    stability_label: '種を変えて作り直す',
  },
  project: null,
}

test('クラスタリングの問題は, エラーでなく案内を出してグループ分けのタブへ導く', () => {
  const call = vi.spyOn(api, 'checkProblem')
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/sources/s1?tab=recipe']}>
        <GroupProblemNote problem={GROUPED} />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  expect(screen.getByText('問題: 客のグループ')).toBeTruthy()
  expect(screen.getByText(/レシピがありません/)).toBeTruthy()
  expect(screen.queryByRole('alert')).toBeNull()
  expect(screen.queryByRole('button', { name: '問題の設定に反映する' })).toBeNull()
  const link = screen.getByRole('link', { name: 'グループ分けのタブへ移る' })
  expect(link.getAttribute('href')).toBe('/sources/s1?tab=groups')
  // レシピの確認 (クラスタリングでは 422) を呼ばない
  expect(call).not.toHaveBeenCalled()
})

test('反映できたら onProgressChange を呼び, 失敗したら呼ばない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  const write = vi
    .spyOn(api, 'writeProblem')
    .mockRejectedValueOnce(new Error('書けません'))
    .mockResolvedValue({
      name: '顧客の表',
      path: '/work/problem/problem.yaml',
      version: 'def',
      changes: [],
      conflicts: [],
      recipe: RECIPE,
    } as unknown as Awaited<ReturnType<typeof api.writeProblem>>)
  const onProgressChange = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Shell onProgressChange={onProgressChange}>
        <ProblemCard
          sourceId="s1"
          recipe={RECIPE}
          latest={RECIPE}
          onRecipe={() => undefined}
          onWritten={() => undefined}
        />
      </Shell>
    </QueryClientProvider>,
  )
  await screen.findByText('問題との食い違いはありません。')
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  fireEvent.click(button)
  await waitFor(() => expect(write).toHaveBeenCalledTimes(1))
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
  expect(onProgressChange).not.toHaveBeenCalled()
  fireEvent.click(button)
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
})

test('反映できたら, 変えた項目の数の比べる先 (問題の既定) を読み直す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  vi.spyOn(api, 'writeProblem').mockResolvedValue({
    name: '顧客の表',
    path: '/work/problem/problem.yaml',
    version: 'def',
    changes: [],
    conflicts: [],
    recipe: RECIPE,
  } as unknown as Awaited<ReturnType<typeof api.writeProblem>>)
  const client = new QueryClient()
  // 反映の前の問題の既定 (古い既定)
  client.setQueryData(['problem_recipe', 's1'], { recipe: { ...RECIPE, steps: [] } })
  render(
    <QueryClientProvider client={client}>
      <ProblemCard
        sourceId="s1"
        recipe={RECIPE}
        latest={RECIPE}
        onRecipe={() => undefined}
        onWritten={() => undefined}
      />
    </QueryClientProvider>,
  )
  await screen.findByText('問題との食い違いはありません。')
  expect(client.getQueryState(['problem_recipe', 's1'])?.isInvalidated).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: '問題の設定に反映する' }))
  await waitFor(() =>
    expect(client.getQueryState(['problem_recipe', 's1'])?.isInvalidated).toBe(true),
  )
})
