import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api, ApiError, useApi } from '../../api/client'
import type { GroupProblem, GroupSummary, Profile } from '../../api/types'
import type { StageValue } from '../../lib/stage'
import { Shell } from '../../test/stage'
import { GroupDecide } from './GroupDecide'

afterEach(() => {
  vi.restoreAllMocks()
})

const PROFILE = {
  columns: {
    member: { type: 'id' },
    spend: { type: 'numeric' },
    region: { type: 'categorical' },
    memo: { type: 'text' },
  },
} as unknown as Profile

/** 群の要約 (ML-EDA の describe_groups の形) */
const SUMMARY: GroupSummary = {
  method: 'kmeans',
  k: 4,
  rows: 4,
  columns: { numeric: ['spend'], categorical: ['region'] },
  width: 3,
  seed: 0,
  groups: [
    { group: 0, rows: 2, share: 0.5, stability: 1, spend: 1.5, region: 'east (100 %)' },
    { group: '全体', rows: 4, share: 1, stability: null, spend: 10.875, region: 'east (50 %)' },
  ],
  stability: { method: 'sample', repeats: 5, fraction: 0.8, ari: 0.9, ari_min: 0.75 },
  silhouette: 0.62,
  source: { path: 'customers.csv' },
  notes: ['グループを作る列に欠損値のある行が 1 行あります'],
}

/** ① が読む, 問題の設定の答えと書き出し先 */
const GROUP_PROBLEM: GroupProblem = {
  name: '顧客のグループ',
  path: '/problems/group/problem.yaml',
  group: {
    columns: ['region', 'spend', 'income'],
    id: 'member',
    k: 4,
    stability: 'sample',
    stability_label: '標本を変えて作り直す',
  },
  project: {
    project: '/projects/group',
    dataset: '/projects/group/data/customers.csv',
    state: 'file',
    ready: true,
    reason: null,
    stale: false,
    stale_summary: null,
  },
}

/** 問題の設定を読み, ① を描く (RecipeTab と同じく, 読み直しの間は fetching) */
function Harness({ onGroupsTab }: { onGroupsTab?: () => void }) {
  const api = useApi()
  const problem = useQuery({
    queryKey: ['group_problem', 's1', 'recipe'],
    queryFn: () => api.groupProblem('s1'),
  })
  if (problem.error) return <p role="alert">{String(problem.error.message)}</p>
  if (!problem.data) return null
  return (
    <GroupDecide
      sourceId="s1"
      problem={problem.data}
      profile={PROFILE}
      fetching={problem.isFetching}
      onGroupsTab={onGroupsTab}
    />
  )
}

function renderDecide(
  shell: Partial<StageValue> = {},
  entry = '/sources/s1?tab=export',
  onGroupsTab?: () => void,
) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[entry]}>
        <Shell {...shell}>
          <Harness onGroupsTab={onGroupsTab} />
        </Shell>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

test('答えの列とグループの数でグループを作り, 指標を出してタブへ導く', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  const groups = vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  const onGroupsTab = vi.fn()
  renderDecide({}, '/sources/s1?tab=export', onGroupsTab)
  expect(await screen.findByText('問題: 顧客のグループ')).toBeInTheDocument()
  expect(screen.getByText(/レシピがありません/)).toBeInTheDocument()
  expect(screen.getByText('region、spend、income')).toBeInTheDocument()
  expect(screen.getByText('標本を変えて作り直す')).toBeInTheDocument()

  // 表に無い列 (income) は外し, 表の順で送る. 安定性は答えの算出方法で数える
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() =>
    expect(groups).toHaveBeenCalledWith('s1', {
      columns: ['spend', 'region'],
      k: 4,
      seed: 0,
      stability: 'sample',
    }),
  )
  const ari = (await screen.findByText('調整ランド指数 (ARI) の平均')).parentElement
  expect(ari).toHaveTextContent('0.9')
  expect(screen.getByText(/全ての行から 80% の行を引き直し/)).toBeInTheDocument()
  // グループごとの表と気付きはタブで見る
  expect(
    screen.queryByRole('table', { name: 'グループごとの行の数、割合、安定性と列の特徴' }),
  ).not.toBeInTheDocument()
  const link = screen.getByRole('link', { name: 'グループ分けのタブへ移る' })
  expect(link.getAttribute('href')).toBe('/sources/s1?tab=groups')
  fireEvent.click(link)
  expect(onGroupsTab).toHaveBeenCalledTimes(1)
})

test('グループを作る列に答えていないか, グループの数が範囲の外ならグループを作れない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValueOnce({
    ...GROUP_PROBLEM,
    group: { ...GROUP_PROBLEM.group!, columns: ['income'] },
  })
  const view = renderDecide()
  const button = await screen.findByRole('button', { name: 'グループを作る' })
  expect(button).toBeDisabled()
  expect(button).toHaveAccessibleDescription(/答えた列が表にありません/)
  view.unmount()

  vi.spyOn(api, 'groupProblem').mockResolvedValueOnce({
    ...GROUP_PROBLEM,
    group: { ...GROUP_PROBLEM.group!, k: 80 },
  })
  renderDecide()
  const again = await screen.findByRole('button', { name: 'グループを作る' })
  expect(again).toBeDisabled()
  expect(again).toHaveAccessibleDescription(/グループの数は 2 から 50 の整数/)
})

test('前に置いた表は確認してから置き換え, コピーした場所とテンプレートが読む列を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValue(true)
  const exporter = vi.spyOn(api, 'exportGroupProject').mockResolvedValue({
    path: '/projects/group/data/customers.csv',
    copied: true,
    rows: 120,
    columns: ['region', 'spend'],
    id: 'member',
  })
  renderDecide()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  // 表を前処理せずにコピーすることと, テンプレートが読む列を案内する
  expect(screen.getByText(/前処理はせず、ファイル 1 つのまま/)).toBeInTheDocument()
  expect(
    screen.getByText(/行を見分ける列だけを使って、学習用と検証用に分けます/),
  ).toBeInTheDocument()

  // 置き換えを断れば送らない
  fireEvent.click(button)
  expect(confirm).toHaveBeenCalledTimes(1)
  expect(exporter).not.toHaveBeenCalled()
  fireEvent.click(button)
  await waitFor(() => expect(exporter).toHaveBeenCalledWith('s1', true))
  await waitFor(() =>
    expect(screen.getByText(/学習のプロジェクトへ書き出しました/)).toHaveTextContent(
      '学習のプロジェクトへ書き出しました: data/customers.csv (120 行。テンプレートがグループを作る列 region、spend、行を見分ける列 member)',
    ),
  )
})

test('書き出した後に次の段階へのボタンを出して進みを知らせ, 失敗では出さず知らせない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  const exporter = vi
    .spyOn(api, 'exportGroupProject')
    .mockRejectedValueOnce(new ApiError(500, '書けません'))
    .mockResolvedValue({
      path: '/projects/group/data/customers.csv',
      copied: true,
      rows: 120,
      columns: ['region', 'spend'],
      id: 'member',
    })
  const onStageChange = vi.fn()
  const onProgressChange = vi.fn()
  renderDecide({ onStageChange, nextStage: 'model', onProgressChange })
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()

  fireEvent.click(button)
  await waitFor(() => expect(exporter).toHaveBeenCalledTimes(1))
  await screen.findByText(/書けません/)
  expect(onProgressChange).not.toHaveBeenCalled()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()

  fireEvent.click(button)
  fireEvent.click(await screen.findByRole('button', { name: 'モデルの作成・選定の段階へ' }))
  expect(onProgressChange).toHaveBeenCalledTimes(1)
  expect(onStageChange).toHaveBeenCalledWith('model')
})

test('書き出した後は, nextStage が null ならボタンを出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  vi.spyOn(api, 'exportGroupProject').mockResolvedValue({
    path: '/projects/group/data/customers.csv',
    copied: true,
    rows: 120,
    columns: ['region'],
    id: null,
  })
  renderDecide({ onStageChange: () => {}, nextStage: null })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await screen.findByText(/学習のプロジェクトへ書き出しました/)
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()
})

test('書き出した後に答えが変わっていれば古い旨を出し, 書き出し直すと消え, 読み直しの失敗では出さない', async () => {
  const stale =
    'ファイルを書き出した後に問題の答え (問いへの答え) が変わりました (どの問いかは記録していません). 上書きして書き出し直してください'
  const read = vi.spyOn(api, 'groupProblem').mockResolvedValue({
    ...GROUP_PROBLEM,
    project: { ...GROUP_PROBLEM.project!, stale: true, stale_summary: stale },
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  const exporter = vi.spyOn(api, 'exportGroupProject').mockResolvedValue({
    path: '/projects/group/data/customers.csv',
    copied: true,
    rows: 120,
    columns: ['region', 'spend'],
    id: 'member',
  })
  const onProgressChange = vi.fn()
  renderDecide({ onProgressChange })
  expect(await screen.findByText(stale)).toBeInTheDocument()

  // 書き出し直すと読み直した様子から消える
  read.mockResolvedValue(GROUP_PROBLEM)
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(screen.queryByText(stale)).not.toBeInTheDocument())
  expect(exporter).toHaveBeenCalledTimes(1)
  expect(onProgressChange).toHaveBeenCalledTimes(1)

  // 読み直しの失敗では出さない (肯定の後に確かめる)
  read.mockResolvedValue({
    ...GROUP_PROBLEM,
    project: { ...GROUP_PROBLEM.project!, stale: true, stale_summary: stale },
  })
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(read).toHaveBeenCalledTimes(3))
  expect(await screen.findByText(stale)).toBeInTheDocument()
  read.mockRejectedValue(new ApiError(500, '読めません'))
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(read).toHaveBeenCalledTimes(4))
  expect(await screen.findByRole('alert')).toHaveTextContent('読めません')
  expect(screen.queryByText(stale)).not.toBeInTheDocument()
})

test('緑のボタンは書き出しの 1 つで, ML-Studio では行き先にいるときだけ緑にする', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  const greens = () =>
    screen
      .getAllByRole('button')
      .filter((button) => button.className.includes('bg-primary-bg'))
      .map((button) => button.textContent)
  // 単独の起動では書き出しが緑で, 「グループを作る」は緑にしない
  const view = renderDecide()
  fireEvent.click(await screen.findByRole('button', { name: 'グループを作る' }))
  await screen.findByText('調整ランド指数 (ARI) の平均')
  expect(greens()).toEqual(['学習のプロジェクトへ書き出す'])
  view.unmount()

  // ML-Studio で問題を選び, 進捗の行き先 (?tab=export) にいれば書き出しを緑にする
  const progress = vi.spyOn(api, 'progress').mockResolvedValue({
    state: 'none',
    summary: 'まだ書き出していません',
    back: null,
    next: {
      label: '学習のプロジェクトへ書き出す',
      detail: '書き出すと、学習・評価の段階がこのデータで学習できます。',
      path: '/sources/s1?tab=export',
    },
  })
  const here = renderDecide({ project: 'group' })
  await waitFor(() => expect(progress).toHaveBeenCalled())
  await waitFor(() => expect(greens()).toEqual(['学習のプロジェクトへ書き出す']))
  here.unmount()

  // 違うタブにいるときは, ML-Studio のバーが緑のボタンを出すので緑にしない
  renderDecide({ project: 'group' }, '/sources/s1?tab=groups')
  await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(progress).toHaveBeenCalledTimes(2))
  expect(greens()).toEqual([])
})
