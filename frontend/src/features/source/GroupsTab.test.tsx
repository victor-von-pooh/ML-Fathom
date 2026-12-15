import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api, ApiError } from '../../api/client'
import type { GroupProblem, GroupSummary, Profile, Source } from '../../api/types'
import type { StageValue } from '../../lib/stage'
import { Shell } from '../../test/stage'
import { GroupsTab } from './GroupsTab'

afterEach(() => {
  vi.restoreAllMocks()
})

const SOURCE = {
  id: 's1',
  name: 'customers.csv',
  path: '/data/customers.csv',
  loader: 'csv',
  kind: 'table',
  options: {},
  target: null,
} as unknown as Source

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
  k: 2,
  rows: 4,
  columns: { numeric: ['spend'], categorical: ['region'] },
  width: 3,
  seed: 0,
  groups: [
    { group: 0, rows: 2, share: 0.5, stability: 1, spend: 1.5, region: 'east (100 %)' },
    { group: 1, rows: 2, share: 0.5, stability: 0.8, spend: 20.25, region: 'west (100 %)' },
    { group: '全体', rows: 4, share: 1, stability: null, spend: 10.875, region: 'east (50 %)' },
  ],
  stability: { method: 'seed', repeats: 5, fraction: null, ari: 0.9, ari_min: 0.75 },
  silhouette: 0.62,
  source: { path: 'customers.csv' },
  notes: ['グループを作る列に欠損値のある行が 1 行あります'],
}

function renderTab() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <GroupsTab source={SOURCE} profile={PROFILE} />
    </QueryClientProvider>,
  )
}

test('初めは数と種類の列を選び, 選んだ列とグループの数でグループを作って要約を出す', async () => {
  const groups = vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  renderTab()
  const fields = within(screen.getByRole('group', { name: 'グループを作る列' }))
  expect(fields.getByRole('checkbox', { name: /spend/ })).toBeChecked()
  expect(fields.getByRole('checkbox', { name: /region/ })).toBeChecked()
  expect(fields.getByRole('checkbox', { name: /member/ })).not.toBeChecked()
  expect(fields.getByRole('checkbox', { name: /memo/ })).not.toBeChecked()

  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '2' } })
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() =>
    expect(groups).toHaveBeenCalledWith('s1', {
      columns: ['spend', 'region'],
      k: 2,
      seed: 0,
      stability: 'seed',
    }),
  )

  // 安定性とまとまりの数と, 指標の意味
  // 指標の名前は ML-Quest の METRIC_NAMES と同じ言い方
  const ari = (await screen.findByText('調整ランド指数 (ARI) の平均')).parentElement
  expect(ari).toHaveTextContent('0.9')
  expect(ari).toHaveTextContent('調整ランド指数 (ARI) の最も低い値 0.75')
  expect(screen.getByText('シルエット係数').parentElement).toHaveTextContent('0.62')
  // 長い指標の名前は省かずに折り返す (共通の StatTile は名前を 1 行で省く)
  expect(screen.getByText('調整ランド指数 (ARI) の平均')).toHaveClass('break-words')
  expect(screen.getByText('調整ランド指数 (ARI) の平均')).not.toHaveClass('truncate')
  expect(screen.getByText(/グループの安定性は調整ランド指数 \(ARI\) で見ます/)).toBeInTheDocument()
  expect(screen.getByText(/1 で全く同じ分かれ方、0 で偶然と同じ程度/)).toBeInTheDocument()
  expect(screen.getByText(/乱数の種を変えてグループを 5 回作り直した/)).toBeInTheDocument()
  expect(screen.queryByText(/の行を引き直し/)).not.toBeInTheDocument()
  expect(screen.getByText('グループを作る列に欠損値のある行が 1 行あります')).toBeInTheDocument()

  // 群ごとの行と全体の行, 列の要約
  const table = screen.getByRole('table', { name: 'グループごとの行の数、割合、安定性と列の特徴' })
  const rows = within(table).getAllByRole('row')
  expect(rows).toHaveLength(4)
  expect(rows[1]).toHaveTextContent('グループ 0')
  expect(rows[1]).toHaveTextContent('50.0%')
  expect(rows[1]).toHaveTextContent('east (100 %)')
  expect(rows[3]).toHaveTextContent('全体')
  expect(within(table).getByText('(平均)')).toBeInTheDocument()
  expect(within(table).getByText('(最も多い値)')).toBeInTheDocument()
  expect(screen.queryByText(/kmeans/)).not.toBeInTheDocument()
})

test('選び方を変えると前の要約を消し, 列が無いかグループの数が範囲の外なら作れない', async () => {
  vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  renderTab()
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  expect(await screen.findByText('グループの要約')).toBeInTheDocument()

  // 群の数を変えると要約を消す. 範囲の外は理由を出して押せない
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '1' } })
  expect(screen.queryByText('グループの要約')).not.toBeInTheDocument()
  expect(screen.getByText('グループの数は 2 から 50 の整数にしてください')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'グループを作る' })).toBeDisabled()

  // 列を全て外すと作れず, 書き出せない
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '3' } })
  const fields = within(screen.getByRole('group', { name: 'グループを作る列' }))
  fireEvent.click(fields.getByRole('checkbox', { name: /spend/ }))
  fireEvent.click(fields.getByRole('checkbox', { name: /region/ }))
  expect(screen.getByRole('button', { name: 'グループを作る' })).toBeDisabled()
  expect(
    screen.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }),
  ).toBeDisabled()
})

test('グループを作れない理由を出す', async () => {
  vi.spyOn(api, 'groups').mockRejectedValue(
    new ApiError(422, 'グループを作れません: グループの数 3 が行の数 2 より多いです'),
  )
  renderTab()
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  expect(await screen.findByRole('alert')).toHaveTextContent(
    'グループの数 3 が行の数 2 より多いです',
  )
})

test('グループを作る列と行を見分ける列で, クラスタリングの表を分析用に書き出す', async () => {
  vi.spyOn(api, 'info').mockResolvedValue({ home: '/Users/alice' } as Awaited<
    ReturnType<typeof api.info>
  >)
  const exporter = vi.spyOn(api, 'exportGroups').mockResolvedValue({
    path: '/Users/alice/datasets/customers_groups',
    info: {},
    notes: ['行の数の半分より多い種類の値がある列があります'],
  })
  renderTab()
  const name = screen.getByLabelText('データセットの名前')
  expect(name).toHaveValue('customers_groups')
  // バージョン 2 は分析用の書き出しで, 学習のプロジェクトへは表のファイルを渡すと案内する
  expect(
    screen.getByText(/後でグループの要約を見直すために、分析用として書き出します/),
  ).toHaveTextContent('学習には使えません。 学習のプロジェクトへ表を渡すには、')

  // 行を見分ける列は群を作る列の他から選ぶ
  const id = screen.getByLabelText('行を見分ける列')
  const options = within(id)
    .getAllByRole('option')
    .map((option) => option.textContent)
  expect(options).toEqual(['-', 'member', 'memo'])
  fireEvent.change(id, { target: { value: 'member' } })
  fireEvent.change(screen.getByLabelText('検証用の割合'), { target: { value: '0.25' } })
  fireEvent.click(screen.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }))
  await waitFor(() =>
    expect(exporter).toHaveBeenCalledWith('s1', {
      columns: ['spend', 'region'],
      id: 'member',
      split: { method: 'random', valid: 0.25, test: 0, seed: 0 },
      name: 'customers_groups',
      overwrite: false,
    }),
  )
  await waitFor(() =>
    expect(screen.getByRole('status')).toHaveTextContent(
      '書き出しました: ~/datasets/customers_groups',
    ),
  )
  // ホームの下は ~ から短く出し, 全体のパスは title で見せる
  expect(screen.getByTitle('/Users/alice/datasets/customers_groups')).toBeInTheDocument()
  expect(screen.getByText(/半分より多い種類の値/)).toBeInTheDocument()
  // 読み直すコードの例は出さない (同じ要約は画面で見られる)
  expect(screen.queryByText(/load_items|describe_groups/)).not.toBeInTheDocument()

  // 分けない場合は検証用の割合を出さない
  fireEvent.change(screen.getByLabelText('分割'), { target: { value: 'none' } })
  expect(screen.queryByLabelText('検証用の割合')).not.toBeInTheDocument()
  expect(screen.getByRole('status')).toBeEmptyDOMElement()
})

test('同じ名前があれば置き換えの案内を添える', async () => {
  vi.spyOn(api, 'exportGroups').mockRejectedValue(
    new ApiError(409, 'customers_groups は既にあります'),
  )
  renderTab()
  fireEvent.click(screen.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }))
  expect(await screen.findByRole('alert')).toHaveTextContent(
    '「同じ名前があれば上書きする」にチェックを入れてください',
  )
})

test('行を見分ける列をグループを作る列にも入れると, 見せる値と送る値を「-」にそろえる', async () => {
  const exporter = vi.spyOn(api, 'exportGroups').mockResolvedValue({
    path: '/home/datasets/customers_groups',
    info: {},
    notes: [],
  })
  renderTab()
  const id = screen.getByLabelText('行を見分ける列')
  fireEvent.change(id, { target: { value: 'member' } })
  expect(id).toHaveValue('member')

  // member を群を作る列に入れると, 行を見分ける列の候補から外れて「-」に戻る
  const fields = within(screen.getByRole('group', { name: 'グループを作る列' }))
  fireEvent.click(fields.getByRole('checkbox', { name: /member/ }))
  expect(id).toHaveValue('')
  fireEvent.click(screen.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }))
  await waitFor(() =>
    expect(exporter).toHaveBeenCalledWith(
      's1',
      expect.objectContaining({ columns: ['member', 'spend', 'region'], id: null }),
    ),
  )
})

test('書き出した後にグループを作る列かグループの数を変えると結果を消す', async () => {
  vi.spyOn(api, 'exportGroups').mockResolvedValue({
    path: '/home/datasets/customers_groups',
    info: {},
    notes: [],
  })
  renderTab()
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '4' } })
  fireEvent.click(screen.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }))
  expect(await screen.findByText(/書き出しました/)).toBeInTheDocument()

  // 群の数を変えると書き出しの結果を消す
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '5' } })
  expect(screen.queryByText(/書き出しました/)).not.toBeInTheDocument()

  // もう一度書き出し, 列を外すと消す
  fireEvent.click(screen.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }))
  expect(await screen.findByText(/書き出しました/)).toBeInTheDocument()
  const fields = within(screen.getByRole('group', { name: 'グループを作る列' }))
  fireEvent.click(fields.getByRole('checkbox', { name: /region/ }))
  expect(screen.queryByText(/書き出しました/)).not.toBeInTheDocument()
})

/** クラスタリングの問題の設定から始めたデータ */
const LINKED = { ...SOURCE, problem: '/problems/group/problem.yaml' } as Source

/** 群分けのタブが読む, 問題の設定の答えと書き出し先 */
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

/** 試しの反映の結果 */
const CHECKED = {
  name: '顧客のグループ',
  path: '/problems/group/problem.yaml',
  version: 'v1',
  changes: ['グループを作る列を spend、region に反映した'],
}

function renderLinked(shell: Partial<StageValue> = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <Shell {...shell}>
        <GroupsTab source={LINKED} profile={PROFILE} />
      </Shell>
    </QueryClientProvider>,
  )
}

test('問題から始めたデータは, 答えで欄を埋め, 違う選び方にすると知らせる', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  vi.spyOn(api, 'checkGroupProblem').mockResolvedValue(CHECKED)
  const groups = vi.spyOn(api, 'groups').mockResolvedValue({
    ...SUMMARY,
    stability: { method: 'sample', repeats: 5, fraction: 0.8, ari: 0.9, ari_min: 0.75 },
  })
  renderLinked()

  // 表に無い列 (income) は外し, 表の順で埋める. 群の数も答えのまま
  const fields = within(await screen.findByRole('group', { name: 'グループを作る列' }))
  expect(fields.getByRole('checkbox', { name: /spend/ })).toBeChecked()
  expect(fields.getByRole('checkbox', { name: /region/ })).toBeChecked()
  expect(screen.getByLabelText('グループの数')).toHaveValue(4)
  expect(screen.getByText('標本を変えて作り直す')).toBeInTheDocument()
  expect(screen.getByText(/ここの調整ランド指数も雛形と同じく標本を変えて/)).toBeInTheDocument()
  expect(screen.getByText(/ここは全ての行から引きます/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  // 安定性は答えの数え方 (標本を変える) で数える
  await waitFor(() =>
    expect(groups).toHaveBeenCalledWith('s1', {
      columns: ['spend', 'region'],
      k: 4,
      seed: 0,
      stability: 'sample',
    }),
  )
  // 説明の文は返した数え方と割合に合わせる
  expect(
    await screen.findByText(/全ての行から 80% の行を引き直し、引いた行でグループを 5 回作り直した/),
  ).toBeInTheDocument()

  // 答えの列が表に無い (income) ので, 答えと違う選び方として知らせる.
  // 群の数を変えても知らせる
  expect(screen.getByText(/問題の答えと違います/)).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '3' } })
  expect(screen.getByText(/問題の設定に反映してください/)).toBeInTheDocument()
})

test('答えと同じ選び方なら知らせず, 役割が変わったら答えで埋めず書き出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValueOnce({
    ...GROUP_PROBLEM,
    group: { ...GROUP_PROBLEM.group!, columns: ['spend', 'region'], stability: 'seed' },
  })
  const view = renderLinked()
  // 書き出しの欄は見出しの名前の区域で選べる
  const exportCard = await screen.findByRole('region', { name: '学習のプロジェクトへ書き出す' })
  expect(
    await within(exportCard).findByRole('button', { name: '学習のプロジェクトへ書き出す' }),
  ).toBeEnabled()
  expect(screen.queryByText(/問題の答えと違います/)).not.toBeInTheDocument()
  expect(screen.queryByText(/ここの調整ランド指数も雛形と同じく/)).not.toBeInTheDocument()
  // 種を変えるの答えなら, 種を変えて数える
  const groups = vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() =>
    expect(groups).toHaveBeenCalledWith('s1', expect.objectContaining({ stability: 'seed' })),
  )
  view.unmount()

  vi.spyOn(api, 'groupProblem').mockResolvedValue({ ...GROUP_PROBLEM, group: null, project: null })
  renderLinked()
  expect(
    await screen.findByText(/クラスタリングで学習する役割ではなくなりました/),
  ).toBeInTheDocument()
  expect(screen.getByLabelText('グループの数')).toHaveValue(3)
  expect(
    screen.queryByRole('button', { name: '学習のプロジェクトへ書き出す' }),
  ).not.toBeInTheDocument()
})

test('前に置いた表は確かめてから置き換え, 写した場所と雛形が読む列を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValue(true)
  const exporter = vi.spyOn(api, 'exportGroupProject').mockResolvedValue({
    path: '/projects/group/data/customers.csv',
    copied: true,
    rows: 120,
    columns: ['region', 'spend'],
    id: 'member',
  })
  renderLinked()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  // 学習のプロジェクトへ渡すのはこちらで, バージョン 2 の書き出しは分析用の書き出しと案内する
  expect(screen.getByText(/学習のプロジェクトへ渡すのはこの書き出しです/)).toBeInTheDocument()

  // 置き換えを断れば送らない
  fireEvent.click(button)
  expect(confirm).toHaveBeenCalledTimes(1)
  expect(exporter).not.toHaveBeenCalled()
  fireEvent.click(button)
  await waitFor(() => expect(exporter).toHaveBeenCalledWith('s1', true))
  await waitFor(() =>
    expect(screen.getByText(/学習のプロジェクトへ書き出しました/)).toHaveTextContent(
      '学習のプロジェクトへ書き出しました: data/customers.csv (120 行。雛形がグループを作る列 region、spend、行を見分ける列 member)',
    ),
  )
})

test('問題を読めなくてもグループ分けを続けられる', async () => {
  vi.spyOn(api, 'groupProblem').mockRejectedValue(
    new ApiError(422, '/problems/group/problem.yaml が始めたときと別の問題に替わっています'),
  )
  renderLinked()
  expect(await screen.findByRole('alert')).toHaveTextContent('別の問題に替わっています')
  expect(screen.getByRole('button', { name: 'グループを作る' })).toBeEnabled()
  expect(screen.queryByText('学習のプロジェクトへ書き出す')).not.toBeInTheDocument()

  // 読めない答えの数え方は使わず, 種を変えて数える
  const groups = vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() =>
    expect(groups).toHaveBeenCalledWith('s1', expect.objectContaining({ stability: 'seed' })),
  )
})

test('読み直しが失敗したら前の答えの算出方法を使わず, 読み直し中はグループを作れない', async () => {
  let fail: (error: Error) => void = () => {}
  vi.spyOn(api, 'groupProblem')
    .mockResolvedValueOnce(GROUP_PROBLEM)
    .mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          fail = reject
        }),
    )
  const groups = vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <GroupsTab source={LINKED} profile={PROFILE} />
    </QueryClientProvider>,
  )
  expect(await screen.findByText('標本を変えて作り直す')).toBeInTheDocument()

  // 読み直している間は押せず, 理由を出す
  void client.invalidateQueries({ queryKey: ['group_problem', 's1'] })
  expect(await screen.findByText('問題を読み込み直しています')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'グループを作る' })).toBeDisabled()

  // 失敗すると前の答え (標本を変える) を使わず, 種を変えて数える
  fail(new ApiError(422, '問題を読めません'))
  expect(await screen.findByText(/問題を読めません/)).toBeInTheDocument()
  expect(screen.queryByText('標本を変えて作り直す')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() =>
    expect(groups).toHaveBeenCalledWith('s1', expect.objectContaining({ stability: 'seed' })),
  )
})

test('まとめるでなくなった問題と, 算出方法を答えていない問題は種を変えて数える', async () => {
  const groups = vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  vi.spyOn(api, 'groupProblem').mockResolvedValueOnce({
    ...GROUP_PROBLEM,
    group: null,
    project: null,
  })
  const view = renderLinked()
  await screen.findByText(/クラスタリングで学習する役割ではなくなりました/)
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() =>
    expect(groups).toHaveBeenLastCalledWith('s1', expect.objectContaining({ stability: 'seed' })),
  )
  view.unmount()

  vi.spyOn(api, 'groupProblem').mockResolvedValueOnce({
    ...GROUP_PROBLEM,
    group: { ...GROUP_PROBLEM.group!, stability: null, stability_label: null },
  })
  renderLinked()
  expect(await screen.findByText('未回答')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  await waitFor(() => expect(groups).toHaveBeenCalledTimes(2))
  expect(groups).toHaveBeenLastCalledWith('s1', expect.objectContaining({ stability: 'seed' }))
})

test('グループの数を答えていない問題は, 開いただけでは答えと違うと知らせない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue({
    ...GROUP_PROBLEM,
    group: { ...GROUP_PROBLEM.group!, columns: ['spend', 'region'], k: null },
  })
  renderLinked()
  expect(await screen.findByLabelText('グループの数')).toHaveValue(3)
  expect(screen.getByText('未回答')).toBeInTheDocument()
  expect(screen.queryByText(/問題の答えと違います/)).not.toBeInTheDocument()

  // 群の数は答えていないので変えても知らせず, 列を変えると知らせる
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '5' } })
  expect(screen.queryByText(/問題の答えと違います/)).not.toBeInTheDocument()
  const fields = within(screen.getByRole('group', { name: 'グループを作る列' }))
  fireEvent.click(fields.getByRole('checkbox', { name: /region/ }))
  expect(screen.getByText(/問題の答えと違います/)).toBeInTheDocument()
})

test('答えと違う選び方は, 変わる点を確かめてから反映し, 読み直すと通知が消える', async () => {
  const answers = vi
    .spyOn(api, 'groupProblem')
    .mockResolvedValueOnce(GROUP_PROBLEM)
    .mockResolvedValue({
      ...GROUP_PROBLEM,
      group: { ...GROUP_PROBLEM.group!, columns: ['spend', 'region'], id: null, k: 5 },
    })
  const check = vi.spyOn(api, 'checkGroupProblem').mockResolvedValue({
    ...CHECKED,
    changes: [
      'グループを作る列を spend、region に反映した',
      '行を見分ける列を外した',
      'グループの数を 5 に反映した',
      '書き出した学習のプロジェクトの config の group は変わらないので、雛形を書き出し直してください',
    ],
  })
  const write = vi.spyOn(api, 'writeGroupProblem').mockResolvedValue({
    changes: ['グループの数を 5 に反映した'],
    group: { columns: ['spend', 'region'], id: null, k: 5, stability: 'sample' },
    path: '/problems/group/problem.yaml',
    version: 'v2',
  })
  vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  renderLinked()

  // 行を見分ける列も答えで埋める. 群を作ってから, 群の数と行を見分ける列を変える
  const id = await screen.findByLabelText('行を見分ける列')
  expect(id).toHaveValue('member')
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '5' } })
  fireEvent.change(id, { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: 'グループを作る' }))
  expect(await screen.findByText('グループの要約')).toBeInTheDocument()

  // 少し待った選び方で確かめ, 変わる点 (書き出し直しの案内も) を出す
  await waitFor(() =>
    expect(check).toHaveBeenLastCalledWith('s1', { columns: ['spend', 'region'], id: null, k: 5 }),
  )
  // 通知の枠は空でも見た目だけ隠し, 読み上げの木に残す (display: none にしない)
  for (const status of screen.getAllByRole('status')) {
    expect(status.className).toContain('empty:sr-only')
    expect(status.className).not.toContain('empty:hidden')
  }
  const changes = await screen.findByRole('region', { name: '反映すると変わる点' })
  expect(changes).toHaveTextContent('グループの数を 5 に反映した')
  expect(changes).toHaveTextContent('雛形を書き出し直してください')

  // 確かめたときの目印とともに反映し, 読み直すと答えが欄と同じになる
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.click(button)
  await waitFor(() =>
    expect(write).toHaveBeenCalledWith(
      's1',
      { columns: ['spend', 'region'], id: null, k: 5 },
      'v1',
    ),
  )
  expect(await screen.findByText('問題の設定に反映しました。')).toBeInTheDocument()
  await waitFor(() => expect(answers).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(screen.queryByText(/問題の答えと違います/)).not.toBeInTheDocument())
  expect(screen.queryByRole('button', { name: '問題の設定に反映する' })).not.toBeInTheDocument()
  // 自分の反映では欄を埋め直さないので, 群の要約も残る
  expect(screen.getByText('グループの要約')).toBeInTheDocument()
  expect(screen.getByLabelText('グループの数')).toHaveValue(5)
})

test('反映できない選び方は理由を出して押せず, 他で変わったら確かめ直す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  const check = vi
    .spyOn(api, 'checkGroupProblem')
    .mockRejectedValueOnce(
      new ApiError(
        422,
        'グループの選び方を反映できません: グループを作る列と行を見分ける列が重なります.',
      ),
    )
    .mockResolvedValue(CHECKED)
  const write = vi
    .spyOn(api, 'writeGroupProblem')
    .mockRejectedValue(new ApiError(409, '問題が他で変わりました'))
  renderLinked()
  expect(await screen.findByRole('alert')).toHaveTextContent('重なります')
  expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeDisabled()

  // 欄を変えると確かめ直し, 409 なら確かめ直す
  fireEvent.change(screen.getByLabelText('グループの数'), { target: { value: '6' } })
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  await waitFor(() => expect(button).toBeEnabled())
  const calls = check.mock.calls.length
  fireEvent.click(button)
  await waitFor(() => expect(write).toHaveBeenCalled())
  expect(await screen.findByText('問題が他で変わりました')).toBeInTheDocument()
  await waitFor(() => expect(check.mock.calls.length).toBeGreaterThan(calls))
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
  renderLinked({ onStageChange, nextStage: 'model', onProgressChange })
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
  renderLinked({ onStageChange: () => {}, nextStage: null })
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
  renderLinked({ onProgressChange })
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

test('緑のボタンは「グループを作る」の 1 つで, ML-Studio で問題を選んでいる間は緑にしない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(GROUP_PROBLEM)
  vi.spyOn(api, 'checkGroupProblem').mockResolvedValue(CHECKED)
  vi.spyOn(api, 'groups').mockResolvedValue(SUMMARY)
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  vi.spyOn(api, 'exportGroupProject').mockResolvedValue({
    path: '/projects/group/data/customers.csv',
    copied: true,
    rows: 120,
    columns: ['region', 'spend'],
    id: 'member',
  })
  const greens = () =>
    screen
      .getAllByRole('button')
      .filter((button) => button.className.includes('bg-primary-bg'))
      .map((button) => button.textContent)
  const view = renderLinked({ onStageChange: vi.fn(), nextStage: 'model' })
  // 要約, 書き出し, 次の段階へのボタンを全て出した形での数
  fireEvent.click(await screen.findByRole('button', { name: 'グループを作る' }))
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await screen.findByRole('button', { name: 'モデルの作成・選定の段階へ' })
  expect(greens()).toEqual(['グループを作る'])
  view.unmount()

  renderLinked({ project: 'group', onStageChange: vi.fn(), nextStage: 'model' })
  await screen.findByRole('button', { name: 'グループを作る' })
  expect(greens()).toEqual([])
})
