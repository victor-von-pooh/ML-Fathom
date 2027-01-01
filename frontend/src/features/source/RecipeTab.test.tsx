import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { api, ApiError } from '../../api/client'
import type {
  ColumnInfo,
  GroupProblem,
  PreviewResult,
  Profile,
  ProjectPlace,
  Recipe,
  StepInfo,
  WrittenSplit,
} from '../../api/types'
import type { StageValue } from '../../lib/stage'
import { Shell } from '../../test/stage'
import { clearDraft, readDraft } from '../../lib/drafts'
import { autoRecipe, replacesSafely } from '../../lib/suggest'
import { RecipeTab } from './RecipeTab'

beforeEach(() => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  window.localStorage.clear()
  window.sessionStorage.clear()
  // 問題から開くと, 決めてほしいことの残りを送る
  vi.spyOn(api, 'saveUndecided').mockImplementation((_, decisions) =>
    Promise.resolve({ undecided: decisions, changed: false }),
  )
})

afterEach(() => {
  cleanup()
  // 外すときに書く下書きを次の試しへ残さない (保存している下書きも捨てる)
  window.localStorage.clear()
  clearDraft('s1')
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

/** 群分けのタブが読む答え (group が null ならクラスタリングでない) */
function linked(group: GroupProblem['group']): GroupProblem {
  return { name: '問題', path: '/work/problem/problem.yaml', group, project: null }
}

/** 最後に描いたタブの QueryClient (読み直しを起こすテスト用) */
let lastClient: QueryClient | null = null

/** 他の API は答えずに待たせ, レシピの部品 (RecipeTab) を描く */
function renderTab(
  shell: Partial<StageValue> = {},
  place: ProjectPlace = PLACE,
  problem: string | null = '/work/problem/problem.yaml',
  kind = 'table',
  recipe: Recipe = RECIPE,
  preview?: PreviewResult,
  infos: StepInfo[] = [],
  target: string | null = null,
  onDecisive?: (columns: string[]) => void,
  profile: Profile = PROFILE,
  extra: Partial<ComponentProps<typeof RecipeTab>> = {},
) {
  vi.spyOn(api, 'recipe').mockResolvedValue(recipe)
  vi.spyOn(api, 'preview').mockReturnValue(
    preview ? Promise.resolve(preview) : new Promise(() => undefined),
  )
  vi.spyOn(api, 'project').mockResolvedValue(place)
  const check = vi.spyOn(api, 'checkProblem').mockResolvedValue({
    name: '問題',
    path: '/work/problem/problem.yaml',
    version: 'abc',
    changes: [],
    conflicts: [],
    choices: [],
  })
  const client = new QueryClient()
  lastClient = client
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/sources/s1?tab=recipe']}>
        <Shell {...shell}>
          <RecipeTab
            sourceId="s1"
            sourceName="表"
            sourcePath="/work/table.csv"
            profile={profile}
            target={target}
            steps={infos}
            kind={kind}
            itemSteps={[]}
            loader="csv"
            options={{}}
            problem={problem ?? undefined}
            onDecisive={onDecisive}
            {...extra}
          />
        </Shell>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return check
}

test('役割を読み込む間は, 確認のカードも学習のプロジェクトへの書き出しも出さず確かめない', async () => {
  vi.spyOn(api, 'groupProblem').mockReturnValue(new Promise(() => undefined))
  const check = renderTab()
  expect(await screen.findByText('問題を読んでいます')).toBeTruthy()
  expect(screen.queryByText('問題との食い違いはありません。')).toBeNull()
  expect(screen.queryByRole('button', { name: '問題の設定に反映する' })).toBeNull()
  expect(screen.queryByText('学習のプロジェクトへ書き出す')).toBeNull()
  // 目的と分割の欄は出すが, 役割が分かるまで目的変数の行に案内を添えない
  expect(screen.getByText('目的と分割')).toBeTruthy()
  expect(screen.queryByText(/上の欄で選びます/)).toBeNull()
  expect(screen.queryByText(/クラスタリングでは使いません/)).toBeNull()
  expect(check).not.toHaveBeenCalled()
})

test('まとめるなら, 確認せずに答えと「グループを作る」を出し, 書き出しは答えの書き出し先へ', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue({
    ...linked({
      columns: ['spend'],
      id: null,
      k: 3,
      stability: 'seed',
      stability_label: '種を変えて作り直す',
    }),
    project: { ...PLACE, project: '/work/project', dataset: '/work/project/data/table.csv' },
  })
  const check = renderTab()
  expect(await screen.findByRole('link', { name: 'グループ分けのタブへ移る' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'グループを作る' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: '問題の設定に反映する' })).toBeNull()
  // 学習のプロジェクトへの書き出しは, 表をそのままコピーする 1 つだけ (レシピの書き出しは出さない)
  expect(screen.getAllByRole('button', { name: '学習のプロジェクトへ書き出す' })).toHaveLength(1)
  expect(screen.getByText(/前処理はせず、ファイル 1 つのまま/)).toBeTruthy()
  // 目的変数を使わないので, 目的変数を選ぶ決めてほしいことも出さない
  expect(screen.queryByText('目的変数を選んでください')).toBeNull()
  // 目的と分割の欄も, 目的変数を選ぶ所を案内しない
  expect(screen.getByText(/クラスタリングでは使いません/)).toBeTruthy()
  expect(screen.queryByText(/上の欄で選びます/)).toBeNull()
  expect(check).not.toHaveBeenCalled()
})

test('まとめるでなければ, 今までどおり確認のカードと学習のプロジェクトへの書き出しを出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const check = renderTab()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(check).toHaveBeenCalled()
  expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeTruthy()
  expect(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeTruthy()
  expect(screen.queryByRole('link', { name: 'グループ分けのタブへ移る' })).toBeNull()
  // 目的変数の無いデータには, 目的変数を選ぶ決めてほしいことを出す
  expect(screen.getByText('目的変数を選んでください')).toBeTruthy()
})

const REREAD_NOTE = '問題の設定を読み直しています。終わるまでボタンは押せません。'

/** 問題の設定を 1 回目は読めて, 2 回目 (読み直し) は止めておく. 2 回目の答えを返す関数を返す */
function holdReread() {
  let release: (value: GroupProblem) => void = () => undefined
  let fail: (error: Error) => void = () => undefined
  vi.spyOn(api, 'groupProblem')
    .mockResolvedValueOnce(linked(null))
    .mockReturnValueOnce(
      new Promise((resolve, reject) => {
        release = resolve
        fail = reject
      }),
    )
  return {
    release: (value: GroupProblem) => release(value),
    fail: (error: Error) => fail(error),
  }
}

/** 問題の設定の読み直しを起こす */
function reread() {
  void lastClient!.invalidateQueries({ queryKey: ['group_problem', 's1'] })
}

test('問題の設定を読み直す間は, 書き出しの欄を隠さずに出したまま押せなくし, 読み終わると押せる', async () => {
  const held = holdReread()
  renderTab()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeEnabled())

  // 読み直しの間も欄は見えたまま (押そうとした所が消えない). ボタンは押せず, 理由を結ぶ
  reread()
  await screen.findByText(REREAD_NOTE)
  const during = screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(during).toBeVisible()
  expect(during).toBeDisabled()
  expect(during).toHaveAccessibleDescription(expect.stringContaining(REREAD_NOTE))

  // 読み終わると押せて, 文が消える
  held.release(linked(null))
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled(),
  )
  expect(screen.queryByText(REREAD_NOTE)).toBeNull()
})

test('問題の設定を読み直す間は, 確認のカードを前の内容のまま出して止め, 読み終わると問題と比べ直す', async () => {
  const held = holdReread()
  const check = renderTab()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  const reflect = screen.getByRole('button', { name: '問題の設定に反映する' })
  await waitFor(() => expect(reflect).toBeEnabled())
  const calls = check.mock.calls.length

  // 読み直しの間もカードは前の内容のまま (下の欄が動かない). 反映は押せず, 確認も呼ばない
  reread()
  expect(await screen.findByText('読み直しています')).toBeTruthy()
  const same = screen.getByText('問題との食い違いはありません。')
  expect(same).toBeVisible()
  // 中の操作は inert で止める
  expect(same.closest('[inert]')).not.toBeNull()
  expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeDisabled()
  // 上に読み込み中を足さない (足すと下の欄が動くため)
  expect(screen.queryByText('問題を読んでいます')).toBeNull()
  expect(check.mock.calls.length).toBe(calls)

  // 読み終わると文が消え, 反映を押せる
  held.release(linked(null))
  await waitFor(() => expect(screen.queryByText('読み直しています')).toBeNull())
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeEnabled(),
  )
  // 読み終わると, 読み直した答えで問題と比べ直す
  await waitFor(() => expect(check.mock.calls.length).toBeGreaterThan(calls))
})

test('問題の設定の読み直しに失敗したら, 確認のカードの止めと薄さを戻す', async () => {
  const held = holdReread()
  renderTab()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeEnabled(),
  )

  reread()
  expect(await screen.findByText('読み直しています')).toBeTruthy()
  const same = screen.getByText('問題との食い違いはありません。')
  expect(same.closest('[inert]')).not.toBeNull()
  expect(same.closest('.opacity-50')).not.toBeNull()

  held.fail(new ApiError(500, '読めません'))
  await waitFor(() => expect(screen.queryByText('読み直しています')).toBeNull())
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeEnabled(),
  )
  const after = screen.getByText('問題との食い違いはありません。')
  expect(after.closest('[inert]')).toBeNull()
  expect(after.closest('.opacity-50')).toBeNull()
})

test('問題の設定を読み直す間は, 学習できる形にする手順を作るボタンも押せない', async () => {
  const held = holdReread()
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, previewWith(['plan']))
  const make = await screen.findByRole('button', { name: '学習できる形にする手順を作る' })
  await waitFor(() => expect(make).toBeEnabled())
  reread()
  await screen.findByText(REREAD_NOTE)
  expect(make).toBeDisabled()
  expect(make).toHaveAccessibleDescription(REREAD_NOTE)
  held.release(linked(null))
  await waitFor(() => expect(make).toBeEnabled())
})

test('問題の設定を読み直す間は, 開いていた確認を隠し, 読み終わるとまた出す', async () => {
  const held = holdReread()
  renderTab()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.click(button)
  expect(await screen.findByRole('dialog', { name: '学習のプロジェクトへ書き出す' })).toBeTruthy()

  reread()
  await screen.findByText(REREAD_NOTE)
  expect(screen.queryByRole('dialog', { name: '学習のプロジェクトへ書き出す' })).toBeNull()
  held.release(linked(null))
  expect(await screen.findByRole('dialog', { name: '学習のプロジェクトへ書き出す' })).toBeTruthy()
})

test('問題の設定の読み直しに失敗しても, 書き出しのボタンは押せるようになる', async () => {
  const held = holdReread()
  renderTab()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeEnabled())
  reread()
  await screen.findByText(REREAD_NOTE)
  held.fail(new ApiError(500, '読めません'))
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled(),
  )
  expect(screen.queryByText(REREAD_NOTE)).toBeNull()
})

test('役割を読めなければ, 今までどおり確認のカードが理由を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockRejectedValue(new ApiError(422, '問題を読めません'))
  const check = renderTab()
  // 確認も同じ理由で断る (カードが理由を出す)
  check.mockRejectedValue(new ApiError(422, '問題を読めません'))
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(screen.getByRole('alert').textContent).toContain('問題を読めません')
  expect(check).toHaveBeenCalled()
  expect(screen.queryByRole('link', { name: 'グループ分けのタブへ移る' })).toBeNull()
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
  await confirmExport()
  await screen.findAllByRole('alert')
  expect(exporter).toHaveBeenCalledTimes(1)
  expect(onProgressChange).not.toHaveBeenCalled()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()

  fireEvent.click(button)
  await confirmExport()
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
  await confirmExport()
  // 書き出した場所は学習のプロジェクトから見た形で出し, 全体のパスはたたんだ「場所」の中に出す
  expect(await screen.findByText(/学習のプロジェクトへ書き出しました/)).toHaveTextContent(
    '学習のプロジェクトへ書き出しました: data/dataset',
  )
  expect(screen.getByText('書き出し先: data/dataset')).toBeVisible()
  for (const place of screen.getAllByText(PLACE.dataset!)) expect(place).not.toBeVisible()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
})

const LOST = '「格子を粗くする」で、入力の細かい変化が 97% 消えました。'

test('学習のプロジェクトへ書き出した結果の下に注意を並べ, 注意が無ければ見出しも出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const exporter = vi
    .spyOn(api, 'exportProject')
    .mockResolvedValue({ ...EXPORTED, notes: [LOST, '画像の無い領域が 1 件あり、除きました。'] })
  renderTab()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  fireEvent.click(button)
  await confirmExport()
  expect(await screen.findByText('書き出しの注意:')).toBeVisible()
  expect(screen.getByText(LOST)).toBeVisible()
  expect(screen.getByText(/画像の無い領域が 1 件/)).toBeVisible()

  exporter.mockResolvedValue({ ...EXPORTED, notes: [] })
  fireEvent.click(button)
  await confirmExport()
  await waitFor(() => expect(screen.queryByText('書き出しの注意:')).toBeNull())
  expect(await screen.findByText(/学習のプロジェクトへ書き出しました/)).toBeVisible()
})

test('名前を付けて書き出した結果の下にも注意を並べ, 数値でない列の注意は列の種類に合わせて言う', async () => {
  vi.spyOn(api, 'exportDataset').mockResolvedValue({
    path: '/work/datasets/表',
    info: { format_version: 2, splits: {}, entries: {} },
    notes: [LOST, '列 city は数値ではありません (str)。学習の前に「日時の分解」を足してください。'],
  })
  const profile = {
    ...PROFILE,
    columns: { ...PROFILE.columns, city: { dtype: 'str', type: 'categorical' } },
  } as unknown as Profile
  renderTab({}, PLACE, null, 'table', RECIPE, undefined, [], null, undefined, profile)
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  fireEvent.click(await screen.findByRole('button', { name: '学習用に書き出す' }))
  expect(await screen.findByText('書き出しの注意:')).toBeVisible()
  expect(screen.getByText(LOST)).toBeVisible()
  expect(
    screen.getByText(
      '列 city は数値ではありません。「ワンホットエンコード」か「ラベルエンコード」の手順を足してください。',
    ),
  ).toBeVisible()
})

/** 書き出す前の確認のダイアログで, 書き出すと答える */
async function confirmExport() {
  fireEvent.click(
    await screen.findByRole('button', { name: /^(上書きして書き出す|このまま書き出す)$/ }),
  )
}

const STALE =
  '書き出した後に問題の答え (問いへの答え) が変わりました (どの問いかは記録していません). 上書きして書き出し直してください'

/** 書き出した後に答えが変わった様子 */
const STALE_PLACE: ProjectPlace = {
  ...PLACE,
  state: 'dataset',
  stale: true,
  stale_summary: STALE,
}

const EXPORTED = {
  path: PLACE.dataset!,
  info: { format_version: 2, splits: {}, entries: {} },
  hints: null,
} as unknown as Awaited<ReturnType<typeof api.exportProject>>

test('書き出した後に答えが変わっていれば古い旨を出し, 書き出し直すと消える', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  vi.spyOn(api, 'exportProject').mockResolvedValue(EXPORTED)
  const onProgressChange = vi.fn()
  renderTab({ onProgressChange }, STALE_PLACE)
  expect(await screen.findByText(STALE)).toBeInTheDocument()
  expect(
    screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }),
  ).toHaveAccessibleDescription(expect.stringContaining(STALE))

  // 書き出し直すと, 読み直した様子 (古くない) から消える
  const read = vi.mocked(api.project)
  read.mockResolvedValue({ ...PLACE, state: 'dataset' })
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await confirmExport()
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(screen.queryByText(STALE)).not.toBeInTheDocument())
  expect(onProgressChange).toHaveBeenCalledTimes(1)
})

test('時系列の予測を学習のプロジェクトへ書き出したら, 出力の幅をクラスの数でなく予測する列の数と出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  vi.spyOn(api, 'exportProject').mockResolvedValue({
    ...EXPORTED,
    info: { format_version: 2, splits: {}, entries: {}, task: 'forecasting' },
    hints: { input_shape: [7], input_dtype: 'float32', outputs: 3 },
  })
  renderTab({}, { ...PLACE, state: 'dataset' })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await confirmExport()
  expect(await screen.findByText(/予測する列の数。列ごとに値を 1 つ出す/)).toBeInTheDocument()
  expect(screen.queryByText(/クラスの数/)).toBeNull()
})

test('書き出した後の読み直しに失敗したら, 前に読んだ古い旨を出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  vi.spyOn(api, 'exportProject').mockResolvedValue(EXPORTED)
  renderTab({}, STALE_PLACE)
  expect(await screen.findByText(STALE)).toBeInTheDocument()

  const read = vi.mocked(api.project)
  read.mockRejectedValue(new ApiError(500, '読めません'))
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await confirmExport()
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  expect(await screen.findAllByRole('alert')).not.toHaveLength(0)
  expect(screen.queryByText(STALE)).not.toBeInTheDocument()
})

test('問題から始めたデータでは, 学習のプロジェクトへの書き出しを上に, 名前を付けた書き出しを折りたたんだ従にする', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab()
  const main = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  const fold = screen.getByText('別の場所に名前を付けて書き出す').closest('details')!
  expect(fold.open).toBe(false)
  expect(fold.contains(main)).toBe(false)
  expect(fold.contains(screen.getByRole('button', { name: '学習用に書き出す' }))).toBe(true)
  // 主のボタンが従より前にある
  expect(main.compareDocumentPosition(fold) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

test('問題の記録が無いデータでは, 名前を付けた書き出しを折りたたまない', async () => {
  renderTab({}, PLACE, null)
  const button = await screen.findByRole('button', { name: '学習用に書き出す' })
  expect(button.closest('details')).toBeNull()
  expect(screen.queryByText('別の場所に名前を付けて書き出す')).toBeNull()
})

test('学習のプロジェクトへ書き出した直後は, 前の物の文でなく今書き出した物の文を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  vi.spyOn(api, 'exportProject').mockResolvedValue(EXPORTED)
  const read = vi.spyOn(api, 'project')
  renderTab({}, { ...PLACE, state: 'dataset' })
  expect(await screen.findByText(/前に書き出したものがあります/)).toBeInTheDocument()
  read.mockResolvedValue({ ...PLACE, state: 'dataset' })
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await confirmExport()
  expect(await screen.findByText(/今書き出したものがあります/)).toBeInTheDocument()
  expect(screen.queryByText(/前に書き出したものがあります/)).not.toBeInTheDocument()
})

test('問題はあるが学習のプロジェクトの記録が無いデータでは, 名前を付けた書き出しを折りたたまない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab({}, { ...PLACE, dataset: null, ready: false, reason: '記録がありません' })
  await screen.findByText('記録がありません')
  const button = screen.getByRole('button', { name: '学習用に書き出す' })
  expect(button.closest('details')).toBeNull()
})

test('書き出し先を読む間と読めなかった間は, 名前を付けた書き出しを折りたたまない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  // mockResolvedValue に渡した promise の結果を待つので, 終わらない promise で読む間を作れる
  renderTab({}, new Promise(() => undefined) as unknown as ProjectPlace)
  expect(
    (await screen.findByRole('button', { name: '学習用に書き出す' })).closest('details'),
  ).toBeNull()
  cleanup()
  renderTab()
  vi.mocked(api.project).mockRejectedValue(new ApiError(500, '読めません'))
  await screen.findByText('読めません')
  expect(screen.getByRole('button', { name: '学習用に書き出す' }).closest('details')).toBeNull()
  expect(screen.getByRole('button', { name: '学習用に書き出す' }).closest('details')).toBeNull()
})

// 手順を足して下書きを書くテストは, 同じデータの下書きを残さないように後ろに置く
test('音声で分析から手順を作れないときは, 手で足す逃げ道を理由に添える', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'audio', { ...RECIPE, item_steps: [] })
  const project = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  const notes = await screen.findAllByText(/分析から手順を作れませんでした/, {}, { timeout: 4000 })
  expect(notes).toHaveLength(2)
  for (const note of notes)
    expect(note).toHaveTextContent('「追加する 1 件ごとの前処理を選ぶ」から手で足して')
  expect(project).toBeDisabled()
  // 作れないので押しても 0 個のまま. 手で足すための選びは出ている
  fireEvent.click(screen.getByRole('button', { name: '学習用の配列にする手順を作る' }))
  expect(project).toBeDisabled()
  expect(screen.getByRole('combobox', { name: /追加する 1 件ごとの前処理/ })).toBeInTheDocument()
})

/** 1 件ごとの前処理の手順を, 並びの順の番号と名前で返す */
function itemOrder(): string[] {
  const card = screen.getByRole('region', { name: '1 件ごとの前処理' })
  return within(card)
    .getAllByRole('button', { name: /^手順 \d+ の前と後を見る$/ })
    .map((button) => button.textContent ?? '')
}

test('格子を粗くする手順を足すと標準化の前に入り, 保存してある並びは変えない', async () => {
  const info = (op: string) => ({ op, kind: 'array', params: {}, description: '', limits: {} })
  const extra = {
    itemSteps: ['standardize_array', 'coarsen_array'].map(info),
  } as unknown as Partial<ComponentProps<typeof RecipeTab>>
  const scale = { op: 'standardize_array' }
  const coarse = { op: 'coarsen_array', cells: 2 }
  const draw = (items: Recipe['item_steps']) =>
    renderTab(
      {},
      PLACE,
      null,
      'array',
      { ...RECIPE, item_steps: items },
      undefined,
      [],
      null,
      undefined,
      PROFILE,
      extra,
    )
  // 後ろに置いて保存したレシピは, そのままの並びで出す
  draw([scale, coarse])
  await screen.findByRole('combobox', { name: /追加する 1 件ごとの前処理/ })
  expect(itemOrder()).toEqual([
    expect.stringMatching(/^1配列の標準化/),
    expect.stringMatching(/^2/),
  ])
  cleanup()

  draw([scale])
  const picks = await screen.findByRole('combobox', { name: /追加する 1 件ごとの前処理/ })
  fireEvent.change(picks, { target: { value: 'coarsen_array' } })
  const card = screen.getByRole('region', { name: '1 件ごとの前処理' })
  fireEvent.click(within(card).getByRole('button', { name: '足す' }))
  expect(itemOrder()[1]).toMatch(/^2配列の標準化/)
  const save = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  fireEvent.click(screen.getByRole('button', { name: 'レシピを保存' }))
  await waitFor(() => expect(save).toHaveBeenCalled())
  expect(save.mock.calls[0]![1].item_steps).toEqual([{ op: 'coarsen_array' }, scale])
})

test('平均の縮め方は, 元の数にする手順を前に置くと選べ, 後ろに動かすと選び直すよう伝える', async () => {
  const info = (op: string, params: Record<string, string>) => ({
    op,
    kind: 'image',
    params,
    description: '',
    limits: {},
  })
  const extra = {
    itemSteps: [
      info('resize', { width: '幅', height: '高さ', method: 'nearest か mean' }),
      info('raw_values', { fill: 'zero か near' }),
    ],
  } as unknown as Partial<ComponentProps<typeof RecipeTab>>
  const size = { op: 'resize', width: 8, height: 8 }
  renderTab(
    {},
    PLACE,
    null,
    'image',
    { ...RECIPE, item_steps: [size, { op: 'raw_values' }] },
    undefined,
    [],
    null,
    undefined,
    PROFILE,
    extra,
  )
  const card = await screen.findByRole('region', { name: '1 件ごとの前処理' })
  const shrink = () => within(card).getByRole('combobox', { name: '元の数の縮め方' })
  const mean = () => within(shrink()).getByRole('option', { name: '測れた画素だけを平均する' })
  const reason = /この手順より前に「元の数のまま使う」を置くと選べます。/
  expect(mean()).toBeDisabled()
  expect(shrink()).toHaveAccessibleDescription(reason)

  fireEvent.click(within(card).getByRole('button', { name: '手順 2 を上へ' }))
  expect(mean()).toBeEnabled()
  expect(shrink()).toHaveAccessibleDescription(/^深度のように元の数で使う画像の大きさを変えるとき/)
  fireEvent.change(shrink(), { target: { value: 'mean' } })
  expect(shrink()).toHaveValue('mean')
  expect(within(card).queryByText(/選び直してください/)).toBeNull()

  fireEvent.click(within(card).getByRole('button', { name: '手順 1 を下へ' }))
  expect(within(card).getByText(/元の数の縮め方を選び直してください/)).toHaveTextContent(reason)
  fireEvent.change(shrink(), { target: { value: 'nearest' } })
  const save = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  fireEvent.click(screen.getByRole('button', { name: 'レシピを保存' }))
  await waitFor(() => expect(save).toHaveBeenCalled())
  expect(save.mock.calls[0]![1].item_steps).toEqual([size, { op: 'raw_values' }])
})

/** 正解の文の手順の説明 (API の info の target_steps) */
const TARGET_INFO = {
  op: 'pretrained_tokenizer',
  kinds: ['image', 'text', 'pointcloud', 'audio'],
  params: { model: '学習済みのモデルの名前' },
  description: '正解の文を番号の並びにする',
  required: ['model'],
  limits: { length: 65536 },
}

/** 正解の文の列のある音声の分析 (分析は文の列を分類と推定する) */
const SPEECH_PROFILE = {
  ...PROFILE,
  summary: { kind: 'audio', rows: 10, roles: {}, has_items: true },
  overview: { roles: { path: 'path' } },
  columns: {
    path: { dtype: 'object', type: 'categorical' } as unknown as ColumnInfo,
    transcription: { dtype: 'object', type: 'text' } as unknown as ColumnInfo,
  },
  target: { column: 'transcription', task: 'classification' },
} as unknown as Profile

test('正解が文の問題では, 正解の文の列を分類と推定せず, 正解の文の手順を求める', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const recipe: Recipe = {
    ...RECIPE,
    target: 'transcription',
    item_steps: [{ op: 'resample', rate: 16000 }],
  }
  const check = renderTab(
    {},
    PLACE,
    '/work/problem/problem.yaml',
    'audio',
    recipe,
    undefined,
    [],
    'transcription',
    undefined,
    SPEECH_PROFILE,
    { targetSteps: [TARGET_INFO], textTarget: true },
  )
  expect(await screen.findByRole('button', { name: '正解の文の手順を足す' })).toBeTruthy()
  // 確かめるレシピもタスクを決めないまま
  await waitFor(() => expect(check).toHaveBeenCalled())
  expect(check.mock.calls.at(-1)![1].task).toBe('none')
  expect(
    (await screen.findAllByText(/正解の文を番号の並びにする手順がありません/)).length,
  ).toBeGreaterThan(0)
})

test('正解が文の問題でなければ, 中身のあるデータでもタスクを決めないレシピは推定したタスクにする', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const recipe: Recipe = {
    ...RECIPE,
    target: 'transcription',
    item_steps: [{ op: 'resample', rate: 16000 }],
  }
  const check = renderTab(
    {},
    PLACE,
    '/work/problem/problem.yaml',
    'audio',
    recipe,
    undefined,
    [],
    'transcription',
    undefined,
    SPEECH_PROFILE,
    { targetSteps: [TARGET_INFO] },
  )
  await waitFor(() => expect(check).toHaveBeenCalled())
  expect(check.mock.calls.at(-1)![1].task).toBe('classification')
  expect(screen.queryByRole('button', { name: '正解の文の手順を足す' })).toBeNull()
})

/** 区間の正解の手順の説明 (API の info の target_steps) */
const SEGMENT_INFO = {
  op: 'segment_frames',
  kinds: ['audio'],
  params: { step: '刻みの秒 (既定 0.02)' },
  description: '区間を刻みごとのクラスの並びにする',
  required: [],
  limits: {},
}

/** 区間の表から読んだ区間の列のある音声の分析 (分析は区間の列を分類と推定する) */
const SEGMENT_PROFILE = {
  ...SPEECH_PROFILE,
  summary: { ...SPEECH_PROFILE.summary, segments_column: 'segments' },
  columns: {
    path: { dtype: 'object', type: 'categorical' } as unknown as ColumnInfo,
    segments: { dtype: 'object', type: 'text' } as unknown as ColumnInfo,
  },
  target: { column: 'segments', task: 'classification' },
} as unknown as Profile

test('区間の列を目的変数にすると, 分類と推定せず, 区間の正解の手順を求める', async () => {
  const recipe: Recipe = {
    ...RECIPE,
    target: 'segments',
    item_steps: [{ op: 'fix_length', seconds: 2 }],
  }
  renderTab(
    {},
    PLACE,
    null,
    'audio',
    recipe,
    undefined,
    [],
    'segments',
    undefined,
    SEGMENT_PROFILE,
    { targetSteps: [TARGET_INFO, SEGMENT_INFO] },
  )
  const add = await screen.findByRole('button', { name: '区間の正解の手順を足す' })
  expect(screen.queryByRole('button', { name: '正解の文の手順を足す' })).toBeNull()
  expect(screen.getByLabelText('タスク')).toHaveValue('none')
  expect(
    (await screen.findAllByText(/区間を刻みごとのクラスにする手順がありません/)).length,
  ).toBeGreaterThan(0)
  // 足すと刻みの秒の欄と刻みの数を出し, 理由は消える
  fireEvent.click(add)
  expect(await screen.findByLabelText('刻みの秒')).toHaveValue(0.02)
  expect(screen.getByText(/1 件の正解は 100 個の刻みになります。/)).toBeTruthy()
  await waitFor(() =>
    expect(screen.queryByText(/区間を刻みごとのクラスにする手順がありません/)).toBeNull(),
  )
  expect(screen.getByLabelText('タスク')).toHaveValue('none')
})

test('表なら, 1 件ごとの前処理の理由を出さず書き出せる', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab()
  expect(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled()
  expect(screen.queryByText(/を学習用の配列にする手順がありません/)).toBeNull()
})

test('手順は日本語の名前と中身の 1 行で出し, 関数名を title に, YAML を閉じた中に置く', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', {
    ...RECIPE,
    steps: [{ op: 'one_hot', columns: ['plan'] }, { op: 'my_step' }],
  })
  const summary = await screen.findByRole('list', { name: 'レシピの手順' })
  expect(within(summary).getByTitle('one_hot')).toHaveTextContent('ワンホットエンコード')
  expect(within(summary).getByText('plan')).toBeInTheDocument()
  // 表に無い手順は関数名のまま
  expect(within(summary).getByText('my_step')).toBeInTheDocument()
  const yaml = screen.getByText(/format_version/)
  expect(yaml.closest('details')).not.toHaveAttribute('open')
})

/** 条件から列を作る手順の情報 (ML-EDA の一覧と同じ引数) */
const CONDITION: StepInfo = {
  op: 'condition',
  params: { column: '比べる列', name: '作る列の名前 (省略すると column を書き換える)' },
  description: '条件に合うかで 2 つの値の列を作る',
  fits: false,
}

test('目的変数から作る condition は, 名前の欄を止めて目的変数を書き換えることを出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const rain = { ...RECIPE, target: 'rain', task: 'classification' }
  renderTab(
    {},
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    {
      ...rain,
      steps: [
        { op: 'condition', column: 'rain' },
        { op: 'condition', column: 'rain', name: 'umbrella' },
        { op: 'condition', column: 'spend', name: 'big' },
      ],
    },
    undefined,
    [CONDITION],
    'rain',
  )
  const fields = await screen.findAllByRole('textbox', { name: '作る列の名前' })
  expect(fields).toHaveLength(3)
  // 空なら止め, 書いた名前は消せるように止めない. どちらも理由を出す
  expect(fields[0]).toBeDisabled()
  expect(fields[0]).toHaveAccessibleDescription(
    expect.stringContaining('目的変数 rain の値を書き換えます'),
  )
  expect(fields[1]).toBeEnabled()
  expect(fields[1]).toHaveAccessibleDescription(expect.stringContaining('名前は付けられません'))
  // 目的変数でない列からは, 今までどおり名前を付けて列を足せる
  expect(fields[2]).toBeEnabled()
  expect(fields[2]).not.toHaveAccessibleDescription(expect.stringContaining('名前は付けられません'))
})

test('欠損の補完の value は, 欄の見出しも中身の 1 行も「定数の値」と出す (比べる値と取り違えない)', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const impute: StepInfo = {
    op: 'impute',
    params: { columns: '埋める列', strategy: '埋め方', value: 'constant で埋める値' },
    description: '欠損を埋める',
    fits: true,
  }
  renderTab(
    {},
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    { ...RECIPE, steps: [{ op: 'impute', columns: ['spend'], strategy: 'constant', value: 0 }] },
    undefined,
    [impute],
  )
  expect(await screen.findByRole('textbox', { name: '定数の値' })).toHaveValue('0')
  expect(screen.queryByRole('textbox', { name: '比べる値' })).toBeNull()
  expect(screen.getAllByText('spend (埋め方 constant, 定数の値 0)').length).toBeGreaterThan(0)
})

test('画像の 1 件ごとの前処理が 0 個なら, 2 つの書き出しを押せず, 理由を出し, 手順を足すと押せる', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const media = { ...RECIPE, item_steps: [] }
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'image', media)
  const project = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  const named = screen.getByRole('button', { name: '学習用に書き出す' })
  const reason =
    '中身を配列にする手順がありません。「決めてほしいこと」の「分析から作る」を押してから書き出してください'
  const notes = await screen.findAllByText(reason)
  expect(notes).toHaveLength(2)
  for (const button of [project, named]) {
    expect(button).toBeDisabled()
    const ids = (button.getAttribute('aria-describedby') ?? '').split(' ')
    expect(notes.some((note) => ids.includes(note.id))).toBe(true)
  }
  // 分析から手順を作ると理由が消え, 2 つの書き出しが押せる
  fireEvent.click(screen.getByRole('button', { name: '学習用の配列にする手順を作る' }))
  await waitFor(() => expect(screen.queryByText(reason)).toBeNull())
  expect(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled()
  expect(screen.getByRole('button', { name: '学習用に書き出す' })).toBeEnabled()
})

/** 全ての手順の後の様子 (学習に使う列に残る数値でない列を渡す) */
function previewWith(textColumns: string[]): PreviewResult {
  const frame = { rows: 10, columns: [{ name: 'spend', dtype: 'float64' }], head: [] }
  return {
    before: frame,
    after: frame,
    added: [],
    removed: [],
    features: ['spend', ...textColumns],
    notes: textColumns.map((name) => `${name} は数値ではありません (str). 学習の前にエンコード…`),
    text_columns: textColumns,
  }
}

test('学習に使う列に数値でない列が残る間は, 学習のプロジェクトへ書き出せず, 理由と手順を作る道を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, previewWith(['plan']))
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(true))
  expect(button).toHaveAccessibleDescription(expect.stringContaining('数値でない列 (plan)'))
  // 書き出しの欄に「学習できる形にする手順を作る」が 1 つ出る (手順の欄のボタンは別の名前)
  expect(screen.getAllByRole('button', { name: '学習できる形にする手順を作る' })).toHaveLength(1)
  expect(screen.getByRole('button', { name: '列の型から手順を作る (下書き)' })).toBeInTheDocument()
})

test('学習に使う列に欠損が残る間は, 学習のプロジェクトへ書き出せず, 理由と手順を作る道を出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const missing = { ...previewWith([]), missing_columns: ['spend'] }
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, missing)
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(true))
  expect(button).toHaveAccessibleDescription(
    expect.stringContaining('学習に使う列 (spend) に欠損が残っているので書き出せません'),
  )
  expect(screen.getAllByRole('button', { name: '学習できる形にする手順を作る' })).toHaveLength(1)
})

/** 式で組み立てる問題から始めたデータの前処理の欄を描く */
function renderFormula(kind: string, recipe: Recipe, preview: PreviewResult, profile = PROFILE) {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const path = '/work/problem/problem.yaml'
  renderTab({}, PLACE, path, kind, recipe, preview, [], null, undefined, profile, { formula: true })
}

test('式で組み立てる問題では, 目的変数も値を変える手順も勧めずに書き出せる', async () => {
  // 偏った列の気付きがあっても, 対数変換を勧めない
  const skewed = {
    ...PROFILE,
    findings: [{ severity: 'info', code: 'skewed', message: '', columns: ['spend'] }],
  } as unknown as Profile
  renderFormula('table', RECIPE, previewWith([]), skewed)
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeEnabled())
  expect(screen.queryByText('目的変数を選んでください')).toBeNull()
  expect(screen.getByText(/式で組み立てる問題では使いません/)).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /気付きから/ })).toBeNull()
  expect(screen.queryByRole('button', { name: /列の型から手順を作る/ })).toBeNull()
  expect(screen.getByText('まだ手順がありません。足さなくても書き出せます。')).toBeInTheDocument()
})

test('式で組み立てる問題では, 欠けた値が残る間は書き出せず, 無くす手順を選ぶよう伝える', async () => {
  renderFormula('table', RECIPE, { ...previewWith([]), missing_columns: ['spend'] })
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeDisabled())
  expect(button).toHaveAccessibleDescription(
    '式で使う列 (spend) に欠けた値が残っているので書き出せません。下の「調整する」の手順に、「欠損のある行の削除」か「欠損の補完」を足してください。',
  )
  expect(screen.queryByRole('button', { name: '学習できる形にする手順を作る' })).toBeNull()
})

test.each([
  ['文の列だけ', ['answer'], ''],
  [
    '文の列と数の列',
    ['answer', 'spend'],
    'spend は、「欠損のある行の削除」か「欠損の補完」を足してください。',
  ],
])(
  '式で組み立てる問題では, 文として学ぶ列の欠けた値に補完を勧めない (%s)',
  async (_, missing, others) => {
    const preview = { ...previewWith([]), missing_columns: missing, written_columns: ['answer'] }
    renderFormula('table', RECIPE, preview)
    const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
    await waitFor(() => expect(button).toBeDisabled())
    expect(button).toHaveAccessibleDescription(
      `式で使う列 (${missing.join('、')}) に欠けた値が残っているので書き出せません。answer は、欠けている行を「欠損のある行の削除」で除いてください。補完すると、間違った文を学習に使うことになります。${others}手順は、下の「調整する」で足せます。`,
    )
  },
)

test('式で組み立てる問題では, 数値でない列を番号に直す手順の名前を伝え, 無いボタンを案内しない', async () => {
  renderFormula('table', RECIPE, previewWith(['plan']))
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeDisabled())
  expect(button).toHaveAccessibleDescription(
    '式で使う列 (plan) は数値でないので書き出せません。カテゴリの列なら、下の「調整する」の手順に「ラベルエンコード」を足してください。文や日時の列は、そのままでは式で使えません。',
  )
  expect(screen.queryByRole('button', { name: '学習できる形にする手順を作る' })).toBeNull()
})

test('式で組み立てる問題の画像は手順が無くても書き出せ, 文は番号の並びにする手順を求める', async () => {
  const bare = { ...RECIPE, item_steps: [] }
  renderFormula('image', bare, previewWith([]))
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled(),
  )
  expect(screen.queryByRole('button', { name: '学習用の配列にする手順を作る' })).toBeNull()
  cleanup()
  renderFormula('text', bare, previewWith([]))
  expect(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeDisabled()
  expect(screen.getByRole('button', { name: '学習用の配列にする手順を作る' })).toBeEnabled()
})

test('組の画像は手順も目的変数も無しで書き出せ, 相手を外すと手順を求める', async () => {
  const sharp = { name: 'sharp', kind: 'image', column: 'sharp', align: true }
  const pairs = {
    ...PROFILE,
    summary: { ...PROFILE.summary, kind: 'image', has_items: true },
    items: { kind: 'image', count: 10, recommended: { materials: [sharp], steps: [] } },
  } as unknown as Profile
  const save = vi.spyOn(api, 'exportDataset').mockResolvedValue({
    path: '/d/pairs',
    info: { task: 'none', splits: { train: {} }, materials: [{ name: 'x' }, { name: 'sharp' }] },
  } as unknown as Awaited<ReturnType<typeof api.exportDataset>>)
  renderTab(
    {},
    PLACE,
    null,
    'image',
    { ...RECIPE, materials: [sharp] },
    undefined,
    [],
    null,
    undefined,
    pairs,
  )
  const button = await screen.findByRole('button', { name: '学習用に書き出す' })
  await waitFor(() => expect(button).toBeEnabled())
  expect(screen.getByText(/組の相手を正解に使うので/)).toBeInTheDocument()
  fireEvent.click(button)
  await waitFor(() => expect(save).toHaveBeenCalled())
  // 使い方の例は, 入力の組をほどいて読む
  expect(await screen.findByText(/TensorDataset\(\*inputs, \*answers\)/)).toBeInTheDocument()

  const card = screen.getByRole('region', { name: '書き出す入力データ' })
  fireEvent.click(within(card).getByRole('checkbox', { name: /^sharp/ }))
  await waitFor(() => expect(button).toBeDisabled())
})

test('式で使う値を標準化したら, 止めずに, 求めた値の単位も変わることを列の名前と伝える', async () => {
  renderFormula('table', RECIPE, {
    ...previewWith([]),
    unit_changes: [{ op: 'standardize', names: ['spend', 'visits'] }],
  })
  expect(
    await screen.findByText(
      '式は、「標準化」をした後の spend、visits の値で計算します。求めた値の単位も変わります。',
    ),
  ).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled()
})

test('学習に使う列で目的変数が決まる間は, 学習のプロジェクトへ書き出せず, 削除するカードを出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const decisive = {
    ...previewWith([]),
    decisive_columns: [
      { column: 'spend', rule: 'spend が 1 以上なら y は 1 です。', message: '理由の文' },
    ],
  }
  const onDecisive = vi.fn()
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, decisive, [], 'y', onDecisive)
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(true))
  expect(button).toHaveAccessibleDescription(
    expect.stringContaining('学習に使う列 (spend) の値で目的変数が決まるので、書き出せません'),
  )
  await waitFor(() => expect(onDecisive).toHaveBeenCalledWith(['spend']))
  expect(screen.getByText('spend の値で目的変数 y が決まります')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'spend を削除する' })).toBeInTheDocument()
})

test('複数の系列を分けていない間は書き出せず, 分ける列を選ぶとレシピに入る', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const split: Recipe = {
    ...RECIPE,
    steps: [{ op: 'lag', columns: ['spend'], lags: [1], by: ['shop'] }],
  }
  const mixed = {
    ...previewWith([]),
    series: {
      time: 'date',
      refused: true,
      message: '別の店の値が入ります。',
      choices: [{ by: ['shop'], recipe: split }],
    },
  }
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, mixed, [], 'y')
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(true))
  expect(button).toHaveAccessibleDescription(
    expect.stringContaining('過去の値や正解に別の系列の値が入るので、書き出せません'),
  )
  expect(screen.getByText('別の店の値が入ります。')).toBeInTheDocument()
  const tried = vi.mocked(api.preview)
  fireEvent.click(screen.getByRole('button', { name: 'shop で分ける' }))
  await waitFor(() => expect(tried.mock.calls.at(-1)![1].steps).toEqual(split.steps))
})

test('「で分ける」を押したら手順の欄にも列が入り, 欄に触れても元に戻らない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const lag = { op: 'lag', columns: ['spend'], lags: [1] }
  const info: StepInfo = {
    op: 'lag',
    params: { by: '系列を分ける列' },
    description: '過去の値の列を作る',
    fits: false,
  }
  const mixed = {
    ...previewWith([]),
    series: {
      time: 'date',
      refused: true,
      message: '別の店の値が入ります。',
      choices: [{ by: ['shop'], recipe: { ...RECIPE, steps: [{ ...lag, by: ['shop'] }] } }],
    },
  }
  const undivided = { ...RECIPE, steps: [{ ...lag, by: [] }] }
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', undivided, mixed, [info], 'y')
  expect(await screen.findByDisplayValue('[]')).toBeInTheDocument()
  fireEvent.click(await screen.findByRole('button', { name: 'shop で分ける' }))
  const field = await screen.findByDisplayValue('[ shop ]')
  fireEvent.focus(field)
  fireEvent.blur(field)
  const tried = vi.mocked(api.preview)
  await waitFor(() => expect(tried.mock.calls.at(-1)![1].steps).toEqual([{ ...lag, by: ['shop'] }]))
  expect(screen.getByDisplayValue('[ shop ]')).toBeInTheDocument()
})

test('書き出しの欄の「学習できる形にする手順を作る」は, 作った手順を保存して進みを知らせる', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const saved = vi
    .spyOn(api, 'saveRecipe')
    .mockImplementation((_, recipe) => Promise.resolve(recipe))
  const onProgressChange = vi.fn()
  renderTab(
    { onProgressChange },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    RECIPE,
    previewWith(['plan']),
  )
  fireEvent.click(await screen.findByRole('button', { name: '学習できる形にする手順を作る' }))
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  expect(saved).toHaveBeenCalledTimes(1)
  // 保存したのは列の型から作った手順 (手順の欄のボタンと同じ作り方)
  const made = autoRecipe(PROFILE.columns, null, [], {}, null, null, null, 'none')
  expect(made.length).toBeGreaterThan(0)
  expect(saved).toHaveBeenCalledWith('s1', { ...RECIPE, steps: made })
  // 目的変数を決めていないので, 保存したことと, 書き出す前に決めてほしいことを 1 つの文で出す
  expect(
    await screen.findByText(
      '保存しました。決めてほしいことが 1 件残っています。「決めてほしいこと」で決めてから書き出してください。',
    ),
  ).toBeInTheDocument()
  expect(screen.queryByText('保存しました')).toBeNull()
  expect(screen.queryByText(/保存していない変更があります/)).toBeNull()
})

/** 数値でない列が残る, 書き出しの欄の「学習できる形にする手順を作る」までを描く */
async function renderMake(recipe: Recipe = RECIPE) {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const onProgressChange = vi.fn()
  renderTab(
    { onProgressChange },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    recipe,
    previewWith(['plan']),
  )
  const make = await screen.findByRole('button', { name: '学習できる形にする手順を作る' })
  return { make, onProgressChange }
}

test('書き出しの欄の道は, 今の手順を置き換えて保存するかを確かめ, 断ると保存しない', async () => {
  const saved = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
  const steps = [{ op: 'drop_columns', columns: ['visits'] }]
  const { make, onProgressChange } = await renderMake({ ...RECIPE, steps })
  fireEvent.click(make)
  expect(confirm).toHaveBeenCalledWith('今の手順を、列の型から作った手順に置き換えて保存しますか')
  expect(saved).not.toHaveBeenCalled()
  expect(onProgressChange).not.toHaveBeenCalled()
  expect(screen.getByText(/手順 \(1\)/)).toBeInTheDocument()
})

test('手順が空でも, 保存していない変更があれば一緒に保存するかを確かめる', async () => {
  const saved = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
  const { onProgressChange } = await renderMake()
  fireEvent.change(screen.getByLabelText('タスク'), { target: { value: 'regression' } })
  await screen.findByText(/保存していない変更があります/)
  fireEvent.click(await screen.findByRole('button', { name: '学習できる形にする手順を作る' }))
  expect(confirm).toHaveBeenCalledWith(
    '列の型から作った手順に置き換えて、保存していない変更と一緒に保存しますか',
  )
  expect(saved).not.toHaveBeenCalled()
  expect(onProgressChange).not.toHaveBeenCalled()
})

test('書き出しの欄の道は, 保存している間は押せない', async () => {
  vi.spyOn(api, 'saveRecipe').mockReturnValue(new Promise(() => undefined))
  const { make } = await renderMake()
  fireEvent.click(make)
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '学習できる形にする手順を作る' })).toBeDisabled(),
  )
  expect(api.saveRecipe).toHaveBeenCalledTimes(1)
})

test('書き出しの欄の道の保存に失敗すると, 進みを知らせず, エラーを出し, 下書きを残す', async () => {
  vi.spyOn(api, 'saveRecipe').mockRejectedValue(new ApiError(500, '書けません'))
  const { make, onProgressChange } = await renderMake()
  fireEvent.click(make)
  expect(await screen.findByText('書けません')).toBeInTheDocument()
  expect(screen.getByText(/保存していない変更があります/)).toBeInTheDocument()
  expect(onProgressChange).not.toHaveBeenCalled()
})

test('手順の欄の「列の型から手順を作る (下書き)」は, 下書きを替えるだけで保存しない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const saved = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  const onProgressChange = vi.fn()
  renderTab({ onProgressChange })
  const button = await screen.findByRole('button', { name: '列の型から手順を作る (下書き)' })
  // 作った手順は下書きで, 保存しなくても「保存と書き出し」の欄で書き出せば次へ進むことをボタンの近くに出す
  await screen.findByText(/で書き出すと、手順も保存して次へ進みます/)
  expect(button).toHaveAccessibleDescription(
    expect.stringContaining('「保存と書き出し」の欄で書き出すと、手順も保存して次へ進みます'),
  )
  expect(button).not.toHaveAccessibleDescription(expect.stringContaining('「レシピを保存」'))
  fireEvent.click(button)
  expect(await screen.findByText(/保存していない変更があります/)).toBeInTheDocument()
  expect(saved).not.toHaveBeenCalled()
  expect(onProgressChange).not.toHaveBeenCalled()
})

test('学習できる形の下書きを保存していなければ, 書き出すと手順も保存して次へ進むと出す', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, previewWith([]))
  fireEvent.click(await screen.findByRole('button', { name: '列の型から手順を作る (下書き)' }))
  expect(await screen.findByText('書き出すと手順も保存して次へ進みます')).toBeInTheDocument()
})

test('数値でない列が残らなければ, 学習のプロジェクトへ書き出せる', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', RECIPE, previewWith([]))
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(api.preview).toHaveBeenCalled())
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
  expect(screen.queryByRole('button', { name: '学習できる形にする手順を作る' })).toBeNull()
})

test('レシピを保存したときと, 名前を付けて書き出したときに進みを知らせ, 失敗では知らせない', async () => {
  vi.spyOn(api, 'saveRecipe')
    .mockRejectedValueOnce(new ApiError(500, '書けません'))
    .mockResolvedValue(RECIPE)
  vi.spyOn(api, 'exportDataset').mockResolvedValue({
    path: '/work/datasets/表',
    info: { format_version: 2, splits: {}, entries: {} },
  } as unknown as Awaited<ReturnType<typeof api.exportDataset>>)
  const onProgressChange = vi.fn()
  renderTab({ onProgressChange }, PLACE, null)
  const save = await screen.findByRole('button', { name: 'レシピを保存' })
  fireEvent.click(save)
  await screen.findAllByRole('alert')
  expect(onProgressChange).not.toHaveBeenCalled()
  fireEvent.click(save)
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  fireEvent.click(screen.getByRole('button', { name: '学習用に書き出す' }))
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(2))
})

test('決めてほしいことが残る間は, 2 つの書き出しの前に題を並べて確認し, 断ると書き出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const project = vi.spyOn(api, 'exportProject').mockResolvedValue(EXPORTED)
  const named = vi.spyOn(api, 'exportDataset')
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
  renderTab()
  const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  // 押せるが, 残っている数を理由として結び付ける
  const note =
    '決めてほしいことが 1 件残っています。「決めてほしいこと」で決めてから書き出してください。'
  expect(button).toBeEnabled()
  expect(button).toHaveAccessibleDescription(note)

  // 学習のプロジェクトへの書き出しは, 画面のダイアログで題を並べて確認する
  fireEvent.click(button)
  const dialog = await screen.findByRole('dialog', { name: '学習のプロジェクトへ書き出す' })
  expect(within(dialog).getByText('目的変数を選んでください')).toBeInTheDocument()
  fireEvent.click(within(dialog).getByRole('button', { name: 'やめる' }))
  expect(project).not.toHaveBeenCalled()
  // 名前を付けた書き出しは, 今までどおり確認する
  fireEvent.click(screen.getByRole('button', { name: '学習用に書き出す' }))
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining('・目的変数を選んでください'))
  expect(confirm).toHaveBeenCalledTimes(1)
  expect(named).not.toHaveBeenCalled()

  // 書き出すと答えれば, 残っている件を添えて書き出す (進捗が, 書き出し直すまで済みにしないため)
  fireEvent.click(button)
  await confirmExport()
  await waitFor(() => expect(project).toHaveBeenCalledTimes(1))
  expect(project).toHaveBeenCalledWith('s1', expect.anything(), false, [
    { id: 'target', title: '目的変数を選んでください' },
  ])
})

test('決めてほしいことが残る間は, 書き出しのボタンを緑にしない (決めた後は緑)', async () => {
  // 問題の記録が無いデータは「学習用に書き出す」が主のボタン. 目的変数が決まっていないので 1 件残る
  renderTab({}, PLACE, null)
  const button = await screen.findByRole('button', { name: '学習用に書き出す' })
  expect(button).toBeEnabled()
  expect(button.className).not.toContain('bg-primary-bg')
  cleanup()

  decideTarget()
  renderTab({}, PLACE, null)
  const decided = await screen.findByRole('button', { name: '学習用に書き出す' })
  expect(decided.className).toContain('bg-primary-bg')
})

/** 目的変数を選ぶことを, ブラウザに「決めた」と記録しておく (決めてほしいことを残さない) */
function decideTarget() {
  window.localStorage.setItem('ml-fathom:decided:s1', JSON.stringify(['target']))
}

/** 次にすることが, このデータの「学習できる形にする手順を作る」の進捗 */
function trainableProgress(label = '学習できる形にする手順を作る') {
  return vi.spyOn(api, 'progress').mockResolvedValue({
    state: 'none',
    summary: 'まだ書き出していません',
    back: null,
    next: {
      label,
      detail: 'plan が数値でないので、学習できる形にして保存します',
      path: '/sources/s1?tab=recipe',
    },
  })
}

test('ML-Studio で開き, 次にすることが学習できる形にする手順なら, 確かめずに一度だけ作って保存する', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  decideTarget()
  trainableProgress()
  const saved = vi
    .spyOn(api, 'saveRecipe')
    .mockImplementation((_, recipe) => Promise.resolve(recipe))
  const confirm = vi.spyOn(window, 'confirm')
  const onProgressChange = vi.fn()
  renderTab(
    { project: 'p1', onProgressChange },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    RECIPE,
    previewWith(['plan']),
  )
  expect(await screen.findByText(/学習できる形にする手順を作って保存しました/)).toHaveTextContent(
    '「調整する」の「手順」を確認してから、「学習のプロジェクトへ書き出す」を押してください。',
  )
  const made = autoRecipe(PROFILE.columns, null, [], {}, null, null, null, 'none')
  expect(saved).toHaveBeenCalledTimes(1)
  expect(saved).toHaveBeenCalledWith('s1', { ...RECIPE, steps: made })
  expect(confirm).not.toHaveBeenCalled()
  // 保存の後に進捗を再取得する (残っている件は 0 件のまま変わらない)
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  expect(api.saveUndecided).toHaveBeenLastCalledWith('s1', [])
  // 進捗を再取得しても, 2 回目は作らない
  await new Promise((resolve) => setTimeout(resolve, 100))
  expect(saved).toHaveBeenCalledTimes(1)
})

test('決めてほしいことが残る間は自動で作らず, 全て決めると残りを送り直して進捗を再取得し, 作って保存する', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  trainableProgress()
  const saved = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  // 記録が変わったと返れば, 進捗を再取得する
  vi.spyOn(api, 'saveUndecided').mockImplementation((_, decisions) =>
    Promise.resolve({ undecided: decisions, changed: true }),
  )
  const onProgressChange = vi.fn()
  renderTab(
    { project: 'p1', onProgressChange },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    RECIPE,
    previewWith(['plan']),
  )
  // 残っている件を送り, 進捗が書き出しを勧めないようにする
  await waitFor(() =>
    expect(api.saveUndecided).toHaveBeenLastCalledWith('s1', [
      { id: 'target', title: '目的変数を選んでください' },
    ]),
  )
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  // 残る間は, 次にすることが学習できる形にする手順でも作らない
  await new Promise((resolve) => setTimeout(resolve, 50))
  expect(saved).not.toHaveBeenCalled()
  expect(screen.queryByText(/手順を作って保存しました/)).toBeNull()
  expect(screen.queryByText(/保存していない変更があります/)).toBeNull()

  // 全て決めると, 残りが無いことを送り直して進捗を再取得し, 自動で作って保存する
  fireEvent.click(await screen.findByRole('button', { name: '目的なしで進める' }))
  await waitFor(() => expect(api.saveUndecided).toHaveBeenLastCalledWith('s1', []))
  await waitFor(() => expect(onProgressChange.mock.calls.length).toBeGreaterThanOrEqual(2))
  await waitFor(() => expect(saved).toHaveBeenCalledTimes(1))
  expect(
    await screen.findByText(/^学習に使う列を学習できる形にする手順を作って保存しました/),
  ).toHaveTextContent(
    '「調整する」の「手順」を確認してから、「学習のプロジェクトへ書き出す」を押してください。',
  )
  // 残りの送り直しと保存で, 進捗を 1 回ずつ再取得する. 再取得しても, 2 回目は作らない
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(3))
  await new Promise((resolve) => setTimeout(resolve, 100))
  expect(saved).toHaveBeenCalledTimes(1)
})

test('テンプレートの列の削除は残して自動で作り, 次にすることが別のときは自動で作らない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  decideTarget()
  trainableProgress()
  const saved = vi.spyOn(api, 'saveRecipe').mockResolvedValue(RECIPE)
  // 列の型から作った手順は visits を削除しないが, テンプレートの削除を先に残すので失わない
  const steps = [{ op: 'drop_columns', columns: ['visits'] }]
  renderTab(
    { project: 'p1' },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    { ...RECIPE, steps },
    previewWith(['plan']),
  )
  await waitFor(() => expect(saved).toHaveBeenCalled())
  expect(saved.mock.calls[0]![1].steps[0]).toEqual(steps[0])
  saved.mockClear()
  cleanup()
  trainableProgress('学習のプロジェクトへ書き出す')
  renderTab(
    { project: 'p1' },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    RECIPE,
    previewWith(['plan']),
  )
  await screen.findByRole('button', { name: '学習できる形にする手順を作る' })
  await new Promise((resolve) => setTimeout(resolve, 50))
  expect(saved).not.toHaveBeenCalled()
})

test('置き換えて失うものが無いのは, 今の手順が作った手順でも削除する列の削除だけのとき', () => {
  const made = [{ op: 'drop_columns', columns: ['id', 'note'] }, { op: 'standardize' }]
  expect(replacesSafely([], made)).toBe(true)
  expect(replacesSafely([{ op: 'drop_columns', columns: ['id'] }], made)).toBe(true)
  expect(replacesSafely([{ op: 'drop_columns', columns: ['customers'] }], made)).toBe(false)
  expect(replacesSafely([{ op: 'one_hot', columns: ['plan'] }], made)).toBe(false)
})

test('自動で作った手順の保存が失敗したら, 理由を出し, 保存したとは出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  decideTarget()
  trainableProgress()
  const saved = vi.spyOn(api, 'saveRecipe').mockRejectedValue(new ApiError(500, '書けません'))
  renderTab(
    { project: 'p1' },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    RECIPE,
    previewWith(['plan']),
  )
  expect(await screen.findByText(/書けません/)).toBeInTheDocument()
  expect(saved).toHaveBeenCalledTimes(1)
  expect(screen.queryByText(/学習できる形にする手順を作って保存しました/)).toBeNull()
})

test('自動で作った手順を保存している間は, 保存したとは出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  decideTarget()
  trainableProgress()
  const saved = vi.spyOn(api, 'saveRecipe').mockReturnValue(new Promise(() => undefined))
  renderTab(
    { project: 'p1' },
    PLACE,
    '/work/problem/problem.yaml',
    'table',
    RECIPE,
    previewWith(['plan']),
  )
  await waitFor(() => expect(saved).toHaveBeenCalledTimes(1))
  await new Promise((resolve) => setTimeout(resolve, 50))
  expect(screen.queryByText(/学習できる形にする手順を作って保存しました/)).toBeNull()
})

test('列の型から手順を作っても, 問題から入れた先へずらす手順は残し, 残すことを確認のダイアログに書く', async () => {
  vi.spyOn(api, 'groupProblem').mockResolvedValue(linked(null))
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true)
  renderTab({}, PLACE, '/work/problem/problem.yaml', 'table', {
    ...RECIPE,
    target: 'spend',
    task: 'forecasting',
    steps: [{ op: 'lead', horizon: 3 }, { op: 'drop_missing' }],
  })
  fireEvent.click(await screen.findByRole('button', { name: '列の型から手順を作る (下書き)' }))
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining('次の手順は残します: '))
  const summary = screen.getByRole('list', { name: 'レシピの手順' })
  await waitFor(() => expect(within(summary).getByTitle('lead')).toBeInTheDocument())
  expect(within(summary).getByTitle('standardize')).toBeInTheDocument()
})

test('時系列として読んだデータでは, 読み方の日時の列と違う時刻の列の指定を外して試し, 外したことを出す', async () => {
  const split = { method: 'time', valid: 0.2, test: 0, seed: 0 }
  const timed = { ...PROFILE, overview: { roles: { time: 'date' } } } as unknown as Profile
  renderTab(
    {},
    PLACE,
    null,
    'timeseries',
    { ...RECIPE, split: { ...split, time: 'published' } },
    undefined,
    [],
    null,
    undefined,
    timed,
  )
  expect(
    await screen.findByText(
      '時刻の列「published」の指定を外しました。時系列として読むときは、読み方の日時の列の順に分けます。',
    ),
  ).toBeInTheDocument()
  // 試すレシピからは外す. 開いただけで編集中のレシピは作らない
  await waitFor(() => expect(api.preview).toHaveBeenCalled())
  const sent = vi.mocked(api.preview).mock.calls.at(-1)![1]
  expect(sent.split).toEqual(split)
  expect(readDraft('s1')).toBeNull()
  // 時系列として読んだので, 時刻の列の欄は出さない
  expect(screen.queryByLabelText('時刻の列')).toBeNull()
})

test('時系列として読んだデータで, 読み方の日時の列と同じ時刻の列の指定は残す', async () => {
  const timed = { ...PROFILE, overview: { roles: { time: 'date' } } } as unknown as Profile
  const split = { method: 'time', valid: 0.2, test: 0, seed: 0, time: 'date' }
  renderTab(
    {},
    PLACE,
    null,
    'timeseries',
    { ...RECIPE, split },
    undefined,
    [],
    null,
    undefined,
    timed,
  )
  await waitFor(() => expect(api.preview).toHaveBeenCalled())
  expect(vi.mocked(api.preview).mock.calls.at(-1)![1].split).toEqual(split)
  expect(screen.queryByText(/の指定を外しました/)).toBeNull()
})

test('時系列として読んだデータでも, 時刻で分けない分割に残った時刻の列の指定は外さない', async () => {
  const timed = { ...PROFILE, overview: { roles: { time: 'date' } } } as unknown as Profile
  const split = { method: 'random', valid: 0.2, test: 0, seed: 0, time: 'published' }
  renderTab(
    {},
    PLACE,
    null,
    'timeseries',
    { ...RECIPE, split },
    undefined,
    [],
    null,
    undefined,
    timed,
  )
  await waitFor(() => expect(api.preview).toHaveBeenCalled())
  expect(vi.mocked(api.preview).mock.calls.at(-1)![1].split).toEqual(split)
  expect(screen.queryByText(/の指定を外しました/)).toBeNull()
})

test('列に書いた分け方を選ぶと, 割合の代わりに分け方の列を選ぶ欄を出し, 戻すと列の指定も外す', async () => {
  const taken = { method: 'random', valid: 0.2, seed: 0 } as const
  const splits: WrittenSplit[] = [
    {
      column: 'part',
      counts: { train: 6, test: 4 },
      split: { method: 'given', column: 'part', from_train: taken },
    },
    {
      column: 'fold',
      counts: { train: 5, valid: 2, test: 3 },
      split: { method: 'given', column: 'fold' },
    },
  ]
  const recipeOf = () => vi.mocked(api.preview).mock.calls.at(-1)![1]
  const draw = (profile: Profile, recipe: Recipe = RECIPE) =>
    renderTab({}, PLACE, null, 'table', recipe, undefined, [], null, undefined, profile)
  draw({ ...PROFILE, splits })
  const method = await screen.findByRole('combobox', { name: '分割' })
  fireEvent.change(method, { target: { value: 'given' } })
  const picked = screen.getByRole('combobox', { name: '分け方の列' })
  expect(picked).toHaveValue('part')
  expect(picked).toHaveAccessibleDescription('学習用 6 件、テスト用 4 件')
  expect(screen.queryByLabelText('テスト用の割合')).toBeNull()

  // 検証用が無ければ, 学習用から取る割合と, 同じ側に入れるグループの列を選べる
  const ratio = screen.getByLabelText('検証用の割合')
  expect(ratio).toHaveValue(0.2)
  expect(ratio).toHaveAccessibleDescription(/学習用からこの割合を取ります。テスト用の行は/)
  fireEvent.change(ratio, { target: { value: '0.3' } })
  await waitFor(() => expect(recipeOf().split.from_train).toEqual({ ...taken, valid: 0.3 }))
  const group = screen.getByRole('combobox', { name: /^グループの列/ })
  expect(within(group).queryByRole('option', { name: 'part' })).toBeNull()
  fireEvent.change(group, { target: { value: 'spend' } })
  await waitFor(() =>
    expect(recipeOf().split.from_train).toEqual({
      method: 'group',
      column: 'spend',
      valid: 0.3,
      seed: 0,
    }),
  )
  fireEvent.change(group, { target: { value: '' } })
  fireEvent.change(ratio, { target: { value: '0.4' } })
  await waitFor(() => expect(recipeOf().split.from_train).toEqual({ ...taken, valid: 0.4 }))
  fireEvent.change(ratio, { target: { value: '0' } })
  expect(ratio).toHaveAccessibleDescription(/^検証用が無いと、/)
  expect(screen.queryByLabelText(/グループの列/)).toBeNull()

  // 検証用が書いてある列では, 学習用から取らない
  fireEvent.change(picked, { target: { value: 'fold' } })
  expect(screen.queryByLabelText('検証用の割合')).toBeNull()
  expect(picked).toHaveAccessibleDescription('学習用 5 件、検証用 2 件、テスト用 3 件')
  await waitFor(() =>
    expect(recipeOf().split).toMatchObject({ method: 'given', column: 'fold', valid: 0.2 }),
  )
  expect(recipeOf().split.from_train).toBeUndefined()
  expect(recipeOf().steps).toEqual([{ op: 'drop_columns', columns: ['part', 'fold'] }])
  fireEvent.change(method, { target: { value: 'group' } })
  await waitFor(() => expect(recipeOf().split.method).toBe('group'))
  expect(recipeOf().split.column).toBeUndefined()
  cleanup()
  clearDraft('s1')

  // 分け方を書いた列が無ければ選べない. 部品が分け方の列を返さなければ出さない
  draw({ ...PROFILE, splits: [] })
  expect(await screen.findByRole('option', { name: /と書いた列が無い/ })).toBeDisabled()
  cleanup()
  draw(PROFILE)
  const plain = await screen.findByRole('combobox', { name: '分割' })
  expect(within(plain).queryByRole('option', { name: /^given/ })).toBeNull()
  cleanup()

  // 問題から始めたレシピが選んでいれば, 候補が分からなくても, 選んだまま出す
  draw(PROFILE, { ...RECIPE, split: { method: 'given', column: 'part' } })
  expect(await screen.findByRole('combobox', { name: '分け方の列' })).toHaveValue('part')
  expect(screen.getByRole('combobox', { name: '分割' })).toHaveValue('given')
})

test('正解の列の並びを持つレシピでは, まとめた行動を出し, 正解の列を壊す手順の候補とタスクを出さない', async () => {
  const targets = ['action_0_dx', 'action_0_dy', 'action_1_dx', 'action_1_dy']
  renderTab(
    {},
    PLACE,
    null,
    'table',
    { ...RECIPE, task: 'regression', targets },
    undefined,
    [],
    null,
    undefined,
    {
      ...PROFILE,
      demonstrations: {
        episodes: 8,
        cameras: [],
        state: ['x', 'y'],
        action: { names: ['dx', 'dy'], steps: 2 },
        recommended: {},
      },
      // 動かない関節の行動は定数の列になる. 列の削除を勧めると書き出せなくなる
      findings: [
        { severity: 'warning', code: 'constant', columns: ['action_0_dy'], message: '定数です。' },
      ],
    } as unknown as Profile,
  )
  expect(await screen.findByText('2 個の行動 (dx、dy) を 2 歩分')).toBeInTheDocument()
  expect(screen.queryByText(/上の欄で選びます/)).toBeNull()
  expect(screen.queryByText('目的変数を選んでください')).toBeNull()
  expect(screen.queryByRole('button', { name: /列の型から手順を作る/ })).toBeNull()
  expect(screen.queryByRole('button', { name: /気付きから/ })).toBeNull()
  // 正解の列の並びは回帰でだけ使える
  const tasks = within(screen.getByLabelText('タスク')).getAllByRole<HTMLOptionElement>('option')
  expect(tasks.filter((item) => !item.disabled).map((item) => item.value)).toEqual(['regression'])
})

test.each([
  [true, 1],
  [false, 0],
])(
  'グラフのデータでは, 使えない表の前処理を試さず, 理由を伝える (式の課題: %s)',
  async (formula, count) => {
    renderTab({}, PLACE, null, 'graph', RECIPE, undefined, [], null, undefined, PROFILE, {
      formula,
    })
    const steps = await screen.findByRole('region', { name: '手順' })
    expect(within(steps).getByText(/つながりを保ったまま書き出します/)).toBeTruthy()
    expect(within(steps).queryAllByText(/式の中で計算してください/)).toHaveLength(count)
    expect(within(steps).queryByRole('button')).toBeNull()

    // 前と後の欄は無く, 試す前処理も送らない
    expect(screen.queryByRole('region', { name: '前処理の前と後' })).toBeNull()
    await new Promise((resolve) => setTimeout(resolve, 600))
    expect(api.preview).not.toHaveBeenCalled()
  },
)

test('グラフのデータに前に足した手順が残っていても, 空にして保存する', async () => {
  const held: Recipe = {
    ...RECIPE,
    steps: [{ op: 'drop_columns', columns: ['visits'] }],
    item_steps: [{ op: 'resize', size: 32 }],
  }
  const save = vi
    .spyOn(api, 'saveRecipe')
    .mockImplementation((_, recipe) => Promise.resolve(recipe))
  renderTab({}, PLACE, null, 'graph', held)
  fireEvent.click(await screen.findByRole('button', { name: 'レシピを保存' }))
  await waitFor(() => expect(save).toHaveBeenCalled())
  const sent = save.mock.calls[0]![1]
  expect(sent.steps).toEqual([])
  expect(sent.item_steps).toBeUndefined()
  expect(sent.split).toEqual(RECIPE.split)
})
