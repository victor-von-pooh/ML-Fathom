// 画像や音声と一緒に置いた表の列を, レシピの画面で入力データに足して, 書き出すまで
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { api, ApiError } from '../../api/client'
import type {
  BesideColumn,
  ColumnInfo,
  PreviewResult,
  Profile,
  ProjectPlace,
  Recipe,
  StepInfo,
} from '../../api/types'
import { clearDraft } from '../../lib/drafts'
import type { StageValue } from '../../lib/stage'
import { Shell } from '../../test/stage'
import { RecipeTab } from './RecipeTab'

beforeEach(() => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  vi.spyOn(api, 'saveUndecided').mockImplementation((_, decisions) =>
    Promise.resolve({ undecided: decisions, changed: false }),
  )
})

afterEach(() => {
  cleanup()
  window.localStorage.clear()
  window.sessionStorage.clear()
  clearDraft('s1')
  vi.restoreAllMocks()
})

/** 問題から始めた音声のレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [{ op: 'standardize', columns: 'auto' }],
  item_steps: [{ op: 'fix_length', seconds: 1 }],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
}
const ADDED: Recipe = {
  ...RECIPE,
  steps: [
    ...RECIPE.steps,
    { op: 'cast', columns: ['声の高さ'], to: 'float' },
    { op: 'standardize', columns: ['声の高さ'] },
  ],
  materials: [{ name: 'columns', kind: 'table', columns: ['声の高さ'] }],
}

/** 音声の分析. 表の値は文字で読むので, 数の列も種類の列に見える */
const PROFILE = {
  summary: {
    kind: 'audio',
    rows: 80,
    roles: {},
    has_items: true,
    source: { metadata: { columns: ['声の高さ', '話し方', '部屋'] } },
  },
  overview: { roles: { path: 'path' } },
  columns: {
    path: { dtype: 'str', type: 'id', missing: 0 } as unknown as ColumnInfo,
    声の高さ: {
      dtype: 'str',
      type: 'categorical',
      missing: 0,
      unique: 60,
    } as unknown as ColumnInfo,
    話し方: { dtype: 'str', type: 'categorical', missing: 0, unique: 2 } as unknown as ColumnInfo,
    部屋: { dtype: 'str', type: 'categorical', missing: 0, unique: 3 } as unknown as ColumnInfo,
  },
  correlations: { columns: [], pearson: [], spearman: [] },
  associations: { columns: [], cramers_v: [] },
  target: { column: '話し方', task: 'classification' },
  timeseries: null,
  findings: ['声の高さ', '部屋'].map((name) => ({
    severity: 'info',
    code: 'high_cardinality',
    message: `${name} の種類が多い`,
    columns: [name],
  })),
} as unknown as Profile

/** 数の列の分析 */
const PITCH: BesideColumn = {
  name: '声の高さ',
  info: {
    type: 'numeric',
    dtype: 'float64',
    missing: 0,
    unique: 60,
    min: 119,
    max: 398,
  } as unknown as ColumnInfo,
  uses: ['number'],
  cast: { op: 'cast', columns: ['声の高さ'], to: 'float' },
  text_steps: [],
  findings: [],
  notes: [],
  reason: null,
}
const ANSWER: BesideColumn = {
  ...PITCH,
  name: '話し方',
  uses: [],
  cast: null,
  reason: '正解の列なので、入力データには足せません。',
}
const ROOM: BesideColumn = {
  ...PITCH,
  name: '部屋',
  info: { type: 'categorical', dtype: 'str', missing: 0, unique: 3 } as unknown as ColumnInfo,
  uses: ['category'],
  cast: null,
}

const PLACE: ProjectPlace = {
  project: '/work/project',
  dataset: '/work/project/data/dataset',
  state: 'missing',
  ready: true,
  reason: null,
  stale: false,
  stale_summary: null,
  code: { written: false, reflected: false },
}

const FRAME = {
  rows: 80,
  columns: ['声の高さ', '部屋'].map((name) => ({ name, dtype: 'str' })),
  head: [],
}

/** 前処理を試した結果 */
const PREVIEW: PreviewResult = {
  before: FRAME,
  after: FRAME,
  added: [],
  removed: [],
  features: [],
  notes: [],
  text_columns: [],
}

/** 音声のデータのレシピの画面を描く */
function renderTab({
  recipe = RECIPE,
  draft = RECIPE,
  place = PLACE,
  preview = PREVIEW,
  profile = PROFILE,
  shell = {},
  extra = {},
}: {
  recipe?: Recipe
  /** 問題の設定から作る, 初めのレシピ */
  draft?: Recipe
  place?: ProjectPlace
  preview?: PreviewResult
  profile?: Profile
  shell?: Partial<StageValue>
  extra?: Partial<ComponentProps<typeof RecipeTab>>
} = {}) {
  vi.spyOn(api, 'groupProblem').mockResolvedValue({
    name: '問題',
    path: '/work/problem/problem.yaml',
    group: null,
    project: null,
  })
  vi.spyOn(api, 'recipe').mockResolvedValue(recipe)
  vi.spyOn(api, 'problemRecipe').mockResolvedValue({
    recipe: draft,
  } as Awaited<ReturnType<typeof api.problemRecipe>>)
  vi.spyOn(api, 'preview').mockResolvedValue(preview)
  vi.spyOn(api, 'project').mockResolvedValue(place)
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    name: '問題',
    path: '/work/problem/problem.yaml',
    version: 'abc',
    changes: [],
    conflicts: [],
    choices: [],
  })
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/sources/s1?tab=recipe']}>
        <Shell {...shell}>
          <RecipeTab
            sourceId="s1"
            sourceName="声"
            sourcePath="/work/voices"
            profile={profile}
            target="話し方"
            steps={[] as StepInfo[]}
            kind="audio"
            itemSteps={[]}
            loader="audio_folder"
            options={{}}
            problem="/work/problem/problem.yaml"
            {...extra}
          />
        </Shell>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** 書き出す入力データの欄 */
const materials = () => screen.findByRole('region', { name: '書き出す入力データ' })

test('音声の表の列を足して保存すると, 標準化の手順と入力データがレシピに入る', async () => {
  vi.spyOn(api, 'beside').mockResolvedValue({ columns: [PITCH, ANSWER, ROOM] })
  const save = vi
    .spyOn(api, 'saveRecipe')
    .mockImplementation((_, recipe) => Promise.resolve(recipe))
  renderTab()
  const card = await materials()
  // 組の相手が無ければ, 組の説明を出さない
  expect(within(card).queryByText(/組にしたもの/)).toBeNull()
  fireEvent.click(await within(card).findByRole('checkbox', { name: /^声の高さ/ }))
  expect(within(card).getByText('書き出す入力データ (1)')).toBeInTheDocument()
  expect(within(card).getByRole('checkbox', { name: /^話し方/ })).toBeDisabled()

  fireEvent.click(screen.getByRole('button', { name: 'レシピを保存' }))
  await waitFor(() => expect(save).toHaveBeenCalled())
  expect(save.mock.calls[0]![1]).toEqual(ADDED)

  // 足した状態を試した結果で, 書き出せるかを決める
  await waitFor(() =>
    expect(vi.mocked(api.preview).mock.calls.at(-1)![1]).toMatchObject({
      materials: ADDED.materials,
    }),
  )
})

test('表を一緒に置いていない音声では, 列を調べず, 入力データの欄も出さない', async () => {
  const beside = vi.spyOn(api, 'beside')
  const { source: _source, ...summary } = PROFILE.summary
  renderTab({ profile: { ...PROFILE, summary } as Profile })
  await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(screen.queryByRole('region', { name: '書き出す入力データ' })).toBeNull()
  expect(beside).not.toHaveBeenCalled()
})

test('足せる列が 1 つも無ければ, 空の入力データの欄を残さない', async () => {
  const beside = vi.spyOn(api, 'beside').mockResolvedValue({ columns: [] })
  renderTab()
  await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(beside).toHaveBeenCalled())
  await waitFor(() =>
    expect(screen.queryByRole('region', { name: '書き出す入力データ' })).toBeNull(),
  )
})

test('正解の列だけの表では列を調べず, 足した後で正解に選んだ列は外せる', async () => {
  const beside = vi.spyOn(api, 'beside').mockResolvedValue({ columns: [ANSWER] })
  const source = { metadata: { columns: ['話し方'] } }
  const profile = { ...PROFILE, summary: { ...PROFILE.summary, source } } as Profile
  renderTab({ profile })
  await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(beside).not.toHaveBeenCalled()
  cleanup()

  const materialsOf = [{ name: 'columns', kind: 'table', columns: ['話し方'] }]
  renderTab({ profile, recipe: { ...RECIPE, materials: materialsOf } })
  fireEvent.click(await within(await materials()).findByRole('checkbox', { name: /^話し方/ }))
  await waitFor(() =>
    expect(screen.queryByRole('region', { name: '書き出す入力データ' })).toBeNull(),
  )
})

test('表の列を調べられなければ, 理由を出し, ほかの操作は止めない', async () => {
  vi.spyOn(api, 'beside').mockRejectedValue(new ApiError(422, '表の列を分析できませんでした'))
  renderTab()
  const card = await materials()
  expect(await within(card).findByText('表の列を分析できませんでした')).toBeInTheDocument()
  await waitFor(() =>
    expect(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toBeEnabled(),
  )
})

test('式で組み立てる問題では, 式で使う列だけを出す', async () => {
  vi.spyOn(api, 'beside').mockResolvedValue({ columns: [PITCH, ROOM] })
  renderTab({ recipe: ADDED, draft: ADDED, extra: { formula: true } })
  const card = await materials()
  expect(await within(card).findByRole('checkbox', { name: /^声の高さ/ })).toBeChecked()
  expect(within(card).queryByRole('checkbox', { name: /^部屋/ })).toBeNull()
})

test.each([
  ['数でない列', { text_columns: ['声の高さ'] }, '印をいったん外して、付け直して'],
  ['欠けた値', { missing_columns: ['声の高さ'] }, '「欠けた値」の扱いを選んで'],
])(
  '足した列に%sが残る間は書き出せず, 入力データの欄で直すよう伝え, 列の型から手順を作らせない',
  async (_, found, advice) => {
    vi.spyOn(api, 'beside').mockResolvedValue({ columns: [PITCH, ANSWER, ROOM] })
    renderTab({ recipe: ADDED, preview: { ...PREVIEW, ...found } })
    const button = await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
    await waitFor(() => expect(button).toHaveAccessibleDescription(expect.stringContaining(advice)))
    expect(button).toBeDisabled()
    expect(screen.queryByRole('button', { name: '学習できる形にする手順を作る' })).toBeNull()
  },
)

test('書き出した後, 学習のコードが古ければ, 次の段階の代わりに, 書き出し直す場所を案内する', async () => {
  vi.spyOn(api, 'beside').mockResolvedValue({ columns: [PITCH, ANSWER, ROOM] })
  vi.spyOn(api, 'exportProject').mockResolvedValue({
    path: PLACE.dataset!,
    info: { format_version: 2, splits: {}, entries: {} },
    hints: null,
  } as unknown as Awaited<ReturnType<typeof api.exportProject>>)
  const onStageChange = vi.fn()
  renderTab({
    recipe: ADDED,
    place: { ...PLACE, code: { written: false, reflected: true } },
    shell: { onStageChange, nextStage: 'model' },
  })
  const area = await screen.findByRole('region', { name: '学習のプロジェクトへ書き出す' })
  const button = within(area).getByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.click(button)
  const confirm = screen.queryByRole('button', { name: /^(上書きして|このまま)書き出す$/ })
  if (confirm) fireEvent.click(confirm)
  expect(await within(area).findByText(/足した入力データは使われません/)).toBeInTheDocument()
  expect(within(area).queryByRole('button', { name: 'モデルの作成・選定の段階へ' })).toBeNull()
  fireEvent.click(within(area).getByRole('button', { name: '問題の設定の段階へ' }))
  expect(onStageChange).toHaveBeenCalledWith('problem')
})

test('入力データに足した列の気付きから, 番号にする手順を勧めない', async () => {
  vi.spyOn(api, 'beside').mockResolvedValue({ columns: [PITCH, ANSWER, ROOM] })
  const infos = [{ op: 'label_encode', params: {}, description: '' }] as unknown as StepInfo[]
  renderTab({ extra: { steps: infos } })
  const card = await materials()
  // 入力データに足していない部屋の気付きは残る
  expect(await screen.findByRole('button', { name: '気付きから 2 手順を足す' })).toBeInTheDocument()
  fireEvent.click(await within(card).findByRole('checkbox', { name: /^声の高さ/ }))
  expect(await screen.findByRole('button', { name: '気付きから 1 手順を足す' })).toBeInTheDocument()
})

test('手で作った手順のあるレシピに列を足して画面を開き直しても, 外すと元のレシピに戻る', async () => {
  vi.spyOn(api, 'beside').mockResolvedValue({ columns: [PITCH, ANSWER, ROOM] })
  const infos = [
    { op: 'minmax', params: { columns: '' }, description: '' },
    { op: 'standardize', params: { columns: '' }, description: '' },
  ] as unknown as StepInfo[]
  const steps = [
    ...RECIPE.steps,
    { op: 'cast', columns: ['声の高さ'], to: 'float' },
    { op: 'filter_rows', column: '声の高さ', compare: '>', value: 150 },
  ]
  const byHand = { ...RECIPE, steps }
  const extra = { steps: infos }
  renderTab({ recipe: byHand, extra })
  const pitch = async () => within(await materials()).findByRole('checkbox', { name: /^声の高さ/ })
  fireEvent.click(await pitch())
  const dirty = '保存していない変更があります (タブを移っても、読み込み直しても残ります)'
  expect(await screen.findByText(dirty)).toBeInTheDocument()
  await waitFor(() =>
    expect(vi.mocked(api.preview).mock.calls.at(-1)![1].steps).toEqual([
      ...steps,
      { op: 'standardize', columns: ['声の高さ'] },
    ]),
  )
  // 入れた標準化の列を手順の一覧で書き直しても, 入れた手順として外れる
  fireEvent.click(screen.getByRole('button', { name: '声の高さ を外す' }))
  cleanup()

  renderTab({ recipe: byHand, extra })
  expect(await screen.findByText(dirty)).toBeInTheDocument()
  fireEvent.click(await pitch())
  await waitFor(() => expect(screen.queryByText(dirty)).toBeNull())
})

test.each([
  ['列だけ', { metadata: { columns: ['話し方', '部屋'] } }],
  ['表ごと', { metadata: null }],
])('足した列が表から%s無くなっても, 外してから書き出せる', async (_, source) => {
  vi.spyOn(api, 'beside').mockResolvedValue({ columns: [ANSWER, ROOM] })
  const { 声の高さ: _pitch, ...columns } = PROFILE.columns
  const summary = { ...PROFILE.summary, source }
  renderTab({ recipe: ADDED, profile: { ...PROFILE, summary, columns } as Profile })
  const card = await materials()
  expect(within(card).getByText('書き出す入力データ (1)')).toBeInTheDocument()
  fireEvent.click(await within(card).findByRole('checkbox', { name: /^声の高さ/ }))
  await waitFor(() => {
    const [, recipe] = vi.mocked(api.preview).mock.calls.at(-1)!
    expect(recipe).toEqual(RECIPE)
  })
})
