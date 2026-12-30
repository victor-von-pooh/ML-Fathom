import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { Link, MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { Info, Profile, Recipe, Source } from '../../api/types'
import { clearDraft, writeDraft } from '../../lib/drafts'
import { SourcePage } from './SourcePage'

beforeEach(() => {
  window.localStorage.clear()
  clearDraft('s1')
  // jsdom に無い, 選んだタブを横に送る動き
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(() => {
  vi.restoreAllMocks()
})

/** 目的の列を決めた表 */
const SOURCE: Source = {
  id: 's1',
  name: 'people',
  path: 'people.csv',
  loader: 'csv',
  kind: 'table',
  options: {},
  target: 'bought',
  created_at: '',
  exists: true,
}

/** 分類のレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: 'bought',
  task: 'classification',
  steps: [],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
}

/** 列の無い分析 */
const PROFILE = {
  summary: { kind: 'table', rows: 10, roles: {}, has_items: false },
  overview: {
    kind: 'table',
    rows: 10,
    columns: 2,
    missing_cells: 0,
    duplicate_rows: 0,
    memory_bytes: 160,
    roles: {},
    sampled: false,
  },
  columns: {},
  correlations: { columns: [], pearson: [], spearman: [] },
  associations: { columns: [], cramers_v: [] },
  target: null,
  timeseries: null,
  anomaly: null,
  findings: [],
} as unknown as Profile

/** データのページを URL で開く */
function renderPage(
  url: string,
  source: Source = SOURCE,
  profile: Profile = PROFILE,
  others: Source[] = [],
  recipe: Recipe = RECIPE,
  /** 開いた画面のまま行き先を替えるリンク (ML-Studio のバーの代わり) */
  places: string[] = [],
) {
  vi.spyOn(api, 'listSources').mockResolvedValue([source, ...others])
  vi.spyOn(api, 'info').mockResolvedValue({
    loaders: [],
    steps: [],
    item_steps: [],
  } as unknown as Info)
  vi.spyOn(api, 'recipe').mockResolvedValue(recipe)
  vi.spyOn(api, 'profile').mockResolvedValue(profile)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[url]}>
        <Routes>
          <Route
            path="/sources/:id"
            element={
              <>
                {/* 同じ Route のまま別のデータへ移るためのリンク */}
                {[source, ...others].map((item) => (
                  <Link key={item.id} to={`/sources/${item.id}`}>
                    {`${item.id} へ`}
                  </Link>
                ))}
                {places.map((place) => (
                  <Link key={place} to={place}>
                    {`${place} へ`}
                  </Link>
                ))}
                <SourcePage />
              </>
            }
          />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** たたんだ欄の見出しのボタン */
const fold = (title: RegExp) => screen.findByRole('button', { name: title })

test('開いたときは ② と ③ をたたみ, 保存と書き出しを ① に出す', async () => {
  renderPage('/sources/s1')

  expect(await screen.findByRole('region', { name: '保存と書き出し' })).toBeInTheDocument()
  const adjust = await fold(/^調整する/)
  expect(adjust).toHaveAttribute('aria-expanded', 'false')
  expect(adjust).toHaveTextContent('既定のまま')
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')
  // たたんだ欄の中身は描かない
  expect(screen.queryByRole('region', { name: '手順' })).toBeNull()
  expect(screen.queryByRole('tab', { name: /^概要と気付き/ })).toBeNull()

  fireEvent.click(adjust)
  expect(await screen.findByRole('region', { name: '手順' })).toBeInTheDocument()
  expect(screen.getByRole('region', { name: '目的と分割' })).toBeInTheDocument()
})

test('?tab=recipe で開くと ② を開いて始める', async () => {
  renderPage('/sources/s1?tab=recipe')

  expect(await screen.findByRole('region', { name: '手順' })).toBeInTheDocument()
  expect(await fold(/^調整する/)).toHaveAttribute('aria-expanded', 'true')
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')
})

test('分析のタブを指して開くと ③ を開いてそのタブを選ぶ', async () => {
  renderPage('/sources/s1?tab=relations')

  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'true')
  expect(await screen.findByRole('tab', { name: '関係' })).toHaveAttribute('aria-selected', 'true')
  expect(await fold(/^調整する/)).toHaveAttribute('aria-expanded', 'false')
})

test('読み込みの設定と保存していないレシピの項目を, ② の要約に数える', async () => {
  writeDraft('s1', { ...RECIPE, split: { ...RECIPE.split, valid: 0.3 } })
  renderPage('/sources/s1', { ...SOURCE, options: { sep: ';' } })

  const adjust = await fold(/^調整する/)
  await within(adjust).findByText('2 項目を変えた')
})

test('グループで分ける問題でグループの列が無ければ, 目的と分割の欄を ① に出す', async () => {
  const grouped: Recipe = { ...RECIPE, split: { ...RECIPE.split, method: 'group' } }
  const saved = vi.spyOn(api, 'saveRecipe').mockImplementation((_id, next) => Promise.resolve(next))
  // グループの列の候補になる列を 1 つ持つ分析
  const profile = {
    ...PROFILE,
    columns: {
      bought: {
        type: 'boolean',
        dtype: 'bool',
        count: 10,
        missing: 0,
        missing_ratio: 0,
        unique: 2,
      },
      user: {
        type: 'categorical',
        dtype: 'object',
        count: 10,
        missing: 0,
        missing_ratio: 0,
        unique: 3,
      },
    },
  } as unknown as Profile
  renderPage('/sources/s1', SOURCE, profile, [], grouped)

  // ② を開かずに目的と分割の欄が見え, 欄の頭に何を決めるかの理由が出る. 手順の欄は ② にたたんだまま
  const splitPane = await screen.findByRole('region', { name: '目的と分割' })
  const reason =
    'グループごとに分けるので、同じグループの行が学習用と検証用に分かれないよう、グループの列を選んでください。'
  expect(within(splitPane).getByText(reason)).toBeInTheDocument()
  expect(await fold(/^調整する/)).toHaveAttribute('aria-expanded', 'false')
  expect(screen.queryByRole('region', { name: '手順' })).toBeNull()

  // 列を選んで保存しても, 開き直すまでは ① に置いたまま
  fireEvent.change(screen.getByLabelText('グループの列'), { target: { value: 'user' } })
  // 選んだら理由は消える
  expect(within(splitPane).queryByText(reason)).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'レシピを保存' }))
  await waitFor(() =>
    expect(saved).toHaveBeenCalledWith(
      's1',
      expect.objectContaining({ split: expect.objectContaining({ column: 'user' }) }),
    ),
  )
  expect(await screen.findByText('保存しました')).toBeInTheDocument()
  expect(screen.getByRole('region', { name: '目的と分割' })).toBeInTheDocument()
  expect(await fold(/^調整する/)).toHaveAttribute('aria-expanded', 'false')
})

/** 注意の気付きが 1 件ある分析 */
const WARNED = {
  ...PROFILE,
  findings: [
    { severity: 'warning', code: 'high_missing', message: '欠損が多い列があります。', columns: [] },
  ],
} as unknown as Profile

test('要点の「気付きを開く」で ③ を開き, 気付きの欄に focus を移す', async () => {
  renderPage('/sources/s1', SOURCE, WARNED)

  expect(await screen.findByText('注意 1 件')).toBeInTheDocument()
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')
  fireEvent.click(screen.getByRole('button', { name: '気付きを開く' }))

  await waitFor(() => expect(document.getElementById('findings-pane')).toHaveFocus())
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'true')
  expect(screen.getByRole('region', { name: '気付き' })).toHaveTextContent(
    '欠損が多い列があります。',
  )
})

test('③ を開いているときに「気付きを開く」を押しても, 気付きの欄に focus を移す', async () => {
  renderPage('/sources/s1?tab=relations', SOURCE, WARNED)

  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'true')
  // 開いているときは作り直さない (選んだタブが残る)
  fireEvent.click(await screen.findByRole('button', { name: '気付きを開く' }))

  await waitFor(() => expect(document.getElementById('findings-pane')).toHaveFocus())
  expect(screen.getByRole('tab', { name: '関係' })).toHaveAttribute('aria-selected', 'true')
})

test('注意の気付きが 0 件なら「気付きを開く」を出さない', async () => {
  renderPage('/sources/s1')

  expect(await screen.findByText('このデータ: 良い')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: '気付きを開く' })).toBeNull()
})

test('手でたたんだ後に「気付きを開く」を押すと, ③ を開き直して気付きの欄に focus を移す', async () => {
  renderPage('/sources/s1', SOURCE, WARNED)

  fireEvent.click(await screen.findByRole('button', { name: '気付きを開く' }))
  await waitFor(() => expect(document.getElementById('findings-pane')).toHaveFocus())
  fireEvent.click(await fold(/^詳しく見る/))
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')

  fireEvent.click(screen.getByRole('button', { name: '気付きを開く' }))
  await waitFor(() => expect(document.getElementById('findings-pane')).toHaveFocus())
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'true')
})

test('「気付きを開く」で ③ を開いた後, 別のデータへ移って戻ると ③ はたたんだ形で始まる', async () => {
  renderPage('/sources/s1', SOURCE, WARNED, [{ ...SOURCE, id: 's2', name: 'other' }])

  fireEvent.click(await screen.findByRole('button', { name: '気付きを開く' }))
  await waitFor(() => expect(document.getElementById('findings-pane')).toHaveFocus())

  fireEvent.click(screen.getByRole('link', { name: 's2 へ' }))
  expect(await screen.findByRole('heading', { name: 'other', level: 1 })).toBeInTheDocument()
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')

  fireEvent.click(screen.getByRole('link', { name: 's1 へ' }))
  expect(await screen.findByRole('heading', { name: 'people', level: 1 })).toBeInTheDocument()
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')
})

test('問題から始めたデータは, 問題の既定と比べた項目を ② の要約に数える', async () => {
  // 問題の既定はタスクが回帰. 保存したレシピ (分類) に手順を足した下書きは, 保存したレシピと比べると
  // 1 項目, 問題の既定と比べると 2 項目 (タスクと手順) 違う
  const problemDefault: Recipe = { ...RECIPE, task: 'regression' }
  writeDraft('s1', { ...RECIPE, steps: [{ op: 'standardize' }] })
  vi.spyOn(api, 'problemRecipe').mockResolvedValue({ recipe: problemDefault })
  vi.spyOn(api, 'groupProblem').mockResolvedValue({ group: null } as never)
  vi.spyOn(api, 'problemReading').mockResolvedValue({ changed: false } as never)
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ conflicts: [], changes: [] } as never)
  vi.spyOn(api, 'project').mockResolvedValue({ dataset: null } as never)
  renderPage('/sources/s1', { ...SOURCE, problem: '/p/problem.yaml' })

  const adjust = await fold(/^調整する/)
  await within(adjust).findByText('2 項目を変えた')
})

test('問題から始めた表は, 役割を読み終えるまで要点に目的変数の欄を出さない', async () => {
  vi.spyOn(api, 'groupProblem').mockReturnValue(new Promise(() => undefined))
  vi.spyOn(api, 'problemRecipe').mockResolvedValue({ recipe: RECIPE })
  vi.spyOn(api, 'problemReading').mockResolvedValue({ changed: false } as never)
  vi.spyOn(api, 'project').mockResolvedValue({ dataset: null } as never)
  renderPage('/sources/s1', { ...SOURCE, problem: '/p/problem.yaml' })

  // 読み方の欄は出し, 目的変数の欄は出さない (読み終えてから消えないように)
  expect(await screen.findByRole('combobox', { name: '読み方' })).toBeInTheDocument()
  expect(screen.queryByRole('combobox', { name: '目的変数' })).toBeNull()
})

/** クラスタリングの問題から始めたデータの問題の設定 (書き出せる形) */
function mockGroupProblem() {
  vi.spyOn(api, 'groupProblem').mockResolvedValue({
    name: '客のグループ',
    path: '/p/problem.yaml',
    group: {
      columns: ['spend'],
      id: null,
      k: 3,
      stability: 'seed',
      stability_label: '種を変えて作り直す',
    },
    project: {
      project: '/proj',
      dataset: '/proj/data/people.csv',
      state: 'missing',
      ready: true,
      reason: null,
      stale: false,
      stale_summary: null,
    },
  })
  vi.spyOn(api, 'problemRecipe').mockResolvedValue({ recipe: RECIPE })
  vi.spyOn(api, 'problemReading').mockResolvedValue({ changed: false } as never)
  vi.spyOn(api, 'project').mockResolvedValue({ dataset: null } as never)
}

test('クラスタリングの問題は ?tab=export で ② と ③ を開かずに始め, ① からグループ分けのタブへ移れる', async () => {
  mockGroupProblem()
  const check = vi.spyOn(api, 'checkProblem')
  // 決めてほしいことが残らないよう目的変数を決めておく (残ると書き出しは緑にならない)
  renderPage('/sources/s1?tab=export', { ...SOURCE, problem: '/p/problem.yaml' })

  // ① に答えと「グループを作る」と書き出しが出て, ② と ③ はたたんだまま
  expect(await screen.findByRole('button', { name: 'グループを作る' })).toBeInTheDocument()
  // クラスタリングは目的変数を使わないので, 要点に目的変数の欄を出さない
  expect(screen.queryByRole('combobox', { name: '目的変数' })).toBeNull()
  expect(screen.queryByText(/目的変数 bought/)).toBeNull()
  expect(screen.getByRole('region', { name: '学習のプロジェクトへ書き出す' })).toBeInTheDocument()
  expect(await fold(/^調整する/)).toHaveAttribute('aria-expanded', 'false')
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'false')
  // 保存と書き出しは ② に置くので, たたんだ間は出ない
  expect(screen.queryByRole('region', { name: '保存と書き出し' })).toBeNull()
  expect(check).not.toHaveBeenCalled()

  // 「グループ分けのタブへ移る」で ③ を開き, グループ分けのタブを選ぶ
  fireEvent.click(screen.getByRole('link', { name: 'グループ分けのタブへ移る' }))
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'true')
  expect(await screen.findByRole('tab', { name: 'グループ分け' })).toHaveAttribute(
    'aria-selected',
    'true',
  )

  // ② を開くと, 保存と書き出しはそこにある
  fireEvent.click(await fold(/^調整する/))
  expect(await screen.findByRole('region', { name: '保存と書き出し' })).toBeInTheDocument()

  // 単独の起動で ② を開いても, 緑は ① の「学習のプロジェクトへ書き出す」の 1 つだけ
  expect(await screen.findByRole('button', { name: '学習用に書き出す' })).toBeInTheDocument()
  const greens = screen
    .getAllByRole('button')
    .filter((button) => button.className.includes('bg-primary-bg'))
    .map((button) => button.textContent)
  expect(greens).toEqual(['学習のプロジェクトへ書き出す'])
})

test('③ のタブを見ているときに行き先が ?tab=export に替わると, ① の書き出しの欄へ移り, ③ のタブは残る', async () => {
  mockGroupProblem()
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ conflicts: [], changes: [] } as never)
  renderPage(
    '/sources/s1?tab=export',
    { ...SOURCE, problem: '/p/problem.yaml' },
    PROFILE,
    [],
    RECIPE,
    ['/sources/s1?tab=export'],
  )

  // 初めに ?tab=export で開いたときは, ① が上にあるので focus を動かさない
  expect(await screen.findByRole('button', { name: 'グループを作る' })).toBeInTheDocument()
  expect(document.getElementById('group-export-pane')).not.toHaveFocus()

  fireEvent.click(screen.getByRole('link', { name: 'グループ分けのタブへ移る' }))
  expect(await screen.findByRole('tab', { name: 'グループ分け' })).toHaveAttribute(
    'aria-selected',
    'true',
  )
  const pane = document.getElementById('group-export-pane')
  const scroll = vi.mocked(Element.prototype.scrollIntoView)
  scroll.mockClear()

  // ML-Studio のバーを押したときと同じく, 開いた画面のまま ?tab=export に替える
  fireEvent.click(screen.getByRole('link', { name: '/sources/s1?tab=export へ' }))
  await waitFor(() => expect(pane).toHaveFocus())
  expect(scroll.mock.contexts).toContain(pane)
  // ③ は開いたままで, 選んでいたグループ分けのタブも残る
  expect(await fold(/^詳しく見る/)).toHaveAttribute('aria-expanded', 'true')
  expect(screen.getByRole('tab', { name: 'グループ分け' })).toHaveAttribute('aria-selected', 'true')
})

test('点群に点ごとの値があれば, 読めた値の名前を要点に出す', async () => {
  const source: Source = { ...SOURCE, kind: 'pointcloud', loader: 'pointclouds', target: null }
  const values = ['pressure', 'stress'].map((name) => ({
    name,
    kind: 'array',
    column: name,
    align: true,
  }))
  const profile = {
    ...PROFILE,
    summary: { ...PROFILE.summary, kind: 'pointcloud', has_items: true },
    items: { recommended: { materials: values } },
  } as unknown as Profile
  renderPage('/sources/s1', source, profile, [], { ...RECIPE, target: null })
  const line = await screen.findByText(/^点ごとの値/)
  expect(line).toHaveTextContent('点ごとの値 pressure、stress (点と同じ順に並ぶ値。')
  expect(screen.queryByText(/^組の相手/)).not.toBeInTheDocument()
})
