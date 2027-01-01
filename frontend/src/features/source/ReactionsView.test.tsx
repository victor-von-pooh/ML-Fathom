import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { Link, MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api, ApiError } from '../../api/client'
import type { ProjectPlace, ReactionsResult, ReactionsSummary, Source } from '../../api/types'
import type { StageValue } from '../../lib/stage'
import { Shell } from '../../test/stage'
import { ReactionsView } from './ReactionsView'

// グラフは描かず, 名前だけを出す (jsdom では canvas を描けないため)
vi.mock('../../lib/chart', () => ({
  Chart: ({ label }: { label: string }) => <div role="img" aria-label={label} />,
}))

// jsdom はタブを横に送る scrollIntoView を持たない
Element.prototype.scrollIntoView = () => {}

afterEach(() => {
  vi.restoreAllMocks()
})

const COUNTS = {
  min: 1,
  max: 3,
  mean: 2,
  std: 1,
  median: 2,
  once: 1,
  bins: [
    { from: 1, to: 1, count: 1 },
    { from: 2, to: 2, count: 1 },
    { from: 3, to: 5, count: 1 },
  ],
}

/** 反応の表の要約 (ML-EDA の describe_reactions の形) */
function summaryOf(overrides: Partial<ReactionsSummary> = {}): ReactionsSummary {
  return {
    columns: {
      user: 'member',
      item: 'item_id',
      time: 'ts',
      reaction: 'qty',
      shown: null,
      presentation: null,
    },
    source: { path: '/data/reactions.csv', loader: 'csv', options: {} },
    rows: 10,
    reactions: 6,
    dropped: {
      missing: 3,
      unreadable_time: 1,
      not_positive: 1,
      unreadable_shown: 0,
      conflict: 0,
      duplicate_shown: 0,
      total: 4,
    },
    users: 3,
    items: 2,
    pairs: 5,
    repeated: 1,
    density: 0.8333,
    per_user: COUNTS,
    per_item: COUNTS,
    popularity: {
      top_items: 1,
      top_share: 0.5,
      gini: 0.25,
      popular: [
        { item: 'i1', reactions: 3 },
        { item: 'i2', reactions: 3 },
      ],
    },
    time: { kind: 'datetime', min: '2025-01-01T00:00:00', max: '2025-01-05T12:00:00', distinct: 6 },
    reaction: { min: 1, max: 2, mean: 1.5, std: 0.5, median: 1.5 },
    shown: null,
    notes: ['ユーザー、アイテムか時刻の欠損した 3 行を除きました'],
    ...overrides,
  }
}

const PLACE: ProjectPlace = {
  project: '/work/project',
  dataset: '/work/project/data/reactions.csv',
  state: 'file',
  ready: true,
  reason: null,
  stale: false,
  stale_summary: null,
}

function renderView(
  summary: ReactionsSummary,
  tab: string | null = 'overview',
  place: ProjectPlace = PLACE,
  shell: Partial<StageValue> = {},
  // 画面の外に置く部品 (行き先を替えるリンクなど)
  extra: ReactNode = null,
) {
  const result: ReactionsResult = {
    name: '総菜の推薦',
    path: '/problems/rank/problem.yaml',
    k: 10,
    summary,
  }
  vi.spyOn(api, 'reactions').mockResolvedValue(result)
  vi.spyOn(api, 'project').mockResolvedValue(place)
  const source = {
    id: 's1',
    name: '総菜の推薦',
    path: '/data/reactions.csv',
    loader: 'csv',
    kind: 'reactions',
    options: {},
    target: null,
    problem: '/problems/rank/problem.yaml',
  } as unknown as Source
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[tab === null ? '/sources/s1' : `/sources/s1?tab=${tab}`]}>
        <Shell {...shell}>
          <ReactionsView source={source} />
          {extra}
        </Shell>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** ③ 詳しく見る欄の見出しのボタン */
function detailFold(): HTMLElement {
  return screen.getByRole('button', { name: /^詳しく見る/ })
}

/** 見出しの付いたカード */
function card(title: string): HTMLElement {
  return screen.getByText(title, { selector: 'h2' }).closest('section')!
}

test('③ の頭に気付きを出し, 概要に数, 読んだ列, 除いた行, 時刻の範囲を出す', async () => {
  renderView(summaryOf())
  expect(
    await screen.findByText('ユーザー、アイテムか時刻の欠損した 3 行を除きました'),
  ).toBeInTheDocument()
  const panel = screen.getByRole('tabpanel')
  expect(within(panel).getByText('ランキングの件数 (K)').parentElement).toHaveTextContent('10')
  expect(within(panel).getByText('除いた行', { selector: 'div' }).parentElement).toHaveTextContent(
    '4',
  )
  const columns = card('読んだ列 (問題の答え)')
  expect(within(columns).getByText('qty')).toBeInTheDocument()
  expect(within(columns).getByText(/0 より大きい行だけ/)).toBeInTheDocument()
  const dropped = card('除いた行')
  expect(within(dropped).getByText('うち、日時として読めない時刻').nextSibling).toHaveTextContent(
    '1',
  )
  const time = card('時刻の範囲')
  expect(within(time).getByText('日時')).toBeInTheDocument()
  expect(within(time).getByText('2025-01-05 12:00:00')).toBeInTheDocument()
  expect(screen.getByText('反応の強さ (残した反応)')).toBeInTheDocument()
})

test('反応の強さの列が無ければ, 全ての行を反応とみなすと知らせる', async () => {
  renderView(
    summaryOf({
      columns: {
        user: 'member',
        item: 'item_id',
        time: 'ts',
        reaction: null,
        shown: null,
        presentation: null,
      },
      reaction: null,
    }),
  )
  const columns = (await screen.findByText('読んだ列 (問題の答え)')).closest('section')!
  expect(within(columns).getByText('反応の強さ').nextSibling).toHaveTextContent(/^-$/)
  expect(within(columns).getByText(/全ての行を反応とみなします/)).toBeInTheDocument()
  expect(screen.queryByText('反応の強さ (残した反応)')).not.toBeInTheDocument()
})

test('表示だけのフラグの列があれば, 表示だけの記録の要約と除いた行の内訳を出す', async () => {
  renderView(
    summaryOf({
      columns: {
        user: 'member',
        item: 'item_id',
        time: 'ts',
        reaction: 'qty',
        shown: 'shown_only',
        presentation: 'impression_id',
      },
      dropped: {
        missing: 1,
        unreadable_time: 0,
        not_positive: 0,
        unreadable_shown: 1,
        conflict: 1,
        duplicate_shown: 1,
        total: 4,
      },
      shown: {
        negatives: 12,
        users: 3,
        items: 4,
        by: 'presentation',
        presentations: 5,
        chosen_presentations: 4,
        unseen_items: 2,
      },
    }),
  )
  const columns = (await screen.findByText('読んだ列 (問題の答え)')).closest('section')!
  expect(within(columns).getByText('表示だけのフラグ').nextSibling).toHaveTextContent('shown_only')
  expect(within(columns).getByText('提示').nextSibling).toHaveTextContent('impression_id')
  expect(within(columns).getByText(/学習の負例/)).toBeInTheDocument()
  const dropped = card('除いた行')
  expect(
    within(dropped).getByText('ユーザー、アイテム、時刻、提示のどれかの欠損').nextSibling,
  ).toHaveTextContent('1')
  expect(within(dropped).getByText('表示だけのフラグが読めない').nextSibling).toHaveTextContent('1')
  expect(
    within(dropped).getByText('選んだ行と同じ提示の同じアイテムの表示だけの行').nextSibling,
  ).toHaveTextContent('1')
  expect(
    within(dropped).getByText('同じ提示の同じアイテムの表示だけの行の 2 行目から').nextSibling,
  ).toHaveTextContent('1')
  const shown = card('表示だけの記録')
  expect(within(shown).getByText('残した表示だけの行 (負例)').nextSibling).toHaveTextContent('12')
  expect(within(shown).getByText('選んだ反応のある提示').nextSibling).toHaveTextContent('4')
  expect(within(shown).getByText('反応の表に無いアイテムの行').nextSibling).toHaveTextContent('2')
  expect(within(shown).getByText(/同じユーザーと提示の行を 1 回の提示/)).toBeInTheDocument()
})

test('表示だけのフラグの列が無ければ, 表示だけの記録と内訳を出さない', async () => {
  renderView(summaryOf())
  const dropped = (await screen.findByText('除いた行', { selector: 'h2' })).closest('section')!
  expect(within(dropped).queryByText('表示だけのフラグが読めない')).not.toBeInTheDocument()
  expect(screen.queryByText('表示だけの記録', { selector: 'h2' })).not.toBeInTheDocument()
  expect(screen.queryByText('提示')).not.toBeInTheDocument()
})

test('偏りに人気の偏りと多いアイテム, ユーザーごととアイテムごとの分布を出す', async () => {
  renderView(summaryOf(), 'bias')
  const popularity = (await screen.findByText('アイテムの人気の偏り')).closest('section')!
  expect(within(popularity).getByText('ジニ係数').nextSibling).toHaveTextContent('0.25')
  expect(within(popularity).getByText('そのアイテムの反応の割合').nextSibling).toHaveTextContent(
    '50.0%',
  )
  const table = within(popularity).getByRole('table', { name: '反応の多いアイテム' })
  expect(within(table).getAllByRole('row')).toHaveLength(3)
  expect(screen.getByRole('img', { name: 'ユーザーごとの反応数の分布' })).toBeInTheDocument()
  expect(screen.getByRole('img', { name: 'アイテムごとの反応数の分布' })).toBeInTheDocument()
})

test('前に置いたファイルは確かめてから置き換えて書き出す', async () => {
  const exporter = vi.spyOn(api, 'exportReactions').mockResolvedValue({
    path: PLACE.dataset!,
    copied: true,
    reactions: 6,
    dropped: 4,
  })
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true)
  renderView(summaryOf(), 'export')
  // 書き出し先は学習のプロジェクトから見た形で出し, 全体のパスはたたんだ「場所」の中に出す
  expect(await screen.findByText('書き出し先: data/reactions.csv')).toBeVisible()
  expect(screen.getByText(PLACE.dataset!)).not.toBeVisible()
  expect(screen.getByText(/前に置いたファイルがあります/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  expect(confirm).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(exporter).toHaveBeenCalledWith('s1', true))
  expect(await screen.findByRole('status')).toHaveTextContent(
    '学習のプロジェクトへ書き出しました: data/reactions.csv (テンプレートが反応とみなす行 6、除く行 4)',
  )
})

test('置き換えを断れば書き出さず, 書き出せない理由を出す', async () => {
  const exporter = vi.spyOn(api, 'exportReactions')
  vi.spyOn(window, 'confirm').mockReturnValue(false)
  renderView(summaryOf(), 'export')
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  expect(exporter).not.toHaveBeenCalled()
})

test('書き出し先がファイルでなければ, 理由を出して押せるボタンを出さない', async () => {
  renderView(summaryOf(), 'export', {
    ...PLACE,
    state: 'occupied',
    ready: false,
    reason: '/work/project/data/reactions.csv はファイルではないので上書きしません',
  })
  expect(await screen.findByText(/ファイルではないので上書きしません/)).toBeInTheDocument()
  expect(
    screen.queryByRole('button', { name: '学習のプロジェクトへ書き出す' }),
  ).not.toBeInTheDocument()
})

test('書き出した後に次の段階へのボタンを出し, 押すと nextStage で呼び, 進みを知らせる', async () => {
  vi.spyOn(api, 'exportReactions').mockResolvedValue({
    path: PLACE.dataset!,
    copied: true,
    reactions: 6,
    dropped: 4,
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  const onStageChange = vi.fn()
  const onProgressChange = vi.fn()
  renderView(summaryOf(), 'export', PLACE, { onStageChange, nextStage: 'model', onProgressChange })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  expect(await screen.findByRole('status')).toBeInTheDocument()
  expect(screen.getByText('次にすること: モデルの作成・選定の段階へ進みます。')).toBeInTheDocument()
  expect(onProgressChange).toHaveBeenCalledTimes(1)
  fireEvent.click(screen.getByRole('button', { name: 'モデルの作成・選定の段階へ' }))
  expect(onStageChange).toHaveBeenCalledWith('model')
})

test('書き出す前と nextStage が null のときは次の段階へのボタンを出さず, 単独では文だけを出す', async () => {
  vi.spyOn(api, 'exportReactions').mockResolvedValue({
    path: PLACE.dataset!,
    copied: true,
    reactions: 6,
    dropped: 4,
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  const view = renderView(summaryOf(), 'export', PLACE, {
    onStageChange: () => {},
    nextStage: 'model',
  })
  await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()
  view.unmount()

  renderView(summaryOf(), 'export', PLACE, { onStageChange: () => {}, nextStage: null })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  expect(await screen.findByRole('status')).toBeInTheDocument()
  // 文は残し, ボタンだけを出さない
  expect(screen.getByText('次にすること: 必要な後続の段階はありません。')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()
})

test('単独では書き出した後に, ボタンを出さずに次の段階を名前で書いた文だけを出す', async () => {
  vi.spyOn(api, 'exportReactions').mockResolvedValue({
    path: PLACE.dataset!,
    copied: true,
    reactions: 6,
    dropped: 4,
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  renderView(summaryOf(), 'export', PLACE, { embedded: false })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  expect(await screen.findByText(/次にすること: モデルの作成・選定の段階/)).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()
})

test('書き出しに失敗したら, 進みを知らせず次の段階へのボタンも出さない', async () => {
  vi.spyOn(api, 'exportReactions').mockRejectedValue(new ApiError(500, '書けません'))
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  const onProgressChange = vi.fn()
  renderView(summaryOf(), 'export', PLACE, {
    onStageChange: () => {},
    nextStage: 'model',
    onProgressChange,
  })
  fireEvent.click(await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  expect(await screen.findByRole('alert')).toBeInTheDocument()
  expect(onProgressChange).not.toHaveBeenCalled()
  expect(screen.queryByRole('button', { name: /の段階へ/ })).not.toBeInTheDocument()
})

test('書き出した後に答えが変わっていれば古い旨を出し, 書き出し直すと消える', async () => {
  const stale =
    'ファイルを書き出した後に問題の答え (問いへの答え) が変わりました (どの問いかは記録していません). 上書きして書き出し直してください'
  vi.spyOn(api, 'exportReactions').mockResolvedValue({
    path: PLACE.dataset!,
    copied: true,
    reactions: 6,
    dropped: 4,
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  const onProgressChange = vi.fn()
  renderView(
    summaryOf(),
    'export',
    { ...PLACE, stale: true, stale_summary: stale },
    {
      onProgressChange,
    },
  )
  expect(await screen.findByText(stale)).toBeInTheDocument()

  // 書き出し直すと読み直した様子から消える
  const read = vi.mocked(api.project)
  read.mockResolvedValue(PLACE)
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(screen.queryByText(stale)).not.toBeInTheDocument())
  expect(onProgressChange).toHaveBeenCalledTimes(1)
})

test('書き出し先の様子を読めない間は, 前に読んだ古い旨を出さない', async () => {
  const stale =
    'ファイルを書き出した後に問題の答え (問いへの答え) が変わりました (どの問いかは記録していません). 上書きして書き出し直してください'
  vi.spyOn(api, 'exportReactions').mockResolvedValue({
    path: PLACE.dataset!,
    copied: true,
    reactions: 6,
    dropped: 4,
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  renderView(summaryOf(), 'export', { ...PLACE, stale: true, stale_summary: stale })
  expect(await screen.findByText(stale)).toBeInTheDocument()

  const read = vi.mocked(api.project)
  read.mockRejectedValue(new ApiError(500, '読めません'))
  fireEvent.click(screen.getByRole('button', { name: '学習のプロジェクトへ書き出す' }))
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  expect(await screen.findAllByRole('alert')).not.toHaveLength(0)
  expect(screen.queryByText(stale)).not.toBeInTheDocument()
})

test('?tab=export で開くと ③ をたたみ, ① に要点と書き出しを出す', async () => {
  renderView(summaryOf(), 'export')
  expect(
    await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' }),
  ).toBeInTheDocument()
  const gist = screen.getByRole('region', { name: '要点' })
  expect(await within(gist).findByText('反応')).toBeInTheDocument()
  expect(within(gist).getByText('ランキングの件数 (K)').nextSibling).toHaveTextContent('10')
  expect(within(gist).getByText('1 件')).toBeInTheDocument()
  expect(detailFold()).toHaveAttribute('aria-expanded', 'false')
  expect(screen.queryByRole('tab', { name: '概要' })).not.toBeInTheDocument()
  // この画面で変えられるものは無いので ② は出さない
  expect(screen.queryByRole('button', { name: /^調整する/ })).not.toBeInTheDocument()
})

test('?tab= が無ければ ③ をたたんで始め, 分析のタブを指せば ③ を開いてそのタブを選ぶ', async () => {
  const view = renderView(summaryOf(), null)
  await screen.findByRole('button', { name: '学習のプロジェクトへ書き出す' })
  expect(detailFold()).toHaveAttribute('aria-expanded', 'false')
  view.unmount()

  renderView(summaryOf(), 'bias')
  expect(await screen.findByText('アイテムの人気の偏り')).toBeInTheDocument()
  expect(detailFold()).toHaveAttribute('aria-expanded', 'true')
  expect(screen.getByRole('tab', { name: '偏り' })).toHaveAttribute('aria-selected', 'true')
})

test('要点の「気付きを開く」で ③ を開き, 気付きの欄に focus を移す', async () => {
  renderView(summaryOf(), 'export')
  fireEvent.click(await screen.findByRole('button', { name: '気付きを開く' }))
  await waitFor(() => expect(document.getElementById('reactions-notes')).toHaveFocus())
  expect(detailFold()).toHaveAttribute('aria-expanded', 'true')
  expect(screen.getByText('ユーザー、アイテムか時刻の欠損した 3 行を除きました')).toBeVisible()
})

test('気付きが 0 件なら「気付きを開く」を出さない', async () => {
  renderView(summaryOf({ notes: [] }), 'export')
  const gist = screen.getByRole('region', { name: '要点' })
  expect(await within(gist).findByText('0 件')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: '気付きを開く' })).not.toBeInTheDocument()
})

test('③ のタブを見ているときに行き先が ?tab=export に替わると, ① の書き出しの欄へ移り, ③ のタブは残る', async () => {
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  renderView(summaryOf(), 'bias', PLACE, {}, <Link to="/sources/s1?tab=export">書き出しへ</Link>)
  expect(await screen.findByText('アイテムの人気の偏り')).toBeInTheDocument()
  const pane = document.getElementById('reactions-export-pane')
  expect(pane).not.toHaveFocus()
  scroll.mockClear()

  // ML-Studio のバーを押したときと同じく, 開いた画面のまま ?tab=export に替える
  fireEvent.click(screen.getByRole('link', { name: '書き出しへ' }))
  await waitFor(() => expect(pane).toHaveFocus())
  expect(scroll.mock.contexts).toContain(pane)
  expect(detailFold()).toHaveAttribute('aria-expanded', 'true')
  expect(screen.getByRole('tab', { name: '偏り' })).toHaveAttribute('aria-selected', 'true')
})
