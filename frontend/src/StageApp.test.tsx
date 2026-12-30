import { QueryClient } from '@tanstack/react-query'
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Listing, ProblemList, Source, StageProgress, StoredProblem } from './api/types'
import { readMarks, writeMarks } from './lib/besideMarks'
import { setNames } from './lib/names'
import { ThemeProvider } from './lib/theme'
import names from './test/names.json'
import { useTheme } from './lib/themeContext'
import { useProgressChange } from './lib/progress'
import { StageApp, type StageAppProps } from './StageApp'

/** 問題の設定の保存場所 */
const ROOT = '/home/user/.ml-pathfinder/problems'

/** 1 つのデータ (problem は始めた問題の設定の識別子) */
function sourceOf(id: string, name: string, problem: string | null): Source {
  return {
    id,
    name,
    path: `/data/${name}.csv`,
    loader: 'csv',
    kind: 'table',
    options: {},
    target: null,
    created_at: '2026-01-01T00:00:00',
    exists: true,
    problem: problem === null ? null : `${ROOT}/${problem}/problem.yaml`,
  }
}

/** 保存場所の問題の設定の 1 件 */
function storedOf(id: string, name: string, reason: string | null = null): StoredProblem {
  return {
    path: `${ROOT}/${id}/problem.yaml`,
    name,
    created_at: null,
    updated_at: null,
    startable: reason === null,
    reason,
    project: null,
  }
}

const SOURCES: Source[] = [
  sourceOf('s1', '総菜の売上', 'aaaaaaaaaaaa'),
  sourceOf('s2', '解約の記録', 'bbbbbbbbbbbb'),
  sourceOf('s3', '手で入れた表', null),
]

const PROBLEMS: ProblemList = {
  root: ROOT,
  problems: [
    storedOf('aaaaaaaaaaaa', '総菜を作る量'),
    storedOf('bbbbbbbbbbbb', '解約の予測'),
    storedOf('cccccccccccc', '入れていない課題', 'データが入っていません'),
    storedOf('eeeeeeeeeeee', 'まだ始めていない予測'),
  ],
  error: null,
}

/** 次にすることが「この問題から始める」の進捗 */
const START_PROGRESS: StageProgress = {
  state: 'none',
  summary: 'まだ始めていません',
  back: null,
  next: {
    label: 'この問題から始める',
    detail: '「この問題から始める」を押すと、問題のデータを登録して分析と前処理を始めます。',
    path: null,
  },
}

const LISTING: Listing = { path: '/home/user', parent: null, home: '/home/user', entries: [] }

/** API の頭 `/api/data` の下だけに答える fetch (他の場所を呼べば 404) */
/** 始めた場所を差し替えると, 保存場所の外のコピーから始めた形になる */
function stubApi(startedAt?: string, progress?: StageProgress) {
  // 始めた問題の設定の識別子 (null はまだ始めていない)
  let started: string | null = null
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (!url.startsWith('/api/data/')) return new Response(null, { status: 404 })
    const path = url.slice('/api/data'.length)
    if (path === '/names') return Response.json(names)
    // 始めた後の一覧は, 始めたデータを頭に持つ (新しい順). 読み直しは少し遅らせて返す
    // (読み直しを待たずに移ると, 移った先が古い一覧を見るように)
    if (path === '/sources' && method === 'GET') {
      if (started === null) return Response.json(SOURCES)
      await new Promise((resolve) => setTimeout(resolve, 20))
      return Response.json([sourceOf('new', '始めたデータ', started), ...SOURCES])
    }
    if (path === '/problems' && method === 'GET') return Response.json(PROBLEMS)
    if (path.startsWith('/progress') && progress) return Response.json(progress)
    if (path.startsWith('/browse')) return Response.json(LISTING)
    if (path === '/problems/start' && method === 'POST') {
      const { path: problem } = JSON.parse(String(init?.body)) as { path: string }
      const id = problem.split('/').at(-2) ?? ''
      started = id
      return Response.json(
        {
          source: { ...sourceOf('new', '始めたデータ', id) },
          problem: startedAt ?? problem,
          form: null,
          notes: [],
          tab: null,
        },
        { status: 201 },
      )
    }
    return new Response(null, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

/** ML-Studio に載せたときの形 (パスの頭 `/data`, API の頭 `/api/data`) で描く */
function renderStage(props: Partial<StageAppProps> = {}) {
  const onProjectChange = vi.fn()
  const onProjectsChange = vi.fn()
  const view = render(
    <StageApp
      basename="/data"
      apiBase="/api/data"
      project={null}
      onProjectChange={onProjectChange}
      onProjectsChange={onProjectsChange}
      embedded
      {...props}
    />,
  )
  return { ...view, onProjectChange, onProjectsChange }
}

beforeEach(() => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  // jsdom はタブの選びを見えるところへ送れない (始めた後に移るデータの画面がタブを出す)
  Element.prototype.scrollIntoView ??= () => {}
  window.history.replaceState(null, '', '/data')
  document.documentElement.classList.remove('dark')
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  setNames(names)
})

describe('StageApp', () => {
  it('名前の表を読めたら、通知を出さない', async () => {
    stubApi()
    renderStage()
    await screen.findByRole('link', { name: '総菜の売上' })
    expect(screen.queryByText(/名前の表を読めませんでした/)).not.toBeInTheDocument()
  })

  it('名前の表を読めなかったら、英字の名前で出していることを 1 か所だけ通知する', async () => {
    const fetchMock = stubApi()
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
        String(input).startsWith('/api/data/names')
          ? new Response(null, { status: 500 })
          : fetchMock(input, init),
      ),
    )
    renderStage()
    expect(
      await screen.findByText('名前の表を読めませんでした。英字の名前で出しています。'),
    ).toBeInTheDocument()
    expect(screen.getAllByText(/名前の表を読めませんでした/)).toHaveLength(1)
  })

  it('API を全て apiBase の下に呼び, パスを basename の下に置く', async () => {
    const fetchMock = stubApi()
    renderStage()
    expect(await screen.findByRole('link', { name: '総菜の売上' })).toHaveAttribute(
      'href',
      '/data/sources/s1',
    )
    // project が null なら絞らない
    expect(screen.getByRole('link', { name: '手で入れた表' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'データセット' })).toHaveAttribute(
      'href',
      '/data/datasets',
    )
    const urls = fetchMock.mock.calls.map(([input]) => String(input))
    expect(urls.length).toBeGreaterThan(0)
    for (const url of urls) expect(url.startsWith('/api/data/')).toBe(true)
  })

  it('embedded ではアプリの名前とライトモードとダークモードの切り替えを出さず, 左の欄の移動は出す', async () => {
    stubApi()
    renderStage()
    await screen.findByRole('link', { name: '総菜の売上' })
    expect(screen.queryByText('ML-Fathom')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /表示にする/ })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'データ' })).toBeInTheDocument()
  })

  it('読むだけの明暗は html のクラスを書き換えず, ML-Studio の切り替えを読み直す', async () => {
    function Shown() {
      return <p>{useTheme().theme}</p>
    }
    render(
      <ThemeProvider readOnly>
        <Shown />
      </ThemeProvider>,
    )
    expect(screen.getByText('light')).toBeInTheDocument()
    expect(document.documentElement.classList.contains('dark')).toBe(false)
    document.documentElement.classList.add('dark')
    expect(await screen.findByText('dark')).toBeInTheDocument()
    document.documentElement.classList.remove('dark')
    expect(await screen.findByText('light')).toBeInTheDocument()
  })

  it('project を渡すと, その問題から始めたデータに絞り, 始める欄を出す', async () => {
    stubApi()
    renderStage({ project: 'aaaaaaaaaaaa' })
    expect(await screen.findByText('総菜を作る量')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'この問題から始める' })).toBeInTheDocument()
    expect(await screen.findByRole('link', { name: '総菜の売上' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '解約の記録' })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '手で入れた表' })).not.toBeInTheDocument()
    // 絞りを外すと全てを出す
    fireEvent.click(screen.getByRole('checkbox', { name: /全てのデータを出す/ }))
    expect(screen.getByRole('link', { name: '解約の記録' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '手で入れた表' })).toBeInTheDocument()
  })

  it('始められない問題は理由を出し, 保存場所に無い識別子は無いと出す', async () => {
    stubApi()
    const { rerender } = renderStage({ project: 'cccccccccccc' })
    expect(await screen.findByText('データが入っていません')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'この問題から始める' })).not.toBeInTheDocument()
    rerender(
      <StageApp
        basename="/data"
        apiBase="/api/data"
        project="dddddddddddd"
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded
      />,
    )
    expect(await screen.findByText(/は保存場所/)).toBeInTheDocument()
  })

  it('選んだ問題から始めると, データの画面へ移り, 同じ値は知らせない', async () => {
    const fetchMock = stubApi()
    const { onProjectChange, onProjectsChange } = renderStage({ project: 'aaaaaaaaaaaa' })
    // ML-Studio の E2E テストと同じく, 欄を区域の名前で選ぶ
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    fireEvent.click(await within(card).findByRole('button', { name: 'この問題から始める' }))
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
    const start = fetchMock.mock.calls.find(
      ([input]) => String(input) === '/api/data/problems/start',
    )
    expect(JSON.parse(String(start?.[1]?.body))).toEqual({ path: PROBLEMS.problems[0]!.path })
    expect(onProjectChange).not.toHaveBeenCalled()
    expect(onProjectsChange).not.toHaveBeenCalled()
  })

  it.each([
    [
      'データが入っていない',
      'データが入っていません (問題の設定の段階の「手元のデータはどこにありますか」で入れてください)',
    ],
    [
      '学習のプロジェクトの記録が無い',
      'project の記録が無いので, 問題の設定の段階で学習のプロジェクトを作ってください',
    ],
  ])('前提が足りない (%s) とき, 文と問題の設定の段階へのボタンを出す', async (_name, summary) => {
    const fetchMock = stubApi(undefined, { state: 'blocked', summary, back: 'problem' })
    const onStageChange = vi.fn()
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await within(card).findByText(summary)).toBeInTheDocument()
    expect(
      fetchMock.mock.calls.some(
        ([input]) => String(input) === '/api/data/progress?problem=aaaaaaaaaaaa',
      ),
    ).toBe(true)
    fireEvent.click(within(card).getByRole('button', { name: '問題の設定の段階へ' }))
    expect(onStageChange).toHaveBeenCalledTimes(1)
    expect(onStageChange).toHaveBeenCalledWith('problem')
  })

  it('この段階が要らない問題では, 理由と次の段階へのボタンを出し, データの登録を勧めない', async () => {
    const summary = '式だけで決まる課題で、手元のデータを使わないので、この段階は必要ありません。'
    stubApi(undefined, { state: 'skip', summary, back: null, next: null })
    const onStageChange = vi.fn()
    // 始められない理由も同じ文なので, 2 度出さない
    renderStage({ project: 'cccccccccccc', onStageChange, nextStage: 'train' })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await within(card).findByText(summary)).toBeInTheDocument()
    expect(within(card).queryByText('データが入っていません')).toBeNull()
    expect(within(card).queryByRole('button', { name: '問題の設定の段階へ' })).toBeNull()
    expect(await screen.findByText('選んだ問題から始めたデータはありません。')).toBeInTheDocument()
    expect(screen.queryByText(/で始めるか/)).toBeNull()
    fireEvent.click(within(card).getByRole('button', { name: '学習・評価の段階へ' }))
    expect(onStageChange).toHaveBeenCalledWith('train')
  })

  it('選んだ問題のデータがまだ無ければ, 開いたときに一度だけ自動で始めてデータの画面へ移る', async () => {
    const fetchMock = stubApi(undefined, START_PROGRESS)
    renderStage({ project: 'eeeeeeeeeeee' })
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
    expect(await screen.findByRole('heading', { level: 1, name: '始めたデータ' })).toBeVisible()
    const starts = fetchMock.mock.calls.filter(
      ([input]) => String(input) === '/api/data/problems/start',
    )
    expect(starts).toHaveLength(1)
    expect(JSON.parse(String(starts[0]?.[1]?.body))).toEqual({
      path: `${ROOT}/eeeeeeeeeeee/problem.yaml`,
    })
    // 一覧へ戻っても, もう一度は始めない (始めたデータがあるので, ボタンは主なボタンでない)
    fireEvent.click(screen.getByRole('link', { name: 'データ' }))
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    const button = await within(card).findByRole('button', { name: 'この問題から始める' })
    await waitFor(() => expect(button.className).not.toMatch(/bg-primary-bg/))
    expect(
      fetchMock.mock.calls.filter(([input]) => String(input) === '/api/data/problems/start'),
    ).toHaveLength(1)
  })

  it('前提が足りないときと, 問題のデータが既にあるときは自動で始めない', async () => {
    const blocked = stubApi(undefined, { state: 'blocked', summary: '足りない物', back: 'problem' })
    renderStage({ project: 'eeeeeeeeeeee' })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await within(card).findByText('足りない物')).toBeInTheDocument()
    expect(blocked.mock.calls.some(([input]) => String(input).endsWith('/problems/start'))).toBe(
      false,
    )
    cleanup()
    const existing = stubApi(undefined, START_PROGRESS)
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByRole('link', { name: '総菜の売上' })
    expect(window.location.pathname).toBe('/data')
    expect(existing.mock.calls.some(([input]) => String(input).endsWith('/problems/start'))).toBe(
      false,
    )
  })

  it.each<[string, StageProgress]>([
    [
      'ファイルの組 (次にすることが書き出し)',
      {
        state: 'none',
        summary: '',
        back: null,
        next: { label: '学習のプロジェクトへ書き出す', detail: '', path: '/datasets/export' },
      },
    ],
    ['skip', { state: 'skip', summary: 'この段階は不要です', back: null, next: null }],
    ['done', { state: 'done', summary: '書き出しました', back: null, next: null }],
  ])(
    '次にすることが「この問題から始める」でない (%s) ときは自動で始めない',
    async (_name, progress) => {
      const fetchMock = stubApi(undefined, progress)
      renderStage({ project: 'eeeeeeeeeeee' })
      const card = await screen.findByRole('region', { name: '選んだ問題' })
      await within(card).findByRole('button', { name: 'この問題から始める' })
      await waitFor(() =>
        expect(
          fetchMock.mock.calls.some(([input]) =>
            String(input).endsWith('/progress?problem=eeeeeeeeeeee'),
          ),
        ).toBe(true),
      )
      await new Promise((resolve) => setTimeout(resolve, 50))
      expect(
        fetchMock.mock.calls.some(([input]) => String(input).endsWith('/problems/start')),
      ).toBe(false)
      expect(window.location.pathname).toBe('/data')
    },
  )

  it('進捗を読めないときは, データが無ければ自動で始める', async () => {
    stubApi()
    renderStage({ project: 'eeeeeeeeeeee' })
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
  })

  it('データのある問題でその登録を外しても, 自動で始め直さない', async () => {
    const base = stubApi(undefined, START_PROGRESS)
    let removed = false
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url === '/api/data/sources/s1' && init?.method === 'DELETE') {
        removed = true
        return new Response(null, { status: 204 })
      }
      if (url === '/api/data/sources' && removed) {
        return Response.json(SOURCES.filter((source) => source.id !== 's1'))
      }
      return base(input, init)
    })
    vi.stubGlobal('fetch', fetchMock)
    vi.stubGlobal('confirm', () => true)
    // 表の列を足した記録も捨てる
    writeMarks('s1', { 気温: { put: [], taken: [] } })
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByRole('link', { name: '総菜の売上' })
    fireEvent.click(screen.getByRole('button', { name: '総菜の売上 の登録を外す' }))
    await waitFor(() =>
      expect(screen.queryByRole('link', { name: '総菜の売上' })).not.toBeInTheDocument(),
    )
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(fetchMock.mock.calls.some(([input]) => String(input).endsWith('/problems/start'))).toBe(
      false,
    )
    expect(window.location.pathname).toBe('/data')
    expect(readMarks('s1')).toEqual({})
  })

  it('問題の設定でデータを入れ直した (始めたデータのファイルが無い) ときは, 新しいデータで一度だけ自動で始め直す', async () => {
    const base = stubApi(undefined, {
      ...START_PROGRESS,
      next: {
        label: 'この問題から始める',
        detail: '「この問題から始める」を押すと、問題の設定で入れ直したデータで始め直します。',
        path: null,
      },
    })
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const response = await base(input, init)
      if (String(input) !== '/api/data/sources') return response
      // 前のデータから始めた s1 のファイルは無い
      const sources = (await response.json()) as Source[]
      return Response.json(
        sources.map((source) => (source.id === 's1' ? { ...source, exists: false } : source)),
      )
    })
    vi.stubGlobal('fetch', fetchMock)
    renderStage({ project: 'aaaaaaaaaaaa' })
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
    const starts = () =>
      fetchMock.mock.calls.filter(([input]) => String(input) === '/api/data/problems/start')
    expect(starts()).toHaveLength(1)
    // 一覧へ戻っても, もう一度は始めない
    fireEvent.click(screen.getByRole('link', { name: 'データ' }))
    await screen.findByRole('region', { name: '選んだ問題' })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(starts()).toHaveLength(1)
  })

  it('始めたデータのファイルが無くても, 次にすることが「この問題から始める」でなければ始めず, 案内も出さない', async () => {
    const base = stubApi(undefined, { state: 'done', summary: '書き出しました', back: null })
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const response = await base(input, init)
      if (String(input) !== '/api/data/sources') return response
      const sources = (await response.json()) as Source[]
      return Response.json(
        sources.map((source) => (source.id === 's1' ? { ...source, exists: false } : source)),
      )
    })
    vi.stubGlobal('fetch', fetchMock)
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByRole('link', { name: '総菜の売上' })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(fetchMock.mock.calls.some(([input]) => String(input).endsWith('/problems/start'))).toBe(
      false,
    )
    expect(screen.queryByText(/データを入れ直しました/)).not.toBeInTheDocument()
  })

  it('自動で始めるのに失敗したら, 理由を出し, ボタンで始め直せる', async () => {
    const base = stubApi(undefined, START_PROGRESS)
    let fail = true
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === '/api/data/problems/start' && fail) {
        return Response.json({ detail: 'データ /data/x.csv が見つかりません' }, { status: 404 })
      }
      return base(input, init)
    })
    vi.stubGlobal('fetch', fetchMock)
    renderStage({ project: 'eeeeeeeeeeee' })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await within(card).findByText(/が見つかりません/)).toBeInTheDocument()
    expect(window.location.pathname).toBe('/data')
    fail = false
    fireEvent.click(within(card).getByRole('button', { name: 'この問題から始める' }))
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
  })

  it('主なボタンは 1 つ (選んだ問題があれば画面の中に無く, 単独では「データを登録」)', async () => {
    stubApi()
    renderStage({ project: 'cccccccccccc' })
    await screen.findByText('データが入っていません')
    expect(screen.getByRole('button', { name: 'データを登録' }).className).not.toMatch(
      /bg-primary-bg/,
    )
    cleanup()
    // 始められてデータが無い問題 (自動では始めない done) でも, 次にすることのバーが緑のボタンを
    // 持つので, 欄のボタンも主なボタンにしない
    stubApi(undefined, { state: 'done', summary: '', back: null, next: null })
    renderStage({ project: 'eeeeeeeeeeee' })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    await within(card).findByRole('button', { name: 'この問題から始める' })
    expect(
      screen.getAllByRole('button').filter((button) => button.className.includes('bg-primary-bg')),
    ).toEqual([])
    cleanup()
    stubApi()
    renderStage()
    await screen.findByRole('link', { name: '総菜の売上' })
    const primaries = screen
      .getAllByRole('button')
      .filter((button) => button.className.includes('bg-primary-bg'))
    expect(primaries.map((button) => button.textContent)).toEqual(['データを登録'])
  })

  it('単独 (onStageChange 無し) では文だけでボタンを出さず, state が blocked でなければ何も出さない', async () => {
    stubApi(undefined, { state: 'blocked', summary: '足りない物', back: 'problem' })
    renderStage({ project: 'aaaaaaaaaaaa' })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await within(card).findByText('足りない物')).toBeInTheDocument()
    expect(within(card).queryByRole('button', { name: '問題の設定の段階へ' })).toBeNull()
    cleanup()
    stubApi(undefined, { state: 'none', summary: 'まだ書き出していません', back: null })
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    const again = await screen.findByRole('region', { name: '選んだ問題' })
    await within(again).findByRole('button', { name: 'この問題から始める' })
    expect(within(again).queryByRole('button', { name: '問題の設定の段階へ' })).toBeNull()
  })

  it('進みを読めない (404) ときと問題を選んでいないときは, 文もボタンも出さない', async () => {
    stubApi()
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    await within(card).findByRole('button', { name: 'この問題から始める' })
    expect(within(card).queryByText(/足りない|データが入っていません/)).toBeNull()
    expect(within(card).queryByRole('button', { name: /の段階へ/ })).toBeNull()
    cleanup()
    stubApi(undefined, { state: 'blocked', summary: '足りない物', back: 'problem' })
    renderStage({ project: null, onStageChange: vi.fn() })
    await screen.findByRole('link', { name: '総菜の売上' })
    expect(screen.queryByText('足りない物')).toBeNull()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })

  it('back が段階の鍵でなければボタンを出さず, 文だけを出す', async () => {
    stubApi(undefined, { state: 'blocked', summary: '足りない物', back: 'unknown' })
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await within(card).findByText('足りない物')).toBeInTheDocument()
    expect(within(card).queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })

  it('進みが変わると進みの読みを古くして ML-Studio に知らせる', async () => {
    const queryClient = new QueryClient()
    queryClient.setQueryData(['progress', 'aaaaaaaaaaaa'], { state: 'blocked' })
    const onProgressChange = vi.fn()
    const { result } = renderHook(() => useProgressChange(queryClient, onProgressChange))
    result.current()
    expect(queryClient.getQueryState(['progress', 'aaaaaaaaaaaa'])?.isInvalidated).toBe(true)
    expect(onProgressChange).toHaveBeenCalledTimes(1)
    // 単独でも読みは古くする
    const alone = renderHook(() => useProgressChange(queryClient, undefined))
    expect(() => alone.result.current()).not.toThrow()
  })

  it('ダイアログで別の問題から始めると, その識別子を知らせる', async () => {
    stubApi()
    const { onProjectChange } = renderStage({ project: 'aaaaaaaaaaaa' })
    fireEvent.click(await screen.findByRole('button', { name: '問題から始める' }))
    const dialog = await screen.findByRole('dialog', { hidden: true })
    fireEvent.click(await within(dialog).findByRole('button', { name: /解約の予測/, hidden: true }))
    fireEvent.click(
      within(dialog).getByRole('button', { name: 'この問題から始める', hidden: true }),
    )
    await waitFor(() => expect(onProjectChange).toHaveBeenCalledWith('bbbbbbbbbbbb'))
    expect(onProjectChange).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
  })

  it('保存場所の外の同じ名前の写しから始めても知らせない', async () => {
    stubApi('/backup/bbbbbbbbbbbb/problem.yaml')
    const { onProjectChange } = renderStage({ project: 'aaaaaaaaaaaa' })
    fireEvent.click(await screen.findByRole('button', { name: '問題から始める' }))
    const dialog = await screen.findByRole('dialog', { hidden: true })
    fireEvent.click(await within(dialog).findByRole('button', { name: /解約の予測/, hidden: true }))
    fireEvent.click(
      within(dialog).getByRole('button', { name: 'この問題から始める', hidden: true }),
    )
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
    expect(onProjectChange).not.toHaveBeenCalled()
  })

  it('ML-Studio で選んだ問題の欄から始めると, 一覧を読み直してから開き「データを開けません」を出さない', async () => {
    stubApi()
    // 移った先が一度でも開けないと出したかを見る
    const headings: string[] = []
    const observer = new MutationObserver(() => {
      document.querySelectorAll('h1').forEach((heading) => headings.push(heading.textContent))
    })
    observer.observe(document.body, { childList: true, subtree: true, characterData: true })
    renderStage({ project: 'aaaaaaaaaaaa' })
    fireEvent.click(await screen.findByRole('button', { name: 'この問題から始める' }))
    await waitFor(() => expect(window.location.pathname).toBe('/data/sources/new'))
    expect(await screen.findByRole('heading', { level: 1, name: '始めたデータ' })).toBeVisible()
    observer.disconnect()
    expect(headings).not.toContain('データを開けません')
  })

  it('ML-Studio が project を替えると, データの一覧へ移る', async () => {
    stubApi()
    window.history.replaceState(null, '', '/data/datasets')
    const { rerender } = renderStage({ project: 'aaaaaaaaaaaa' })
    // 最初に受け取った値では移さない
    expect(window.location.pathname).toBe('/data/datasets')
    rerender(
      <StageApp
        basename="/data"
        apiBase="/api/data"
        project="bbbbbbbbbbbb"
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded
      />,
    )
    await waitFor(() => expect(window.location.pathname).toBe('/data'))
    expect(await screen.findByText('解約の予測')).toBeInTheDocument()

    // 全てを出した目印は選び直すと外れ, 一覧にいれば移さない (履歴を増やさない)
    fireEvent.click(screen.getByRole('checkbox', { name: /全てのデータを出す/ }))
    expect(screen.getByRole('checkbox', { name: /全てのデータを出す/ })).toBeChecked()
    const length = window.history.length
    rerender(
      <StageApp
        basename="/data"
        apiBase="/api/data"
        project="aaaaaaaaaaaa"
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded
      />,
    )
    await waitFor(() =>
      expect(screen.getByRole('checkbox', { name: /全てのデータを出す/ })).not.toBeChecked(),
    )
    expect(window.history.length).toBe(length)
    expect(window.location.pathname).toBe('/data')
  })

  it('ML-Studio が project を替えて一覧へ移すときは, 履歴を増やさず置き換える', async () => {
    stubApi()
    window.history.replaceState(null, '', '/data/datasets')
    const { rerender } = renderStage({ project: 'aaaaaaaaaaaa' })
    const length = window.history.length
    rerender(
      <StageApp
        basename="/data"
        apiBase="/api/data"
        project="bbbbbbbbbbbb"
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded
      />,
    )
    await waitFor(() => expect(window.location.pathname).toBe('/data'))
    expect(window.history.length).toBe(length)
  })

  it('画面の頭の見出しは段階の名前で, 知らないパスと開けないデータにも見出しを出す', async () => {
    stubApi()
    const { container } = renderStage()
    expect(await screen.findByRole('heading', { level: 1 })).toHaveTextContent('データの分析')
    // キーの操作と portal の出し先の範囲
    expect(container.querySelector('[data-stage-root]')).not.toBeNull()
    cleanup()

    window.history.replaceState(null, '', '/data/nowhere')
    renderStage()
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('データの分析')
    expect(screen.getByRole('heading', { level: 2, name: 'ページが見つかりません' })).toBeVisible()
    expect(screen.getByRole('link', { name: 'データの一覧へ戻る' })).toHaveAttribute(
      'href',
      '/data',
    )
    cleanup()

    window.history.replaceState(null, '', '/data/sources/nope')
    renderStage()
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('nope')
    expect(
      await screen.findByRole('heading', { level: 1, name: 'データを開けません' }),
    ).toBeInTheDocument()
    expect(screen.getByText('データ nope が見つかりません')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
    const crumbs = screen.getByRole('navigation', { name: 'パンくず' })
    expect(within(crumbs).getByRole('link', { name: 'データの分析' })).toHaveAttribute(
      'href',
      '/data',
    )
  })

  it('一覧は登録したデータのカードと要点の欄を持ち, 見本と問題から始めるは「ほかの始め方」に畳む', async () => {
    stubApi()
    renderStage()
    const list = await screen.findByRole('region', { name: '登録したデータ' })
    expect(await within(list).findByRole('link', { name: '総菜の売上' })).toBeVisible()
    expect(within(list).getAllByText('問題から')).toHaveLength(2)
    const aside = screen.getByRole('complementary', { name: '登録したデータの要点' })
    // 全体と表の件数
    expect(within(aside).getAllByText('3 件')).toHaveLength(2)
    const others = screen.getByText('ほかの始め方（見本のデータ、保存した問題）').closest('details')
    expect(others).not.toHaveAttribute('open')
    expect(
      within(others as HTMLElement).getByRole('button', { name: '見本のデータを入れる' }),
    ).toBeInTheDocument()
    expect(
      within(others as HTMLElement).getByRole('button', { name: '問題から始める' }),
    ).toBeInTheDocument()
  })

  it('同じ問題から何度か始めた登録は新しい順に並べ, 古い方に「前に始めた登録」と出す', async () => {
    const twice: Source[] = [
      {
        ...sourceOf('old', '3 日後に折り畳み傘を持っていくか', 'aaaaaaaaaaaa'),
        created_at: '2026-12-14T03:26:00',
        problem_part: '傘',
        project_dataset: '/project/data/umbrella',
      },
      {
        ...sourceOf('new', '3 日後に折り畳み傘を持っていくか', 'aaaaaaaaaaaa'),
        created_at: '2026-12-14T03:32:00',
        problem_part: '傘',
        problem_part_index: 1,
      },
    ]
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) =>
        String(input) === '/api/sources'
          ? Response.json(twice)
          : new Response(null, { status: 404 }),
      ),
    )
    window.history.replaceState(null, '', '/')
    render(
      <StageApp
        basename=""
        apiBase="/api"
        project={null}
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded={false}
      />,
    )
    const list = await screen.findByRole('region', { name: '登録したデータ' })
    const rows = await within(list).findAllByRole('listitem')
    expect(rows).toHaveLength(2)
    const [newer, older] = rows as [HTMLElement, HTMLElement]
    // 新しい登録が上で, 古い登録だけにラベルが付く. 段, 日時, 書き出し済みも行に出す
    expect(within(newer).getByText(/^登録 (2026\/)?12\/14 03:32$/)).toBeInTheDocument()
    expect(within(newer).queryByText('前に始めた登録')).not.toBeInTheDocument()
    // 段は他の画面と同じく段の順と名前 (順の分からない古い行は名前だけ)
    expect(within(newer).getByText('段 2 段目「傘」')).toBeInTheDocument()
    expect(within(older).getByText('段 傘')).toBeInTheDocument()
    expect(within(older).getByText(/^登録 (2026\/)?12\/14 03:26$/)).toBeInTheDocument()
    expect(within(older).getByText('前に始めた登録')).toBeInTheDocument()
    expect(within(older).getByText('書き出し済み')).toBeInTheDocument()
    expect(within(newer).queryByText('書き出し済み')).not.toBeInTheDocument()
  })

  it('単独では名前とライトモードとダークモードの切り替えを出し, 絞らない', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === '/api/sources') return Response.json(SOURCES)
      return new Response(null, { status: 404 })
    })
    vi.stubGlobal('fetch', fetchMock)
    window.history.replaceState(null, '', '/')
    render(
      <StageApp
        basename=""
        apiBase="/api"
        project={null}
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded={false}
      />,
    )
    expect(await screen.findByRole('link', { name: '手で入れた表' })).toHaveAttribute(
      'href',
      '/sources/s3',
    )
    expect(screen.getByText('ML-Fathom')).toBeInTheDocument()
    expect(screen.queryByText('選んだ問題')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'ダークモードにする' }))
    expect(document.documentElement.classList.contains('dark')).toBe(true)
  })

  describe('開いているデータと選んだ問題の食い違い', () => {
    const MISMATCH = '開いているデータは選んだ問題のものではありません。'
    const listCalls = (fetchMock: ReturnType<typeof stubApi>) =>
      fetchMock.mock.calls.filter(
        ([i, init]) => String(i) === '/api/data/sources' && (init?.method ?? 'GET') === 'GET',
      ).length

    it('違う問題から始めたデータの URL で文とボタンを出し, 押すと一覧へ移る', async () => {
      stubApi()
      window.history.replaceState(null, '', '/data/sources/s1')
      renderStage({ project: 'bbbbbbbbbbbb' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
      fireEvent.click(screen.getByRole('button', { name: 'データの一覧へ' }))
      expect(window.location.pathname).toBe('/data')
      expect(await screen.findByText('解約の記録')).toBeVisible()
      expect(screen.queryByText(MISMATCH)).toBeNull()
    })

    it('問題から始めていないデータでも, 問題を選んでいれば出す', async () => {
      stubApi()
      window.history.replaceState(null, '', '/data/sources/s3')
      renderStage({ project: 'aaaaaaaaaaaa' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
    })

    it('同じ問題から始めたデータでは出さない', async () => {
      stubApi()
      window.history.replaceState(null, '', '/data/sources/s1')
      renderStage({ project: 'aaaaaaaaaaaa' })
      // 一覧が画面に反映されたことを, データの名前の見出しで確かめてから否定を見る
      expect(await screen.findByRole('heading', { level: 1, name: '総菜の売上' })).toBeVisible()
      expect(screen.queryByText(MISMATCH)).toBeNull()
    })

    it('project が無いときは出さない', async () => {
      stubApi()
      window.history.replaceState(null, '', '/data/sources/s1')
      renderStage({ project: null })
      expect(await screen.findByRole('heading', { level: 1, name: '総菜の売上' })).toBeVisible()
      expect(screen.queryByText(MISMATCH)).toBeNull()
    })

    it('一覧を読み直せなかったときは, 出していた文を消す', async () => {
      const base = stubApi()
      let fail = false
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
        fail && String(input) === '/api/data/sources' && (init?.method ?? 'GET') === 'GET'
          ? new Response(null, { status: 500 })
          : base(input, init),
      )
      vi.stubGlobal('fetch', fetchMock)
      window.history.replaceState(null, '', '/data/sources/s1')
      renderStage({ project: 'bbbbbbbbbbbb' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
      const before = listCalls(fetchMock as never)
      // 一覧へ移って読み直しを失敗させ (retry は 1 回なので 2 回読んで isError), 戻る
      fail = true
      fireEvent.click(screen.getByRole('button', { name: 'データの一覧へ' }))
      await waitFor(() => expect(listCalls(fetchMock as never)).toBe(before + 2), {
        timeout: 4000,
      })
      act(() => window.history.back())
      await waitFor(() => expect(window.location.pathname).toBe('/data/sources/s1'))
      // 戻った後のデータの画面が描かれてから (見出し), 文が消えたことを見る
      expect(await screen.findByRole('heading', { level: 1, name: '総菜の売上' })).toBeVisible()
      await waitFor(() => expect(listCalls(fetchMock as never)).toBe(before + 4), {
        timeout: 4000,
      })
      await waitFor(() => expect(screen.queryByText(MISMATCH)).toBeNull())
    })
  })

  describe('段の分からないデータ', () => {
    /** 段に分けた問題 aaaaaaaaaaaa のデータ (段の記録あり 2 つ, 無し 1 つ) と, 段を記録する API */
    function stubParts() {
      let sources: Source[] = [
        { ...sourceOf('p1', '判定の表', 'aaaaaaaaaaaa'), problem_part: '判定' },
        { ...sourceOf('p2', '1 段目の表', 'aaaaaaaaaaaa'), problem_part: '1 段目' },
        sourceOf('p3', '段を選ぶ前の表', 'aaaaaaaaaaaa'),
      ]
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const path = String(input).slice('/api/data'.length)
        const method = init?.method ?? 'GET'
        if (path === '/sources' && method === 'GET') return Response.json(sources)
        if (path === '/problems') return Response.json(PROBLEMS)
        const set = /^\/sources\/(\w+)\/part$/.exec(path)
        if (set && method === 'POST') {
          const { part } = JSON.parse(String(init?.body)) as { part: string }
          sources = sources.map((item) =>
            item.id === set[1] ? { ...item, problem_part: part } : item,
          )
          return Response.json(sources.find((item) => item.id === set[1]))
        }
        return new Response(null, { status: 404 })
      })
      vi.stubGlobal('fetch', fetchMock)
      return fetchMock
    }

    it('選んだ段のデータだけを一覧に出し, 段の分からないデータは分けて出す', async () => {
      const fetchMock = stubParts()
      renderStage({ project: 'aaaaaaaaaaaa', part: '判定' })
      expect(await screen.findByRole('link', { name: '判定の表' })).toBeVisible()
      expect(screen.queryByRole('link', { name: '1 段目の表' })).toBeNull()
      const card = screen.getByRole('region', { name: '段の分からないデータ' })
      expect(within(card).getByRole('link', { name: '段を選ぶ前の表' })).toBeVisible()
      // 選んだ段のデータにすると, 欄から一覧へ移る
      fireEvent.click(
        within(card).getByRole('button', { name: '段を選ぶ前の表 を「判定」の段のデータにする' }),
      )
      await waitFor(() =>
        expect(screen.queryByRole('region', { name: '段の分からないデータ' })).toBeNull(),
      )
      const posted = fetchMock.mock.calls.find(([input]) => String(input).endsWith('/p3/part'))
      expect(JSON.parse(String(posted?.[1]?.body))).toEqual({ part: '判定' })
      expect(await screen.findByRole('link', { name: '段を選ぶ前の表' })).toBeVisible()
    })

    it('段を選んでいなければ欄を出さない', async () => {
      stubParts()
      renderStage({ project: 'aaaaaaaaaaaa' })
      expect(await screen.findByRole('link', { name: '段を選ぶ前の表' })).toBeVisible()
      expect(screen.queryByRole('region', { name: '段の分からないデータ' })).toBeNull()
    })

    it('段の分からないデータを開くと, 食い違いの代わりに段を決めるボタンを出す', async () => {
      stubParts()
      window.history.replaceState(null, '', '/data/sources/p3')
      renderStage({ project: 'aaaaaaaaaaaa', part: '判定' })
      expect(await screen.findByText(/このデータはどの段のものか分かりません。/)).toBeVisible()
      expect(screen.queryByText('開いているデータは選んだ問題のものではありません。')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: 'この段のデータにする' }))
      await waitFor(() =>
        expect(screen.queryByText(/このデータはどの段のものか分かりません。/)).toBeNull(),
      )
    })

    it('別の段のデータを開くと, 食い違いの文を出す', async () => {
      stubParts()
      window.history.replaceState(null, '', '/data/sources/p2')
      renderStage({ project: 'aaaaaaaaaaaa', part: '判定' })
      expect(
        await screen.findByText('開いているデータは選んだ問題のものではありません。'),
      ).toBeVisible()
    })
  })
})
