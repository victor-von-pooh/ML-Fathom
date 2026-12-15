import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react'
import { BrowserRouter, useLocation, useNavigate } from 'react-router'

import { App } from './App'
import { ApiContext, ApiError, createApi } from './api/client'
import { getNames, namesFailed, setNames, setNamesFailed, subscribeNames } from './lib/names'
import { useProgressChange } from './lib/progress'
import { StageContext, type StageKey, type StageValue } from './lib/stage'
import { ThemeProvider } from './lib/theme'

/** データの分析の段階の画面のルートの部品の props (ML-Studio と単独で同じ形) */
export interface StageAppProps {
  /** 画面のパスの頭 (例 `/data`). 単独では `""` */
  basename: string
  /** API の頭 (例 `/api/data`). 単独では `/api` */
  apiBase: string
  /** ML-Studio で選んだ問題の設定の識別子. null は選んでいない (一覧を絞らない) */
  project: string | null
  /** 部品の中で保存場所の問題の設定から始めたときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** 問題の設定の一覧が変わったときに呼ぶ (このアプリは一覧を変えないので呼ばない) */
  onProjectsChange: () => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さず, ライトモードかダークモードかは読むだけにする) */
  embedded: boolean
  /** 書き出した後の「<次の段階の名前>の段階へ」のボタンで呼ぶ. 単独では渡さない (ボタンを出さずに文だけを出す) */
  onStageChange?: (stage: StageKey) => void
  /** 次の段階の行き先. null は後ろに要る段階が無い (ボタンを出さない). 単独では渡さない */
  nextStage?: StageKey | null
  /** 書き出す, 答えを反映するときに呼ぶ. 単独では渡さない */
  onProgressChange?: () => void
  /**
   * ML-Studio で選んだ段の名前 (段に分けた問題のときだけ). 全ての API の呼び出しで送り, サーバーが
   * その段の問題として読む. ML-Studio は段を替えると部品を作り直す. 単独では渡さない
   */
  part?: string | null
}

/** 部品ごとの TanStack Query の client */
function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        // エラーの応答などのユーザー側のエラーは繰り返さない
        retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 1,
      },
    },
  })
}

/**
 * ML-Studio が project を替えたら, データの一覧に移す
 *
 * 最初に受け取った値と, 部品が知らせた値が返ってきたときは移さない (開いた URL と,
 * 始めた後のデータの画面に留まるため). 既に一覧にいれば移さない. 移すときは履歴を置き換える (ML-Studio が URL の検索の引数に問題を持つので, 戻る・進むで余分な履歴を作らないため)
 */
function FollowProject({
  project,
  reportedBack,
}: {
  project: string | null
  /** 部品が知らせた値が返ってきたか (読むと知らせた値を忘れる) */
  reportedBack: (project: string | null) => boolean
}) {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  // パスは移動のたびに変わるので, 移すかを決めるときだけ読む
  const path = useRef(pathname)
  useLayoutEffect(() => {
    path.current = pathname
  }, [pathname])
  // 前に合わせた値 (undefined はまだ合わせていない. StrictMode の 2 度の実行でも 1 度だけ移す)
  const followed = useRef<string | null | undefined>(undefined)
  useEffect(() => {
    if (followed.current === project) return
    const first = followed.current === undefined
    followed.current = project
    const own = reportedBack(project)
    if (first || own || path.current === '/') return
    void navigate('/', { replace: true })
  }, [project, reportedBack, navigate])
  return null
}

/**
 * データの分析の段階の画面のルートの部品
 *
 * 自分のルーター (basename の下) と TanStack Query の client を持つ. 単独では main.tsx が
 * 既定の値 (basename `""`, apiBase `/api`, project null, embedded false) で描く
 */
export function StageApp({
  basename,
  apiBase,
  project,
  onProjectChange,
  embedded,
  onStageChange,
  nextStage,
  onProgressChange,
  part = null,
}: StageAppProps) {
  const [queryClient] = useState(makeQueryClient)
  const api = useMemo(() => createApi(apiBase, part), [apiBase, part])
  // 名前の表は起動のときに 1 回読む. 置いたら全体を描き直す (読む前と読めないときはキーのまま出す.
  // 読めないときは上に 1 か所だけ通知を出す)
  useSyncExternalStore(subscribeNames, getNames)
  const failed = useSyncExternalStore(subscribeNames, namesFailed)
  useEffect(() => {
    let alive = true
    api
      .names()
      .then((names) => {
        if (alive) setNames(names)
      })
      .catch(() => {
        if (alive) setNamesFailed()
      })
    return () => {
      alive = false
    }
  }, [api])
  // 部品が ML-Studio の画面に知らせた値 (返ってきたときに一覧へ移さないため)
  const reported = useRef<string | null | undefined>(undefined)
  const report = useCallback(
    (next: string | null) => {
      reported.current = next
      onProjectChange(next)
    },
    [onProjectChange],
  )
  const reportedBack = useCallback((next: string | null) => {
    const own = reported.current === next
    reported.current = undefined
    return own
  }, [])
  const progressChange = useProgressChange(queryClient, onProgressChange)
  const stage = useMemo<StageValue>(
    () => ({
      project,
      onProjectChange: report,
      embedded,
      onStageChange,
      nextStage,
      onProgressChange: progressChange,
      part,
    }),
    [project, report, embedded, onStageChange, nextStage, progressChange, part],
  )
  return (
    <ThemeProvider readOnly={embedded}>
      <QueryClientProvider client={queryClient}>
        <ApiContext.Provider value={api}>
          <StageContext.Provider value={stage}>
            <BrowserRouter basename={basename}>
              <FollowProject project={project} reportedBack={reportedBack} />
              {failed && (
                <p role="status" className="px-4 py-2 text-xs text-ink-2">
                  名前の表を読めませんでした。英字の名前で出しています。
                </p>
              )}
              <App />
            </BrowserRouter>
          </StageContext.Provider>
        </ApiContext.Provider>
      </QueryClientProvider>
    </ThemeProvider>
  )
}
