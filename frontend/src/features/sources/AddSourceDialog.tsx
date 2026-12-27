import { keepPreviousData, useMutation, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import {
  ArrowUp,
  CircleAlert,
  ClipboardList,
  File,
  Folder,
  Home,
  Info,
  TriangleAlert,
} from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { ApiError, useApi } from '../../api/client'
import type { FinderKind, ProblemStarted, Shape, Source } from '../../api/types'
import { Button, Dialog, ErrorBox, Spinner } from '../../components/common'
import { FinderButtons } from '../../components/finder-buttons'
import { checkMessages } from '../../lib/dataCheck'
import { formatBytes } from '../../lib/format'
import { kindName } from '../../lib/names'
import { useStartFromProblem } from './useStartFromProblem'
import { useShortPath } from '../../lib/useShortPath'
import { loaderName } from '../../lib/stepNames'
import { ShapeDialog } from './ShapeDialog'
import { STAGE_NAMES } from '../../lib/stage'

/**
 * ML-Pathfinder の保存場所にある問題の設定の一覧. 押すとその問題の設定を選ぶ.
 * 始められないものも理由を付けて並べる
 */
function StoredProblems({
  picked,
  onPick,
  disabled,
}: {
  picked: string | null
  onPick: (path: string) => void
  /** Finder のダイアログを待っている間は選べない */
  disabled: boolean
}) {
  const short = useShortPath()
  const api = useApi()
  const problems = useQuery({ queryKey: ['problems'], queryFn: api.problems })
  const list = problems.data
  return (
    <section aria-labelledby="stored-problems" className="mb-4">
      <h3 id="stored-problems" className="mb-1 text-xs font-semibold text-ink-2">
        {STAGE_NAMES.problem}の段階で保存した問題
      </h3>
      {problems.isPending && <Spinner />}
      {problems.error && <ErrorBox error={problems.error} />}
      {list?.error && <p className="text-xs text-critical-text">{list.error}</p>}
      {list && list.problems.length === 0 && !list.error && (
        <p className="text-xs text-ink-3">
          保存場所 (<span className="font-mono">{list.root}</span>) に問題がありません。
          下のファイルの選び方で選べます。
        </p>
      )}
      {list && list.problems.length > 0 && (
        <ul
          aria-label="保存した問題"
          className="max-h-48 relative overflow-auto rounded-lg border border-line"
        >
          {list.problems.map((item) => (
            <li key={item.path}>
              <button
                type="button"
                onClick={() => onPick(item.path)}
                // 始められないものは理由を出して選べなくする
                disabled={!item.startable || disabled}
                aria-pressed={picked === item.path}
                aria-describedby={item.reason ? `reason-${item.path}` : undefined}
                className={clsx(
                  'flex w-full items-start gap-2 px-3 py-1.5 text-left text-sm hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-70',
                  picked === item.path && 'bg-accent-soft',
                )}
              >
                <ClipboardList size={14} className="mt-0.5 shrink-0 text-accent" aria-hidden />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium">{item.name}</span>
                  <span className="block truncate font-mono text-xs text-ink-3" title={item.path}>
                    {short(item.path)}
                  </span>
                  {item.reason && (
                    <span id={`reason-${item.path}`} className="block text-xs text-warning-text">
                      {item.reason}
                    </span>
                  )}
                  {item.project?.dataset && (
                    <span className="block text-xs text-ink-2">学習のプロジェクトあり</span>
                  )}
                </span>
                <span className="shrink-0 text-xs text-ink-3">
                  {item.updated_at?.slice(0, 16).replace('T', ' ')}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

/**
 * ファイルかディレクトリを選び, 読み込みを確かめて登録する.
 * problem では問題の設定 (ML-Pathfinder の保存場所の一覧か, problem.yaml か
 * それが入ったディレクトリ) を選び, 決めた状態で始める
 */
export function AddSourceDialog({
  onClose,
  onAdded,
  mode = 'data',
}: {
  onClose: () => void
  /**
   * 登録したデータと, 開くタブ (クラスタリングの問題の設定から始めた群分けなど). 返す Promise が
   * 解けるまで登録のボタンを読み込み中のままにする
   */
  onAdded: (source: Source, tab?: ProblemStarted['tab'] | 'recipe' | 'export') => Promise<void>
  mode?: 'data' | 'problem'
}) {
  const api = useApi()
  const fromProblem = mode === 'problem'
  const [dir, setDir] = useState('~')
  // 「移動」で打った場所を調べている間 (まだ前のフォルダの一覧が出ている)
  const [moving, setMoving] = useState(false)
  // 開いたときはパスの欄に focus を置く (打って移るのが最初の操作のため)
  const pathRef = useRef<HTMLInputElement>(null)
  const [typed, setTyped] = useState('')
  const [picked, setPicked] = useState<string | null>(null)
  const [loader, setLoader] = useState<string>('')
  // Finder のダイアログ (使えるかは起動の間は変わらないので 1 度だけ聞く. 聞けなければ出さない).
  // データはファイルでもフォルダでもよく, 問題の設定も problem.yaml かそれが入ったフォルダなので両方を出す
  const finder = useQuery({ queryKey: ['finder'], queryFn: api.finder, staleTime: Infinity })
  const choose = useMutation({ mutationFn: (kind: FinderKind) => api.chooseInFinder(kind) })
  const stopFinder = useMutation({ mutationFn: () => api.stopFinder() })
  const finderKinds: FinderKind[] = ['file', 'folder']
  // Finder のダイアログを待っている間は, 一覧などからも選べない (後から返った場所で選び直さないため)
  const waiting = choose.isPending
  // 待っている間にダイアログを閉じたら, Finder のダイアログも閉じる (外した後は結果を使わない)
  const waitingNow = useRef(false)
  useLayoutEffect(() => {
    waitingNow.current = waiting
  }, [waiting])
  useEffect(
    () => () => {
      if (waitingNow.current) void api.stopFinder().catch(() => undefined)
    },
    [api],
  )
  // 開けないディレクトリ (権限が無いなど) の後も, 前の一覧と「上へ」を使えるように
  const listing = useQuery({
    queryKey: ['browse', dir],
    queryFn: () => api.browse(dir),
    placeholderData: keepPreviousData,
  })
  const candidates = useQuery({
    queryKey: ['detect', picked],
    queryFn: () => api.detect(picked!),
    enabled: picked !== null && !fromProblem,
  })
  // 登録する前の確認 (読めない理由, 使わないもの, 時間の目安). 選び直すたびに今のファイルを見る
  const check = useQuery({
    queryKey: ['check', picked],
    queryFn: () => api.check(picked!),
    enabled: picked !== null && !fromProblem,
    staleTime: 0,
    gcTime: 0,
    retry: false,
  })
  // 読めない場所 (データが 0 行の CSV など, 読み込みの候補があっても) は登録できない
  const blocked = check.data?.readable === false
  // ファイルの組の役割はデータを登録せず, ダイアログを閉じて書き出しの画面へ移る
  const start = useStartFromProblem({ onAdded, onLeave: onClose })
  // 「読み方を決める」で開いている読み方の案と, 開いた理由 (登録のエラーの文. 案で開いたときは null)
  const [shaping, setShaping] = useState<{ shape: Shape; reason: string | null } | null>(null)
  const add = useMutation({
    mutationFn: async (): Promise<
      { source: Source } | { shaping: NonNullable<typeof shaping> }
    > => {
      const path = picked!
      const create = async () => ({
        source: await api.createSource({ path, loader: loader || undefined }),
      })
      // csv で読むときだけ, 表として読めない形の CSV か (気象庁の CSV など) を先に調べる
      if ((loader || candidates.data?.[0]?.loader) !== 'csv') return create()
      const shape = (await api.shape(path).catch(() => null))?.shape ?? null
      if (shape?.needed) return { shaping: { shape, reason: null } }
      try {
        return await create()
      } catch (error) {
        // 案は要らないはずの CSV でも, 読めなければ読み方を決められるようにする
        if (shape && error instanceof ApiError && error.status === 422)
          return { shaping: { shape, reason: error.message } }
        throw error
      }
    },
    onSuccess: (result) => {
      if ('shaping' in result) {
        setShaping(result.shaping)
        return
      }
      return onAdded(result.source)
    },
  })
  // 「読み方を決める」で選んだ読み方で登録する (エラーはそのダイアログの中に出す)
  const addShaped = useMutation({
    mutationFn: (options: Record<string, unknown>) =>
      api.createSource({ path: picked!, loader: 'csv', options }),
    onSuccess: (source) => onAdded(source),
  })

  // 選んだ場所 (ディレクトリも画像や文のまとまりとして選べる)
  const pick = (path: string) => {
    setPicked(path)
    setLoader('')
    add.reset()
    start.reset()
  }
  // 1 つ上 (開けなかったフォルダでは一覧が無いので, 移ろうとしたパスの 1 つ上)
  const parent = listing.error ? parentPath(dir) : listing.data?.parent
  const best = candidates.data?.[0]
  // 読めるのに登録の候補が無い場所 (書き出したデータセットなど. load_items で読むもの) は,
  // 登録のボタンが出ないので, どこで開くかを伝える
  const elsewhere = !fromProblem && check.data?.readable === true && candidates.data?.length === 0
  // 読み方を決める間は, ファイルを選ぶダイアログの代わりに出す (「やめる」で戻る)
  if (shaping && picked)
    return (
      <ShapeDialog
        fileName={picked.split('/').pop() || picked}
        shape={shaping.shape}
        current={null}
        fromPart={null}
        changing={false}
        reason={shaping.reason}
        busy={addShaped.isPending}
        error={addShaped.error}
        onClose={() => {
          setShaping(null)
          addShaped.reset()
        }}
        onSubmit={(options) => addShaped.mutate(options)}
      />
    )
  return (
    <Dialog
      title={fromProblem ? '問題から始める' : 'データを登録'}
      onClose={onClose}
      // 登録か始める途中は閉じない (結果を見せるため)
      busy={add.isPending || start.isPending}
      initialFocus={pathRef}
    >
      {fromProblem ? (
        <p className="mb-3 text-xs text-ink-2">
          {STAGE_NAMES.problem}の段階で保存した問題を一覧から選ぶか、problem.yaml
          (か、それが入ったフォルダ)
          をファイルから選びます。入れたデータを登録し、目的変数、タスク、分割、
          使わない列を決めた状態で始めます。
          ここで変えた選び方は、開いたデータの「問題」のカードから問題の設定に反映できます。
          正解が画像の領域か点群の問題は、ファイルの組の書き出しを問題の値で埋めて開きます。
          ランキングの問題は入れた反応の表を登録し、
          分析と学習のプロジェクトへの書き出しの画面を開きます。
        </p>
      ) : (
        <p className="mb-3 text-xs text-ink-2">
          分析するファイル (csv、json、parquet、xlsx、画像、文、点群など) か、
          画像や文のファイルを集めたフォルダを選びます。多視点の撮影 (transforms.json がある)
          と、ロボットの実演の記録 (LeRobot の形で、meta/info.json がある)
          のフォルダも選べます。元のファイルは変えません。
        </p>
      )}
      {fromProblem && <StoredProblems picked={picked} onPick={pick} disabled={waiting} />}
      {fromProblem && <h3 className="mb-1 text-xs font-semibold text-ink-2">ファイルから選ぶ</h3>}
      <form
        className="mb-3 flex gap-2"
        onSubmit={(event) => {
          event.preventDefault()
          // ディレクトリなら開き, ファイルならそれを選ぶ
          const value = typed.trim()
          // 前に打った場所を調べている間と Finder のダイアログを待っている間は, Enter でも受け付けない
          if (!value || moving || waiting) return
          // 打った場所を調べている間は, 前のフォルダを選べないようにする
          setMoving(true)
          api
            .browse(value)
            .then(
              () => setDir(value),
              () => pick(value),
            )
            .finally(() => setMoving(false))
        }}
      >
        <label className="sr-only" htmlFor="browse-path">
          フォルダのパス
        </label>
        <input
          id="browse-path"
          ref={pathRef}
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
          placeholder={listing.data?.path ?? '~/data'}
          className="h-8 flex-1 rounded-lg border border-line bg-surface px-2 font-mono text-sm"
        />
        <Button type="submit" disabled={moving || waiting}>
          移動
        </Button>
      </form>
      {finder.data?.available && (
        <FinderButtons
          kinds={finderKinds}
          waiting={waiting}
          error={choose.error ?? stopFinder.error}
          onChoose={(kind) =>
            // 結果は呼び出しの callback で使う (ダイアログを外した後は呼ばれない)
            choose.mutate(kind, {
              onSuccess: (result) => {
                // 選び終えたので, この後に閉じても Finder を止めに行かない
                waitingNow.current = false
                // 一覧で選んだのと同じに扱う (選ばずに閉じたら今の選びのまま)
                if (result.path) pick(result.path)
              },
            })
          }
          onStop={() => stopFinder.mutate()}
        />
      )}
      <div className="mb-2 flex items-center gap-2 text-xs text-ink-3 [&>button]:shrink-0 [&>button]:whitespace-nowrap">
        <Button
          variant="ghost"
          icon={ArrowUp}
          disabled={!parent}
          onClick={() => parent && setDir(parent)}
        >
          上へ
        </Button>
        <Button variant="ghost" icon={Home} onClick={() => setDir('~')}>
          ホーム
        </Button>
        <span className="min-w-0 flex-1 truncate font-mono">{listing.data?.path}</span>
        {/* 移った先の一覧が届くまでは前のフォルダの一覧なので選べない (前のフォルダを選ばないため) */}
        {listing.data && (
          <Button
            variant="ghost"
            className="ml-auto"
            disabled={listing.isPlaceholderData || moving || waiting}
            onClick={() => pick(listing.data.path)}
          >
            このフォルダを選ぶ
          </Button>
        )}
      </div>
      {listing.isPending && <Spinner />}
      {listing.error && <ErrorBox error={listing.error} />}
      <ul
        aria-label="フォルダの中身"
        className="mb-4 max-h-64 relative overflow-auto rounded-lg border border-line"
      >
        {listing.data?.entries.map((entry) => (
          <li key={entry.path} className="flex items-center">
            <button
              type="button"
              disabled={waiting}
              onClick={() => pick(entry.path)}
              onDoubleClick={() => entry.is_dir && setDir(entry.path)}
              className={clsx(
                'flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50',
                picked === entry.path && 'bg-accent-soft',
              )}
            >
              {entry.is_dir ? (
                <Folder size={14} className="text-accent" aria-hidden />
              ) : (
                <File size={14} className="text-ink-3" aria-hidden />
              )}
              <span className="flex-1 truncate font-mono">{entry.name}</span>
              {!entry.is_dir && (
                <span className="text-xs text-ink-3">{formatBytes(entry.size)}</span>
              )}
            </button>
            {entry.is_dir && (
              <Button
                variant="ghost"
                className="mr-1 shrink-0"
                aria-label={`${entry.name} を開く`}
                onClick={() => setDir(entry.path)}
              >
                開く
              </Button>
            )}
          </li>
        ))}
        {listing.data?.truncated && (
          <li className="px-3 py-2 text-xs text-ink-3">
            多いので先頭の 1000 件だけを出しています。
          </li>
        )}
        {listing.data?.entries.length === 0 && (
          <li className="px-3 py-2 text-sm text-ink-3">空のフォルダです。</li>
        )}
      </ul>
      {picked && (
        <section aria-label="選んだ場所" className="rounded-lg border border-line p-3">
          <div className="mb-2 truncate font-mono text-sm">{picked}</div>
          {fromProblem && (
            <div className="flex justify-end">
              <Button
                variant="primary"
                disabled={start.isPending || waiting}
                onClick={() => start.mutate(picked)}
              >
                {start.isPending ? '読み込み中…' : 'この問題から始める'}
              </Button>
            </div>
          )}
          {start.error && <ErrorBox error={start.error} />}
          {!fromProblem && candidates.isPending && <Spinner label="形式を調べています" />}
          {/* 大きなフォルダの確認は数秒から数十秒かかるので, 止まって見えないように出す */}
          {!fromProblem && !candidates.isPending && check.isPending && (
            <Spinner label="選んだデータを確認しています。数秒かかることがあります。" />
          )}
          {!fromProblem && candidates.error && <ErrorBox error={candidates.error} />}
          {!fromProblem && check.error && <ErrorBox error={check.error} />}
          {!fromProblem && check.data && (
            <div className="mb-2 space-y-1 text-sm">
              {checkMessages(check.data).map((message) => (
                <p
                  key={message.text}
                  className={clsx(
                    'flex items-start gap-1.5',
                    message.tone === 'error' && 'text-critical-text',
                    message.tone === 'warning' && 'text-warning-text',
                    message.tone === 'info' && 'text-ink-2',
                  )}
                >
                  {message.tone === 'error' ? (
                    <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                  ) : message.tone === 'warning' ? (
                    <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                  ) : (
                    <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
                  )}
                  {message.text}
                </p>
              ))}
            </div>
          )}

          {elsewhere && (
            <p className="mb-2 flex items-start gap-1.5 text-sm text-ink-2">
              <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
              このフォルダは書き出したデータセット (dataset.yaml のあるフォルダ)
              なので、ここでは登録できません。ML-Fathom
              で書き出したものは、「データセット」の画面で開いてください。ほかで書き出したものは、書き出す前の元のフォルダを選んでください。
            </p>
          )}
          {!fromProblem && best && !blocked && (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <label htmlFor="loader">読み込み</label>
              <select
                id="loader"
                value={loader || best.loader}
                onChange={(event) => setLoader(event.target.value)}
                className="h-8 rounded-lg border border-line bg-surface px-2"
              >
                {candidates.data!.map((item) => (
                  <option key={item.loader} value={item.loader}>
                    {loaderName(item.loader)} ({kindName(item.kind)}、確率{' '}
                    {Math.round(item.score * 100)}%)
                  </option>
                ))}
              </select>
              <Button
                variant="primary"
                className="ml-auto"
                disabled={add.isPending || check.isPending || waiting}
                onClick={() => add.mutate()}
              >
                {add.isPending ? '読み込み中…' : '登録'}
              </Button>
            </div>
          )}
          {add.error && <ErrorBox error={add.error} />}
        </section>
      )}
    </Dialog>
  )
}

/** パスの 1 つ上 (ルートと, 上の無い相対の名前は null) */
function parentPath(path: string): string | null {
  const trimmed = path.replace(/\/+$/, '')
  const index = trimmed.lastIndexOf('/')
  if (index < 0) return null
  return index === 0 ? (trimmed.length > 1 ? '/' : null) : trimmed.slice(0, index)
}
