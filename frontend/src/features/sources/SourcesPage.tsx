import { type QueryClient, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, ClipboardList, FolderSearch, Plus, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router'

import { useApi } from '../../api/client'
import type { ProblemStarted, Source } from '../../api/types'
import { clearDraft } from '../../lib/drafts'
import { Button, Card, EmptyState, ErrorBox, PageHeader, Spinner } from '../../components/common'
import { KIND_LABELS } from '../../lib/format'
import {
  belongsToProject,
  hasUnknownPart,
  problemIdOf,
  isStageKey,
  STAGE_NAMES,
  useStage,
} from '../../lib/stage'
import { AddSourceDialog } from './AddSourceDialog'
import { UnknownPartCard } from './UnknownPart'
import { useOpenAdded } from './useOpenAdded'
import { useStartFromProblem } from './useStartFromProblem'
import { useShortPath } from '../../lib/useShortPath'

/** 始めるボタンの文 (進捗の API の next.label と同じ) */
const START_LABEL = 'この問題から始める'

/** 開いたときに自動で始めた問題の識別子 (部品ごとの client に持つ. 一度だけ始めるため) */
const autoStarted = new WeakMap<QueryClient, Set<string>>()

/** 部品ごとの, 自動で始めた問題の識別子の集合 */
function autoStartedOf(queryClient: QueryClient): Set<string> {
  let started = autoStarted.get(queryClient)
  if (!started) {
    started = new Set()
    autoStarted.set(queryClient, started)
  }
  return started
}

/**
 * ML-Studio で選んだ問題の欄. 名前と「この問題から始める」を出す.
 * 始められなければ理由を, 保存場所に無ければ無いと出す. 問題のデータをまだ登録していなければ,
 * 開いたときに一度だけ自動で始める (失敗したら理由を出し, ボタンで始め直せる)
 */
function ProjectProblem({
  project,
  hasData,
  missingIds,
  onAdded,
  onStartingChange,
}: {
  project: string
  /** この問題から始めたデータがあるか (一覧を読み終えるまでと, 読めないときは undefined) */
  hasData: boolean | undefined
  /**
   * この問題から始めたデータが全てファイルの無い物なら, その ID の並び (問題の設定でデータを
   * 入れ直した後. 他は null)
   */
  missingIds: string[] | null
  onAdded: (source: Source, tab?: ProblemStarted['tab'] | 'recipe' | 'export') => Promise<void>
  /** 始めている間かが変わったときに呼ぶ (一覧の空の案内を隠すため) */
  onStartingChange: (starting: boolean) => void
}) {
  const short = useShortPath()
  const api = useApi()
  const queryClient = useQueryClient()
  const problems = useQuery({ queryKey: ['problems'], queryFn: api.problems })
  const start = useStartFromProblem({ onAdded })
  const { onStageChange } = useStage()
  // 前提が足りないかは進みの API の blocked と同じ (読めなければ出さない)
  const progress = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.progress(project),
    retry: false,
  })
  const blocked = progress.data?.state === 'blocked' ? progress.data : null
  // 戻り先は API の back (段階の鍵でなければボタンを出さない)
  const back = blocked && isStageKey(blocked.back) ? blocked.back : null
  const item = problems.data?.problems.find((entry) => problemIdOf(entry.path) === project)
  // 自動で始めるのは, 始められる問題で, この問題のデータが無く, 進捗の次にすることが
  // 「この問題から始める」のとき (進捗を読めないときは, データが無ければ始める). ファイルの組,
  // skip, done の問題を開くたびに始め直さないため. 部品ごとに一度だけで, 開いたときにデータが
  // 無かった場合だけ (データがあると分かった後と, ボタンで始めた後は, 登録を外しても始めない)
  const nextIsStart = progress.isError || progress.data?.next?.label === START_LABEL
  const auto = item?.startable === true && hasData === false && !progress.isPending && nextIsStart
  const startPath = item?.path
  const { mutate } = start
  useEffect(() => {
    if (hasData === true) autoStartedOf(queryClient).add(project)
  }, [hasData, project, queryClient])
  useEffect(() => {
    if (!auto || startPath === undefined) return
    const started = autoStartedOf(queryClient)
    if (started.has(project)) return
    started.add(project)
    mutate(startPath)
  }, [auto, startPath, project, queryClient, mutate])
  // 問題の設定でデータを入れ直した (始めたデータのファイルが全て無く, 進捗の次にすることが
  // 「この問題から始める」) ときは, 新しいデータで一度だけ自動で始め直す. 鍵に無い物の ID を
  // 含め, 始め直した後に新しい物の登録を外しても, 同じ入れ直しでは始め直さない
  const replaced = missingIds !== null && progress.data?.next?.label === START_LABEL
  const replacedKey = missingIds === null ? null : `${project}\u0000${missingIds.join(',')}`
  useEffect(() => {
    if (!replaced || replacedKey === null || item?.startable !== true || startPath === undefined)
      return
    const started = autoStartedOf(queryClient)
    if (started.has(replacedKey)) return
    started.add(replacedKey)
    mutate(startPath)
  }, [replaced, replacedKey, item?.startable, startPath, queryClient, mutate])
  useEffect(() => {
    onStartingChange(start.isPending)
    return () => onStartingChange(false)
  }, [start.isPending, onStartingChange])
  // ほかに押すデータが無いときだけ, 始めるボタンを主なボタンにする (前のデータの物だけなら主に)
  const primary = hasData !== true || replaced
  return (
    <Card title="選んだ問題" className="mb-4">
      {problems.isPending && <Spinner />}
      {problems.error && <ErrorBox error={problems.error} live={false} />}
      {problems.data?.error && <p className="text-sm text-critical-text">{problems.data.error}</p>}
      {problems.data && !problems.data.error && !item && (
        <p className="text-sm text-critical-text">
          問題 <span className="font-mono">{project}</span> は保存場所 (
          <span className="font-mono">{problems.data.root}</span>) にありません.
        </p>
      )}
      {item && (
        <div className="flex flex-wrap items-center gap-3">
          <ClipboardList size={16} className="shrink-0 text-accent" aria-hidden />
          <div className="min-w-0 flex-1">
            <div className="truncate font-semibold">{item.name}</div>
            <div className="truncate font-mono text-xs text-ink-3" title={item.path}>
              {short(item.path)}
            </div>
            {item.reason && !blocked && <p className="text-sm text-warning-text">{item.reason}</p>}
          </div>
          {item.startable && (
            <Button
              variant={primary ? 'primary' : 'secondary'}
              disabled={start.isPending}
              onClick={() => {
                autoStartedOf(queryClient).add(project)
                start.mutate(item.path)
              }}
            >
              {start.isPending ? '読み込み中…' : START_LABEL}
            </Button>
          )}
        </div>
      )}
      {blocked && (
        <div className="mt-3">
          <p className="text-sm text-warning-text">{blocked.summary}</p>
          {onStageChange && back && (
            <div className="mt-2">
              <Button variant="primary" onClick={() => onStageChange(back)}>
                {STAGE_NAMES[back]}の段階へ
              </Button>
            </div>
          )}
        </div>
      )}
      {replaced && !start.isPending && !start.isSuccess && (
        <p className="mt-3 text-sm text-warning-text">
          問題の設定でデータを入れ直しました。「{START_LABEL}
          」で新しいデータから始め直してください。
        </p>
      )}
      <p role="status" className="mt-3 text-sm text-ink-2 empty:hidden">
        {start.isPending && '問題に入れたデータを読み込み, 分析を始めています…'}
      </p>
      {start.error && (
        <div className="mt-3">
          <ErrorBox error={start.error} />
          <p className="mt-2 text-sm text-ink-2">
            原因を直してから「この問題から始める」を押すと, もう一度始めます.
          </p>
        </div>
      )}
    </Card>
  )
}

/** 登録したデータの一覧 */
export function SourcesPage() {
  const short = useShortPath()
  const api = useApi()
  const sources = useQuery({ queryKey: ['sources'], queryFn: api.listSources })
  const [adding, setAdding] = useState<'data' | 'problem' | null>(null)
  // 選んだ問題から始めている間 (空の一覧の案内を出さない)
  const [starting, setStarting] = useState(false)
  const queryClient = useQueryClient()
  const { project, part, onProgressChange } = useStage()
  // ML-Studio で問題の設定を選んでいれば, そこから始めたデータに絞る (外すと全てを出す). 外したのは
  // そのときの問題の設定だけ (ML-Studio で選び直したら, また絞るため)
  const [allFor, setAllFor] = useState<string | null>(null)
  const showAll = project !== null && allFor === project
  const filtered = project !== null && !showAll
  const shown = filtered
    ? sources.data?.filter((source) => belongsToProject(source, project, part))
    : sources.data
  // 登録したら一覧を読み直してから, そのデータの画面へ (読み直す間はダイアログを開いたままにし,
  // 登録のボタンを読み込み中のままにする)
  const added = useOpenAdded(() => setAdding(null))
  // 途中で失敗しても登録できた分を一覧に出すため, 成否によらず読み直す
  const samples = useMutation({
    mutationFn: api.addSamples,
    onSettled: () => queryClient.invalidateQueries({ queryKey: ['sources'] }),
  })
  const remove = useMutation({
    mutationFn: api.deleteSource,
    onSuccess: (_, id) => {
      // 登録を外したデータの編集中の手順も捨てる
      clearDraft(id)
      samples.reset()
      // 問題から始めたデータは段階の次にすることの行き先なので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      return queryClient.invalidateQueries({ queryKey: ['sources'] })
    },
  })
  // この問題から始めたデータがあるか (一覧を読み終えるまでと, 読めないときは分からない)
  const hasData =
    project !== null && sources.data && !sources.isError
      ? sources.data.some((source) => belongsToProject(source, project, part))
      : undefined
  // この問題から始めたデータが全てファイルの無い物なら, その ID (問題の設定でデータを入れ直した後)
  const linked =
    project !== null && sources.data && !sources.isError
      ? sources.data.filter((source) => belongsToProject(source, project, part))
      : []
  const missingIds =
    linked.length > 0 && linked.every((source) => !source.exists)
      ? linked.map((source) => source.id).sort()
      : null
  // 選んだ問題から段を選ぶ前に始めた, 段の分からないデータ (段を選んでいるときだけ)
  const unknown =
    project !== null && part != null && sources.data && !sources.isError
      ? sources.data.filter((source) => hasUnknownPart(source, project, part))
      : []
  // 主なボタンは 1 つ. ML-Studio で問題を選んでいれば欄の「この問題から始める」で,
  // 見出しのボタンは目立たせない. 単独では「データを登録」
  const headerVariant = project === null ? 'secondary' : 'ghost'
  // 操作を試すための見本 (表, 時系列, 画像, 文, 点群) を保存場所に作って登録
  return (
    <>
      <PageHeader
        title="データの分析"
        subtitle="分析して前処理するデータ. 元のファイルは変えません"
        actions={
          <>
            <Button
              variant="ghost"
              icon={Sparkles}
              disabled={samples.isPending}
              onClick={() => samples.mutate()}
            >
              {samples.isPending ? '見本を作っています…' : '見本のデータを入れる'}
            </Button>
            <Button
              variant={headerVariant}
              icon={ClipboardList}
              onClick={() => setAdding('problem')}
            >
              問題から始める
            </Button>
            <Button
              variant={project === null ? 'primary' : headerVariant}
              icon={Plus}
              onClick={() => setAdding('data')}
            >
              データを登録
            </Button>
          </>
        }
      />
      {project !== null && (
        <ProjectProblem
          project={project}
          hasData={hasData}
          missingIds={missingIds}
          onAdded={added}
          onStartingChange={setStarting}
        />
      )}
      {part != null && unknown.length > 0 && <UnknownPartCard sources={unknown} part={part} />}
      {project !== null && (
        <label className="mb-3 flex items-center gap-2 text-sm text-ink-2">
          <input
            type="checkbox"
            checked={showAll}
            onChange={(event) => setAllFor(event.target.checked ? project : null)}
          />
          全てのデータを出す (選んだ問題から始めていないものも)
        </label>
      )}
      {sources.isPending && <Spinner />}
      {sources.error && <ErrorBox live={false} error={sources.error} />}
      {samples.error && <ErrorBox error={samples.error} />}
      <p role="status" className="mb-3 text-sm text-ink-2 empty:hidden">
        {samples.data &&
          (samples.data.length === 0
            ? '見本は登録済みです'
            : `見本を ${samples.data.length} 件登録しました (保存場所の samples に作りました)`)}
      </p>
      {sources.data?.length === 0 && !starting && (
        <EmptyState icon={FolderSearch} title="まだデータがありません">
          「データを登録」で, 分析したいファイルかフォルダを選んでください.
          まず操作を試すなら「見本のデータを入れる」で, 表, 時系列, 画像, 文,
          点群の見本を登録できます
        </EmptyState>
      )}
      {filtered && !starting && sources.data && sources.data.length > 0 && shown?.length === 0 && (
        <p className="mb-3 text-sm text-ink-3">
          選んだ問題から始めたデータはまだありません. 「この問題から始める」で始めるか,
          「全てのデータを出す」で他のデータを開けます.
        </p>
      )}
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {shown?.map((source) => (
          <Card key={source.id} className="relative">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <Link
                  to={`/sources/${source.id}`}
                  className="block truncate font-semibold text-accent-text hover:underline"
                >
                  {source.name}
                </Link>
                <div className="truncate font-mono text-xs text-ink-3" title={source.path}>
                  {short(source.path)}
                </div>
              </div>
              <span className="shrink-0 rounded-full bg-surface-2 px-2 py-0.5 text-xs">
                {KIND_LABELS[source.kind] ?? source.kind}
              </span>
            </div>
            <div className="mt-3 flex items-center gap-3 text-xs text-ink-3">
              <span>読み込み {source.loader}</span>
              <span>目的変数 {source.target ?? '-'}</span>
              {source.problem && <span>問題から</span>}
              {!source.exists && (
                <span className="flex items-center gap-1 text-critical-text">
                  <AlertTriangle size={12} aria-hidden /> ファイルがありません
                </span>
              )}
              <button
                type="button"
                aria-label={`${source.name} の登録を外す`}
                onClick={() => {
                  if (window.confirm(`${source.name} の登録を外しますか (ファイルは消えません)`)) {
                    remove.mutate(source.id)
                  }
                }}
                className="ml-auto rounded p-1 hover:bg-surface-2"
              >
                <Trash2 size={14} aria-hidden />
              </button>
            </div>
          </Card>
        ))}
      </div>
      {adding && <AddSourceDialog mode={adding} onClose={() => setAdding(null)} onAdded={added} />}
    </>
  )
}
