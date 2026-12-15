import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { Check, ClipboardList } from 'lucide-react'
import { useEffect, useId, useState } from 'react'
import { Link } from 'react-router'

import { ApiError, useApi } from '../../api/client'
import type { GroupProblem, ProblemChoice, ProblemFinding, Profile, Recipe } from '../../api/types'
import { Button, Card, ErrorBox, Spinner } from '../../components/common'
import { autoLag, removeDrop } from '../../lib/decisions'
import { useStage } from '../../lib/stage'
import { useShortPath } from '../../lib/useShortPath'

/** 食い違いの重大度の名前と色 */
const LEVELS: Record<ProblemFinding['level'], { label: string; className: string }> = {
  error: { label: 'エラー', className: 'text-critical-text' },
  warning: { label: '注意', className: 'text-warning-text' },
  info: { label: '通知', className: 'text-ink-2' },
}

/** 選ぶ問いの選択肢の名前 */
const OPTIONS = {
  known: '予測の時点で分かる列にする',
  drop: 'レシピで削除する',
  use: 'レシピで使う',
  unknown: '予測の時点で分からない列にする',
} as const

/** 反映するときに送る答え (use はその場で編集中のレシピを変えるので送らない) */
type Picked = Exclude<ProblemChoice['options'][number], 'use'>

/**
 * 問題の設定から始めたデータで, 編集中のレシピと問題の設定の食い違いを出し,
 * 選んだ答えとともに問題の設定に反映する
 */
export function ProblemCard({
  sourceId,
  notes = [],
  recipe,
  latest,
  profile,
  paused = false,
  onRecipe,
  onWritten,
}: {
  sourceId: string
  /** 始めたときの ML-Quest の通知 (作るものの落とす列と欠損, 画像の大きさなど) */
  notes?: string[]
  /** 編集中のレシピ (打つたびに試さないよう, 少し待ったもの) */
  recipe: Recipe | null
  /** 待つ前の最新の編集中のレシピ (反映するのはこれ) */
  latest: Recipe | null
  /** 分析の結果 (「レシピで使う」で戻した列を, 列の型から作る手順に通し直すため) */
  profile?: Profile
  /** 問題の設定の役割を読み直している間は確かめない (読み直した後に確かめ直す) */
  paused?: boolean
  /** 編集中のレシピを置き換える (分かる列の削除を外す「レシピで使う」で使う) */
  onRecipe: (recipe: Recipe) => void
  onWritten: (recipe: Recipe) => void
}) {
  const short = useShortPath()
  const api = useApi()
  const queryClient = useQueryClient()
  const { onProgressChange } = useStage()
  const idBase = useId()
  const [picked, setPicked] = useState<Record<string, Picked>>({})
  // 編集のたびにカードが消えないように, 確かめ直す間は前の結果を出す
  const check = useQuery({
    queryKey: ['problem-check', sourceId, JSON.stringify(recipe)],
    queryFn: () => api.checkProblem(sourceId, recipe!),
    // 役割の読み直しと同時に確かめないよう, 画面に戻ったときは確かめ直さず,
    // 読み直しが済んで止めを外したときに確かめ直す (古くなった結果は外すと読み直す)
    enabled: recipe !== null && !paused,
    placeholderData: keepPreviousData,
    retry: false,
    refetchOnWindowFocus: false,
  })
  const data = check.data
  const choices = data?.choices ?? []
  // 問題の設定で読み方が変わったと分かったら, データの画面の上で読み直してもらう
  const rereadNeeded = data?.conflicts.some((item) => item.id === 'data.reading') ?? false
  useEffect(() => {
    if (rereadNeeded)
      void queryClient.invalidateQueries({ queryKey: ['problem-reading', sourceId] })
  }, [rereadNeeded, queryClient, sourceId])
  const write = useMutation({
    mutationFn: () =>
      api.writeProblem(
        sourceId,
        latest!,
        // 今の選ぶ問いの答えだけ (前に出て消えた問いの答えは送らない)
        Object.fromEntries(
          choices.filter((c) => picked[c.column]).map((c) => [c.column, picked[c.column]!]),
        ),
        data?.version,
      ),
    onSuccess: (result) => {
      setPicked({})
      queryClient.setQueryData(['recipe', sourceId], result.recipe)
      void queryClient.invalidateQueries({ queryKey: ['problem-check', sourceId] })
      // 反映で問題の相手をまとめる列が替わるので, 前後の様子 (problem_group) も読み直す
      void queryClient.invalidateQueries({ queryKey: ['preview', sourceId] })
      onWritten(result.recipe)
      // 答えで後ろの段階が要らないかも替わるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
    },
    // 他で変わった (409) ら確かめ直す (古い目印のまま押し続けないように)
    onError: (error) => {
      if (error instanceof ApiError && error.status === 409) {
        void queryClient.invalidateQueries({ queryKey: ['problem-check', sourceId] })
      }
    },
  })
  const errors = data?.conflicts.filter((item) => item.level === 'error') ?? []
  const unanswered = choices.filter((choice) => !picked[choice.column])
  // 反映する差があるか (問題の設定が変わるか, 選ぶ問いがある). エラーの食い違いがあれば, 直すと反映できると伝える.
  // differs を返さない古い backend では, 今までどおり出す
  const reflectable =
    (data?.differs ?? true) ||
    (data?.changes.length ?? 0) > 0 ||
    choices.length > 0 ||
    errors.length > 0
  // 確認が最新の編集に追いついていない間は反映さない
  const settling =
    check.isPlaceholderData || check.isFetching || JSON.stringify(latest) !== JSON.stringify(recipe)
  const blocked =
    paused || !data || settling || errors.length > 0 || unanswered.length > 0 || write.isPending
  // 反映した後に編集したら, 反映しましたの表示を消す
  // (タスクは保存した後に推定で埋まることがあるので比べない)
  const withoutTask = (value: Recipe | null | undefined) =>
    JSON.stringify(value ? { ...value, task: null } : null)
  const written =
    write.data && withoutTask(latest) === withoutTask(write.data.recipe) ? write.data : null
  return (
    <Card
      title={
        <span className="flex min-w-0 items-center gap-1.5">
          <ClipboardList className="size-4 shrink-0 text-accent" aria-hidden />
          問題{data?.name ? `: ${data.name}` : ''}
          {/* 読み直していることは見出しの横に 1 行で出す (カードの中に行を足すか見出しが折り返すと,
              下の欄が動くため). 読み上げられるよう, 枠は常に置いて中身だけを替える */}
          <span
            aria-live="polite"
            className="ml-2 min-w-0 truncate text-xs font-normal text-ink-3 empty:hidden"
          >
            {paused ? '読み直しています' : ''}
          </span>
        </span>
      }
      name="問題"
      tone="highlight"
    >
      <p className="mb-3 text-xs text-ink-3">
        問題の設定の段階で決めた状態から始めたデータです。ここで変えた選び方を、
        問題と比べて反映できます。列の使い方は自動では変えません。
      </p>
      {/* 問題の設定を読み直す間は, 前の内容を薄くして出したまま操作を止める (確認は呼ばない).
          隠すと下の欄が上に詰まり, 読み終わったときに下の欄が押し戻されて, 押そうとした所が動くため */}
      <div inert={paused} className={clsx(paused && 'opacity-50')}>
        {notes.length > 0 && (
          <section aria-label="始めたときの通知" className="mb-3">
            <h3 className="text-xs font-semibold text-ink-2">始めたときの通知</h3>
            <ul className="mt-1 list-disc pl-5 text-xs text-ink-2">
              {notes.map((text) => (
                <li key={text}>{text}</li>
              ))}
            </ul>
          </section>
        )}
        {check.isPending && check.fetchStatus !== 'idle' && <Spinner label="問題と比べています" />}
        {check.error && <ErrorBox error={check.error} />}
        {data && (
          <div className="space-y-3 text-sm">
            {data.changes.length > 0 && (
              <section aria-label="反映すると変わる点">
                <h3 className="text-xs font-semibold text-ink-2">反映すると変わる点</h3>
                <ul className="mt-1 list-disc pl-5 text-xs">
                  {data.changes.map((text) => (
                    <li key={text}>{text}</li>
                  ))}
                </ul>
              </section>
            )}
            {data.conflicts.length > 0 && (
              <section aria-label="問題との食い違い">
                <h3 className="text-xs font-semibold text-ink-2">問題との食い違い</h3>
                <ul className="mt-1 space-y-1 text-xs">
                  {data.conflicts.map((item) => (
                    <li key={item.message}>
                      <span className={clsx('mr-1 font-semibold', LEVELS[item.level].className)}>
                        {LEVELS[item.level].label}
                      </span>
                      {item.message}
                    </li>
                  ))}
                </ul>
              </section>
            )}
            {choices.map((choice, index) => (
              <div key={choice.column} className="rounded-lg border border-line p-3">
                <p id={`${idBase}-${index}`} className="text-xs text-ink-2">
                  {choice.message}
                </p>
                <div
                  className="mt-2 flex flex-wrap gap-2"
                  role="group"
                  aria-labelledby={`${idBase}-${index}`}
                >
                  {choice.options.map((option) => (
                    <Button
                      key={option}
                      // 選んだ答えは色でなく目印 (緑のボタンは 1 画面に 1 つ)
                      icon={picked[choice.column] === option ? Check : undefined}
                      aria-pressed={picked[choice.column] === option}
                      onClick={() => {
                        // レシピで使うは, その場で削除を外す (学習に使う列が変わるので, 確認し直した
                        // 結果を見てから反映する)
                        if (option === 'use') {
                          if (latest) {
                            onRecipe(
                              removeDrop(
                                latest,
                                choice.column,
                                profile?.columns[choice.column],
                                profile?.findings,
                                profile ? autoLag(profile, latest) : null,
                              ),
                            )
                          }
                          return
                        }
                        setPicked({ ...picked, [choice.column]: option })
                      }}
                    >
                      {OPTIONS[option]}
                    </Button>
                  ))}
                </div>
              </div>
            ))}
            {data.changes.length === 0 && data.conflicts.length === 0 && choices.length === 0 && (
              <p className="text-xs text-good-text">問題との食い違いはありません。</p>
            )}
            {/* 反映する差が無ければボタンを出さない (食い違いが無いのに押すものがあるように見えるため).
                編集の後に確かめ直す間と反映している間は, 前の結果で消さずに押せないまま出す
                (ボタンが消えてまた出ると, 押そうとした所が動くため) */}
            {(reflectable || settling || write.isPending) && (
              <div className="flex flex-wrap items-center gap-2">
                <Button disabled={blocked} onClick={() => write.mutate()}>
                  {write.isPending ? '反映しています…' : '問題の設定に反映する'}
                </Button>
                <span role="status" className="text-xs text-ink-3">
                  {errors.length > 0
                    ? 'エラーの食い違いを直すと反映できます。'
                    : unanswered.length > 0
                      ? `${unanswered.map((choice) => choice.column).join('、')} の扱いを選んでください。`
                      : ''}
                </span>
              </div>
            )}
            <p className="truncate font-mono text-xs text-ink-3" title={data.path}>
              {short(data.path)}
            </p>
          </div>
        )}
        {write.error && <ErrorBox error={write.error} />}
        <div role="status" className="mt-3 text-xs text-good-text empty:hidden">
          {written && (
            <>
              反映しました (レシピもここに保存しました)。
              {written.changes.length > 0 && (
                <ul className="mt-1 list-disc pl-5">
                  {written.changes.map((text) => (
                    <li key={text}>{text}</li>
                  ))}
                </ul>
              )}
            </>
          )}
        </div>
      </div>
    </Card>
  )
}

/**
 * クラスタリングで学習する問題の設定から始めたデータの「問題の設定」のカード.
 * まとめるはレシピを持たないので, 確認と反映をせず, 理由を案内として出して
 * 群分けのタブ (プロジェクトへ書き出す所) へ導く
 */
export function GroupProblemNote({ problem }: { problem: GroupProblem }) {
  const short = useShortPath()
  return (
    <Card
      title={
        <span className="flex items-center gap-1.5">
          <ClipboardList className="size-4 text-accent" aria-hidden />
          問題{problem.name ? `: ${problem.name}` : ''}
        </span>
      }
      name="問題"
      tone="highlight"
    >
      <div className="space-y-3 text-sm">
        <p className="text-ink-2">
          クラスタリングの問題から始めたデータにはレシピがありません。
          学習のプロジェクトは表をファイル 1 つのまま読み、分割も学習のプロジェクトが行うため、
          ここでの前処理は問題の設定に反映さず、学習のプロジェクトへも書き出しません。
        </p>
        <p>
          <Link to="?tab=groups" replace className="text-accent-text underline">
            グループ分けのタブへ移る
          </Link>
          <span className="ml-1 text-xs text-ink-3">
            (答えた列でグループを見て、表をそのまま学習のプロジェクトへ書き出します)
          </span>
        </p>
        <p className="truncate font-mono text-xs text-ink-3" title={problem.path}>
          {short(problem.path)}
        </p>
      </div>
    </Card>
  )
}
