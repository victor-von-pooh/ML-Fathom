import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { Check, ClipboardList } from 'lucide-react'
import { useEffect, useId, useState } from 'react'

import { ApiError, useApi } from '../../api/client'
import type {
  ProblemChoice,
  ProblemFinding,
  Profile,
  Recipe,
  TargetArrayCard,
  TargetAudio,
  TargetAudioCard,
  TargetSegments,
  TargetSegmentsCard,
  TargetTextCard,
} from '../../api/types'
import { Button, Card, ErrorBox, Spinner } from '../../components/common'
import { PlaceDetails } from '../../components/PlaceDetails'
import { autoLag, removeDrop } from '../../lib/decisions'
import { formatNumber } from '../../lib/format'
import { revisionLabel } from '../../lib/pretrained'
import { projectKey } from '../../lib/progress'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { codeAdvice } from '../../lib/writtenCode'
import {
  AUDIO_STEP,
  DEFAULT_SEGMENT_STEP,
  SEGMENT_STEP,
  audioAlignIssue,
  audioAlignValues,
  frameCount,
  segmentSeconds,
  targetArrayRows,
  targetAudioRows,
  targetSegmentRows,
  targetStepOf,
  targetTextRows,
} from '../../lib/targetSteps'
import { CodeNotice } from './CodeNotice'

/** 食い違いの重大度の名前と色 */
const LEVELS: Record<ProblemFinding['level'], { label: string; className: string }> = {
  error: { label: 'エラー', className: 'text-critical-text' },
  warning: { label: '注意', className: 'text-warning-text' },
  info: { label: '通知', className: 'text-ink-2' },
}

/** 始めたときの通知をたたんだときの文 (今のデータの注意は, 分析の気付きが出す) */
const OUTDATED_TEXT =
  '読み込みの設定を変えたので、始めたときの通知は今のデータと合わないことがあります。' +
  '今の注意は「気付き」を見てください。'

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
  outdated = false,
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
  /** 通知の後に読み込みの設定を変えたか (今のデータと合わないことがあるので, たたんで出す) */
  outdated?: boolean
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
  const api = useApi()
  const queryClient = useQueryClient()
  const stage = useStage()
  const { onProgressChange } = stage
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
  // 前に書き出した学習のコードが, 今の材料に合うか (書き出し先を読めない理由は, 書き出す欄に出る)
  const place = useQuery({
    queryKey: projectKey(sourceId),
    queryFn: () => api.project(sourceId),
    retry: false,
  })
  const data = check.data
  const choices = data?.choices ?? []
  const noteList = (
    <ul className="mt-1 list-disc pl-5 text-xs text-ink-2">
      {notes.map((text) => (
        <li key={text}>{text}</li>
      ))}
    </ul>
  )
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
      // 反映で問題の既定が替わるので, 「調整する」の欄の変えた項目の数の比べる先も読み直す
      void queryClient.invalidateQueries({ queryKey: ['problem_recipe', sourceId] })
      // 反映で, 学習のコードを書き出し直す必要が出るかも変わる
      void queryClient.invalidateQueries({ queryKey: projectKey(sourceId) })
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
  // コードを書き出せないレシピでは, 食い違いの欄に理由が出るので, 書き出し直すようには案内しない
  const refused = data?.conflicts.some((item) => item.id === 'data.code') ?? false
  const advice = latest && !refused ? codeAdvice(place.data?.code, latest, stage) : null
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
        {STAGE_NAMES.problem}の段階で決めた状態から始めたデータです。ここで変えた選び方を、
        問題と比べて反映できます。列の使い方は自動では変えません。
      </p>
      {/* 問題の設定を読み直す間は, 前の内容を薄くして出したまま操作を止める (確認は呼ばない).
          隠すと下の欄が上に詰まり, 読み終わったときに下の欄が押し戻されて, 押そうとした所が動くため */}
      <div inert={paused} className={clsx(paused && 'opacity-50')}>
        {notes.length > 0 && (
          <section aria-label="始めたときの通知" className="mb-3">
            {outdated ? (
              <>
                <p className="mb-1 text-xs text-ink-2">{OUTDATED_TEXT}</p>
                <details className="text-xs text-ink-2">
                  <summary className="cursor-pointer">始めたときの通知</summary>
                  {noteList}
                </details>
              </>
            ) : (
              <>
                <h3 className="text-xs font-semibold text-ink-2">始めたときの通知</h3>
                {noteList}
              </>
            )}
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
            {data.target_text && <TargetTextSection card={data.target_text} />}
            {data.target_audio && recipe && (
              <TargetAudioSection card={data.target_audio} recipe={recipe} />
            )}
            {data.target_array && <TargetArraySection card={data.target_array} />}
            {data.target_segments && recipe && (
              <TargetSegmentsSection card={data.target_segments} recipe={recipe} />
            )}
            <PlaceDetails path={data.path} label="問題の設定の場所" />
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
        <div role="status" className="mt-2 empty:hidden">
          {advice && <CodeNotice advice={advice} />}
        </div>
      </div>
    </Card>
  )
}

/** 項目, 値, 説明の 3 列の表 (正解の文と区間の正解の様子で同じ形) */
function RowsTable({ labelledBy, rows }: { labelledBy: string; rows: [string, string, string][] }) {
  return (
    <table aria-labelledby={labelledBy} className="mt-1 w-full text-xs">
      <thead className="sr-only">
        <tr>
          <th scope="col">項目</th>
          <th scope="col">値</th>
          <th scope="col">説明</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([name, value, note]) => (
          <tr key={name} className="border-t border-line first:border-t-0">
            <th
              scope="row"
              className="py-1 pr-2 text-left font-normal whitespace-nowrap text-ink-3"
            >
              {name}
            </th>
            <td className="pr-2 font-mono [overflow-wrap:anywhere]">{value}</td>
            <td className="text-ink-3 [overflow-wrap:anywhere]">{note}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

/**
 * 正解が時間の区間の問題の, 区間の正解の様子. 学習のプロジェクトに書き出したデータセットが
 * 区間の正解を持てば, 区間の列, クラス, 刻みの秒, 1 件の正解の形を出す. 書き出す前は
 * 編集中のレシピで書き出すもの (問題の設定から来た刻みの秒とそろえる秒) を出す
 */
function TargetSegmentsSection({ card, recipe }: { card: TargetSegmentsCard; recipe: Recipe }) {
  const id = useId()
  const { exported } = card
  const planned = targetStepOf(recipe)
  const step =
    planned?.op === SEGMENT_STEP
      ? typeof planned.step === 'number'
        ? planned.step
        : DEFAULT_SEGMENT_STEP
      : null
  const { seconds, center } = segmentSeconds(recipe)
  // 編集中の手順が書き出したものと違えば, 書き出し直すと変わることを添える
  const changed = exported && step !== null && segmentsChanged(exported, card.column, step, seconds)
  return (
    <section aria-labelledby={id}>
      <h3 id={id} className="text-xs font-semibold text-ink-2">
        区間の正解
      </h3>
      {exported ? (
        <>
          <p className="mt-1 text-xs text-ink-2">
            学習のプロジェクトに書き出したデータセットは、区間の正解 (刻みごとのクラスの並び)
            を持っています。
          </p>
          <RowsTable labelledBy={id} rows={targetSegmentRows(exported)} />
          {changed && (
            <p className="mt-1 text-xs text-warning-text">
              編集中の区間の正解の手順は、書き出したものと違います。書き出し直すと変わります。
            </p>
          )}
        </>
      ) : step !== null ? (
        <p className="mt-1 text-xs text-ink-2">
          {seconds !== null && !center
            ? `書き出すと、音声を ${formatNumber(seconds)} 秒にそろえ、区間の列 ${card.column ?? '-'} を ${String(step)} 秒の刻みごとのクラスにします。1 件の正解は ${formatNumber(frameCount(seconds, step))} 個の刻みです。`
            : `書き出すと、区間の列 ${card.column ?? '-'} を ${String(step)} 秒の刻みごとのクラスにします。刻みの数は、1 件ごとの前処理で音声をそろえる秒から決まります。`}
          クラスは、学習用の分割に出た区間の種類を名前の順に並べたものです。
        </p>
      ) : (
        <p className="mt-1 text-xs text-ink-3">
          {`区間の列は ${card.column ?? '-'} です。区間の正解の手順を組むと、書き出すものがここに出ます。`}
        </p>
      )}
    </section>
  )
}

/**
 * 正解が音声の問題の, 音声の正解の様子. 正解の音声の列と数 (入力の件から外した正解の音声の数と,
 * 見つからない音声を指す行の数) を出す. 学習のプロジェクトに書き出したデータセットが正解の音声を
 * 持てば, 正解の音声の列, チャンネル数, 1 件の正解の形を出す. 書き出す前は編集中のレシピで書き出す
 * もの (1 件ごとの前処理でそろえる値) を出す
 */
function TargetAudioSection({ card, recipe }: { card: TargetAudioCard; recipe: Recipe }) {
  const id = useId()
  const { exported } = card
  const planned = targetStepOf(recipe)?.op === AUDIO_STEP
  const issue = audioAlignIssue(recipe)
  const { rate, channels, seconds } = audioAlignValues(recipe)
  // 編集中の目的の列やチャンネル数が書き出したものと違えば, 書き出し直すと変わることを添える
  const changed = exported && planned && audioChanged(exported, card.column, channels)
  return (
    <section aria-labelledby={id}>
      <h3 id={id} className="text-xs font-semibold text-ink-2">
        音声の正解
      </h3>
      <p className="mt-1 text-xs text-ink-2">
        {`正解の音声の列は ${card.column ?? '-'} です。`}
        {card.files !== null &&
          `この列が指す ${formatNumber(card.files)} 件の音声を正解として読み、入力の件にしていません。`}
      </p>
      {card.missing !== null && card.missing > 0 && (
        <p className="mt-1 text-xs text-warning-text">
          {`見つからない音声を指す行が ${formatNumber(card.missing)} 行あります。その件は正解の無い件になります。`}
        </p>
      )}
      {exported ? (
        <>
          <p className="mt-1 text-xs text-ink-2">
            学習のプロジェクトに書き出したデータセットは、音声の正解 (入力と同じ形の波形)
            を持っています。
          </p>
          <RowsTable labelledBy={id} rows={targetAudioRows(exported)} />
          {changed && (
            <p className="mt-1 text-xs text-warning-text">
              編集中の正解の音声の手順は、書き出したものと違います。書き出し直すと変わります。
            </p>
          )}
        </>
      ) : planned && issue ? (
        <p className="mt-1 text-xs text-warning-text">
          正解の音声の手順のままでは書き出せません。「正解の音声の手順」の欄の理由を見て、1
          件ごとの前処理を直してください。
        </p>
      ) : planned ? (
        <p className="mt-1 text-xs text-ink-2">
          {`書き出すと、正解の音声を入力と同じく ${rate !== null ? `${formatNumber(rate)} Hz、` : ''}${channels !== null ? `${formatNumber(channels)} チャンネル、` : ''}${seconds !== null ? `${formatNumber(seconds)} 秒` : '同じ長さ'}にそろえた波形にします。1 件の正解は入力と同じ形です。`}
        </p>
      ) : (
        <p className="mt-1 text-xs text-ink-3">
          正解の音声の手順を組むと、書き出すものがここに出ます。
        </p>
      )}
    </section>
  )
}

/**
 * 正解が数値の配列の問題の, 正解の配列の様子. 正解の配列を指す列を出し, 学習のプロジェクトに
 * 書き出したデータセットが正解の配列を持てば, 1 件の正解の形と入力の標準化の値を出す
 */
function TargetArraySection({ card }: { card: TargetArrayCard }) {
  const id = useId()
  const { exported } = card
  return (
    <section aria-labelledby={id}>
      <h3 id={id} className="text-xs font-semibold text-ink-2">
        配列の正解
      </h3>
      <p className="mt-1 text-xs text-ink-2">
        {`正解の配列を指す列は ${card.column ?? '-'} です。入力と正解は、どちらも数値の配列として書き出します。`}
      </p>
      {exported ? (
        <>
          <p className="mt-1 text-xs text-ink-2">
            学習のプロジェクトに書き出したデータセットは、配列の正解を持っています。
          </p>
          <RowsTable labelledBy={id} rows={targetArrayRows(exported)} />
        </>
      ) : (
        <p className="mt-1 text-xs text-ink-3">
          学習のプロジェクトに書き出すと、書き出した正解の形がここに出ます。
        </p>
      )}
    </section>
  )
}

/** 編集中の正解の音声の手順が, 書き出したものと違うか (読めない値は比べない) */
function audioChanged(
  exported: TargetAudio,
  column: string | null,
  channels: number | null,
): boolean {
  return (
    column !== exported.column ||
    (exported.channels !== null && channels !== null && channels !== exported.channels)
  )
}

/** 編集中の区間の正解の手順が, 書き出したものと違うか (読めない値は比べない) */
function segmentsChanged(
  exported: TargetSegments,
  column: string | null,
  step: number,
  seconds: number | null,
): boolean {
  return (
    column !== exported.column ||
    (exported.step !== null && Math.abs(step - exported.step) > 1e-9) ||
    (exported.seconds !== null && seconds !== null && Math.abs(seconds - exported.seconds) > 1e-9)
  )
}

/**
 * 正解が文の問題の, 正解の文の様子. 学習のプロジェクトに書き出したデータセットが
 * 文の正解を持てば, 正解の文の列, tokenizer, 先頭の番号, 長さを出す. 書き出す前は
 * 編集中の手順で書き出すものを出す
 */
function TargetTextSection({ card }: { card: TargetTextCard }) {
  const id = useId()
  const { planned, exported } = card
  // 編集中の手順が書き出したものと違えば, 書き出し直すと変わることを添える
  // (リビジョンはハッシュに固定して残るので比べない)
  const changed =
    exported &&
    planned &&
    (planned.model !== exported.model ||
      (planned.length ?? 128) !== exported.length ||
      (planned.language ?? null) !== exported.language ||
      (planned.task ?? null) !== exported.task ||
      card.column !== exported.column)
  return (
    <section aria-labelledby={id}>
      <h3 id={id} className="text-xs font-semibold text-ink-2">
        正解の文
      </h3>
      {exported ? (
        <>
          <p className="mt-1 text-xs text-ink-2">
            学習のプロジェクトに書き出したデータセットは、文の正解 (番号の並び) を持っています。
          </p>
          <RowsTable labelledBy={id} rows={targetTextRows(exported)} />
          {changed && (
            <p className="mt-1 text-xs text-warning-text">
              編集中の正解の文の手順は、書き出したものと違います。書き出し直すと変わります。
            </p>
          )}
        </>
      ) : planned?.model ? (
        <p className="mt-1 text-xs text-ink-2">
          {`書き出すと、正解の文の列 ${card.column ?? '-'} を、既製のモデル ${planned.model} (${revisionLabel(planned.revision, planned.local)}) の tokenizer で長さ ${planned.length ?? 128} の番号の並びにします${
            planned.language || planned.task
              ? ` (先頭に${[planned.language && `言語 ${planned.language}`, planned.task && `課題 ${planned.task}`].filter(Boolean).join(' と')} の番号を付けます)`
              : ''
          }。先頭と終わりに付く特別な番号は、書き出すときに既製のモデルから決まります (CTC で文を出すモデルでは付けません)。`}
        </p>
      ) : (
        <p className="mt-1 text-xs text-ink-3">
          {`正解の文の列は ${card.column ?? '-'} です。正解の文の手順を組むと、書き出すものがここに出ます。`}
        </p>
      )}
    </section>
  )
}
