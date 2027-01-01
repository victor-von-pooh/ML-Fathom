import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { FolderOutput, Wand2 } from 'lucide-react'
import { useState } from 'react'

import { ApiError, useApi } from '../../api/client'
import type { Recipe } from '../../api/types'
import { Button, ErrorBox, Spinner } from '../../components/common'
import { anomalyOf, demandOf, priceOf, upliftOf } from '../../lib/recipe'
import { undecidedNote, undecidedRecords, type Decision } from '../../lib/decisions'
import { describedBy } from '../../components/common-utils'
import { nextStepText, STAGE_NAMES, useStage } from '../../lib/stage'
import { useCodeAdvice } from '../../lib/useCodeAdvice'
import { useExportVariant } from '../../lib/exportVariant'
import { AnomalyRows } from './AnomalyRows'
import { CodeNotice } from './CodeNotice'
import { ExportConfirm } from './ExportConfirm'
import { DemandRows } from './DemandRows'
import { ExportNotes } from './ExportNotes'
import { ModelHintsView } from './ModelHintsView'
import { PriceRows } from './PriceRows'
import { UpliftRows } from './UpliftRows'
import { projectRelative } from '../../lib/format'
import { PlaceDetails } from '../../components/PlaceDetails'
import { projectKey } from '../../lib/progress'

/** 列の名前を文に並べる (多いときは先頭の 5 つ) */
function listed(names: string[]): string {
  return names.slice(0, 5).join('、') + (names.length > 5 ? ' など' : '')
}

/**
 * 式で使う列に欠けた値が残るときの, 直し方の文
 *
 * 文として学ぶ列 (問いと答えなど) には補完を勧めない. 決まった文で埋めると, 間違った文を
 * 正解として学ぶため. ほかの列も残っていれば, 列ごとに分けて書く
 */
function missingAdvice(missing: string[], written: string[]): string {
  const texts = missing.filter((name) => written.includes(name))
  const others = missing.filter((name) => !written.includes(name))
  if (texts.length === 0) {
    return '下の「調整する」の手順に、「欠損のある行の削除」か「欠損の補完」を足してください。'
  }
  return [
    `${listed(texts)} は、欠けている行を「欠損のある行の削除」で除いてください。`,
    '補完すると、間違った文を学習に使うことになります。',
    others.length > 0
      ? `${listed(others)} は、「欠損のある行の削除」か「欠損の補完」を足してください。`
      : '',
    '手順は、下の「調整する」で足せます。',
  ].join('')
}

/**
 * 問題の設定から始めたデータを, 問題の設定に記録したプロジェクトの書き出し先
 * (学習のスクリプトがデータセットを読む場所) へ書き出す.
 * 前に書き出したデータセットは確かめてから置き換え, データセットでないものは
 * 置き換えない
 */
export function ProjectExport({
  sourceId,
  recipe,
  checked = recipe,
  onExported,
  reasons,
  emptyItemsReason,
  textColumns = [],
  missingColumns = [],
  writtenColumns = [],
  formula = false,
  columnsAdded = false,
  decisiveColumns = [],
  seriesReason,
  decisions = [],
  onMakeTrainable,
  makingTrainable = false,
  paused = false,
}: {
  sourceId: string
  recipe: Recipe
  /** 問題の設定との食い違いを確かめるレシピ (打つたびに試さないよう, 少し待ったもの) */
  checked?: Recipe | null
  onExported: () => void
  /** 書き出せない理由を並べた要素の id (理由があれば押せない) */
  reasons?: string
  /** 中身の手順が無くて書き出せない理由の文 (あれば押せず, ボタンの近くに出す) */
  emptyItemsReason?: string
  /** 学習に使う列に残る数値でない列 (あれば押せず, 理由と学習できる形にする道を出す) */
  textColumns?: string[]
  /** 学習に使う列に欠損の残る列 (あれば押せず, 理由と学習できる形にする道を出す) */
  missingColumns?: string[]
  /** 式で組み立てる問題の, 文として学ぶ列 (欠けた値の補完を勧めない) */
  writtenColumns?: string[]
  /** 式で組み立てる問題か (式の値が変わらないよう, 学習できる形にする手順はユーザーが選ぶ) */
  formula?: boolean
  /** 画像や音声と一緒に置いた表の列を入力データに足したか (直す所が「書き出す入力データ」の欄になる) */
  columnsAdded?: boolean
  /** 学習に使う列のうち, 目的変数を決める列 (あれば押せず, 決めてほしいことへ導く) */
  decisiveColumns?: string[]
  /** 複数の系列を分けていなくて書き出せない理由の文 (あれば押せず, 決めてほしいことへ導く) */
  seriesReason?: string
  /** 決めていないこと (押せるが, 数を出し, 押したときに題を並べて確認する) */
  decisions?: Decision[]
  /** 学習できる形にする手順を作って保存する (作れないときは渡さない) */
  onMakeTrainable?: () => void
  /** 学習できる形にする手順を保存している間 (二度押ししないように押せなくする) */
  makingTrainable?: boolean
  /**
   * 問題の設定を読み直している間. 前の内容を出したまま, 書き出しと手順を作るボタンを押せなくする
   * (読み直す前の答えで書き出さないため. 欄を隠すと, 押そうとした所が一瞬消えるので隠さない)
   */
  paused?: boolean
}) {
  const api = useApi()
  const queryClient = useQueryClient()
  const stage = useStage()
  // 進捗の次にすることがこの書き出しなら緑 (ML-Studio のバーがボタンを出さないため)
  const mainVariant = useExportVariant(sourceId)
  const { onStageChange, nextStage, onProgressChange } = stage
  // 確認のダイアログで聞いている, 上書きする前のデータセットの場所 (上書きしなければ null)
  const [asking, setAsking] = useState<{ dataset: string | null } | null>(null)
  const place = useQuery({
    queryKey: projectKey(sourceId),
    queryFn: () => api.project(sourceId),
    retry: false,
    // 学習のコードは別の画面で書き出し直すので, 戻ったときに読み直す
    refetchOnWindowFocus: 'always',
  })
  // 前に書き出した学習のコードが, 今の入力データに合わないときの案内
  const advice = useCodeAdvice(sourceId, place.data?.code, recipe, checked, paused)
  const exporter = useMutation({
    mutationFn: (body: { recipe: Recipe; overwrite: boolean }) =>
      api.exportProject(sourceId, body.recipe, body.overwrite, undecidedRecords(decisions)),
    onSuccess: (_, body) => {
      // 書き出しはレシピも保存するので, 読み直しを待たずに保存したものにする
      queryClient.setQueryData(['recipe', sourceId], body.recipe)
      void queryClient.invalidateQueries({ queryKey: ['datasets'] })
      void queryClient.invalidateQueries({ queryKey: ['recipe', sourceId] })
      void queryClient.invalidateQueries({ queryKey: projectKey(sourceId) })
      onExported()
      // 書き出した場所は後ろの段階の前提の物なので, ML-Studio に進みを読み直してもらう
      onProgressChange()
    },
    // 他で書き出し先が変わった (409) ら様子を読み直す
    onError: (error) => {
      if (error instanceof ApiError && error.status === 409) {
        void queryClient.invalidateQueries({ queryKey: projectKey(sourceId) })
      }
    },
  })
  const data = place.data
  // 書き出した後にレシピを変えたら, 前の結果とエラーは出さない
  const same = JSON.stringify(exporter.variables?.recipe) === JSON.stringify(recipe)
  const done = exporter.data && same ? exporter.data : null
  // 異常の検知のデータセットの説明の anomaly (他のタスクは null)
  const doneAnomaly = done ? anomalyOf(done.info) : null
  // 効果の見積もりのデータセットの説明の uplift (他のタスクは null)
  const doneUplift = done ? upliftOf(done.info) : null
  // 価格の最適化のデータセットの説明の price (他のタスクは null)
  const donePrice = done ? priceOf(done.info) : null
  // 需要の予測と発注のデータセットの説明の demand (他のタスクは null)
  const doneDemand = done ? demandOf(done.info) : null
  const failed = exporter.error && same ? exporter.error : null
  if (place.isPending) return <Spinner label="学習のプロジェクトの書き出し先を調べています" />
  // 問題の設定を読めない理由は問題の設定のカードに出るので, ここは短く
  if (place.error) return <ErrorBox error={place.error} />
  if (!data) return null

  // 書き出した直後の読み直しの間は, 読み直す前の古さを出さない
  const showStale = Boolean(data.stale_summary) && !(exporter.isSuccess && place.isFetching)
  const staleId = `project-stale-${sourceId}`
  const emptyId = `project-empty-items-${sourceId}`
  const textId = `project-text-${sourceId}`
  const hasText = textColumns.length > 0
  const shownText = listed(textColumns)
  const decisiveId = `project-decisive-${sourceId}`
  const hasDecisive = decisiveColumns.length > 0
  const decisiveNames = decisiveColumns.join('、')
  const seriesId = `project-series-${sourceId}`
  // 目的変数を決める列を先に知らせる
  const hasSeries = !hasDecisive && seriesReason !== undefined
  const missingId = `project-missing-${sourceId}`
  // 数値でない列を先に知らせる (学習できる形にする手順が欠損も埋めるため)
  const hasMissing = !hasText && missingColumns.length > 0
  const shownMissing = listed(missingColumns)
  const undecidedId = `project-undecided-${sourceId}`
  const pausedId = `project-paused-${sourceId}`
  const undecided = undecidedNote(decisions.length)
  // 決めていないことが残るか, 前に書き出したデータセットがあれば, 両方を 1 回のダイアログで
  // 確かめる. どちらも無ければすぐに書き出す
  const run = () => {
    const replace = data.state === 'dataset'
    if (decisions.length === 0 && !replace) {
      exporter.mutate({ recipe, overwrite: false })
      return
    }
    setAsking({ dataset: replace ? (data.dataset ?? '') : null })
  }
  return (
    <section aria-labelledby={`project-export-${sourceId}`} className="mt-4">
      <h3 id={`project-export-${sourceId}`} className="text-xs font-semibold text-ink-2">
        学習のプロジェクトへ書き出す
      </h3>
      {data.dataset ? (
        <>
          <p className="mt-1 text-xs text-ink-3">
            問題に記録した学習のプロジェクトの、データセットを読む場所に書き出します。
          </p>
          <p className="mt-1 text-xs">書き出し先: {projectRelative(data.dataset, data.project)}</p>
          <PlaceDetails path={data.dataset} />
          {data.state === 'dataset' && (
            <p className="text-xs text-ink-3">
              {done
                ? '今書き出したものがあります (もう一度書き出すと、確認してから上書きします)'
                : '前に書き出したものがあります (書き出すと、確認してから上書きします)'}
            </p>
          )}
        </>
      ) : null}
      {data.reason && <p className="mt-1 text-xs text-warning-text">{data.reason}</p>}
      {showStale && (
        <p id={staleId} className="mt-1 text-xs text-warning-text">
          {data.stale_summary}
        </p>
      )}
      {data.ready && (
        <Button
          // 決めてほしいことが残る間は, 決めることが先なので緑にしない (押すと確認してから書き出す)
          variant={undecided ? 'secondary' : mainVariant}
          icon={FolderOutput}
          className="mt-2"
          // 書き出し先の様子を読み直す間は押せない (古い様子で置き換えを決めないように)
          disabled={
            paused ||
            exporter.isPending ||
            place.isFetching ||
            reasons !== undefined ||
            emptyItemsReason !== undefined ||
            hasText ||
            hasMissing ||
            hasDecisive ||
            hasSeries
          }
          aria-describedby={describedBy(
            reasons,
            emptyItemsReason && emptyId,
            hasDecisive && decisiveId,
            hasSeries && seriesId,
            hasText && textId,
            hasMissing && missingId,
            showStale && staleId,
            undecided && !hasDecisive && !hasSeries && undecidedId,
            paused && pausedId,
          )}
          onClick={run}
        >
          {exporter.isPending ? '書き出し中…' : '学習のプロジェクトへ書き出す'}
        </Button>
      )}
      {/* 読み直しの理由の文は, 読み上げられるよう常に置いた aria-live の枠に入れる */}
      {data.ready && (
        <p id={pausedId} aria-live="polite" className="mt-1 text-xs text-ink-3 empty:hidden">
          {paused ? '問題の設定を読み直しています。終わるまでボタンは押せません。' : ''}
        </p>
      )}
      {data.ready && hasDecisive && (
        <p id={decisiveId} className="mt-1 text-xs text-critical-text">
          {`学習に使う列 (${decisiveNames}) の値で目的変数が決まるので、書き出せません。「決めてほしいこと」で ${decisiveNames} を削除してください。`}
        </p>
      )}
      {data.ready && hasSeries && (
        <p id={seriesId} className="mt-1 text-xs text-critical-text">
          過去の値や正解に別の系列の値が入るので、書き出せません。「決めてほしいこと」で、系列の分け方を決めてください。
        </p>
      )}
      {data.ready && undecided && !hasDecisive && !hasSeries && (
        <p id={undecidedId} className="mt-1 text-xs text-warning-text">
          {undecided}
        </p>
      )}
      {data.ready && hasText && (
        <div className="mt-1 space-y-1">
          <p id={textId} className="text-xs text-warning-text">
            {formula ? (
              `式で使う列 (${shownText}) は数値でないので書き出せません。カテゴリの列なら、下の「調整する」の手順に「ラベルエンコード」を足してください。文や日時の列は、そのままでは式で使えません。`
            ) : columnsAdded ? (
              `入力データに足した表の列 (${shownText}) を数にする手順が無いので、書き出せません。下の「調整する」の「書き出す入力データ」で、その列の印をいったん外して、付け直してください。`
            ) : (
              <>
                学習に使う列に数値でない列 ({shownText}) が残っているので書き出せません (
                {STAGE_NAMES.train}
                の段階の学習が失敗するため)。学習できる形にしてから書き出してください。
              </>
            )}
          </p>
          {onMakeTrainable && (
            <Button
              icon={Wand2}
              disabled={makingTrainable || paused}
              aria-describedby={paused ? pausedId : undefined}
              onClick={onMakeTrainable}
            >
              学習できる形にする手順を作る
            </Button>
          )}
        </div>
      )}
      {data.ready && hasMissing && (
        <div className="mt-1 space-y-1">
          <p id={missingId} className="text-xs text-warning-text">
            {formula ? (
              `式で使う列 (${shownMissing}) に欠けた値が残っているので書き出せません。${missingAdvice(missingColumns, writtenColumns)}`
            ) : columnsAdded ? (
              `入力データに足した表の列 (${shownMissing}) に欠けた値が残っているので、書き出せません。下の「調整する」の「書き出す入力データ」で、その列の「欠けた値」の扱いを選んでください。`
            ) : (
              <>
                学習に使う列 ({shownMissing}) に欠損が残っているので書き出せません (
                {STAGE_NAMES.train}
                の段階の学習で loss が nan になり、失敗するため)。
                「気付きから手順を足す」か下のボタンで欠損を埋めてから書き出してください。
              </>
            )}
          </p>
          {onMakeTrainable && (
            <Button
              icon={Wand2}
              disabled={makingTrainable || paused}
              aria-describedby={paused ? pausedId : undefined}
              onClick={onMakeTrainable}
            >
              学習できる形にする手順を作る
            </Button>
          )}
        </div>
      )}
      {data.ready && emptyItemsReason && (
        <p id={emptyId} className="mt-1 text-xs text-warning-text">
          {emptyItemsReason}
        </p>
      )}
      {/* 読み直す間は開いていた確認を隠し, 読み終わるとまた出す (読み直した答えで確認するため) */}
      {asking && !paused && (
        <ExportConfirm
          decisions={decisions}
          dataset={asking.dataset}
          onCancel={() => setAsking(null)}
          onConfirm={() => {
            setAsking(null)
            exporter.mutate({ recipe, overwrite: asking.dataset !== null })
          }}
        />
      )}
      {failed && <ErrorBox error={failed} />}
      {done && (
        <div className="mt-3 space-y-2 text-sm">
          <p role="status" className="text-good-text">
            学習のプロジェクトへ書き出しました: {projectRelative(done.path, data.project)}
          </p>
          <PlaceDetails path={done.path} />
          <ExportNotes notes={done.notes} />
          {doneAnomaly && <AnomalyRows summary={doneAnomaly} />}
          {doneUplift && <UpliftRows summary={doneUplift} />}
          {donePrice && <PriceRows summary={donePrice} />}
          {doneDemand && <DemandRows summary={doneDemand} />}
          {done.hints && (
            <ModelHintsView
              hints={done.hints}
              anomaly={doneAnomaly !== null}
              uplift={doneUplift !== null}
              price={donePrice !== null}
              demand={doneDemand !== null}
              task={done.info.task}
            />
          )}
          {/* 学習のコードが古ければ, 次の段階へ進む前に書き出し直してもらう */}
          {advice ? (
            <CodeNotice advice={advice} />
          ) : (
            <p className="mt-2 text-xs text-ink-3">{nextStepText(stage)}</p>
          )}
          {!advice && onStageChange && nextStage && (
            <div className="mt-2">
              <Button onClick={() => onStageChange(nextStage)}>
                {STAGE_NAMES[nextStage]}の段階へ
              </Button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
