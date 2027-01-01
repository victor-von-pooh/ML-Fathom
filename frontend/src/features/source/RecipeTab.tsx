import { type QueryClient, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { ArrowDown, ArrowUp, Plus, Save, Sparkles, Trash2, Upload, Wand2 } from 'lucide-react'
import { type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { useRecipeDraft } from '../../lib/drafts'
import { useDebounced } from '../../lib/useDebounced'
import YAML from 'yaml'

import { useApi } from '../../api/client'
import type {
  FrameView,
  ItemStepInfo,
  Profile,
  Recipe,
  RecipeStep,
  StepInfo,
  TargetStepInfo,
  UpliftOutcome,
} from '../../api/types'
import { describedBy } from '../../components/common-utils'
import { Button, Card, ErrorBox, FieldError, Spinner } from '../../components/common'
import { actionsText } from '../../lib/demonstrations'
import { columnUse, hasBeside, lostColumns } from '../../lib/beside'
import { followStep } from '../../lib/besideEdit'
import { readMarks, writeMarks } from '../../lib/besideMarks'
import { followSize, hasPartner, partnerChoices, plainPair } from '../../lib/materials'
import { defaultDatasetName, formatNumber } from '../../lib/format'
import { outcomeName, splitMethodName, taskName, unlabeledName } from '../../lib/names'
import { GIVEN, writtenSplits } from '../../lib/givenSplit'
import {
  adviseNotes,
  confirmUndecided,
  findDecisions,
  undecidedNote,
  undecidedRecords,
  withAutoItems,
  withGivenSplit,
} from '../../lib/decisions'
import {
  ANOMALY_KINDS,
  rowIdColumns,
  anomalyOf,
  canKeepUnlabeled,
  DEMAND_KINDS,
  demandBlockedColumns,
  demandOf,
  demandStepErrors,
  fitDemand,
  fitPrice,
  fitTreatment,
  fitUnlabeled,
  itemLimitErrors,
  looksLikeDatetime,
  PRICE_KINDS,
  priceBlockedColumns,
  RECIPE_TASKS,
  changedItems,
  priceOf,
  priceStepErrors,
  splitLabel,
  untargetedDraft,
  UPLIFT_KINDS,
  UPLIFT_OUTCOMES,
  upliftOf,
  graphSnippet,
  materialsSnippet,
  usageSnippet,
  withItemStep,
  withOutcome,
  withPriceRole,
  withRowId,
  withTask,
  withTreatment,
  withUnlabeled,
  type UnlabeledMode,
} from '../../lib/recipe'
import {
  autoItemSteps,
  autoRecipe,
  ITEM_KINDS,
  keepAnswerSteps,
  replacesSafely,
  suggestSteps,
  type AfterSteps,
} from '../../lib/suggest'
import { STAGE_NAMES, useMainVariant, useStage } from '../../lib/stage'
import { paramAbout } from '../../lib/stepChoices'
import { paramName, stepName, stepSummary } from '../../lib/stepNames'
import { type Unsettled, unsettledParts } from '../../lib/settled'
import { useDecided } from '../../lib/useDecided'
import { BesideColumns } from './BesideColumns'
import { DecisionsCard } from './DecisionsCard'
import { Findings } from './Findings'
import { AnomalyRows } from './AnomalyRows'
import { DemandFields } from './DemandFields'
import { DemandRows } from './DemandRows'
import { DemandSummaryCard } from './DemandSummaryCard'
import { ExportNotes } from './ExportNotes'
import { GivenSplitFields } from './GivenSplitFields'
import { GroupDecide } from './GroupDecide'
import { ProblemCard } from './ProblemCard'
import { ProjectExport } from './ProjectExport'
import { ItemPreviewCard } from './ItemPreviewCard'
import { MaterialsCard } from './MaterialsCard'
import { ModelHintsView } from './ModelHintsView'
import { PriceRows } from './PriceRows'
import { PriceSummaryCard } from './PriceSummaryCard'
import { StepParamInput } from './StepParamInput'
import { TargetStepsCard } from './TargetStepsCard'
import { TokenizerTable } from './TokenizerTable'
import {
  isAudioTarget,
  isSegmentTarget,
  targetOpFor,
  targetStepOf,
  targetStepsFit,
} from '../../lib/targetSteps'
import { UpliftRows } from './UpliftRows'
import { UpliftSummaryCard } from './UpliftSummaryCard'
import { useUpliftSummary } from './useUpliftSummary'
import { useShortPath } from '../../lib/useShortPath'
import { projectKey } from '../../lib/progress'

/** 列の指定 (auto か列の名前の並び) を選ぶ欄 */
function ColumnsField({
  value,
  columns,
  onChange,
  id,
  allowAuto,
}: {
  value: unknown
  columns: string[]
  onChange: (value: unknown) => void
  id: string
  /** auto (型から選ぶ) を使える手順か (列を落とすなどは名前で選ぶだけ) */
  allowAuto: boolean
}) {
  const auto = allowAuto && (value === 'auto' || value === undefined)
  const chosen = Array.isArray(value) ? (value as string[]) : []
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {allowAuto && (
        <label className="flex items-center gap-1 text-xs">
          <input
            type="checkbox"
            checked={auto}
            onChange={(event) => onChange(event.target.checked ? 'auto' : [])}
          />
          auto (型から選ぶ)
        </label>
      )}
      {!auto &&
        chosen.map((name) => (
          <button
            key={name}
            type="button"
            onClick={() => onChange(chosen.filter((item) => item !== name))}
            className="rounded bg-accent-soft px-1.5 font-mono text-xs text-accent-text"
            aria-label={`${name} を外す`}
          >
            {name} ×
          </button>
        ))}
      {!auto && (
        <select
          id={id}
          aria-label="列を足す"
          value=""
          onChange={(event) => event.target.value && onChange([...chosen, event.target.value])}
          className="h-7 rounded border border-line bg-surface px-1 font-mono text-xs"
        >
          <option value="">列を足す…</option>
          {columns
            .filter((name) => !chosen.includes(name))
            .map((name) => (
              <option key={name}>{name}</option>
            ))}
        </select>
      )}
    </div>
  )
}

/** 1 つの手順の編集 */
function StepEditor({
  step,
  index,
  before = [],
  info,
  columns,
  target,
  active,
  count,
  onChange,
  onMove,
  onRemove,
  onSelect,
}: {
  step: RecipeStep
  index: number
  /** この手順より前の手順 (選べない値のある引数で使う) */
  before?: RecipeStep[]
  info: StepInfo | undefined
  columns: string[]
  target?: string | null
  active: boolean
  count: number
  onChange: (step: RecipeStep) => void
  onMove: (delta: number) => void
  onRemove: () => void
  onSelect: () => void
}) {
  return (
    <li
      className={clsx(
        'rounded-lg border p-3',
        active ? 'border-accent bg-accent-soft/40' : 'border-line bg-surface',
      )}
    >
      <div className="mb-2 flex items-center gap-2">
        <button
          type="button"
          onClick={onSelect}
          className="flex min-w-0 flex-1 items-center gap-2 text-left"
          aria-label={`手順 ${index + 1} の前と後を見る`}
        >
          <span className="tabular-nums rounded-full bg-surface-2 px-2 text-xs">{index + 1}</span>
          <span
            className="shrink-0 text-sm font-semibold"
            title={info?.description ? `${step.op}: ${info.description}` : step.op}
          >
            {stepName(step.op)}
          </span>
          <span className="truncate text-xs text-ink-3">
            {stepSummary(step) || info?.description}
          </span>
          {info?.fits && (
            <span className="shrink-0 rounded bg-surface-2 px-1 text-[10px] text-ink-3">
              学習用で当てはめ
            </span>
          )}
        </button>
        <Button
          variant="ghost"
          aria-label={`手順 ${index + 1} を上へ`}
          disabled={index === 0}
          onClick={() => onMove(-1)}
        >
          <ArrowUp size={14} />
        </Button>
        <Button
          variant="ghost"
          aria-label={`手順 ${index + 1} を下へ`}
          disabled={index === count - 1}
          onClick={() => onMove(1)}
        >
          <ArrowDown size={14} />
        </Button>
        <Button variant="ghost" aria-label={`手順 ${index + 1} を消す`} onClick={onRemove}>
          <Trash2 size={14} />
        </Button>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-2 sm:grid-cols-[9rem_minmax(0,1fr)]">
        {Object.entries(info?.params ?? {}).map(([name, description]) => {
          const id = `step-${index}-${name}`
          // 目的変数から作る condition は目的変数を書き換えるだけで, 別の名前の列は作れない
          // (同じ行の正解を学習に使う列に入れることになるため. ML-EDA のエラーと同じ決まり)
          const fromTarget =
            step.op === 'condition' && name === 'name' && !!target && step.column === target
          // 名前を書いた後でも消せるように, 空のときだけ入力を止める
          const fixedName = fromTarget && step.name === undefined
          return (
            <div key={name} className="contents">
              <label htmlFor={id} title={name} className="pt-1 text-xs text-ink-2">
                {paramName(name, step.op)}
              </label>
              <div>
                {name === 'columns' ? (
                  <ColumnsField
                    id={id}
                    allowAuto={description.includes('auto')}
                    value={step[name]}
                    columns={columns}
                    onChange={(value) => onChange({ ...step, [name]: value })}
                  />
                ) : (
                  <StepParamInput
                    id={id}
                    step={step}
                    name={name}
                    before={before}
                    disabled={fixedName}
                    describedBy={fromTarget ? `${id}-fixed` : `${id}-about`}
                    onChange={onChange}
                  />
                )}
                {fromTarget ? (
                  <p id={`${id}-fixed`} className="mt-0.5 text-[11px] text-ink-2">
                    {`目的変数 ${target} から作るので、名前は付けられません (空にしてください)。目的変数 ${target} の値を書き換えます。別の名前の列にすると、同じ行の正解が学習に使う列に入るためです。`}
                  </p>
                ) : (
                  <p id={`${id}-about`} className="mt-0.5 text-[11px] text-ink-3">
                    {paramAbout(step.op, name, description, before)}
                  </p>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </li>
  )
}

/**
 * 名前を付けた保存場所への書き出し. 学習のプロジェクトの記録がある
 * データでは, 主の書き出しが学習のプロジェクトへなので折りたたんで従にする
 */
function NamedExportFold({ fold, children }: { fold: boolean; children: ReactNode }) {
  if (!fold) return <>{children}</>
  return (
    <details className="mt-4 border-t border-line pt-3">
      <summary className="cursor-pointer text-xs font-semibold text-ink-2">
        別の場所に名前を付けて書き出す
      </summary>
      <p className="mt-1 text-xs text-ink-3">
        問題に記録した学習のプロジェクトではなく、名前を付けた保存先に書き出します。
      </p>
      {children}
    </details>
  )
}

/** 表の先頭の行 */
function FramePreview({ view, highlight }: { view: FrameView; highlight: string[] }) {
  return (
    <div className="relative overflow-auto rounded-lg border border-line">
      <table className="text-xs">
        <thead className="bg-surface-2">
          <tr>
            {view.columns.map((column) => (
              <th
                key={column.name}
                className={clsx(
                  'px-2 py-1 text-left font-mono whitespace-nowrap',
                  highlight.includes(column.name) && 'bg-accent-soft text-accent-text',
                )}
              >
                {column.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {view.head.slice(0, 8).map((row, index) => (
            <tr key={index} className="border-t border-line">
              {row.map((value, column) => (
                <td key={column} className="max-w-[10rem] truncate px-2 py-0.5 font-mono">
                  {value === null ? <span className="text-ink-3">-</span> : formatNumber(value)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** レシピの手順の一覧 (日本語の名前と中身の 1 行). ML-EDA のレシピの形 (YAML) は閉じた中に置く */
function RecipeSummary({ recipe }: { recipe: Recipe }) {
  const items = recipe.item_steps ?? []
  const list = (steps: RecipeStep[], label: string) => (
    <ol aria-label={label} className="space-y-0.5 text-sm">
      {steps.map((step, index) => {
        const summary = stepSummary(step)
        return (
          <li key={index} className="flex min-w-0 gap-2">
            <span className="tabular-nums text-ink-3">{index + 1}.</span>
            <span className="shrink-0" title={step.op}>
              {stepName(step.op)}
            </span>
            {summary && <span className="truncate text-ink-3">{summary}</span>}
          </li>
        )
      })}
    </ol>
  )
  return (
    <div className="space-y-2">
      {recipe.steps.length === 0 ? (
        <p className="text-sm text-ink-3">まだ手順がありません。</p>
      ) : (
        list(recipe.steps, 'レシピの手順')
      )}
      {items.length > 0 && (
        <>
          <p className="text-xs font-semibold text-ink-2">1 件ごとの前処理</p>
          {list(items, 'レシピの 1 件ごとの前処理')}
        </>
      )}
      <details>
        <summary className="cursor-pointer text-xs font-semibold text-ink-2">YAML を見る</summary>
        <pre className="mt-1 max-h-72 relative overflow-auto text-xs">{YAML.stringify(recipe)}</pre>
      </details>
    </div>
  )
}

/** 学習できる形にする手順を作るボタンの文 (進捗の API の next.label と同じ) */
const TRAINABLE_LABEL = '学習できる形にする手順を作る'

/** 開いたときに自動で学習できる形にしたデータの id (部品ごとの client に持つ. 一度だけ作るため) */
const autoTrainable = new WeakMap<QueryClient, Set<string>>()

/**
 * ML-Studio で開いたときに, 学習できる形にする手順を一度だけ自動で作る部品
 *
 * ready が真になったら run を呼ぶ. run は手順を作って保存し, 保存できたら onMade を呼ぶ.
 * 作らなかったとき (決めてほしいことが残るときと, 置き換えると失うものがあるとき) は偽を返し,
 * 次に ready が真になったときにまた呼ぶ. 作った後に確認してほしいことを出す (保存の途中と
 * 失敗したときは出さない)
 */
function AutoTrainable({
  sourceId,
  ready,
  run,
  undecided,
}: {
  sourceId: string
  ready: boolean
  run: (onMade: () => void) => boolean
  /** 決めてほしいことの残りの数 */
  undecided: number
}) {
  const queryClient = useQueryClient()
  const [made, setMade] = useState(false)
  // 呼ぶのは ready が変わったときだけなので, 最新の run を持っておく
  const latest = useRef(run)
  useLayoutEffect(() => {
    latest.current = run
  })
  useEffect(() => {
    if (!ready) return
    let done = autoTrainable.get(queryClient)
    if (!done) {
      done = new Set()
      autoTrainable.set(queryClient, done)
    }
    if (done.has(sourceId)) return
    if (latest.current(() => setMade(true))) done.add(sourceId)
  }, [ready, sourceId, queryClient])
  if (!made) return null
  return (
    <p role="status" className="mt-2 text-sm text-ink-2">
      学習に使う列を学習できる形にする手順を作って保存しました。
      {undecided > 0
        ? `決めてほしいことが ${undecided} 件残っています。「決めてほしいこと」で決めてください。「調整する」の「手順」を確認してから、「学習のプロジェクトへ書き出す」を押してください。`
        : '「調整する」の「手順」を確認してから、「学習のプロジェクトへ書き出す」を押してください。'}
    </p>
  )
}

/** レシピの画面を 3 つの欄に分けて描く先 */
export interface RecipeSlots {
  /** ① 決める欄 (問題との確認, 決めてほしいこと, 保存と書き出し) */
  decide: HTMLElement | null
  /** ② 調整する欄 (目的と分割, 課題ごとの欄, 手順, 1 件ごとの前処理) */
  adjust: HTMLElement | null
  /** ③ 詳しく見る欄 (前処理の前と後, レシピの YAML) */
  detail: HTMLElement | null
}

/** 分割から時刻の列の指定 (split.time) を外す */
function withoutTime(split: Recipe['split']): Recipe['split'] {
  const { time: _time, ...rest } = split
  return rest
}

/** 前処理のレシピの編集, 1 段ずつの前と後, 書き出し */
export function RecipeTab({
  sourceId,
  sourceName,
  sourcePath,
  profile,
  target,
  steps,
  kind,
  itemSteps,
  targetSteps = [],
  loader,
  options,
  problem,
  problemNotes = [],
  problemNotesOutdated = false,
  textTarget = false,
  formula = false,
  stale = false,
  onDecisive,
  slots,
  onChanges,
  onGroupsTab,
}: {
  sourceId: string
  sourceName: string
  /** 元のデータの場所 (名前が日本語ならファイルの名前を書き出しの名前に) */
  sourcePath: string
  profile: Profile
  target: string | null
  steps: StepInfo[]
  /** データの種類 (画像, 文, 点群, 音声は中身の手順も組み立てる) */
  kind: string
  itemSteps: ItemStepInfo[]
  /** 正解の文の手順の一覧 (API の info の target_steps) */
  targetSteps?: TargetStepInfo[]
  /** 読み込みと読み込みの設定 (決めてほしいことで読み方を変えるため) */
  loader: string
  options: Record<string, unknown>
  /** 問題の設定から始めた場合の problem.yaml の場所 */
  problem?: string | null
  /** 問題の設定から始めたときの通知 */
  problemNotes?: string[]
  /** その通知の後に, 読み込みの設定を変えたか */
  problemNotesOutdated?: boolean
  /** 始めた問題が正解が文の問題か (正解の文の列を分類と推定せず, 正解の文の手順を求める) */
  textTarget?: boolean
  /** 始めた問題が式で組み立てる問題か (目的変数を使わない) */
  formula?: boolean
  /**
   * 分析を求め直している間 (タスクか目的の列を変えた直後で, 前の分析を出したまま) か.
   * その間は前の気付きで手順を組まないように, 手順を作る押しボタンを止める
   */
  stale?: boolean
  /** 学習に使う列のうち, 目的変数を決める列が分かるたびに呼ぶ (要点の気付きに出すため) */
  onDecisive?: (columns: string[]) => void
  /**
   * 3 つの欄の中身を描く先. 渡さなければ ①, ②, ③ の順にたたまずに並べる.
   * null の欄 (たたんだまま一度も開いていない欄) の中身は描かない
   */
  slots?: RecipeSlots
  /** 編集中で保存していないレシピの項目の数が変わるたびに呼ぶ (② のたたんだ行の要約に足す) */
  onChanges?: (count: number) => void
  /** クラスタリングの問題の ① で「グループ分けのタブへ移る」を押したとき (③ を開く) */
  onGroupsTab?: () => void
}) {
  const short = useShortPath()
  const api = useApi()
  const media = ITEM_KINDS.includes(kind)
  const [addingItem, setAddingItem] = useState('')
  const queryClient = useQueryClient()
  // 保存したレシピは段階の次にすること (数値でない列の案内) を決めるので, ML-Studio に進みを読み直してもらう
  const { onProgressChange, project } = useStage()
  const mainVariant = useMainVariant()
  // ML-Studio で選んだ問題の進捗 (次にすることが学習できる形にする手順なら, 開いたときに作る)
  const progress = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.progress(project!),
    enabled: project !== null && Boolean(problem),
    retry: false,
  })
  const saved = useQuery({ queryKey: ['recipe', sourceId], queryFn: () => api.recipe(sourceId) })
  // 始めた問題の設定の役割を開くたびに読み直す. まとめるはレシピを持たないので,
  // 確認と「プロジェクトへ書き出す」の代わりに群分けのタブへ導く
  // (読めなければ問題の設定のカードが理由を出す). 群分けのタブと鍵を分け, タブを離れたら
  // 持っている結果を捨てる (古い答えで確認を走らせず, 開くたびに読み込み中から始めるため)
  const linked = useQuery({
    queryKey: ['group_problem', sourceId, 'recipe'],
    queryFn: () => api.groupProblem(sourceId),
    enabled: Boolean(problem),
    retry: false,
    gcTime: 0,
  })
  const grouping = linked.data?.group ? linked.data : null
  // クラスタリングの問題と, 式で組み立てる問題は目的変数を使わない
  const noTarget = grouping !== null || formula
  // 読み直しの間は, 確認のカードと「学習のプロジェクトへ書き出す」を前の内容のまま出して止める
  // (ML-Pathfinder の「まとめる」で答えを直して戻ったときに, 前の答えのまま確認の 422 を出したり
  // 書き出したりしないように). 選んだ答えを消さないよう外さず, 押そうとした所が動かないよう隠さない
  const waiting = Boolean(problem) && linked.isFetching
  const checking = Boolean(problem) && !linked.isPending && !grouping
  // 学習のプロジェクトの記録の有無 (ProjectExport と同じ鍵. 取得中と失敗の間は折りたたまない)
  const place = useQuery({
    queryKey: projectKey(sourceId),
    queryFn: () => api.project(sourceId),
    retry: false,
    enabled: checking,
  })
  const recorded = checking && place.data?.dataset != null
  // 編集中のレシピ (編集するまでは保存したもの. タブを移っても残す).
  // 目的の列は上の指定に合わせる
  const [draft, setDraft] = useRecipeDraft(sourceId)
  const base = draft ?? saved.data ?? null
  // 目的の列が無いのに正解の欠けた行を残す指定があれば, 編集中のレシピから消す
  // (目的の列を外すときにも消す. ここは別の操作で外れた場合のため)
  useEffect(() => {
    if (target) return
    const next = untargetedDraft(draft, saved.data ?? null)
    if (next) setDraft(next)
  }, [target, draft, saved.data, setDraft])
  // 時系列として読んだデータを時刻で分けるときは読み方の日時の列で分けるので, 違う時刻の
  // 列の指定が残っていれば外して試し, 保存し, 外したことを分割の欄に出す (ML-EDA が
  // エラーにする. 同じ列なら残す. 時刻で分けない分割は ML-EDA が見ないので残す).
  // 開いただけで編集中にしないように, 下書きは書き換えない
  const readTime = profile.overview.roles?.time
  const staleTime =
    readTime &&
    base?.split.time &&
    base.split.time !== readTime &&
    ['time', 'group_time'].includes(base.split.method)
      ? base.split.time
      : null
  // タスクを決めていない場合は, 分析で推定したタスク (分類か回帰) にする. 正解が文の
  // 問題, 正解の手順を書いたレシピ, 区間の列か正解の音声の列を目的変数にしたレシピでは推定しない
  // (正解の文の列, 区間の列, 正解の音声の列を分類と推定するため).
  // 目的の列が無ければ, 上で消すまでの間も正解の欠けた行を残す指定を外して試す.
  // 処置の列か, 価格の最適化か需要の予測と発注の列が目的の列と同じになれば, その指定を
  // 外して試す (ML-EDA がエラーにする)
  const guessed = profile.target?.task ?? 'none'
  const segmentsColumn = profile.summary.segments_column
  const segmentTarget = isSegmentTarget(segmentsColumn, target)
  const audioColumns = profile.summary.target_audio_columns
  const audioTarget = isAudioTarget(audioColumns, target)
  // グラフは, 頂点と辺のつながりを保ったまま書き出す. 1 行を 1 件とする表の手順は使えない
  // (ML-EDA が止める) ので, 手順の欄と, 試した前と後の欄を出さない. 前に足した手順が残って
  // いると画面から消せないので, 空にして保存し, 書き出す
  const graph = kind === 'graph'
  const recipe = useMemo(
    () =>
      base
        ? fitDemand(
            fitPrice(
              fitTreatment(
                fitUnlabeled(
                  {
                    ...base,
                    target,
                    task:
                      base.task === 'none' &&
                      target &&
                      !draft &&
                      !textTarget &&
                      !segmentTarget &&
                      !audioTarget &&
                      !targetStepOf(base)
                        ? guessed
                        : base.task,
                    split: staleTime ? withoutTime(base.split) : base.split,
                    ...(graph && { steps: [], item_steps: undefined }),
                  },
                  target,
                ),
                target,
              ),
              target,
            ),
            target,
          )
        : null,
    [base, target, guessed, draft, staleTime, textTarget, segmentTarget, audioTarget, graph],
  )
  // 保存の応答が届いたときの今のレシピ (保存の間に編集した下書きを消さないため)
  const latest = useRef(recipe)
  useEffect(() => {
    latest.current = recipe
  }, [recipe])
  const [selected, setSelected] = useState<number | null>(null)
  const [adding, setAdding] = useState('')
  const [name, setName] = useState(defaultDatasetName(sourceName, sourcePath))
  const [overwrite, setOverwrite] = useState(false)

  const columns = Object.keys(profile.columns)
  const upto = recipe ? (selected === null ? recipe.steps.length : selected + 1) : 0
  // 打つたびに前処理を試さないように, 少し待ってから試す
  const pending = useDebounced({ recipe, upto })
  const preview = useQuery({
    queryKey: ['preview', sourceId, JSON.stringify(pending.recipe), pending.upto],
    queryFn: () => api.preview(sourceId, pending.recipe!, pending.upto),
    enabled: pending.recipe !== null && !graph,
    retry: false,
  })
  // 今の手順を全て通した後の様子 (気付きから足す手順を, 手順の後の列で決めるため. 途中の手順を
  // 選んでいないときは上と同じ鍵なので, 求め直さない)
  const finalPreview = useQuery({
    queryKey: [
      'preview',
      sourceId,
      JSON.stringify(pending.recipe),
      pending.recipe?.steps.length ?? 0,
    ],
    queryFn: () => api.preview(sourceId, pending.recipe!, pending.recipe!.steps.length),
    enabled: pending.recipe !== null && !graph,
    retry: false,
  })
  // 画像や音声と一緒に置いた表の, 入力データに足せる列 (文の区切り方を比べるので, 表のあるデータだけで読む).
  // 入力データに足した後で正解に選んだ列は, 外せるように出しておく
  const besideReady = hasBeside(
    kind,
    profile,
    recipe && target && columnUse(recipe, target) !== null ? null : target,
  )
  const beside = useQuery({
    queryKey: ['beside', sourceId, target],
    queryFn: () => api.beside(sourceId),
    enabled: besideReady,
    retry: false,
  })
  // 学習できる形にする手順を作る押しボタンが使う (処置の後に決まる列の気付きがある)
  const upliftSummary = useUpliftSummary(sourceId, recipe, recipe?.task === 'uplift')
  // 要約が届くまで (失敗なら出ないまま) は, 処置の後に決まる列を落とせないので手順を作らせない
  const upliftWait =
    recipe?.task === 'uplift' && recipe.target && recipe.treatment
      ? upliftSummary.error
        ? '要約を読めないので処置の後に決まる列を削除できません'
        : upliftSummary.data
          ? null
          : '介入の記録の要約を読んでいます'
      : null
  // 保存したレシピを読み終えるまでは, 変更の目印を出さない
  const dirty =
    draft !== null &&
    saved.data !== undefined &&
    JSON.stringify(draft) !== JSON.stringify(saved.data)
  // 保存と書き出しはレシピも保存するので, 編集中の目印を外す
  // 書き出しの欄の「学習できる形にする手順を作る」は, 作った手順のレシピを渡して保存まで済ませる
  const save = useMutation({
    mutationFn: (next: Recipe) => api.saveRecipe(sourceId, next),
    onSuccess: (data, sent) => {
      queryClient.setQueryData(['recipe', sourceId], data)
      // 保存の間に編集した下書きは残す (送った物と同じときだけ編集中の目印を外す)
      if (JSON.stringify(latest.current) === JSON.stringify(sent)) setDraft(null)
      onProgressChange()
    },
  })
  const exporter = useMutation({
    mutationFn: () => api.exportDataset(sourceId, recipe!, name, overwrite),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['datasets'] })
      void queryClient.invalidateQueries({ queryKey: ['recipe', sourceId] })
      setDraft(null)
      onProgressChange()
    },
  })
  // 今のレシピの全ての手順の後の様子が届いたときの列と残る欠損 (届くまでと, 手順が失敗する間は null)
  const after = useMemo<AfterSteps | null>(() => {
    const data = finalPreview.data
    if (!data || finalPreview.isPlaceholderData) return null
    if (JSON.stringify(pending.recipe) !== JSON.stringify(recipe)) return null
    return {
      columns: data.after.columns.map((item) => item.name),
      missing: data.missing_columns ?? [],
    }
  }, [finalPreview.data, finalPreview.isPlaceholderData, pending.recipe, recipe])
  // 既にある手順は候補から除く (押すたびに同じ手順が増えないように). 手順があれば, 手順を
  // 通した後の様子が届くまで候補を出さない (前の手順で消した列への手順を足さないため)
  const suggestions = useMemo(() => {
    if ((recipe?.steps.length ?? 0) > 0 && after === null) return []
    // 正解の列の並びと他の入力の列は, 手順で消したり番号にしたりすると書き出せないので,
    // 候補を出さない (ロボットの実演では, 初めのレシピに要る手順が入っている)
    if (recipe?.targets) return []
    // 式は書き出した値をそのまま使うので, 値や列を変える手順を勧めない
    if (formula) return []
    // 手順の名前と対象の列が同じものは, 引数が違っても既にあるとみなす
    const keyOf = (step: RecipeStep) =>
      JSON.stringify([step.op, step.columns ?? step.column ?? null])
    const present = new Set((recipe?.steps ?? []).map(keyOf))
    // 入力データに足した表の列の手順は「書き出す入力データ」の欄で決める. 分析は表の値を文字のまま見ているので,
    // 数の列にも番号にする手順などを勧めてしまう
    return suggestSteps(
      profile.findings.filter(
        ({ columns: [name] }) => !name || !recipe || columnUse(recipe, name) === null,
      ),
      target,
      profile.columns,
      profile.overview.roles,
      recipe?.task ?? null,
      after,
    ).filter((step) => !present.has(keyOf(step)))
  }, [profile, target, recipe, after, formula])
  const infoOf = (op: string) => steps.find((item) => item.op === op)
  // 学習に使う列のうち, 目的変数を決める列 (今のレシピの全ての手順の後の様子が届いたときだけ.
  // 残る間は決めてほしいことに出し, 学習のプロジェクトへ書き出せない)
  const decisive = useMemo(() => {
    const data = finalPreview.data
    if (!data || finalPreview.isPlaceholderData) return []
    if (JSON.stringify(pending.recipe) !== JSON.stringify(recipe)) return []
    return data.decisive_columns ?? []
  }, [finalPreview.data, finalPreview.isPlaceholderData, pending.recipe, recipe])
  // 系列を分ける列の問い (目的変数を決める列と同じく, 今のレシピの様子が届いたときだけ)
  const series = useMemo(() => {
    const data = finalPreview.data
    if (!data || finalPreview.isPlaceholderData) return null
    if (JSON.stringify(pending.recipe) !== JSON.stringify(recipe)) return null
    return data.series ?? null
  }, [finalPreview.data, finalPreview.isPlaceholderData, pending.recipe, recipe])
  // 問題の相手をまとめる列 (グループの列にする選択肢を, 問題で決めた列と食い違わせない)
  const problemGroup = finalPreview.data?.problem_group
  // 全ての手順の後の様子が届いたときだけ, 要点に知らせる (届くまでは前の数のまま)
  const decisiveKey =
    finalPreview.data &&
    !finalPreview.isPlaceholderData &&
    JSON.stringify(pending.recipe) === JSON.stringify(recipe)
      ? JSON.stringify(decisive.map((item) => item.column))
      : null
  // 親が描き直すたびに関数が替わっても, 数が変わったときだけ知らせる
  const decisiveReport = useRef(onDecisive)
  useEffect(() => {
    decisiveReport.current = onDecisive
  })
  useEffect(() => {
    if (decisiveKey !== null) decisiveReport.current?.(JSON.parse(decisiveKey) as string[])
  }, [decisiveKey])
  const [decided, decide] = useDecided(sourceId)
  const decisions = useMemo(
    () =>
      recipe
        ? findDecisions({
            profile,
            recipe,
            kind,
            target,
            loader,
            options,
            decided,
            decisive,
            problemGroup,
            series,
            textTarget,
            noTarget,
            formula,
          })
        : [],
    [
      profile,
      recipe,
      kind,
      target,
      loader,
      options,
      decided,
      decisive,
      problemGroup,
      series,
      textTarget,
      noTarget,
      formula,
    ],
  )
  // 決めてほしいことが残るときの, 書き出す前に決めてほしい旨の文
  const undecided = undecidedNote(decisions.length)
  // 問題から開いている間は, 残っている件を backend に送る. 進捗が, 残る間は書き出しを
  // 勧めず済みにしないため (決めた目印はブラウザにだけあり, backend からは分からない).
  // 記録が変わったときだけ進捗を再取得する. 失敗したら次に変わったときに送り直す
  const undecidedKey =
    checking && !waiting && recipe ? JSON.stringify(undecidedRecords(decisions)) : null
  const reportedUndecided = useRef<string | null>(null)
  useEffect(() => {
    if (undecidedKey === null || undecidedKey === reportedUndecided.current) return
    reportedUndecided.current = undecidedKey
    api.saveUndecided(sourceId, JSON.parse(undecidedKey) as { id: string; title: string }[]).then(
      (result) => {
        if (result.changed) onProgressChange()
      },
      () => {
        reportedUndecided.current = null
      },
    )
  }, [undecidedKey, sourceId, onProgressChange, api])

  // 既定で済まないので ① に出す前処理の欄. 一度 ① に出したら, 開き直すまで ① に置いたままにする
  // (直して保存した途端に欄が ② へ移り, 見ていた所が消えないように)
  const [held, setHeld] = useState<Record<keyof Unsettled, boolean>>({
    split: false,
    steps: false,
    items: false,
  })
  // ② のたたんだ行に足す, 既定から変えたレシピの項目の数. 問題から始めたデータは, 問題の設定から
  // 作る既定 (始めたときに保存したレシピと同じ) と今のレシピを比べる. 問題から始めていないか,
  // 既定を読めないときは, 保存したレシピと編集中の下書きを比べる
  const problemDefault = useQuery({
    queryKey: ['problem_recipe', sourceId],
    queryFn: () => api.problemRecipe(sourceId),
    enabled: Boolean(problem),
    retry: false,
  })
  const defaultRecipe = problem ? problemDefault.data?.recipe : null
  const changes = defaultRecipe
    ? changedItems(recipe, defaultRecipe)
    : changedItems(draft, saved.data ?? null)
  useEffect(() => {
    onChanges?.(changes)
  }, [changes, onChanges])
  // 読み込み中と読めないときは ① の場所に出す
  const inDecide = (node: ReactNode) =>
    slots ? slots.decide && createPortal(node, slots.decide) : node
  if (saved.error) return inDecide(<ErrorBox error={saved.error} />)
  if (recipe === null) return inDecide(<Spinner />)

  const update = (next: Recipe) => {
    setDraft(followSize(recipe, next))
    save.reset()
    exporter.reset()
  }
  const setSteps = (next: RecipeStep[]) => update({ ...recipe, steps: next })
  const items = recipe.item_steps ?? []
  const setItems = (next: RecipeStep[]) => update({ ...recipe, item_steps: next })
  const kindSteps = itemSteps.filter((item) => item.kind === kind)
  // 正解の手順 (中身のあるデータで目的変数があり, タスクを決めないとき. 手順が残っていれば
  // 外せるように出す). 組む手順は, 書いた手順か, 目的変数に合う手順 (区間の列なら区間の正解の
  // 手順, 正解の音声の列なら正解の音声の手順, 他は正解の文の手順)
  const targetOp = targetStepOf(recipe)?.op ?? targetOpFor(segmentsColumn, target, audioColumns)
  const targetInfo = targetSteps.find((item) => item.op === targetOp)
  const targetFits = targetStepsFit(
    recipe,
    target,
    kind,
    targetInfo?.kinds ?? [],
    profile,
    targetOp,
  )
  // 中身の手順の引数が上限を超えていれば, 送る前に理由を出して試すと書き出すを止める
  // (ファイルの組の書き出しの欄と同じ. API も 422 で止める)
  const limitErrors = media ? itemLimitErrors(items, kindSteps) : []
  const reasons = limitErrors.length > 0 ? 'item-step-reasons' : undefined
  // 中身の手順が無くてもよいか. 式は書き出した値をそのまま使うので, 大きさのそろった画像などは手順
  // 無しで書き出す (文だけは, 番号の並びにする手順が要る)
  // 大きさのそろった組の画像と音声も, 片方だけの値を変えないように, 手順無しで書き出せる
  const partners = partnerChoices(kind, profile)
  // 画像や音声と一緒に置いた表の列. 式で組み立てる問題では, 式で使う列だけ (ほかの列を足しても, 学習の
  // コードは使わない)
  const placed = ((besideReady && beside.data?.columns) || []).filter(
    (column) => !formula || (defaultRecipe && columnUse(defaultRecipe, column.name) !== null),
  )
  // 表から無くなった列も, 外せるように出す (残っていると, 前処理も書き出しも失敗する)
  const lost = lostColumns(kind, profile, recipe)
  const columnsShown =
    lost.length > 0 || (besideReady && (beside.data ? placed.length > 0 : !formula))
  const added = placed.filter((column) => columnUse(recipe, column.name) !== null)
  const marks = readMarks(sourceId)
  // 今のレシピを試した結果か (打っている途中は, 前のレシピの結果が残る)
  const fresh = JSON.stringify(pending.recipe) === JSON.stringify(recipe)
  const plainItems = (formula && kind !== 'text') || plainPair(recipe, kind, profile)
  // 中身の列を持つデータで中身の手順が無いと, 表の情報 (幅, 高さなど) だけが書き出されるので止める
  const emptyItems = media && items.length === 0 && !plainItems
  // 分析から手順を作れない (音声で周波数などが分析に無い) ときは, 手で足す逃げ道を添える
  const emptyItemsReason = emptyItems
    ? autoItemSteps(kind, profile).length > 0
      ? '中身を配列にする手順がありません。「決めてほしいこと」の「分析から作る」を押してから書き出してください'
      : '中身を配列にする手順がありません。分析から手順を作れませんでした。「追加する 1 件ごとの前処理を選ぶ」から手で足してから書き出してください'
    : undefined
  // 選んでいる手順は, 動かした先でも選んだままにする
  const move = (index: number, delta: number) => {
    const next = [...recipe.steps]
    const [item] = next.splice(index, 1)
    next.splice(index + delta, 0, item!)
    if (selected === index) setSelected(index + delta)
    else if (selected === index + delta) setSelected(index)
    setSteps(next)
  }
  const result = preview.data
  const isFinal = upto === recipe.steps.length
  // グループの列で分ける分割 (列が要る). グループの層化は目的の値で層を作るので, 回帰と時系列の
  // 予測では使えない (ML-EDA の load_recipe が止める)
  const grouped = ['group', 'group_time', 'stratified_group'].includes(recipe.split.method)
  const stratifiable = !['regression', 'forecasting'].includes(recipe.task)
  // 列に書いた分け方で分けるか. 今の部品が分け方の列を返さなくても, 選んであれば出す
  const given = recipe.split.method === GIVEN
  const written = writtenSplits(profile, target)
  // 異常の検知は表と時系列だけで, 分割は無作為だけ (ML-EDA の異常の検知の表の決まり)
  const anomaly = recipe.task === 'anomaly'
  const anomalyKind = ANOMALY_KINDS.includes(kind)
  // 効果を見積もるは表と時系列だけで, 分割は層化だけ (ML-EDA の介入の記録の表の決まり)
  const uplift = recipe.task === 'uplift'
  const upliftKind = UPLIFT_KINDS.includes(kind)
  // 価格の最適化は表と時系列だけで, 分割は層化だけ (ML-EDA の値段を変えた記録の表の決まり)
  const priced = recipe.task === 'price'
  const priceKind = PRICE_KINDS.includes(kind)
  // 需要の予測と発注は表と時系列だけで, 分割は時刻の順だけ (ML-EDA の需要の記録の表の決まり)
  const demanded = recipe.task === 'demand'
  const demandKind = DEMAND_KINDS.includes(kind)
  // タスクと合わない分割の欄の下のエラー (出ているものだけ分割の欄から結ぶ)
  const splitErrors = {
    anomaly: anomaly && recipe.split.method !== 'random',
    uplift: uplift && recipe.split.method !== 'stratified',
    price: priced && recipe.split.method !== 'stratified',
    demand: demanded && recipe.split.method !== 'time',
    group: recipe.split.method === 'stratified_group' && !stratifiable,
  }
  const splitDescribed = describedBy(
    ...Object.entries(splitErrors).map(([key, shown]) => shown && `split-error-${key}`),
  )
  // 行の id の列の候補. 分析で欠けも同じ値も無い列だけ (ML-EDA が他の列をエラーにする).
  // 目的の列と, 処置の列, 価格の最適化と需要の予測と発注の列は選べない
  const idColumns = rowIdColumns(
    profile.columns,
    target,
    recipe.treatment,
    recipe.price,
    recipe.cost,
    recipe.product,
    recipe.date,
    recipe.stock,
  )
  // 値段, 原価と在庫の数の列の候補. 数の型 (真偽値を除く. 分析の型は値の少ない整数をカテゴリに
  // するので, 読み込んだ型で見る) の列から目的の列と行の id の列を除く (ML-EDA がエラーにする. 他の
  // 役割の列は選ぶと他の欄の指定を消す)
  const numberColumns = columns.filter(
    (name) =>
      /^(u?int|float)/i.test(profile.columns[name]?.dtype ?? '') &&
      name !== target &&
      name !== recipe.id,
  )
  // 商品の id の列の候補 (価格の最適化と需要の予測と発注). 目的の列と行の id の列を除く
  const productColumns = columns.filter((name) => name !== target && name !== recipe.id)
  // 価格の最適化で, 書けない列を名前で書いた手順のエラー
  const priceErrors = priceStepErrors(recipe)
  // 書き出した価格の最適化のデータセットの説明の price (他のタスクは null)
  const exportedPrice = exporter.data ? priceOf(exporter.data.info) : null
  // 日付の列の候補. 数と真偽値でない列から目的の列と行の id の列を除く (ML-EDA が数か真偽値の
  // 日付の列をエラーにする)
  const dateColumns = columns.filter(
    (name) =>
      !/^(u?int|float|bool)/i.test(profile.columns[name]?.dtype ?? '') &&
      name !== target &&
      name !== recipe.id,
  )
  // 需要の予測と発注で, ML-EDA が止める手順のエラー
  const demandErrors = demandStepErrors(recipe, (op) => infoOf(op)?.fits ?? false)
  // 書き出した需要の予測と発注のデータセットの説明の demand (他のタスクは null)
  const exportedDemand = exporter.data ? demandOf(exporter.data.info) : null
  const exportedMaterials = (
    (exporter.data?.info.materials as { name: string }[] | undefined) ?? []
  ).map((item) => item.name)
  // 処置の列の候補. 目的の列と行の id の列は選べない (ML-EDA がエラーにする)
  const treatmentColumns = columns.filter((name) => name !== target && name !== recipe.id)
  // 書き出した効果の見積もりのデータセットの説明の uplift (他のタスクは null)
  const exportedUplift = exporter.data ? upliftOf(exporter.data.info) : null
  // 時刻で分ける分割を, 時刻の列の無い読み方 (表) で選んだか. 日時の型の列があれば読み方を案内する.
  // 需要の予測と発注は日付の列の欄の列で分けるので案内しない
  const timeSplit =
    !demanded &&
    ['time', 'group_time'].includes(recipe.split.method) &&
    !profile.overview.roles?.time
  const datetimes = Object.entries(profile.columns)
    .filter(([, info]) => looksLikeDatetime(info))
    .map(([name]) => name)
  // 書き出した異常の検知のデータセットの説明の anomaly (他のタスクは null)
  const exportedAnomaly = exporter.data ? anomalyOf(exporter.data.info) : null
  // 分割の後の気付きは重要度つきで出し, 同じ文は注意の並びから除く
  const findings = result?.findings ?? []
  // 数値でない列の注意は, 列の種類と決めてほしいことに合わせて言い換える (文の列に日時の分解を
  // 勧めたり, 決めてほしいことで聞いている列に別の手順を勧めたりしないため)
  const notes = adviseNotes(
    (result?.notes ?? []).filter((note) => !findings.some((item) => item.message === note)),
    profile.columns,
    decisions,
  )
  // 列の型から学習できる形にする手順を作る (手順の欄のボタンと, 書き出しの欄の道で同じ).
  // 手順の欄のボタンは下書きを替えるだけ. 書き出しの欄の道 (persist) は保存まで済ませ,
  // ML-Studio の進みを読み直させる (保存するまで進みの「次にすること」が替わらないため)
  // (正解の列の並びを持つレシピでは作らない. 列の型から作る手順が正解の列まで入力として扱うため.
  // 式で組み立てる問題でも作らない. 標準化などで値の単位が変わり, 式の答えが変わるため)
  // 入力データに足した表の列でも作らない. 分析は表の値を文字のまま見ているので, 数の列を種類の列にしてしまう
  const canMakeTrainable =
    !stale && upliftWait === null && !recipe.targets && !formula && added.length === 0
  const trainableSteps = () =>
    autoRecipe(
      profile.columns,
      target,
      [
        ...profile.findings,
        // 処置の後に決まる列は介入の記録の要約の気付きにある
        ...(uplift ? (upliftSummary.data?.findings ?? []) : []),
      ],
      profile.overview.roles,
      target ? (profile.timeseries?.columns[target]?.period ?? null) : null,
      profile.timeseries?.series_by ?? null,
      profile.timeseries?.interval_seconds ?? null,
      recipe.task,
    )
  // 列の型から作った手順 (今の手順の正解の作り方を決める手順は残す)
  const draftSteps = () => keepAnswerSteps(recipe.steps, trainableSteps())
  const makeTrainable = (persist: boolean) => {
    const made = draftSteps()
    // 保存まで進むときは, 保存することと保存していない変更も一緒に保存することを確かめる
    // (手順が空でも, 保存していない変更があれば確かめる)
    const message = !persist
      ? recipe.steps.length > 0 && '今の手順を、列の型から作った手順に置き換えますか'
      : dirty
        ? '列の型から作った手順に置き換えて、保存していない変更と一緒に保存しますか'
        : recipe.steps.length > 0 && '今の手順を、列の型から作った手順に置き換えて保存しますか'
    // 正解の作り方を決める手順を残すときは, 残す手順の名前も添える
    const keeping = recipe.steps.filter((step) => made.includes(step))
    const note = keeping.some((step) => step.op === 'lead' || step.op === 'condition')
      ? `\n\n次の手順は残します: ${[...new Set(keeping.map((step) => stepName(step.op)))].join('、')}。`
      : ''
    if (message && !window.confirm(message + note)) return
    setSelected(null)
    setSteps(made)
    if (persist) save.mutate({ ...recipe, steps: made })
  }
  // 学習に使う列に残る数値でない列 (今のレシピの全ての手順の後の様子が届いたときだけ見る.
  // 前と後の様子の注意「… は数値ではありません」と同じ判定で, 残る間は書き出しを押せない)
  const previewed =
    result &&
    !preview.isPlaceholderData &&
    pending.upto === recipe.steps.length &&
    JSON.stringify(pending.recipe) === JSON.stringify(recipe)
  const textColumns = previewed ? (result.text_columns ?? []) : []
  // 学習に使う列に残る欠損 (数値でない列と同じく, 残る間は書き出しを押せない. 学習の loss が nan になる)
  const missingColumns = previewed ? (result.missing_columns ?? []) : []
  const untrainable = textColumns.length > 0 || missingColumns.length > 0
  // 分割と手順が既定で済むか. 保存したレシピで判定する (編集中の下書きで判定すると,
  // ② で触っている間に欄が ① へ動くため). 手順を作っても学習できる形にならないかは,
  // 下書きが無く, 今の手順が列の型から作った手順と同じときだけ見る
  const stuck = untrainable && JSON.stringify(recipe.steps) === JSON.stringify(draftSteps())
  const judge = (subject: Recipe, autoStuck: boolean) =>
    unsettledParts({
      recipe: subject,
      timeRole: profile.overview.roles?.time,
      fits: (op) => infoOf(op)?.fits ?? false,
      autoStuck,
      media: media && !plainItems,
      autoItems: media ? autoItemSteps(kind, profile).length : 0,
      // 正解が文の問題か, 区間の列か正解の音声の列を目的変数にしたレシピで, 手順を組めるのに無いとき
      targetMissing:
        (textTarget || segmentTarget || audioTarget) &&
        targetStepOf(subject) === null &&
        targetStepsFit(
          subject,
          target,
          kind,
          targetSteps.find((item) => item.op === targetOpFor(segmentsColumn, target, audioColumns))
            ?.kinds ?? [],
          profile,
          targetOpFor(segmentsColumn, target, audioColumns),
        )
          ? segmentTarget
            ? 'segments'
            : audioTarget
              ? 'audio'
              : 'text'
          : null,
    })
  if (saved.data) {
    const found = judge({ ...saved.data, target }, draft === null && stuck)
    const next = {
      split: held.split || found.split !== null,
      steps: held.steps || found.steps !== null,
      items: held.items || found.items !== null,
    }
    if (next.split !== held.split || next.steps !== held.steps || next.items !== held.items)
      setHeld(next)
  }
  // ① に出した欄の頭に出す理由の文. 今のレシピ (編集中の下書き) で判定し, 直した欄では消す
  const placeReasons = judge(recipe, stuck)
  const reasonLine = (part: keyof Unsettled) => {
    const text = held[part] ? placeReasons[part] : null
    return text && <p className="mb-3 text-sm text-warning-text">{text}</p>
  }
  // 式で使う値の単位を変える手順 (止めないが, 求めた値の単位も変わることを書き出す所で伝える)
  const unitChanges = previewed ? (result.unit_changes ?? []) : []
  // 下書きが学習できる形 (数値でない列も欠損も残らない) で, 書き出せば手順も保存して段階が済みになる
  const trainableDraft = checking && dirty && Boolean(previewed) && !untrainable
  // 開いたときに自動で学習できる形にするか. ML-Studio の進捗の次にすることが, このデータの
  // 「学習できる形にする手順を作る」で, 保存していない変更が無く, 数値でない列か欠損が残るとき
  const nextStep = progress.data?.next
  const autoReady =
    checking &&
    !waiting &&
    canMakeTrainable &&
    !dirty &&
    !save.isPending &&
    untrainable &&
    nextStep?.label === TRAINABLE_LABEL &&
    (nextStep.path ?? '').startsWith(`/sources/${sourceId}?`)
  // 決めてほしいことが残る間は自動で作らない (文の列の削除など, ユーザーが決める前に手順を
  // 作って保存しないため). 今の手順と作る手順のどちらで残っても作らない. 全て決めた後に,
  // 置き換えても失うものが無いときだけ, 確認せずに作って保存する
  const autoMake = (onMade: () => void) => {
    if (decisions.length > 0) return false
    const made = draftSteps()
    // 今の手順を全て残すか, 置き換えても失うものが無いときだけ
    const kept = recipe.steps.every((step) => made.includes(step))
    if (!kept && !replacesSafely(recipe.steps, made)) return false
    const next = { ...recipe, steps: made }
    const remaining = findDecisions({
      profile,
      recipe: next,
      kind,
      target,
      loader,
      options,
      decided,
      decisive,
    })
    if (remaining.length > 0) return false
    setSelected(null)
    setSteps(made)
    save.mutate(next, { onSuccess: onMade })
    return true
  }
  // 前処理の欄. 目的と分割, 手順, 1 件ごとの前処理は, 既定で済まないときだけ ① に出す
  // 目的と分割の欄
  const splitCard = (
    <>
      <Card title="目的と分割">
        {reasonLine('split')}
        {/* 長い選択肢の文で欄がカードの外へ広がらないように, 右の列は幅を超えない */}
        <div className="grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[7rem_minmax(0,1fr)] sm:items-center sm:gap-2">
          <span className="text-ink-3">目的変数</span>
          <span>
            {recipe.targets ? (
              profile.demonstrations ? (
                actionsText(profile.demonstrations)
              ) : (
                `${recipe.targets.length} 列`
              )
            ) : (
              <span className="font-mono">{target ?? '-'}</span>
            )}
            {/* 目的変数を使わない問題は要点に目的変数の欄が無いので, 選ぶ所を案内しない.
                役割を読み終えるまでは添えない (読む間に違う案内を出さないため) */}
            {!target && !recipe.targets && !(Boolean(problem) && linked.isPending) && (
              <span className="text-xs text-ink-3">
                {grouping
                  ? ' (クラスタリングでは使いません)'
                  : formula
                    ? ' (式で組み立てる問題では使いません)'
                    : hasPartner(recipe, kind, profile)
                      ? ' (組の相手を正解に使うので、選ばなくてもかまいません)'
                      : ' (上の欄で選びます)'}
              </span>
            )}
          </span>
          <label htmlFor="task" className="text-ink-3">
            タスク
          </label>
          <select
            id="task"
            value={recipe.task}
            onChange={(event) => update(withTask(recipe, event.target.value))}
            className="h-8 rounded border border-line bg-surface px-2 w-full min-w-0"
          >
            {RECIPE_TASKS.map((value) => (
              <option
                key={value}
                value={value}
                disabled={
                  // 正解の列の並びは, 今のタスク (回帰) だけで使える (ML-EDA が他をエラーにする)
                  (recipe.targets !== undefined && value !== recipe.task) ||
                  (value === 'anomaly' && !anomalyKind && !anomaly) ||
                  (value === 'uplift' && !upliftKind && !uplift) ||
                  (value === 'price' && !priceKind && !priced) ||
                  (value === 'demand' && !demandKind && !demanded)
                }
              >
                {(value === 'anomaly' && !anomalyKind) ||
                (value === 'uplift' && !upliftKind) ||
                (value === 'price' && !priceKind) ||
                (value === 'demand' && !demandKind)
                  ? `${taskName(value)} (表と時系列だけ)`
                  : taskName(value)}
              </option>
            ))}
          </select>
          <label htmlFor="split" className="text-ink-3">
            分割
          </label>
          <select
            id="split"
            aria-invalid={splitDescribed !== undefined || undefined}
            aria-describedby={splitDescribed}
            value={recipe.split.method}
            onChange={(event) => {
              if (event.target.value === GIVEN) {
                update(withGivenSplit(recipe, kind, written[0]!))
                return
              }
              const split: Recipe['split'] = { ...recipe.split, method: event.target.value }
              // 分けないときはグループの列の欄を出さないので, 隠れたまま残さない. 分け方の列は, グルー
              // プの列には使えない
              if (split.method === 'none' || given) delete split.column
              delete split.from_train
              // 時刻の列の欄は時刻で分けるときだけ出す. 時系列として読まないなら, 空の欄に
              // 日時に見える最初の列を入れる
              if (!['time', 'group_time'].includes(split.method)) delete split.time
              else if (!split.time && !profile.overview.roles?.time && datetimes[0])
                split.time = datetimes[0]
              update({ ...recipe, split })
            }}
            className="h-8 rounded border border-line bg-surface px-2 w-full min-w-0"
          >
            <option
              value="random"
              disabled={(uplift || priced || demanded) && recipe.split.method !== 'random'}
            >
              {splitMethodName('random')}
            </option>
            {/* 名前は ML-EDA の表から引き, 括弧の中にこの画面での意味を添える */}
            {(
              [
                [
                  'stratified',
                  uplift
                    ? '処置で層を作る'
                    : priced
                      ? '値段の区分で層を作る'
                      : 'クラスの割合を保つ',
                ],
                ['time', demanded ? '発注を決める日の順' : '最後を検証用に'],
                ['group', ''],
                ['group_time', '新しい相手を検証用に'],
              ] as const
            ).map(([value, note]) => (
              <option
                key={value}
                value={value}
                disabled={
                  (anomaly ||
                    ((uplift || priced) && value !== 'stratified') ||
                    (demanded && value !== 'time')) &&
                  recipe.split.method !== value
                }
              >
                {note ? `${splitMethodName(value)} (${note})` : splitMethodName(value)}
              </option>
            ))}
            <option
              value="stratified_group"
              disabled={
                (!stratifiable || anomaly || uplift || priced || demanded) &&
                recipe.split.method !== 'stratified_group'
              }
            >
              {`${splitMethodName('stratified_group')} (${
                stratifiable ? 'クラスの割合を保つ' : '回帰と時系列では使えない'
              })`}
            </option>
            {(profile.splits || given) && (
              <option
                value={GIVEN}
                disabled={
                  (written.length === 0 || anomaly || uplift || priced || demanded) && !given
                }
              >
                {written.length > 0 || given
                  ? splitMethodName(GIVEN)
                  : `${splitMethodName(GIVEN)} (train、test などと書いた列が無い)`}
              </option>
            )}
            <option
              value="none"
              disabled={(anomaly || uplift || priced || demanded) && recipe.split.method !== 'none'}
            >
              {splitMethodName('none')}
            </option>
          </select>
          {/* 異常の検知は正常の行を無作為に分け, 異常の行を検証用とテスト用に配る (ML-EDA は
                他の分け方を load_recipe で止める) */}
          {splitErrors.anomaly && (
            <div className="sm:col-start-2">
              <FieldError id="split-error-anomaly">
                {`異常の検知の分割は${splitMethodName('random')}だけです (正常の行を無作為に分け、異常の行を検証用とテスト用に置くため)。分割を${splitMethodName('random')}にしてください`}
              </FieldError>
            </div>
          )}
          {/* 効果を見積もるは処置で層を作り, 全ての分割に処置の群と対照の群を置く (ML-EDA は
                他の分け方を load_recipe で止める) */}
          {splitErrors.uplift && (
            <div className="sm:col-start-2">
              <FieldError id="split-error-uplift">
                {`「効果を見積もる」の分割は${splitMethodName('stratified')}だけです (処置で層を作り、全ての分割に処置群と対照群を置くため)。分割を${splitMethodName('stratified')}にしてください`}
              </FieldError>
            </div>
          )}
          {/* 価格の最適化は値段の区分で層を作り, 値段の高い行と低い行を全ての分割に置く (ML-EDA
                は他の分け方を load_recipe で止める) */}
          {splitErrors.price && (
            <div className="sm:col-start-2">
              <FieldError id="split-error-price">
                {`価格の最適化の分割は${splitMethodName('stratified')}だけです (値段の区分で層を作り、値段の高い行と低い行を全ての分割に置くため)。分割を${splitMethodName('stratified')}にしてください`}
              </FieldError>
            </div>
          )}
          {/* 需要の予測と発注は発注を決める日の順に分け, 先の期間が後の分割に入らないようにする
                (ML-EDA は他の分け方を load_recipe で止める) */}
          {splitErrors.demand && (
            <div className="sm:col-start-2">
              <FieldError id="split-error-demand">
                {`需要の予測と発注の分割は${splitMethodName('time')}だけです (発注を決める日の順に分け、学習用の正解に検証用の日の販売数が入らないようにするため)。分割を${splitMethodName('time')}にしてください`}
              </FieldError>
            </div>
          )}
          {/* タスクを変えてグループの層化が残った場合 (ML-EDA は load_recipe で止める) */}
          {splitErrors.group && (
            <div className="sm:col-start-2">
              <FieldError id="split-error-group">
                {`${splitMethodName('stratified_group')}は回帰と時系列の予測では使えません (目的の値で層を作れないため)。${splitMethodName('group')}か${splitMethodName('group_time')}を選ぶか、タスクを分類にしてください`}
              </FieldError>
            </div>
          )}
          {/* 時系列として読まない表と文は, 時刻で分ける日時の列を選ぶ (ML-EDA の split.time).
                日時に見える列を先に並べる */}
          {/* 時系列として読んだので外した時刻の列の指定 (黙って外さないように出す) */}
          {staleTime && (
            <p role="status" className="sm:col-start-2 text-xs text-ink-2">
              {`${paramName('time')}「${staleTime}」の指定を外しました。時系列として読むときは、読み方の日時の列の順に分けます。`}
            </p>
          )}
          {timeSplit && (
            <>
              <label htmlFor="split-time" className="text-ink-3">
                {paramName('time')}
              </label>
              <select
                id="split-time"
                aria-invalid={!recipe.split.time || undefined}
                aria-describedby={recipe.split.time ? undefined : 'split-time-error'}
                value={recipe.split.time ?? ''}
                onChange={(event) => {
                  const split: Recipe['split'] = { ...recipe.split, time: event.target.value }
                  if (!split.time) delete split.time
                  update({ ...recipe, split })
                }}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">選ぶ…</option>
                {[...datetimes, ...columns.filter((name) => !datetimes.includes(name))].map(
                  (column) => (
                    <option key={column} value={column}>
                      {datetimes.includes(column) ? column : `${column} (日時に見えません)`}
                    </option>
                  ),
                )}
                {/* 今のデータに無い列 (読み方を変えたなど) も, 選んだままと分かるように出す */}
                {recipe.split.time && !columns.includes(recipe.split.time) && (
                  <option value={recipe.split.time}>{recipe.split.time}</option>
                )}
              </select>
              {!recipe.split.time && (
                <div className="sm:col-start-2">
                  <FieldError id="split-time-error">
                    {`${paramName('time')}を選んでください。選んだ列の順で、新しい行を検証用とテスト用に分けます。`}
                  </FieldError>
                </div>
              )}
            </>
          )}
          {/* 列に書いた分け方では, 全体の割合を決めない */}
          {given && (
            <GivenSplitFields
              split={recipe.split}
              written={written}
              columns={columns}
              formula={Boolean(formula)}
              onColumn={(item) => update(withGivenSplit(recipe, kind, item))}
              onChange={(split) => update({ ...recipe, split })}
            />
          )}
          {(given ? [] : (['valid', 'test'] as const)).map((key) => (
            <div key={key} className="contents">
              <label htmlFor={`split-${key}`} className="text-ink-3">
                {key === 'valid' ? '検証用の割合' : 'テスト用の割合'}
              </label>
              <input
                id={`split-${key}`}
                type="number"
                step="0.05"
                min="0"
                max="0.9"
                value={recipe.split[key] ?? 0}
                onChange={(event) =>
                  update({
                    ...recipe,
                    split: {
                      ...recipe.split,
                      [key]: event.target.value === '' ? 0 : Number(event.target.value),
                    },
                  })
                }
                className="h-8 w-24 rounded border border-line bg-surface px-2"
              />
            </div>
          ))}
          {/* グループの列は group, group_time, stratified_group の分割に使い (要る), 他の分割では
                分割をまたぐ重なりを確認する (任意)
                (分けないときは重なりが無いので出さない) */}
          {recipe.split.method !== 'none' && !given && (
            <>
              <label htmlFor="split-column" className="text-ink-3">
                グループの列
                {!grouped && (
                  <span className="block text-xs"> (任意。分割をまたぐ重なりを確認する)</span>
                )}
              </label>
              <select
                id="split-column"
                value={recipe.split.column ?? ''}
                onChange={(event) => {
                  // 空を選んだら列の指定を消す (古い列で重なりを確かめ続けないように)
                  const split: Recipe['split'] = { ...recipe.split, column: event.target.value }
                  if (!split.column) delete split.column
                  update({ ...recipe, split })
                }}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">{grouped ? '選ぶ…' : '-'}</option>
                {columns.map((column) => (
                  <option key={column}>{column}</option>
                ))}
                {/* 今のデータに無い列 (読み方を変えたなど) も, 選んだままと分かるように出す */}
                {recipe.split.column && !columns.includes(recipe.split.column) && (
                  <option value={recipe.split.column}>{recipe.split.column}</option>
                )}
              </select>
            </>
          )}
          {/* 正解の欠けた行は目的の列がある場合だけ選ぶ (ML-EDA の split.unlabeled) */}
          {target && (
            <>
              <label htmlFor="split-unlabeled" className="text-ink-3">
                正解の無い行
              </label>
              <select
                id="split-unlabeled"
                aria-describedby="split-unlabeled-help"
                value={recipe.split.unlabeled ?? 'drop'}
                disabled={
                  !canKeepUnlabeled(recipe, profile.columns[target], profile.overview.sampled)
                }
                onChange={(event) =>
                  update(withUnlabeled(recipe, event.target.value as UnlabeledMode))
                }
                className="h-8 rounded border border-line bg-surface px-2 disabled:opacity-60"
              >
                <option value="drop">{unlabeledName('drop')}</option>
                <option value="keep">{unlabeledName('keep')}</option>
                {/* 正常と見なすは異常の検知だけ (ML-EDA が他のタスクでエラーにする) */}
                {(anomaly || recipe.split.unlabeled === 'normal') && (
                  <option value="normal">{unlabeledName('normal')}</option>
                )}
              </select>
              <p id="split-unlabeled-help" className="sm:col-span-2 text-xs text-ink-3">
                {profile.columns[target] &&
                  `目的変数の無い行: ${formatNumber(profile.columns[target].missing)} 行${
                    profile.overview.sampled ? ' (間引いて分析した行で)' : ''
                  }. `}
                {demanded
                  ? `予測期間の合計の分からない発注を決める日の行 (記録の終わりの近くの日と、予測期間に欠損日のある日) を、削除するか unlabeled の分割に残すかを選びます。残した行は学習・評価に使わず、推論と同じ前処理をかけて取っておきます (記録の最後の日の近くは${STAGE_NAMES.infer}の段階で発注の数を決める行と同じ形です)。`
                  : uplift || priced
                    ? `${uplift ? '結果' : '販売数'}に欠損のある行を、削除するか unlabeled の分割に残すかを選びます。残した行は学習・評価に使わず、推論と同じ前処理をかけて取っておきます。`
                    : anomaly
                      ? `「${unlabeledName('normal')}」は正解の列が空の行を正常 (正解 0) として扱い、正常の行と同じく学習用、検証用、テスト用に分けます。異常の行にだけ 1 を入れた表で選びます。空の行を学習に使わずに別に取っておく場合は「${unlabeledName('keep')}」を選びます。`
                      : '半教師あり学習や異常の検知のように、正解の無い行も学習に使う場合は残します。train、valid、test の中身は変わらず、残した行には学習用で当てはめた前処理をかけます。'}
              </p>
            </>
          )}
          {/* 処置の列と結果の種類は効果を見積もるだけ (ML-EDA のレシピの treatment と outcome) */}
          {uplift && (
            <>
              <label htmlFor="treatment" className="text-ink-3">
                処置の列
              </label>
              <select
                id="treatment"
                aria-describedby="treatment-help"
                value={recipe.treatment ?? ''}
                onChange={(event) => update(withTreatment(recipe, event.target.value))}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">選ぶ…</option>
                {treatmentColumns.map((column) => (
                  <option key={column}>{column}</option>
                ))}
                {/* 候補でない列 (今のデータに無いなど) も, 選んだままと分かるように出す */}
                {recipe.treatment && !treatmentColumns.includes(recipe.treatment) && (
                  <option value={recipe.treatment}>{recipe.treatment}</option>
                )}
              </select>
              <label htmlFor="outcome-kind" className="text-ink-3">
                結果の種類
              </label>
              <select
                id="outcome-kind"
                value={recipe.outcome ?? ''}
                onChange={(event) =>
                  update(withOutcome(recipe, event.target.value as UpliftOutcome | ''))
                }
                className="h-8 rounded border border-line bg-surface px-2 w-full min-w-0"
              >
                <option value="">値から決める</option>
                {UPLIFT_OUTCOMES.map((outcome) => (
                  <option key={outcome} value={outcome}>
                    {outcomeName(outcome)}
                  </option>
                ))}
              </select>
              <p id="treatment-help" className="sm:col-span-2 text-xs text-ink-3">
                処置の列は行動した (クーポンを配った) 行が 1 か真、しなかった行が 0 か偽の列です。 1
                の行を処置群、0 の行を対照群と呼びます。学習に使う列から除き、全ての分割に 0 と 1
                で残します。処置は無作為に配った記録を前提にします。{' '}
                {target
                  ? '目的変数は結果の列 (買ったか、または買った額) です。'
                  : '上で結果の列 (買ったか、または買った額) を目的変数に選んでください。'}
              </p>
            </>
          )}
          {/* 値段, 原価, 商品の id の列は価格の最適化だけ (ML-EDA のレシピの price, cost, product) */}
          {priced && (
            <>
              <label htmlFor="price-price" className="text-ink-3">
                値段の列
              </label>
              <select
                id="price-price"
                aria-describedby="price-help"
                value={recipe.price ?? ''}
                onChange={(event) => update(withPriceRole(recipe, 'price', event.target.value))}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">選ぶ…</option>
                {numberColumns.map((column) => (
                  <option key={column}>{column}</option>
                ))}
                {/* 候補でない列 (今のデータに無いなど) も, 選んだままと分かるように出す */}
                {recipe.price && !numberColumns.includes(recipe.price) && (
                  <option value={recipe.price}>{recipe.price}</option>
                )}
              </select>
              <p id="price-help" className="sm:col-span-2 text-xs text-ink-3">
                {
                  '値段の列は売ったときの値段 (0 より大きい数) の列です。学習に使う列の最後に残し、候補の値段に変えて販売数を予測します。値段は試しに変えた記録 (無作為に近い) を前提にします。'
                }
                {target
                  ? '目的変数は販売数の列 (その値段での販売数。0 以上の数) です。'
                  : '上で販売数の列 (その値段での販売数。0 以上の数) を目的変数に選んでください。'}
              </p>
              <label htmlFor="price-cost" className="text-ink-3">
                原価の列
              </label>
              <select
                id="price-cost"
                aria-describedby="cost-help"
                value={recipe.cost ?? ''}
                onChange={(event) => update(withPriceRole(recipe, 'cost', event.target.value))}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">-</option>
                {numberColumns.map((column) => (
                  <option key={column}>{column}</option>
                ))}
                {/* 候補でない列 (今のデータに無いなど) も, 選んだままと分かるように出す */}
                {recipe.cost && !numberColumns.includes(recipe.cost) && (
                  <option value={recipe.cost}>{recipe.cost}</option>
                )}
              </select>
              <p id="cost-help" className="sm:col-span-2 text-xs text-ink-3">
                {
                  '原価は商品 1 つを仕入れるか作るのにかかる値段 (0 以上の数) です。利益は (値段 − 原価) × 販売数で、原価の列が「-」なら売上で数えます。学習に使う列から除き、全ての分割に元の値で残します。'
                }
              </p>
              <label htmlFor="price-product" className="text-ink-3">
                商品の id の列
              </label>
              <select
                id="price-product"
                aria-describedby="product-help"
                value={recipe.product ?? ''}
                onChange={(event) => update(withPriceRole(recipe, 'product', event.target.value))}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">-</option>
                {productColumns.map((column) => (
                  <option key={column}>{column}</option>
                ))}
                {/* 候補でない列 (今のデータに無いなど) も, 選んだままと分かるように出す */}
                {recipe.product && !productColumns.includes(recipe.product) && (
                  <option value={recipe.product}>{recipe.product}</option>
                )}
              </select>
              <p id="product-help" className="sm:col-span-2 text-xs text-ink-3">
                値段を選ぶ単位の商品を指す列です (同じ商品の行は何行あってもよい)。
                学習に使う列から除き、全ての分割にそのまま残します。商品の特徴は別の列に書きます。
                「-」なら行ごとに値段を選びます。
              </p>
            </>
          )}
          {/* 商品の id, 日付, 在庫の数の列と期間は需要の予測と発注だけ (ML-EDA のレシピの product,
                date, stock, horizon, interval) */}
          {demanded && (
            <DemandFields
              recipe={recipe}
              target={target}
              productColumns={productColumns}
              dateColumns={dateColumns}
              stockColumns={numberColumns}
              onChange={(next) => {
                setSelected(null)
                update(next)
              }}
            />
          )}
          {/* 行の id の列は異常の検知, 効果を見積もる, 価格の最適化と需要の予測と発注だけ
                (行を元の表と突き合わせる。ML-EDA のレシピの id) */}
          {(anomaly || uplift || priced || demanded) && (
            <>
              <label htmlFor="row-id" className="text-ink-3">
                行の id の列
              </label>
              <select
                id="row-id"
                aria-describedby="row-id-help"
                value={recipe.id ?? ''}
                onChange={(event) => update(withRowId(recipe, event.target.value))}
                className="h-8 rounded border border-line bg-surface px-2 font-mono w-full min-w-0"
              >
                <option value="">-</option>
                {idColumns.map((column) => (
                  <option key={column}>{column}</option>
                ))}
                {/* 候補でない列 (今のデータに無い, 欠けか同じ値がある) も, 選んだままと分かるように出す */}
                {recipe.id && !idColumns.includes(recipe.id) && (
                  <option value={recipe.id}>{recipe.id}</option>
                )}
              </select>
              <p id="row-id-help" className="sm:col-span-2 text-xs text-ink-3">
                1 行ごとの番号 (ID) の列です。学習には使わず、
                書き出す全ての分割にそのまま残すので、{' '}
                {uplift
                  ? '行ごとの効果を元の表の行 (顧客) と突き合わせられます。'
                  : priced
                    ? '選んだ値段を元の表の行と突き合わせられます。'
                    : demanded
                      ? '発注の数を元の表の行 (商品と発注を決める日) と突き合わせられます。'
                      : '異常らしいと出た行を元の表の行と突き合わせられます。'}
                候補は、欠損も重複した値も無い列だけです。「-」なら行の順番の番号 row_id
                を付けます。{' '}
                {uplift || priced || demanded
                  ? ''
                  : target
                    ? '目的変数は異常の正解の列 (異常は 1 か真、正常は 0 か偽) です。'
                    : '目的変数が無いので、全ての行を正常と見なします。'}
              </p>
            </>
          )}
        </div>
      </Card>
    </>
  )
  // 課題ごとの欄 (介入の記録, 値段, 需要の要約. 手順を足すボタンを持つので ② に置く)
  const taskCards = (
    <>
      {uplift && (
        <UpliftSummaryCard
          sourceId={sourceId}
          recipe={recipe}
          onDrop={(names) => {
            setSelected(null)
            setSteps([{ op: 'drop_columns', columns: names }, ...recipe.steps])
          }}
        />
      )}
      {priced && <PriceSummaryCard sourceId={sourceId} recipe={recipe} />}
      {demanded && <DemandSummaryCard sourceId={sourceId} recipe={recipe} />}
    </>
  )
  // 手順の欄
  const stepsCard = graph ? (
    <Card title="手順">
      <p className="text-sm text-ink-2">
        グラフのデータは、頂点と辺のつながりを保ったまま書き出します。行の削除や標準化などの手順は使えません。
        {formula && '値を変えて使うときは、式の中で計算してください。'}
      </p>
    </Card>
  ) : (
    <>
      <Card
        name="手順"
        title={`手順 (${recipe.steps.length})`}
        actions={
          <div className="flex flex-wrap gap-2">
            {!recipe.targets && !formula && (
              <Button
                icon={Wand2}
                className={clsx(media && 'hidden')}
                disabled={!canMakeTrainable}
                aria-describedby={
                  stale
                    ? 'recipe-stale-help'
                    : upliftWait
                      ? 'recipe-uplift-help'
                      : checking
                        ? 'recipe-draft-help'
                        : undefined
                }
                onClick={() => makeTrainable(false)}
                title="文や ID の列を削除し、カテゴリをエンコードし、欠損を埋め、標準化する手順を列の型から作ります (時系列は過去の値の列も足します)"
              >
                列の型から手順を作る (下書き)
              </Button>
            )}
            {suggestions.length > 0 && (
              <Button
                icon={Sparkles}
                disabled={stale}
                aria-describedby={stale ? 'recipe-stale-help' : undefined}
                onClick={() => setSteps([...recipe.steps, ...suggestions])}
                title="気付き (ID らしい列、欠損、偏った分布など) に合う手順を足す"
              >
                気付きから {suggestions.length} 手順を足す
              </Button>
            )}
          </div>
        }
      >
        {reasonLine('steps')}
        {/* 前の分析の気付き (前のタスクの正解の欠けなど) で手順を組まないように, 理由を出して待つ */}
        <div role="status">
          {stale && (
            <p id="recipe-stale-help" className="mb-2 text-xs text-ink-2">
              タスクか目的変数を変えたので、分析を求め直しています。終わるまで手順を作れません
            </p>
          )}
          {!stale && upliftWait && (
            <p id="recipe-uplift-help" className="mb-2 text-xs text-ink-2">
              {upliftWait}
            </p>
          )}
        </div>
        {formula && (
          <p className="mb-2 text-xs text-ink-2">
            式は、ここで書き出した値で計算します。標準化などで値を変えると、求めた値の単位も変わります。
          </p>
        )}
        {checking && !media && !recipe.targets && !formula && (
          <p id="recipe-draft-help" className="mb-2 text-xs text-ink-2">
            {
              '「列の型から手順を作る (下書き)」で作った手順は下書きです。「保存と書き出し」の欄で書き出すと、手順も保存して次へ進みます。'
            }
          </p>
        )}
        <ol className="space-y-2">
          {recipe.steps.map((step, index) => (
            <StepEditor
              key={`${index}-${step.op}`}
              step={step}
              index={index}
              count={recipe.steps.length}
              info={infoOf(step.op)}
              target={target}
              columns={columns.filter(
                (name) =>
                  !priceBlockedColumns(recipe, step.op).includes(name) &&
                  !demandBlockedColumns(recipe, step.op).includes(name),
              )}
              active={selected === index}
              onSelect={() => setSelected(selected === index ? null : index)}
              onChange={(next) => {
                // 表の列を足したときに入れた手順は, 直しても, 列を外すと外れるようにする
                if (added.length > 0)
                  writeMarks(sourceId, followStep({ recipe, marks }, index, next))
                setSteps(recipe.steps.map((item, at) => (at === index ? next : item)))
              }}
              onMove={(delta) => move(index, delta)}
              onRemove={() => {
                setSelected(null)
                setSteps(recipe.steps.filter((_, at) => at !== index))
              }}
            />
          ))}
        </ol>
        {/* 値段の列は値段の手順だけで, 原価と商品の id の列は落とす手順だけで書ける (ML-EDA は
              他の手順をエラーにする) */}
        {priceErrors.length > 0 && (
          <ul className="mt-2 space-y-1 text-xs text-critical-text">
            {priceErrors.map((message) => (
              <li key={message}>{message}</li>
            ))}
          </ul>
        )}
        {priced && (
          <p className="mt-2 text-xs text-ink-3">
            {`値段の列 (${recipe.price ?? '未選択'}) の値を変えられる手順は「外れ値の切り詰め」「対数変換」「標準化」「最小最大正規化」だけです (候補の値段にも同じ手順をかけ直すため)。行を絞る「行の絞り込み」「欠損のある行の削除」「重複した行の削除」は値段の列を見てかまいません。他の手順の列の候補には値段の列を出しません。`}
          </p>
        )}
        {/* 需要の予測と発注の lag の書き方と位置, 商品の id と在庫の数の列 (ML-EDA は
              他の書き方をエラーにする) */}
        {demandErrors.length > 0 && (
          <ul className="mt-2 space-y-1 text-xs text-critical-text">
            {demandErrors.map((message) => (
              <li key={message}>{message}</li>
            ))}
          </ul>
        )}
        {demanded && (
          <p className="mt-2 text-xs text-ink-3">
            {`過去の販売数は「ラグと移動平均」で列にします (by に商品の id の列 (${recipe.product ?? '未選択'})、time に日付の列 (${recipe.date ?? '未選択'})、freq に 1D を書き、値を学ぶ手順より前に置きます)。手順は日ごとの行にかけ、その後で発注を決める日の行に絞ります。商品の id と在庫の数の列は、「列の削除」と行を絞る手順の他の候補に出しません。`}
          </p>
        )}
        {recipe.steps.length === 0 && (
          <p className="text-sm text-ink-3">
            {formula
              ? 'まだ手順がありません。足さなくても書き出せます。'
              : 'まだ手順がありません。下で足すか、「気付きから手順を足す」で候補を入れます。'}
          </p>
        )}
        <div className="mt-3 flex gap-2">
          <label className="sr-only" htmlFor="add-step">
            足す手順
          </label>
          <select
            id="add-step"
            value={adding}
            onChange={(event) => setAdding(event.target.value)}
            className="h-8 w-0 min-w-0 flex-1 rounded border border-line bg-surface px-2 text-sm"
          >
            <option value="">足す手順を選ぶ…</option>
            {steps.map((item) => (
              <option key={item.op} value={item.op}>
                {stepName(item.op)} — {item.description}
              </option>
            ))}
          </select>
          <Button
            icon={Plus}
            disabled={!adding}
            onClick={() => {
              setSteps([...recipe.steps, { op: adding }])
              setAdding('')
            }}
          >
            足す
          </Button>
        </div>
      </Card>
    </>
  )
  // 1 件ごとの前処理の欄 (画像, 文, 点群, 音声, 数値の配列)
  const itemsCard = (
    <>
      {media && (
        <Card
          name="1 件ごとの前処理"
          title={`1 件ごとの前処理 (${items.length})`}
          actions={
            // 式の値を変えないよう, 正規化や標準化まで足すボタンは出さない (文は番号の並びにするだけ).
            // 組の画像と音声では, 大きさをそろえる手順だけを作る
            !(formula && kind !== 'text') && (
              <Button
                icon={Wand2}
                onClick={() => {
                  if (
                    items.length === 0 ||
                    window.confirm('今の 1 件ごとの前処理を、分析から作った手順に置き換えますか')
                  ) {
                    // 読めない件があれば, 書き出しで止まらないように表の手順で除く
                    update(withAutoItems(recipe, kind, profile))
                  }
                }}
                title="分析 (最も多い大きさ、語の数、点の数、音声の周波数とチャンネルと長さ、読めない件) から、学習用の配列にする手順を作る"
              >
                学習用の配列にする手順を作る
              </Button>
            )
          }
        >
          {reasonLine('items')}
          <p className="mb-2 text-xs text-ink-3">
            1 件ずつの中身 (画像、文、点群、音声、数値の配列) を学習用の配列にする手順。
            上の表の手順で件を絞った後に、書き出すときにかける
            (値を学ぶ手順は学習用の件で当てはめます)。
          </p>
          <ol className="space-y-2">
            {items.map((step, index) => (
              <StepEditor
                key={`item-${index}-${step.op}`}
                step={step}
                index={index}
                before={items.slice(0, index)}
                count={items.length}
                info={kindSteps.find((item) => item.op === step.op)}
                columns={[]}
                active={false}
                onSelect={() => undefined}
                onChange={(next) => setItems(items.map((item, at) => (at === index ? next : item)))}
                onMove={(delta) => {
                  const next = [...items]
                  const [moved] = next.splice(index, 1)
                  next.splice(index + delta, 0, moved!)
                  setItems(next)
                }}
                onRemove={() => setItems(items.filter((_, at) => at !== index))}
              />
            ))}
          </ol>
          {limitErrors.length > 0 && (
            <ul id="item-step-reasons" className="mt-2 list-disc pl-5 text-xs text-critical-text">
              {limitErrors.map((error) => (
                <li key={error}>{error}</li>
              ))}
            </ul>
          )}
          {kind === 'text' && profile.items?.tokenizers && (
            <TokenizerTable
              comparison={profile.items.tokenizers}
              current={items.find((step) => step.op === 'vocabulary')}
              onUse={(step) => {
                const index = items.findIndex((item) => item.op === 'vocabulary')
                const next = {
                  ...(index >= 0 ? items[index] : {}),
                  ...step,
                  op: 'vocabulary',
                }
                setItems(
                  index >= 0
                    ? items.map((item, at) => (at === index ? next : item))
                    : [...items, next],
                )
              }}
            />
          )}
          <div className="mt-3 flex gap-2">
            <label className="sr-only" htmlFor="add-item-step">
              追加する 1 件ごとの前処理
            </label>
            <select
              id="add-item-step"
              value={addingItem}
              onChange={(event) => setAddingItem(event.target.value)}
              className="h-8 w-0 min-w-0 flex-1 rounded border border-line bg-surface px-2 text-sm"
            >
              <option value="">追加する 1 件ごとの前処理を選ぶ…</option>
              {kindSteps.map((item) => (
                <option key={item.op} value={item.op}>
                  {stepName(item.op)} — {item.description}
                </option>
              ))}
            </select>
            <Button
              icon={Plus}
              disabled={!addingItem}
              onClick={() => {
                setItems(withItemStep(items, addingItem))
                setAddingItem('')
              }}
            >
              足す
            </Button>
          </div>
        </Card>
      )}
      {(partners.length > 0 || columnsShown) && (
        <MaterialsCard
          kind={kind}
          profile={profile}
          recipe={recipe}
          choices={partners}
          infos={itemSteps}
          columnCount={added.length + lost.length}
          onChange={update}
        >
          {beside.isPending && besideReady && <Spinner label="表の列を調べています" />}
          {beside.error && <ErrorBox error={beside.error} />}
          {(placed.length > 0 || lost.length > 0) && (
            <BesideColumns
              kind={kind}
              recipe={recipe}
              columns={placed}
              lost={lost}
              marks={marks}
              draft={defaultRecipe ?? null}
              plain={formula}
              infos={itemSteps}
              issue={fresh && finalPreview.error ? finalPreview.error.message : null}
              onChange={(next, changed) => {
                // 手順の数が変わるので, 途中の手順を選んだままにしない
                setSelected(null)
                if (changed) writeMarks(sourceId, changed)
                update(next)
              }}
            />
          )}
        </MaterialsCard>
      )}
      {targetInfo && target && (targetFits || targetStepOf(recipe)) && (
        <TargetStepsCard
          sourceId={sourceId}
          recipe={recipe}
          target={target}
          info={targetInfo}
          onChange={update}
        />
      )}
    </>
  )
  // 決めてほしいこと, 既定で済まない欄, 保存と書き出しの置き場. クラスタリングの問題では
  // 段階を済みにするのに要らないので ② (① は答えでグループを作ることと書き出しだけ).
  // 役割を初めて読む間はどちらにも無し (読み終えて ① から ② へ動かないように)
  const recipeIn = Boolean(problem) && linked.isPending ? null : grouping ? 'adjust' : 'decide'
  const recipeDecide = (
    <>
      <DecisionsCard
        sourceId={sourceId}
        decisions={decisions}
        onRecipe={(next) => {
          // 変わらない選択 (落とす手順の無い列を残すなど) は下書きにしない
          if (JSON.stringify(next) === JSON.stringify(recipe)) return
          setSelected(null)
          update(next)
        }}
        onDecide={decide}
      />
      {/* 既定で済まない前処理の欄 (触らないと書き出せないか, 段階を済みにできない) */}
      {held.split && splitCard}
      {held.steps && stepsCard}
      {held.items && itemsCard}
      <Card title="保存と書き出し">
        <div className="flex flex-wrap items-center gap-2">
          <Button icon={Save} disabled={save.isPending} onClick={() => save.mutate(recipe)}>
            レシピを保存
          </Button>
          {save.isSuccess &&
            (undecided ? (
              // 保存できても, 決めてほしいことが残るうちは書き出す前に決めてほしい
              <span className="text-xs text-warning-text">保存しました。{undecided}</span>
            ) : (
              <span className="text-xs text-good-text">保存しました</span>
            ))}
          {dirty && (
            <span className="text-xs text-warning-text">
              保存していない変更があります (タブを移っても、読み込み直しても残ります)
            </span>
          )}
          {trainableDraft && (
            <span className="text-xs text-ink-2">書き出すと手順も保存して次へ進みます</span>
          )}
        </div>
        <AutoTrainable
          sourceId={sourceId}
          ready={autoReady && decisions.length === 0}
          run={autoMake}
          undecided={decisions.length}
        />
        {save.error && <ErrorBox error={save.error} />}
        {unitChanges.map((item, index) => (
          <p key={`${index}-${item.op}`} className="mt-2 text-sm text-warning-text">
            {`式は、「${stepName(item.op)}」をした後の ${item.names.join('、')} の値で計算します。求めた値の単位も変わります。`}
          </p>
        ))}
        {checking && (
          <ProjectExport
            sourceId={sourceId}
            recipe={recipe}
            checked={pending.recipe}
            reasons={reasons}
            emptyItemsReason={emptyItemsReason}
            textColumns={textColumns}
            missingColumns={missingColumns}
            writtenColumns={result?.written_columns}
            formula={formula}
            columnsAdded={added.length > 0}
            decisiveColumns={decisive.map((item) => item.column)}
            seriesReason={series?.refused ? series.message : undefined}
            decisions={decisions}
            onMakeTrainable={canMakeTrainable ? () => makeTrainable(true) : undefined}
            makingTrainable={save.isPending}
            paused={waiting}
            onExported={() => {
              // 書き出しはレシピも保存するので, 編集中の目印を外す
              setDraft(null)
              save.reset()
            }}
          />
        )}
        <NamedExportFold fold={recorded}>
          <div className="mt-4 grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[7rem_minmax(0,1fr)] sm:items-center sm:gap-2">
            <label htmlFor="dataset-name" className="text-ink-3">
              データセットの名前
            </label>
            <input
              id="dataset-name"
              value={name}
              onChange={(event) => setName(event.target.value)}
              className="h-8 rounded border border-line bg-surface px-2 font-mono"
            />
            <span className="hidden sm:block" />
            <label className="flex items-center gap-1 text-xs">
              <input
                type="checkbox"
                checked={overwrite}
                onChange={(event) => setOverwrite(event.target.checked)}
              />
              同じ名前があれば上書きする
            </label>
          </div>
          {undecided && (
            <p id="export-undecided" className="mt-3 text-xs text-warning-text">
              {undecided}
            </p>
          )}
          <Button
            // 学習のプロジェクトの記録があれば, 主の書き出しは学習のプロジェクトへ. 決めてほしい
            // ことが残る間は, 決めることが先なので緑にしない (押すと確認してから書き出す).
            // クラスタリングの問題では, 主な操作は ① の書き出しなので緑にしない
            variant={recorded || undecided || grouping ? 'secondary' : mainVariant}
            icon={Upload}
            className="mt-3"
            disabled={
              exporter.isPending ||
              !name ||
              reasons !== undefined ||
              emptyItemsReason !== undefined ||
              Boolean(series?.refused)
            }
            aria-describedby={describedBy(
              reasons,
              emptyItemsReason && 'export-empty-items',
              undecided && 'export-undecided',
            )}
            onClick={() => {
              if (confirmUndecided(decisions)) exporter.mutate()
            }}
          >
            {exporter.isPending ? '書き出し中…' : '学習用に書き出す'}
          </Button>
          {emptyItemsReason && (
            <p id="export-empty-items" className="mt-1 text-xs text-warning-text">
              {emptyItemsReason}
            </p>
          )}
          {exporter.error && (
            <ErrorBox error={exporter.error}>
              {String(exporter.error).includes('既にあります') && (
                <p className="mt-1 text-xs">
                  上書きする場合は「同じ名前があれば上書きする」にチェックを入れてください。
                </p>
              )}
            </ErrorBox>
          )}
          {exporter.data && (
            <div className="mt-3 space-y-2 text-sm">
              <p className="text-good-text">
                書き出しました:{' '}
                <span title={exporter.data.path} className="break-all">
                  {short(exporter.data.path)}
                </span>
              </p>
              <ExportNotes
                notes={adviseNotes(exporter.data.notes ?? [], profile.columns, decisions)}
              />
              {exportedAnomaly && <AnomalyRows summary={exportedAnomaly} />}
              {exportedUplift && <UpliftRows summary={exportedUplift} />}
              {exportedPrice && <PriceRows summary={exportedPrice} />}
              {exportedDemand && <DemandRows summary={exportedDemand} />}
              {exporter.data.hints && (
                <ModelHintsView
                  hints={exporter.data.hints}
                  anomaly={exportedAnomaly !== null}
                  uplift={exportedUplift !== null}
                  price={exportedPrice !== null}
                  demand={exportedDemand !== null}
                  task={exporter.data.info.task}
                />
              )}
              <p className="text-xs text-ink-3">学習のプロジェクトの学習スクリプトでの使い方:</p>
              <pre className="relative overflow-auto rounded bg-surface-2 p-2 text-xs">
                {kind === 'graph'
                  ? graphSnippet(exporter.data.path, exporter.data.info.unit)
                  : exportedMaterials.length > 1
                    ? materialsSnippet(
                        exporter.data.path,
                        (exporter.data.info.splits as Record<string, unknown> | undefined) ?? {},
                        exportedMaterials,
                        Boolean(exporter.data.info.target),
                      )
                    : usageSnippet(
                        exporter.data.path,
                        (exporter.data.info.splits as Record<string, unknown> | undefined) ?? {},
                        media,
                        exportedAnomaly !== null,
                        exportedUplift !== null,
                        exportedPrice !== null,
                        exportedDemand !== null,
                      )}
              </pre>
            </div>
          )}
        </NamedExportFold>
      </Card>
    </>
  )
  // 3 つの欄の中身. ① は書き出しに要るもの, ② は触ると段階のものが変わるもの, ③ は見るだけのもの
  const decidePart = (
    <>
      {/* 初めて読む間だけ. 読み直しの間は確認のカードの中に小さく出す (上に足すと下の欄が動くため) */}
      {waiting && !grouping && !checking && <Spinner label="問題を読んでいます" />}
      {grouping && (
        <GroupDecide
          sourceId={sourceId}
          problem={grouping}
          profile={profile}
          fetching={waiting}
          onGroupsTab={onGroupsTab}
        />
      )}
      {checking && (
        <ProblemCard
          sourceId={sourceId}
          notes={problemNotes}
          outdated={problemNotesOutdated}
          recipe={pending.recipe}
          latest={recipe}
          profile={profile}
          paused={waiting}
          onRecipe={(next) => {
            setSelected(null)
            update(next)
          }}
          onWritten={() => {
            // 反映したレシピはここにも保存したので, 編集中の目印を外す
            setSelected(null)
            setDraft(null)
            save.reset()
            exporter.reset()
          }}
        />
      )}
      {recipeIn === 'decide' && recipeDecide}
    </>
  )
  const adjustPart = (
    <>
      {recipeIn === 'adjust' && recipeDecide}
      {!held.split && splitCard}
      {taskCards}
      {!held.steps && stepsCard}
      {!held.items && itemsCard}
    </>
  )
  const detailPart = (
    <>
      {!graph && (
        <Card
          name="前処理の前と後"
          title={
            selected === null
              ? `全ての手順の後 (${recipe.steps.length} 手順)`
              : `手順 ${selected + 1} (${stepName(recipe.steps[selected]?.op ?? '')}) の前と後`
          }
        >
          {preview.isFetching && <Spinner label="前処理を試しています" />}
          {preview.error && <ErrorBox error={preview.error} />}
          {result && (
            <div className="space-y-4">
              <div className="flex flex-wrap gap-4 text-sm">
                <span>
                  行 {formatNumber(result.before.rows)} → {formatNumber(result.after.rows)}
                </span>
                <span>
                  列 {result.before.columns.length} → {result.after.columns.length}
                </span>
                {result.added.length > 0 && (
                  <span className="text-good-text">足した列 {result.added.length}</span>
                )}
                {result.removed.length > 0 && (
                  <span className="text-critical-text">消えた列: {result.removed.join('、')}</span>
                )}
              </div>
              {!isFinal || recipe.steps.length > 0 ? (
                <>
                  <div>
                    <h3 className="mb-1 text-xs font-semibold text-ink-3">
                      {selected === null ? '最後の手順の前' : '前'}
                    </h3>
                    <FramePreview view={result.before} highlight={result.removed} />
                  </div>
                  <div>
                    <h3 className="mb-1 text-xs font-semibold text-ink-3">後</h3>
                    <FramePreview view={result.after} highlight={result.added} />
                  </div>
                </>
              ) : (
                <FramePreview view={result.after} highlight={[]} />
              )}
              {isFinal && result.splits && (
                <div className="rounded-lg bg-surface-2 p-3 text-sm [overflow-wrap:anywhere]">
                  <div className="mb-1 font-semibold">学習用のデータ</div>
                  <div>
                    分割:{' '}
                    {Object.entries(result.splits)
                      .map(([split, count]) => `${splitLabel(split)} ${formatNumber(count)} 行`)
                      .join('、')}
                  </div>
                  <div>学習に使う列: {result.features?.length ?? 0}</div>
                  {result.classes && result.classes.length > 0 && (
                    <div>クラス: {result.classes.join('、')}</div>
                  )}
                  {result.anomaly && (
                    <div className="mt-2">
                      <AnomalyRows summary={result.anomaly} />
                    </div>
                  )}
                  {result.uplift && (
                    <div className="mt-2">
                      <UpliftRows summary={result.uplift} />
                    </div>
                  )}
                  {result.price && (
                    <div className="mt-2">
                      <PriceRows summary={result.price} />
                    </div>
                  )}
                  {result.demand && (
                    <div className="mt-2">
                      <DemandRows summary={result.demand} />
                    </div>
                  )}
                  {/* 選んだ列などで変わる注意と気付きを, 読み上げにも知らせる */}
                  <div role="status" aria-live="polite">
                    {notes.length > 0 && (
                      <ul className="mt-2 list-disc pl-5 text-warning-text">
                        {notes.map((note) => (
                          <li key={note}>{note}</li>
                        ))}
                      </ul>
                    )}
                    {findings.length > 0 && (
                      <div className="mt-2">
                        <Findings findings={findings} />
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
          <p className="mt-3 text-xs text-ink-3">
            「手順」の欄で手順の番号を押すと、その手順の前と後を見られます
            (もう一度押すと全ての手順の後)。 値を学ぶ手順 (標準化、補完など)
            は学習用のデータだけで当てはめます。
          </p>
        </Card>
      )}
      {media && (
        <ItemPreviewCard sourceId={sourceId} kind={kind} recipe={recipe} reasons={reasons} />
      )}
      <Card title="レシピ" padded>
        <RecipeSummary recipe={recipe} />
      </Card>
    </>
  )
  if (slots) {
    return (
      <>
        {slots.decide && createPortal(decidePart, slots.decide)}
        {slots.adjust && createPortal(adjustPart, slots.adjust)}
        {slots.detail && createPortal(detailPart, slots.detail)}
      </>
    )
  }
  return (
    <div className="space-y-4">
      {decidePart}
      {adjustPart}
      {detailPart}
    </div>
  )
}
