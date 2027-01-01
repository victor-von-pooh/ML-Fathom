import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Fragment, useCallback, useEffect, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'

import { useApi } from '../../api/client'
import type { Material } from '../../api/types'
import { tabPanelProps } from '../../components/common-utils'
import {
  Button,
  Card,
  ErrorBox,
  Fold,
  PageHeader,
  Spinner,
  Tabs,
  VerdictBadge,
  type TabItem,
  type VerdictLevel,
} from '../../components/common'
import { readDraft, useRecipeDraft, writeDraft } from '../../lib/drafts'
import { formatBytes } from '../../lib/format'
import { kindName, levelBadgeName } from '../../lib/names'
import { graphValues, profileFacts, valueNames } from '../../lib/profileFacts'
import { ANOMALY_KINDS, untargetedDraft } from '../../lib/recipe'
import { STAGE_NAMES, belongsToProject, hasUnknownPart, useStage } from '../../lib/stage'
import { UnknownPartBanner } from '../sources/UnknownPart'
import { ColumnsTab } from './ColumnsTab'
import { DataTab } from './DataTab'
import { Findings } from './Findings'
import { GroupsTab } from './GroupsTab'
import { OverviewTab } from './OverviewTab'
import { ProblemReading } from './ProblemReading'
import { ClearHeader } from './ClearHeader'
import { LoaderOptions } from './LoaderOptions'
import { ReshapeSource } from './ReshapeSource'
import { RecipeTab } from './RecipeTab'
import { RelationsTab } from './RelationsTab'
import { SamplesTab } from './SamplesTab'
import { TargetChoice } from './TargetChoice'
import { TimeSeriesTab } from './TimeSeriesTab'
import { ReactionsView } from './ReactionsView'
import { TrajectoryView } from './TrajectoryView'
import { useShortPath } from '../../lib/useShortPath'
import { useDetailPane } from '../../lib/useDetailPane'
import { pointValues, seenPartners } from '../../lib/materials'
import { loaderName } from '../../lib/stepNames'
import { changedOptions, notesOutdated } from '../../lib/options'

type TabId =
  | 'overview'
  | 'columns'
  | 'relations'
  | 'timeseries'
  | 'samples'
  | 'groups'
  | 'data'
  | 'recipe'
  | 'export'

/** 分析のタブでない行き先 (recipe は ② を指し, export は ① の書き出しを指す) */
const PANE_TABS = new Set<TabId>(['recipe', 'export'])

// 群分け (正解の無い表) の群を作れる種類 (ML-EDA の describe_groups が読むもの)
const GROUP_KINDS = new Set(['table', 'timeseries'])

/** 部品の判定から, ML-Quest の LEVEL_BADGES のキーへの対応 (部品の caution は unclear に当たる) */
const LEVEL_BADGE_KEYS: Record<VerdictLevel, string> = {
  good: 'good',
  caution: 'unclear',
  bad: 'bad',
  unknown: 'unknown',
}

/** 1 件ごとに組にしたものの名前の行. 種類が kind と違うものには, 種類も添える */
function PairedNames({
  title,
  items,
  kind,
  unit,
}: {
  title: string
  items: Material[]
  kind: string
  /** 組の数え方か, 値の並び方の文 */
  unit: string
}) {
  return (
    <p className="mt-2 text-sm">
      {title}{' '}
      {items.map((item, index) => (
        <span key={item.name}>
          {index > 0 && '、'}
          <span className="font-mono font-semibold">{item.name}</span>
          {item.kind !== kind && ` (${kindName(item.kind)})`}
        </span>
      ))}{' '}
      <span className="text-xs text-ink-2">
        ({unit}書き出すものは「調整する」の「書き出す入力データ」で選びます)
      </span>
    </p>
  )
}

/** このデータの良し悪しのバッジ (語は ML-Quest の LEVEL_BADGES から読む) */
function DataVerdict({ level }: { level: VerdictLevel }) {
  return (
    <VerdictBadge text={`このデータ: ${levelBadgeName(LEVEL_BADGE_KEYS[level])}`} level={level} />
  )
}

/** 1 つのデータの分析と前処理 */
export function SourcePage() {
  const short = useShortPath()
  const api = useApi()
  const { id = '' } = useParams()
  // 前処理の部品で分かった, 学習に使う列のうち目的変数を決める列 (データごと. 要点の気付きに出す)
  const [decisive, setDecisive] = useState<{ id: string; columns: string[] }>({
    id,
    columns: [],
  })
  // 3 つの欄の中でレシピの部品を描く先 (たたんだまま一度も開いていない欄は null)
  const [decideEl, setDecideEl] = useState<HTMLElement | null>(null)
  const [adjustEl, setAdjustEl] = useState<HTMLElement | null>(null)
  const [detailEl, setDetailEl] = useState<HTMLElement | null>(null)
  // 編集中で保存していないレシピの項目の数 (データごと. ② のたたんだ行の要約に足す)
  const [recipeChanges, setRecipeChanges] = useState({ id, count: 0 })
  const onRecipeChanges = useCallback(
    (count: number) =>
      setRecipeChanges((prev) => (prev.id === id && prev.count === count ? prev : { id, count })),
    [id],
  )
  const [search, setSearch] = useSearchParams()
  const queryClient = useQueryClient()
  const sources = useQuery({ queryKey: ['sources'], queryFn: api.listSources })
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  const source = sources.data?.find((item) => item.id === id)
  // 開いたデータが選んだ問題から始めたものでなければ食い違いを出す. 一覧を読めなかったとき
  // (失敗でも前の値が残るので isError を見る) と, 選んでいないときは出さない
  const { project, part } = useStage()
  const navigate = useNavigate()
  const mismatch =
    project !== null &&
    !sources.isError &&
    source !== undefined &&
    !belongsToProject(source, project, part)
  // 段を選ぶ前に始めたデータは, 食い違いの代わりに段を決めるボタンを出す
  const unknownPart =
    project !== null &&
    part != null &&
    !sources.isError &&
    source !== undefined &&
    hasUnknownPart(source, project, part)
      ? part
      : null
  const banner =
    unknownPart !== null && source !== undefined ? (
      <UnknownPartBanner source={source} part={unknownPart} />
    ) : (
      mismatch && (
        <div role="status" className="mb-4 flex flex-wrap items-center gap-3 text-sm text-ink-2">
          <p>開いているデータは選んだ問題のものではありません。</p>
          <Button onClick={() => void navigate('/')}>データの一覧へ</Button>
        </div>
      )
    )
  // 前処理のタスク (編集中のレシピ, 無ければ保存したレシピ) が異常の検知なら,
  // 分析で異常の正解の数も数える
  const [draft] = useRecipeDraft(id)
  const anomalyKind = source !== undefined && ANOMALY_KINDS.includes(source.kind)
  const saved = useQuery({
    queryKey: ['recipe', id],
    queryFn: () => api.recipe(id),
    enabled: anomalyKind && !draft,
  })
  const task = anomalyKind && (draft ?? saved.data)?.task === 'anomaly' ? 'anomaly' : undefined
  // 始めた問題の役割 (RecipeTab と同じクエリのキー. クラスタリングなら見出しの下の文を替える)
  const linked = useQuery({
    queryKey: ['group_problem', id, 'recipe'],
    queryFn: () => api.groupProblem(id),
    enabled: Boolean(source?.problem) && GROUP_KINDS.has(source?.kind ?? ''),
    retry: false,
    gcTime: 0,
  })
  const grouping = Boolean(source?.problem) && Boolean(linked.data?.group)
  // 役割を読んでいる間 (要点の目的変数の欄を出してから消さないよう, 読み終えるまで出さない)
  const roleLoading =
    Boolean(source?.problem) && GROUP_KINDS.has(source?.kind ?? '') && linked.isPending
  // 式で組み立てる問題から始めたデータも, クラスタリングと同じく目的変数を使わない
  const formula = source?.problem_formula ?? false
  const profile = useQuery({
    queryKey: ['profile', id, source?.target ?? null, task ?? null],
    queryFn: () => api.profile(id, task),
    // 記録した軌跡とランキングの反応の表は表として分析せず, それぞれの要約を出す.
    // 保存したレシピを読む間は待つ (タスクの違う分析を求め直さないように)
    enabled:
      source !== undefined &&
      source.kind !== 'trajectory' &&
      source.kind !== 'reactions' &&
      !(anomalyKind && !draft && saved.isPending),
    // 目的の列を変えて分析し直す間も, 前の結果を出したままにする
    placeholderData: keepPreviousData,
  })
  const setTarget = useMutation({
    mutationFn: (target: string | null) => api.updateSource(id, { target }),
    onSuccess: async (_source, target) => {
      // 目的の列を外したら, 正解の欠けた行を残す指定を編集中のレシピから消す
      // (目的の列の無い keep はエラー. ② を開いていなくても消す)
      if (target === null) {
        const saved = await queryClient.fetchQuery({
          queryKey: ['recipe', id],
          queryFn: () => api.recipe(id),
        })
        const next = untargetedDraft(readDraft(id), saved)
        if (next) writeDraft(id, next)
      }
      await queryClient.invalidateQueries({ queryKey: ['sources'] })
    },
  })

  const requested = (search.get('tab') as TabId | null) ?? 'overview'
  // URL の ?tab= が欄の中を指すときは, その欄を開いて始める. recipe (前処理の手順) は
  // ② を指し, 分析のタブは ③ を指す. export (クラスタリングの書き出し) は ① を指し, 開く欄は無し.
  // 開いた画面のまま recipe に替わったら ② を作り直して開く. export に替わったら ① の書き出しの
  // 欄へ移る (替わった数を数え, 描画した後に動かす). ③ で選んでいた分析のタブは, 欄を指す行き先に
  // 替わっても残す (③ のタブが概要に戻らないように)
  // 別のデータに移ったときは, 開き直したのと同じく初めの形に戻す
  const initial = () => ({
    id,
    tab: requested,
    analysis: PANE_TABS.has(requested) ? 'overview' : requested,
    adjust: requested === 'recipe' ? 1 : 0,
    exports: 0,
    detail: search.get('tab') !== null && !PANE_TABS.has(requested),
  })
  const [opened, setOpened] = useState(initial)
  if (opened.id !== id) {
    setOpened(initial())
  } else if (opened.tab !== requested) {
    setOpened({
      ...opened,
      tab: requested,
      analysis: PANE_TABS.has(requested) ? opened.analysis : requested,
      adjust: opened.adjust + (requested === 'recipe' ? 1 : 0),
      exports: opened.exports + (requested === 'export' ? 1 : 0),
    })
  }
  // ① の書き出しの欄へスクロールして focus を移す (初めに開いたときは ① が上にあるので動かさない)
  const exportOpens = opened.id === id ? opened.exports : 0
  useEffect(() => {
    if (exportOpens === 0) return
    const pane = document.getElementById('group-export-pane')
    pane?.scrollIntoView({ block: 'start' })
    pane?.focus({ preventScroll: true })
  }, [exportOpens])
  // ① の「気付きを開く」などで ③ を開いて, その中の要素へ移る (別のデータに移ったら捨てる)
  const { ref: detailRef, count: detailCount, goDetail } = useDetailPane(id)
  const goFindings = () => goDetail('findings-pane')
  // ① の「グループ分けのタブへ移る」は, タブを選ぶ (リンクが ?tab=groups にする) と同時に ③ を開く
  const goGroups = () => goDetail('source-tab-groups')
  const column = search.get('column')
  const go = (next: TabId, extra: Record<string, string> = {}) =>
    setSearch({ tab: next, ...extra }, { replace: true })

  // 読み込み中と開けないときも, 段階の頭へのパンくずと見出しを出す
  const crumb = <Link to="/">{STAGE_NAMES.data}</Link>
  if (sources.isPending) {
    return (
      <>
        <PageHeader breadcrumb={crumb} title={id} />
        <Spinner />
      </>
    )
  }
  if (!source) {
    return (
      <>
        <PageHeader breadcrumb={crumb} title="データを開けません" />
        <ErrorBox
          live={false}
          error={sources.error ?? new Error(`データ ${id} が見つかりません`)}
        />
      </>
    )
  }
  if (source.kind === 'trajectory') {
    return (
      <>
        {banner}
        <TrajectoryView key={source.id} source={source} />
      </>
    )
  }
  if (source.kind === 'reactions') {
    return (
      <>
        {banner}
        <ReactionsView key={source.id} source={source} />
      </>
    )
  }
  const data = profile.data
  const partners = data && source ? seenPartners(source.kind, data) : []
  const values = data && source ? pointValues(source.kind, data) : []
  const warnings = data?.findings.filter((item) => item.severity === 'warning').length ?? 0
  const items: TabItem<Exclude<TabId, 'recipe' | 'export'>>[] = [
    // 注意の気付きをタブの上に出している間は, タブに件数を出さない (タブの中に一覧が無いため)
    {
      id: 'overview',
      label: '概要と気付き',
      count: warnings > 0 ? undefined : data?.findings.length,
    },
    { id: 'columns', label: '列', count: data ? Object.keys(data.columns).length : undefined },
    { id: 'relations', label: '関係' },
    ...(data?.timeseries ? [{ id: 'timeseries' as const, label: '時系列' }] : []),
    ...(data?.summary.has_items ? [{ id: 'samples' as const, label: '中身を見る' }] : []),
    ...(data && GROUP_KINDS.has(source.kind)
      ? [{ id: 'groups' as const, label: 'グループ分け' }]
      : []),
    { id: 'data', label: '表の中身' },
  ]
  // 読み方を変えて無くなったタブは概要に戻す (recipe と export は分析のタブではなく欄を指す)
  const tab =
    data && !PANE_TABS.has(requested) && !items.some((item) => item.id === requested)
      ? 'overview'
      : requested
  const decisiveCount = decisive.id === id ? decisive.columns.length : 0
  // 欄を指す行き先のときは, 前に選んでいた分析のタブを出す (読み方を変えて無くなっていれば概要)
  const kept = opened.id === id ? opened.analysis : 'overview'
  const analysisTab: Exclude<TabId, 'recipe' | 'export'> =
    tab === 'recipe' || tab === 'export'
      ? data && !items.some((item) => item.id === kept)
        ? 'overview'
        : (kept as Exclude<TabId, 'recipe' | 'export'>)
      : tab
  // 読み込みの設定は, 分析に失敗した (設定が合わない) ときは ① に出す (直さないと進めないため)
  const loaderBlock = (
    <div className="flex flex-col items-start gap-1.5">
      <h3 className="text-[15px] font-bold">読み込み</h3>
      <p className="text-sm text-ink-2">分析が合わないときは、読み込みの設定を変えます。</p>
      <LoaderOptions
        key={`${source.id}:${JSON.stringify(source.options)}`}
        source={source}
        loader={info.data?.loaders.find((item) => item.name === source.loader)}
        sheets={profile.data?.overview.sheets}
        arrays={profile.data?.items?.candidates}
        kinds={!!profile.data?.summary.array_kinds}
      />
      {/* 表に整える設定と一緒に残った header を知らせて消す (欄には出さないため) */}
      <ClearHeader key={`${source.id}:header`} source={source} />
      {/* 登録した CSV の読み方を「読み方を決める」で変える (分析の後で列を足したいとき) */}
      <ReshapeSource key={source.id} source={source} />
    </div>
  )
  const loaderFirst = profile.isError && !data
  const optionCount = changedOptions(source)
  const recipeMessage =
    data && source.kind === 'capture' ? (
      <p className="rounded-xl border border-line bg-surface p-4 text-sm text-ink-2">
        多視点の撮影はここでは前処理と書き出しをしません。
        撮影ごとの正解の点群と組にして書き出す場合は、{' '}
        <Link to="/datasets/export?form=capture_clouds" className="text-accent-text underline">
          ファイルの組を書き出す
        </Link>{' '}
        を使います。
      </p>
    ) : null

  const recipeShown = Boolean(data && info.data && source.kind !== 'capture')
  const changes = optionCount + (recipeShown && recipeChanges.id === id ? recipeChanges.count : 0)
  return (
    <>
      {banner}
      <ProblemReading key={source.id} source={source} />
      <PageHeader
        breadcrumb={<Link to="/">{STAGE_NAMES.data}</Link>}
        title={source.name}
        subtitle={
          grouping
            ? '問題の答えでグループを作って確認し、表を学習のプロジェクトへ書き出す。'
            : formula
              ? '問題の式で使うデータを確認し、学習用のデータセットを書き出す。'
              : '目的変数と決めてほしいことを確認し、学習用のデータセットを書き出す。'
        }
      />
      <div className="flex flex-col gap-4">
        {/* ① 決める欄: 目的変数, 問題との確認, 決めてほしいこと, 保存と書き出し */}
        <Card title="要点">
          {data && (
            <TargetChoice
              key={source.id}
              source={source}
              profile={data}
              onTarget={(target) => setTarget.mutate(target)}
              noTarget={grouping || roleLoading || formula}
            />
          )}
          {partners.length > 0 && (
            <PairedNames
              title="組の相手"
              items={partners}
              kind={source.kind}
              unit="1 行が 1 組。"
            />
          )}
          {values.length > 0 && (
            <PairedNames
              title="点ごとの値"
              items={values}
              kind="array"
              unit="点と同じ順に並ぶ値。"
            />
          )}
          {profile.isPending && !data && <p className="text-sm text-ink-3">分析しています。</p>}
          {profile.error && <ErrorBox live={false} error={profile.error} />}
          {data && (
            <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] sm:gap-x-6">
              {profileFacts(data).map(({ label, value, note }) => (
                <div key={label}>
                  <dt className="text-[13px] text-ink-2">{label}</dt>
                  <dd className="text-xl font-semibold tabular-nums">{value}</dd>
                  {note && <dd className="text-[13px] break-words text-ink-2">{note}</dd>}
                </div>
              ))}
              <div>
                <dt className="text-[13px] text-ink-2">気付き</dt>
                <dd className="flex flex-col items-start gap-1 pt-1">
                  {/* 良し悪しは短いバッジにし, 件数はバッジの外に普通の文字で出す */}
                  <DataVerdict
                    level={decisiveCount > 0 ? 'bad' : warnings > 0 ? 'caution' : 'good'}
                  />
                  {decisiveCount > 0 && (
                    <span className="text-[13px] text-ink-2">
                      学習に使う列に注意 {decisiveCount} 件
                    </span>
                  )}
                  {warnings > 0 && (
                    <>
                      <span id="warning-count" className="text-[13px] text-ink-2">
                        注意 {warnings} 件
                      </span>
                      {/* 注意の中身はたたんだ ③ にあるので, そこへ移るボタンを出す */}
                      <Button aria-describedby="warning-count" onClick={goFindings}>
                        気付きを開く
                      </Button>
                    </>
                  )}
                </dd>
              </div>
            </dl>
          )}
          {data?.graphs && (
            <dl
              aria-label="値として読んだ列"
              className="mt-4 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-sm [&>dd]:break-words [&>dt]:whitespace-nowrap"
            >
              {graphValues(data, data.graphs).map(({ part, columns }) => (
                <Fragment key={part}>
                  <dt className="text-ink-2">{part}の値</dt>
                  <dd>{valueNames(columns)}</dd>
                </Fragment>
              ))}
            </dl>
          )}
          {loaderFirst && <div className="mt-4">{loaderBlock}</div>}
        </Card>
        {setTarget.error && <ErrorBox error={setTarget.error} />}
        {recipeMessage}
        <div ref={setDecideEl} className="flex flex-col gap-4 empty:hidden" />
        {/* ② 調整する欄: 読み込みの設定, 目的と分割, 手順など既定のままでも進めるもの */}
        <Fold
          key={`adjust:${id}:${opened.adjust}`}
          title="調整する"
          summary={changes > 0 ? `${changes} 項目を変えた` : '既定のまま'}
          defaultOpen={opened.adjust > 0}
        >
          <div className="flex flex-col gap-4">
            {!loaderFirst && loaderBlock}
            <div ref={setAdjustEl} className="flex flex-col gap-4 empty:hidden" />
          </div>
        </Fold>
        {/* ③ 詳しく見る欄: 気付き, 分析のタブ, 前と後, レシピの YAML (見るだけのもの) */}
        <div ref={detailRef} className="flex flex-col">
          <Fold
            key={`detail:${id}:${detailCount}`}
            title="詳しく見る"
            defaultOpen={opened.detail || detailCount > 0}
          >
            <div className="flex flex-col gap-4">
              {data && warnings > 0 && (
                // ① の「気付きを開く」で focus を移す先
                <div id="findings-pane" tabIndex={-1} className="rounded-xl focus:outline-none">
                  <Card
                    name="気付き"
                    title={`気付き (注意 ${warnings} 件、参考 ${data.findings.length - warnings} 件)`}
                  >
                    <Findings
                      findings={data.findings}
                      onColumn={(name) => go('columns', { column: name })}
                    />
                  </Card>
                </div>
              )}
              <section aria-label="このデータ" className="flex flex-col gap-1.5 text-[15px]">
                <h3 className="text-[15px] font-bold">このデータ</h3>
                <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 [&>dd]:break-words [&>dt]:whitespace-nowrap">
                  <dt className="text-ink-2">種類</dt>
                  <dd>{kindName(source.kind)}</dd>
                  <dt className="text-ink-2">読み込み</dt>
                  <dd title={source.loader}>{loaderName(source.loader)}</dd>
                  {data && (
                    <>
                      <dt className="text-ink-2">メモリ</dt>
                      <dd className="tabular-nums">{formatBytes(data.overview.memory_bytes)}</dd>
                    </>
                  )}
                </dl>
                <p className="font-mono text-[13px] break-all text-ink-3" title={source.path}>
                  {short(source.path)}
                </p>
              </section>
              <div>
                <Tabs
                  items={items}
                  value={analysisTab}
                  onChange={(next) => go(next)}
                  idBase="source"
                  label="分析"
                />
                <div {...tabPanelProps('source', analysisTab)} tabIndex={0} className="pt-4">
                  {profile.isPending && <Spinner label="分析しています" />}
                  {data && analysisTab === 'overview' && (
                    <OverviewTab
                      profile={data}
                      onColumn={(name) => go('columns', { column: name })}
                      findingsAbove={warnings > 0}
                    />
                  )}
                  {data && analysisTab === 'columns' && (
                    <ColumnsTab
                      profile={data}
                      selected={column}
                      onSelect={(name) => go('columns', { column: name })}
                    />
                  )}
                  {data && analysisTab === 'relations' && (
                    <RelationsTab profile={data} source={source} noTarget={grouping || formula} />
                  )}
                  {data && analysisTab === 'timeseries' && data.timeseries && (
                    <TimeSeriesTab series={data.timeseries} />
                  )}
                  {data && analysisTab === 'samples' && (
                    <SamplesTab key={source.id} source={source} profile={data} />
                  )}
                  {data && analysisTab === 'groups' && (
                    <GroupsTab
                      key={`${source.id}:${JSON.stringify(source.options)}`}
                      source={source}
                      profile={data}
                    />
                  )}
                  {analysisTab === 'data' && (
                    <DataTab sourceId={id} segmentsColumn={data?.summary.segments_column ?? null} />
                  )}
                </div>
              </div>
              <div ref={setDetailEl} className="flex flex-col gap-4 empty:hidden" />
            </div>
          </Fold>
        </div>
      </div>
      {data && info.data && source.kind !== 'capture' && (
        <RecipeTab
          key={`${source.id}:${source.kind}:${JSON.stringify(source.options)}`}
          sourceId={id}
          sourceName={source.name}
          sourcePath={source.path}
          profile={data}
          target={source.target}
          steps={info.data.steps}
          kind={source.kind}
          itemSteps={info.data.item_steps}
          targetSteps={info.data.target_steps}
          loader={source.loader}
          options={source.options}
          problem={source.problem}
          problemNotes={source.problem_notes ?? []}
          problemNotesOutdated={notesOutdated(source)}
          textTarget={source.problem_text ?? false}
          formula={formula}
          stale={profile.isPlaceholderData}
          onDecisive={(columns) =>
            setDecisive((prev) =>
              prev.id === id && prev.columns.join('\n') === columns.join('\n')
                ? prev
                : { id, columns },
            )
          }
          slots={{ decide: decideEl, adjust: adjustEl, detail: detailEl }}
          onChanges={onRecipeChanges}
          onGroupsTab={goGroups}
        />
      )}
    </>
  )
}
