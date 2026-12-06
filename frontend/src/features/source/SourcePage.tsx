import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'

import { useApi } from '../../api/client'
import { tabPanelProps } from '../../components/common-utils'
import { Button, ErrorBox, PageHeader, Spinner, Tabs, type TabItem } from '../../components/common'
import { readDraft, useRecipeDraft, writeDraft } from '../../lib/drafts'
import { KIND_LABELS } from '../../lib/format'
import { ANOMALY_KINDS, untargetedDraft } from '../../lib/recipe'
import { belongsToProject, hasUnknownPart, useStage } from '../../lib/stage'
import { UnknownPartBanner } from '../sources/UnknownPart'
import { ColumnsTab } from './ColumnsTab'
import { DataTab } from './DataTab'
import { GroupsTab } from './GroupsTab'
import { OverviewTab } from './OverviewTab'
import { LoaderOptions } from './LoaderOptions'
import { ReadAsControl } from './ReadAsControl'
import { RecipeTab } from './RecipeTab'
import { RelationsTab } from './RelationsTab'
import { SamplesTab } from './SamplesTab'
import { TimeSeriesTab } from './TimeSeriesTab'
import { ReactionsView } from './ReactionsView'
import { TrajectoryView } from './TrajectoryView'
import { useShortPath } from '../../lib/useShortPath'

type TabId =
  'overview' | 'columns' | 'relations' | 'timeseries' | 'samples' | 'groups' | 'data' | 'recipe'

// 群分け (正解の無い表) の群を作れる種類 (ML-EDA の describe_groups が読むもの)
const GROUP_KINDS = new Set(['table', 'timeseries'])

/** 1 つのデータの分析と前処理 */
export function SourcePage() {
  const short = useShortPath()
  const api = useApi()
  const { id = '' } = useParams()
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
          <p>開いているデータは選んだ問題のものではありません</p>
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
      // (目的の列の無い keep はエラー. 前処理のタブを開いていなくても消す)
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
  const column = search.get('column')
  const go = (next: TabId, extra: Record<string, string> = {}) =>
    setSearch({ tab: next, ...extra }, { replace: true })

  // 読み込み中と開けないときも, 段階の頭へのパンくずと見出しを出す
  const crumb = <Link to="/">データの分析</Link>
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
  const items: TabItem<TabId>[] = [
    { id: 'overview', label: '概要と気付き', count: data?.findings.length },
    { id: 'columns', label: '列', count: data ? Object.keys(data.columns).length : undefined },
    { id: 'relations', label: '関係' },
    ...(data?.timeseries ? [{ id: 'timeseries' as const, label: '時系列' }] : []),
    ...(data?.summary.has_items ? [{ id: 'samples' as const, label: '中身を見る' }] : []),
    ...(data && GROUP_KINDS.has(source.kind)
      ? [{ id: 'groups' as const, label: 'グループ分け' }]
      : []),
    { id: 'data', label: '表の中身' },
    { id: 'recipe', label: '前処理と書き出し' },
  ]
  // 読み方を変えて無くなったタブは概要に戻す
  const tab = data && !items.some((item) => item.id === requested) ? 'overview' : requested
  return (
    <>
      {banner}
      <PageHeader
        breadcrumb={<Link to="/">データの分析</Link>}
        title={source.name}
        subtitle={
          <span className="font-mono" title={source.path}>
            {KIND_LABELS[source.kind] ?? source.kind} · {source.loader} · {short(source.path)}
          </span>
        }
        actions={
          // 読み込みの設定は, 分析に失敗した (設定が合わない) ときも直せるように出す
          <div className="flex flex-wrap items-start gap-3">
            <LoaderOptions
              key={`${source.id}:${JSON.stringify(source.options)}`}
              source={source}
              loader={info.data?.loaders.find((item) => item.name === source.loader)}
              sheets={profile.data?.overview.sheets}
            />
            {data && (
              <>
                <ReadAsControl source={source} profile={data} />
                {/* 多視点の撮影は前処理と書き出しを扱わないので, 目的の列は選ばない */}
                {source.kind !== 'capture' && (
                  <label className="flex items-center gap-2 text-sm">
                    目的変数
                    <select
                      value={source.target ?? ''}
                      onChange={(event) => setTarget.mutate(event.target.value || null)}
                      className="h-8 rounded-lg border border-line bg-surface px-2 font-mono"
                    >
                      <option value="">-</option>
                      {Object.keys(data.columns).map((name) => (
                        <option key={name}>{name}</option>
                      ))}
                    </select>
                  </label>
                )}
              </>
            )}
          </div>
        }
      />
      {setTarget.error && <ErrorBox error={setTarget.error} />}
      <Tabs items={items} value={tab} onChange={(next) => go(next)} idBase="source" label="分析" />
      <div {...tabPanelProps('source', tab)} tabIndex={0} className="pt-4">
        {profile.isPending && <Spinner label="分析しています" />}
        {profile.error && <ErrorBox live={false} error={profile.error} />}
        {data && tab === 'overview' && (
          <OverviewTab profile={data} onColumn={(name) => go('columns', { column: name })} />
        )}
        {data && tab === 'columns' && (
          <ColumnsTab
            profile={data}
            selected={column}
            onSelect={(name) => go('columns', { column: name })}
          />
        )}
        {data && tab === 'relations' && <RelationsTab profile={data} />}
        {data && tab === 'timeseries' && data.timeseries && (
          <TimeSeriesTab series={data.timeseries} />
        )}
        {data && tab === 'samples' && <SamplesTab key={source.id} source={source} profile={data} />}
        {data && tab === 'groups' && (
          <GroupsTab
            key={`${source.id}:${JSON.stringify(source.options)}`}
            source={source}
            profile={data}
          />
        )}
        {tab === 'data' && <DataTab sourceId={id} />}
        {data && tab === 'recipe' && source.kind === 'capture' && (
          <p className="rounded-xl border border-line bg-surface p-4 text-sm text-ink-2">
            多視点の撮影はここでは前処理と書き出しをしません.
            撮影ごとの正解の点群と組にして書き出す場合は,{' '}
            <Link to="/datasets/export?form=capture_clouds" className="text-accent-text underline">
              ファイルの組を書き出す
            </Link>{' '}
            を使います.
          </p>
        )}
        {data && tab === 'recipe' && info.data && source.kind !== 'capture' && (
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
            loader={source.loader}
            options={source.options}
            problem={source.problem}
            problemNotes={source.problem_notes ?? []}
            stale={profile.isPlaceholderData}
          />
        )}
      </div>
    </>
  )
}
