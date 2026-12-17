import { useQuery } from '@tanstack/react-query'
import { Download, Info } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { Link, useSearchParams } from 'react-router'

import { useApi } from '../../api/client'
import type {
  Source,
  TrajectoryElement,
  TrajectoryEpisode,
  TrajectoryStats,
  TrajectorySummary,
} from '../../api/types'
import { tabPanelProps } from '../../components/common-utils'
import {
  Button,
  Card,
  ErrorBox,
  Fold,
  PageHeader,
  Spinner,
  StatTile,
  Tabs,
  type TabItem,
} from '../../components/common'
import { Chart } from '../../lib/chart'
import { countsOption, histogramOption } from '../../lib/charts'
import { formatCount, formatNumber } from '../../lib/format'
import { endName, kindName } from '../../lib/names'
import {
  binValues,
  downloadAnalysis,
  END_ORDER,
  guardLabel,
  SOURCE_LABELS,
} from '../../lib/trajectory'
import { Stat } from './ColumnsTab'
import { useShortPath } from '../../lib/useShortPath'
import { useDetailPane } from '../../lib/useDetailPane'
import { KeyFacts } from './KeyFacts'
import { STAGE_NAMES } from '../../lib/stage'

type TabId = 'overview' | 'elements' | 'guard' | 'episodes'

/** 分析のタブの識別子 (URL の ?tab= が分析のタブを指すかの判定) */
const TAB_IDS = new Set<string>(['overview', 'elements', 'guard', 'episodes'])

/** 説明の値を短い文にする */
function describeValue(value: unknown): string {
  if (value === null || value === undefined) return '-'
  if (typeof value === 'boolean') return value ? 'はい' : 'いいえ'
  if (typeof value === 'number') return formatNumber(value)
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

/** 気付き (ML-EDA の notes) の一覧 */
export function Notes({ notes }: { notes: string[] }) {
  if (notes.length === 0) {
    return <p className="text-sm text-good-text">読むときと要約で気付いたことはありません。</p>
  }
  return (
    <ul className="divide-y divide-line">
      {notes.map((note, index) => (
        <li key={`${index}-${note}`} className="flex gap-3 py-2.5 text-sm text-ink-2">
          <Info size={16} aria-hidden className="mt-0.5 shrink-0 text-accent-text" />
          <span className="min-w-0 break-words">{note}</span>
        </li>
      ))}
    </ul>
  )
}

/** 全てのエピソードの値の要約と, 並べたエピソードのヒストグラム */
function Distribution({
  title,
  stats,
  values,
  axis,
  truncated,
  children,
}: {
  title: string
  stats: TrajectoryStats
  values: number[]
  axis: string
  truncated: boolean
  children?: ReactNode
}) {
  const histogram = useMemo(() => binValues(values), [values])
  return (
    <Card title={title}>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[14rem_minmax(0,1fr)]">
        <div>
          <Stat label="平均" value={formatNumber(stats.mean)} />
          <Stat label="標準偏差" value={formatNumber(stats.std)} />
          <Stat label="最小" value={formatNumber(stats.min)} />
          <Stat label="中央値" value={formatNumber(stats.median)} />
          <Stat label="最大" value={formatNumber(stats.max)} />
          {children}
        </div>
        <div className="min-w-0">
          {histogram ? (
            <Chart
              label={`${title}のヒストグラム`}
              option={histogramOption(histogram, axis, histogram.labels)}
            />
          ) : (
            <p className="text-sm text-ink-3">描ける値がありません。</p>
          )}
          {truncated && (
            <p className="mt-1 text-xs text-ink-3">
              グラフは先頭の {formatCount(values.length)} 件のエピソードで描いています
              (左の値は全てのエピソード)。
            </p>
          )}
        </div>
      </div>
    </Card>
  )
}

/** 概要: 数, 長さと報酬の和の分布, 終わり方, 説明 */
function OverviewPanel({ summary }: { summary: TrajectorySummary }) {
  const episodes = summary.per_episode
  const lengths = useMemo(() => episodes.map((row) => row.length), [episodes])
  const returns = useMemo(
    () => episodes.flatMap((row) => (row.return === null ? [] : [row.return])),
    [episodes],
  )
  const ends = END_ORDER.map((end) => ({
    value: endName(end),
    count: summary.ends[end],
  }))
  const described: [string, unknown][] = [
    ['表の形式', summary.format],
    ['説明 (JSON)', summary.described ? 'あり' : 'なし'],
    ['説明のバージョン', summary.format_version],
    ['出どころ', summary.source && (SOURCE_LABELS[summary.source] ?? summary.source)],
    ['環境', summary.env],
    ['エポック', summary.epoch],
    ['説明の文', summary.description],
    ['全てのエピソードを記録したか', summary.complete],
    ['削除したエピソード', summary.dropped_episodes],
    ['観測の空間', summary.observation_space],
    ['行動の空間', summary.action_space],
    ['観測の列', summary.observation_columns.join('、')],
    ['行動の列', summary.action_columns.join('、')],
    ['その他の列', summary.extra_columns.join('、') || null],
  ]
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-7">
        <StatTile label="エピソード" value={formatCount(summary.episodes)} />
        <StatTile label="行" value={formatCount(summary.rows)} />
        <StatTile label="環境を進めた歩数" value={formatCount(summary.steps)} hint="報酬のある行" />
        <StatTile label="長さの平均" value={formatNumber(summary.length.mean)} />
        <StatTile label="報酬の和の平均" value={formatNumber(summary.return.mean)} />
        <StatTile label="安全上の制約" value={summary.guarded ? 'あり' : 'なし'} />
        <StatTile
          label="行動を選んだ確率"
          value={summary.with_action_prob ? 'あり' : 'なし'}
          hint="確率の列"
        />
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
        <Distribution
          title="エピソードの長さ"
          stats={summary.length}
          values={lengths}
          axis="歩数"
          truncated={summary.per_episode_truncated}
        />
        <Distribution
          title="報酬の和"
          stats={summary.return}
          values={returns}
          axis="報酬の和"
          truncated={summary.per_episode_truncated}
        >
          <Stat label="和が有限でないエピソード" value={formatNumber(summary.unknown_returns)} />
        </Distribution>
      </div>
      <Card title="終わり方ごとのエピソードの数">
        <Chart label="終わり方ごとのエピソードの数" height={160} option={countsOption(ends)} />
      </Card>
      <Card title="記録の説明">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-x-6 md:grid-cols-2">
          {described.map(([label, value]) => (
            <Stat key={label} label={label} value={describeValue(value)} />
          ))}
        </div>
      </Card>
    </div>
  )
}

/** 観測か行動の要素ごとの統計の表 */
function ElementTable({ caption, elements }: { caption: string; elements: TrajectoryElement[] }) {
  const headers = [
    '型',
    '欠損',
    'nan (数でない値)',
    '無限大',
    '最小',
    '最大',
    '平均',
    '標準偏差',
    '中央値',
  ]
  return (
    <div className="relative overflow-x-auto">
      <table className="w-full text-xs">
        <caption className="sr-only">{caption}</caption>
        <thead className="text-ink-3">
          <tr>
            <th scope="col" className="py-1 text-left font-normal">
              要素
            </th>
            {headers.map((header) => (
              <th key={header} scope="col" className="text-right font-normal">
                {header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {elements.map((item) => (
            <tr key={item.name} className="border-t border-line">
              <th scope="row" className="py-1 text-left font-mono font-normal">
                {item.name}
              </th>
              <td className="text-right">{item.type}</td>
              {[
                item.missing,
                item.nan,
                item.infinite,
                item.min,
                item.max,
                item.mean,
                item.std,
                item.median,
              ].map((value, index) => (
                <td key={headers[index + 1]} className="tabular-nums text-right font-mono">
                  {formatNumber(value)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** 行動を選んだ確率の列の有無と, 欠けと範囲の外の数 */
function ActionProbCard({ summary }: { summary: TrajectorySummary }) {
  const prob = summary.action_prob
  return (
    <Card title="行動を選んだ確率">
      {prob === null ? (
        <p className="text-sm text-ink-3">表に行動を選んだ確率の列はありません。</p>
      ) : (
        <>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-x-6 md:grid-cols-2">
            <Stat label="欠損" value={formatNumber(prob.missing)} />
            <Stat
              label="範囲の外 (0 より大きく 1 以下でない値)"
              value={formatNumber(prob.out_of_range)}
            />
            <Stat label="最小" value={formatNumber(prob.min)} />
            <Stat label="最大" value={formatNumber(prob.max)} />
            <Stat label="平均" value={formatNumber(prob.mean)} />
            <Stat label="中央値" value={formatNumber(prob.median)} />
          </div>
          <p className="mt-2 text-xs text-ink-3">
            確率の列 (action_prob) の欠損は空の値の数です (安全上の制約で止めた行は確率が空)。
            最小から中央値は範囲の中の値で求めます。
          </p>
        </>
      )}
    </Card>
  )
}

/** 観測と行動: 要素ごとの統計と, 行動の値ごとの数 */
function ElementsPanel({ summary }: { summary: TrajectorySummary }) {
  const counted = summary.actions.filter((item) => item.counts !== null)
  return (
    <div className="space-y-4">
      <Card name="行動" title={`行動 (${summary.actions.length} 要素)`}>
        <ElementTable caption="行動の要素ごとの統計" elements={summary.actions} />
        <p className="mt-2 text-xs text-ink-3">
          欠損は空の値の数です (安全上の制約で止めた行は行動が空)。nan は値として数えます。
        </p>
        {counted.map((item) => (
          <div key={item.name} className="mt-4">
            <h3 className="mb-1 text-xs font-semibold text-ink-2">
              <span className="font-mono">{item.name}</span> の値ごとの数
            </h3>
            <Chart
              label={`${item.name} の値ごとの数`}
              height={Math.max(120, Math.min(item.counts!.length, 20) * 22)}
              option={countsOption(
                item.counts!.map((entry) => ({ value: String(entry.value), count: entry.count })),
              )}
            />
          </div>
        ))}
      </Card>
      <ActionProbCard summary={summary} />
      <Card name="観測" title={`観測 (${summary.observations.length} 要素)`}>
        <ElementTable caption="観測の要素ごとの統計" elements={summary.observations} />
      </Card>
    </div>
  )
}

/** 守り: 結果ごとの行の数と, 理由ごとの数 */
function GuardPanel({ guard }: { guard: NonNullable<TrajectorySummary['guard']> }) {
  const results = Object.entries(guard.results)
    .sort((a, b) => b[1] - a[1])
    .map(([result, count]) => ({ value: guardLabel(result), count }))
  return (
    <div className="space-y-4">
      <Card title="安全上の制約の結果ごとの行の数">
        <Chart
          label="安全上の制約の結果ごとの行の数"
          height={Math.max(120, results.length * 28)}
          option={countsOption(results)}
        />
      </Card>
      <Card
        name="安全上の制約が働いた理由"
        title={`安全上の制約が働いた理由 (${guard.reasons.length} 種類)`}
      >
        {guard.reasons.length === 0 ? (
          <p className="text-sm text-ink-3">安全上の制約が働いた理由はありません。</p>
        ) : (
          <table className="w-full text-sm">
            <caption className="sr-only">安全上の制約が働いた理由ごとの行の数</caption>
            <thead className="text-xs text-ink-3">
              <tr>
                <th scope="col" className="py-1 text-left font-normal">
                  理由
                </th>
                <th scope="col" className="text-right font-normal">
                  行
                </th>
              </tr>
            </thead>
            <tbody>
              {guard.reasons.map((item) => (
                <tr key={item.reason} className="border-t border-line">
                  <td className="py-1 break-words">
                    {item.reason}
                    {item.example !== item.reason && (
                      <span className="block text-xs text-ink-3">例: {item.example}</span>
                    )}
                  </td>
                  <td className="tabular-nums pl-3 text-right font-mono">
                    {formatNumber(item.count)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  )
}

/** エピソードごとの一覧 */
function EpisodesPanel({ summary }: { summary: TrajectorySummary }) {
  const rows: TrajectoryEpisode[] = summary.per_episode
  return (
    <Card
      name="エピソードごとの一覧"
      title={`エピソードごとの一覧 (${formatCount(rows.length)} 件)`}
    >
      {summary.per_episode_truncated && (
        <p role="note" className="mb-2 text-xs text-warning-text">
          エピソードが {formatCount(summary.episodes)} 件あるので、先頭の {formatCount(rows.length)}{' '}
          件だけを並べています。
        </p>
      )}
      <div className="max-h-[70vh] relative overflow-auto">
        <table className="w-full text-xs">
          <caption className="sr-only">エピソードごとの行の数、長さ、報酬の和、終わり方</caption>
          <thead className="sticky top-0 bg-surface text-ink-3">
            <tr>
              {['エピソード', '行', '長さ', '報酬の和', '終わり方', '乱数の種'].map((header) => (
                <th key={header} scope="col" className="py-1 text-right font-normal">
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr
                key={row.episode}
                className="tabular-nums border-t border-line text-right font-mono"
              >
                <th scope="row" className="py-1 font-normal">
                  {row.episode}
                </th>
                <td>{formatNumber(row.rows)}</td>
                <td>{formatNumber(row.length)}</td>
                <td>{formatNumber(row.return)}</td>
                <td className="font-sans">{endName(row.end)}</td>
                <td>{formatNumber(row.seed)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

/**
 * 記録した軌跡の分析 (ML-EDA の describe_trajectory). データごとの画面と同じく欄に分ける (R32).
 * ① に要点と「分析を書き出す」を並べ, 気付き, このデータ, 分析のタブは ③ 詳しく見る欄にたたむ.
 * 読み込みの設定も前処理も持たず, この画面で変えられるものは無いので, ② 調整する欄は出さない
 */
export function TrajectoryView({ source }: { source: Source }) {
  const short = useShortPath()
  const api = useApi()
  const [search, setSearch] = useSearchParams()
  const summary = useQuery({
    queryKey: ['trajectory', source.id],
    queryFn: () => api.trajectory(source.id),
  })
  const data = summary.data
  const items: TabItem<TabId>[] = [
    { id: 'overview', label: '概要' },
    { id: 'elements', label: '観測と行動' },
    ...(data?.guard ? [{ id: 'guard' as const, label: '安全上の制約' }] : []),
    { id: 'episodes', label: 'エピソード', count: data?.episodes },
  ]
  const raw = search.get('tab')
  const requested = (raw as TabId | null) ?? 'overview'
  const tab = items.some((item) => item.id === requested) ? requested : 'overview'
  // URL の ?tab= が分析のタブを指して開いたときは, ③ を開いてそのタブを選ぶ (初めの値だけを使う).
  // 分析のタブでない行き先 (recipe, export) では ③ をたたんだまま
  const [detailFirst] = useState(raw !== null && TAB_IDS.has(raw))
  const { ref: detailRef, count: detailCount, goDetail } = useDetailPane(source.id)
  return (
    <>
      <PageHeader
        breadcrumb={<Link to="/">{STAGE_NAMES.data}</Link>}
        title={source.name}
        subtitle="エピソードの長さと報酬を確認し、分析を書き出す。"
      />
      <div className="flex flex-col gap-4">
        {/* ① 決める欄: 要点と, 分析の書き出し */}
        <Card title="要点">
          {summary.isPending && <p className="text-sm text-ink-3">分析しています。</p>}
          {summary.error && <ErrorBox live={false} error={summary.error} />}
          {data && (
            <KeyFacts
              facts={[
                { label: 'エピソード', value: formatCount(data.episodes) },
                { label: '行', value: formatCount(data.rows) },
                { label: '長さの平均', value: formatNumber(data.length.mean) },
                { label: '報酬の和の平均', value: formatNumber(data.return.mean) },
                { label: '安全上の制約', value: data.guarded ? 'あり' : 'なし' },
              ]}
              notes={data.notes.length}
              onNotes={() => goDetail('trajectory-notes')}
            />
          )}
        </Card>
        <Card title="分析を書き出す">
          <p className="text-sm text-ink-2">
            分析の要約を JSON のファイルとしてブラウザで保存します。
            元のデータを読み直せば同じ要約を作れるので、データセットにはしません。
          </p>
          <Button
            icon={Download}
            className="mt-3"
            disabled={!data}
            onClick={() => data && downloadAnalysis(data)}
          >
            分析を書き出す
          </Button>
        </Card>
        {/* ③ 詳しく見る欄: 気付き, このデータ, 分析のタブ (見るだけのもの) */}
        <div ref={detailRef} className="flex flex-col">
          <Fold
            key={`detail:${detailCount}`}
            title="詳しく見る"
            defaultOpen={detailFirst || detailCount > 0}
          >
            <div className="flex flex-col gap-4">
              {data && (
                // ① の「気付きを開く」で focus を移す先
                <div id="trajectory-notes" tabIndex={-1} className="rounded-xl focus:outline-none">
                  <Card name="気付き" title={`気付き (${data.notes.length} 件)`}>
                    <Notes notes={data.notes} />
                  </Card>
                </div>
              )}
              <section aria-label="このデータ" className="flex flex-col gap-1.5 text-[15px]">
                <h3 className="text-[15px] font-bold">このデータ</h3>
                <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 [&>dd]:break-words [&>dt]:whitespace-nowrap">
                  <dt className="text-ink-2">種類</dt>
                  <dd>{kindName(source.kind)}</dd>
                </dl>
                <p className="font-mono text-[13px] break-all text-ink-3" title={source.path}>
                  {short(source.path)}
                </p>
              </section>
              <div>
                <Tabs
                  items={items}
                  value={tab}
                  onChange={(next) => setSearch({ tab: next }, { replace: true })}
                  idBase="trajectory"
                  label="軌跡の分析"
                />
                <div {...tabPanelProps('trajectory', tab)} tabIndex={0} className="pt-4">
                  {summary.isPending && <Spinner label="分析しています" />}
                  {summary.error && <ErrorBox error={summary.error} />}
                  {data && tab === 'overview' && <OverviewPanel summary={data} />}
                  {data && tab === 'elements' && <ElementsPanel summary={data} />}
                  {data && tab === 'guard' && data.guard && <GuardPanel guard={data.guard} />}
                  {data && tab === 'episodes' && <EpisodesPanel summary={data} />}
                </div>
              </div>
            </div>
          </Fold>
        </div>
      </div>
    </>
  )
}
