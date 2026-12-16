import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { FolderOutput } from 'lucide-react'
import { Link, useSearchParams } from 'react-router'

import { ApiError, useApi } from '../../api/client'
import type { ReactionCounts, ReactionsResult, ReactionsSummary, Source } from '../../api/types'
import { tabPanelProps } from '../../components/common-utils'
import { nextStepText, STAGE_NAMES, useStage } from '../../lib/stage'
import { useExportVariant } from '../../lib/exportVariant'
import {
  Button,
  Card,
  ErrorBox,
  PageHeader,
  Spinner,
  StatTile,
  Tabs,
  type TabItem,
} from '../../components/common'
import { Chart } from '../../lib/chart'
import { countsOption } from '../../lib/charts'
import { formatCount, formatNumber, formatPercent, projectRelative } from '../../lib/format'
import { PlaceDetails } from '../../components/PlaceDetails'
import { kindName } from '../../lib/names'
import { binCounts, timeKindName, timeText } from '../../lib/reactions'
import { Stat } from './ColumnsTab'
import { DataTab } from './DataTab'
import { Notes } from './TrajectoryView'
import { useShortPath } from '../../lib/useShortPath'
import { projectKey } from '../../lib/progress'
import { loaderName } from '../../lib/stepNames'

type TabId = 'overview' | 'bias' | 'data' | 'export'

/** 概要: 数, 気付き, 読んだ列, 除いた行, 時刻の範囲, 反応の強さ, 表示だけの記録 */
function OverviewPanel({ result }: { result: ReactionsResult }) {
  const summary = result.summary
  const { columns, dropped, time, reaction, shown } = summary
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-8">
        <StatTile label="反応" value={formatCount(summary.reactions)} hint="除いた後の行" />
        <StatTile label="行" value={formatCount(summary.rows)} hint="除く前" />
        <StatTile label="除いた行" value={formatCount(dropped.total)} />
        <StatTile label="ユーザー" value={formatCount(summary.users)} />
        <StatTile label="アイテム" value={formatCount(summary.items)} />
        <StatTile label="ユーザーとアイテムの組" value={formatCount(summary.pairs)} />
        <StatTile
          label="密度"
          value={formatPercent(summary.density, 2)}
          hint="組 ÷ (ユーザー × アイテム)"
        />
        <StatTile label="ランキングの件数 (K)" value={formatNumber(result.k)} />
      </div>
      <Card name="気付き" title={`気付き (${summary.notes.length} 件)`}>
        <Notes notes={summary.notes} />
      </Card>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
        <Card title="読んだ列 (問題の答え)">
          <Stat label="ユーザー" value={columns.user} />
          <Stat label="アイテム" value={columns.item} />
          <Stat label="時刻" value={columns.time} />
          <Stat label="反応の強さ" value={columns.reaction ?? '-'} />
          <Stat label="表示だけのフラグ" value={columns.shown ?? '-'} />
          {columns.shown && <Stat label="提示" value={columns.presentation ?? '-'} />}
          <p className="mt-2 text-xs text-ink-3">
            {columns.reaction
              ? '反応の強さが 0 より大きい行だけを反応とみなします。'
              : '反応の強さの列が無いので、全ての行を反応とみなします。'}{' '}
            {columns.shown &&
              '表示だけのフラグが真の行は表示だけの記録 (学習の負例) にし、反応には数えません。'}
            他の列は読みません。列は{STAGE_NAMES.problem}の段階で答え直せます。
          </p>
        </Card>
        <Card title="除いた行">
          <Stat
            label={
              columns.presentation
                ? 'ユーザー、アイテム、時刻、提示のどれかの欠損'
                : 'ユーザー、アイテム、時刻のどれかの欠損'
            }
            value={formatNumber(dropped.missing)}
          />
          <Stat
            label="うち、日時として読めない時刻"
            value={formatNumber(dropped.unreadable_time)}
          />
          <Stat label="反応の強さが 0 以下か数でない" value={formatNumber(dropped.not_positive)} />
          {columns.shown && (
            <>
              <Stat
                label="表示だけのフラグが読めない"
                value={formatNumber(dropped.unreadable_shown)}
              />
              <Stat
                label="選んだ行と同じ提示の同じアイテムの表示だけの行"
                value={formatNumber(dropped.conflict)}
              />
              <Stat
                label="同じ提示の同じアイテムの表示だけの行の 2 行目から"
                value={formatNumber(dropped.duplicate_shown)}
              />
            </>
          )}
          <Stat label="合計" value={formatNumber(dropped.total)} />
          <p className="mt-2 text-xs text-ink-3">
            雛形の学習のスクリプトも同じ決まりで除き、除いた数を train.log に書きます。
          </p>
        </Card>
        <Card title="時刻の範囲">
          <Stat label="種類" value={timeKindName(time.kind)} />
          <Stat label="最も古い" value={timeText(time.min)} />
          <Stat label="最も新しい" value={timeText(time.max)} />
          <Stat label="異なる時刻" value={formatNumber(time.distinct)} />
          <p className="mt-2 text-xs text-ink-3">
            雛形は反応を時刻の順に並べ、古い反応を学習用、新しい反応を検証用とテスト用にします。
          </p>
        </Card>
        {shown && (
          <Card title="表示だけの記録">
            <Stat label="残した表示だけの行 (負例)" value={formatNumber(shown.negatives)} />
            <Stat label="ユーザー" value={formatNumber(shown.users)} />
            <Stat label="アイテム" value={formatNumber(shown.items)} />
            <Stat label="提示" value={formatNumber(shown.presentations)} />
            <Stat label="選んだ反応のある提示" value={formatNumber(shown.chosen_presentations)} />
            <Stat label="反応の表に無いアイテムの行" value={formatNumber(shown.unseen_items)} />
            <p className="mt-2 text-xs text-ink-3">
              {shown.by === 'presentation'
                ? '同じユーザーと提示の行を 1 回の提示とみなします。'
                : '提示の列が無いので、同じユーザーと時刻の行を 1 回の提示とみなします。'}{' '}
              雛形は表示だけのアイテムを学習の負例にし、1
              回の提示の中で選んだアイテムを上に並べられたかも確認します。
            </p>
          </Card>
        )}
        {reaction && (
          <Card title="反応の強さ (残した反応)">
            <Stat label="平均" value={formatNumber(reaction.mean)} />
            <Stat label="標準偏差" value={formatNumber(reaction.std)} />
            <Stat label="最小" value={formatNumber(reaction.min)} />
            <Stat label="中央値" value={formatNumber(reaction.median)} />
            <Stat label="最大" value={formatNumber(reaction.max)} />
          </Card>
        )}
      </div>
    </div>
  )
}

/** ユーザーごとか品物ごとの反応の数の分布 */
function CountsCard({ title, counts }: { title: string; counts: ReactionCounts }) {
  return (
    <Card title={title}>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[14rem_minmax(0,1fr)]">
        <div>
          <Stat label="平均" value={formatNumber(counts.mean)} />
          <Stat label="標準偏差" value={formatNumber(counts.std)} />
          <Stat label="最小" value={formatNumber(counts.min)} />
          <Stat label="中央値" value={formatNumber(counts.median)} />
          <Stat label="最大" value={formatNumber(counts.max)} />
          <Stat label="1 回だけ" value={formatNumber(counts.once)} />
        </div>
        <div className="min-w-0">
          <Chart label={`${title}の分布`} option={countsOption(binCounts(counts))} />
        </div>
      </div>
    </Card>
  )
}

/** 偏り: ユーザーごとと品物ごとの数, 人気の偏り, 多い品物 */
function BiasPanel({ summary }: { summary: ReactionsSummary }) {
  const popularity = summary.popularity
  return (
    <div className="space-y-4">
      <Card title="アイテムの人気の偏り">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-x-6 md:grid-cols-2">
          <Stat label="上位 10 % のアイテムの数" value={formatNumber(popularity.top_items)} />
          <Stat label="そのアイテムの反応の割合" value={formatPercent(popularity.top_share)} />
          <Stat label="ジニ係数" value={formatNumber(popularity.gini)} />
          <Stat label="同じ組の 2 行目から" value={formatNumber(summary.repeated)} />
        </div>
        <p className="mt-2 text-xs text-ink-3">
          ジニ係数は 0 でどのアイテムも同じ数、1 に近いほど少ないアイテムに反応が集まります。
          雛形は人気順 (学習用の反応の多い順) と比べるので、偏りが大きいほど人気順は強い相手です。
        </p>
        {popularity.popular.length > 0 && (
          <table className="mt-3 w-full text-sm">
            <caption className="sr-only">反応の多いアイテム</caption>
            <thead className="text-xs text-ink-3">
              <tr>
                <th scope="col" className="py-1 text-left font-normal">
                  アイテム
                </th>
                <th scope="col" className="text-right font-normal">
                  反応
                </th>
              </tr>
            </thead>
            <tbody>
              {popularity.popular.map((row, index) => (
                <tr key={`${index}-${String(row.item)}`} className="border-t border-line">
                  <th scope="row" className="py-1 text-left font-mono font-normal break-all">
                    {String(row.item)}
                  </th>
                  <td className="tabular-nums pl-3 text-right font-mono">
                    {formatNumber(row.reactions)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
        <CountsCard title="ユーザーごとの反応数" counts={summary.per_user} />
        <CountsCard title="アイテムごとの反応数" counts={summary.per_item} />
      </div>
    </div>
  )
}

/**
 * 反応の表をファイル 1 つのまま, 問題の設定に記録したプロジェクトの骨組みが読む場所へ写す.
 * 前に置いたファイルは確かめてから置き換え, ファイルでないものは置き換えない
 */
function ExportPanel({ sourceId }: { sourceId: string }) {
  const api = useApi()
  const stage = useStage()
  // 進捗の次にすることがこの書き出しなら緑 (ML-Studio のバーがボタンを出さないため)
  const mainVariant = useExportVariant(sourceId)
  const { onStageChange, nextStage, onProgressChange } = stage
  const queryClient = useQueryClient()
  const place = useQuery({
    queryKey: projectKey(sourceId),
    queryFn: () => api.project(sourceId),
    retry: false,
  })
  const exporter = useMutation({
    mutationFn: (overwrite: boolean) => api.exportReactions(sourceId, overwrite),
    onSuccess: () => onProgressChange(),
    onSettled: (_, error) => {
      // 書き出した後と, 他で書き出し先が変わった (409) ときは様子を読み直す
      if (!error || (error instanceof ApiError && error.status === 409)) {
        void queryClient.invalidateQueries({ queryKey: projectKey(sourceId) })
      }
    },
  })
  if (place.isPending) return <Spinner label="学習のプロジェクトの書き出し先を調べています" />
  if (place.error) return <ErrorBox error={place.error} />
  const data = place.data
  const run = () => {
    const replace = data.state === 'file'
    if (
      replace &&
      !window.confirm(`${data.dataset} には前に置いた反応の表があります。上書きしますか。`)
    ) {
      return
    }
    exporter.mutate(replace)
  }
  const done = exporter.data
  // 書き出した直後の読み直しの間は, 読み直す前の古さを出さない
  const showStale = Boolean(data.stale_summary) && !(exporter.isSuccess && place.isFetching)
  const staleId = `reactions-stale-${sourceId}`
  return (
    <Card title="学習のプロジェクトへ書き出す">
      <p className="text-sm text-ink-2">
        反応の表を前処理せず、ファイル 1 つのまま、問題に記録した学習のプロジェクトの雛形が読む場所
        (config の data.dataset) にコピーします。ランキングの問題はレシピが無く、
        分割は雛形が時刻で行います。
      </p>
      {data.dataset && (
        <>
          <p className="mt-2 text-xs">書き出し先: {projectRelative(data.dataset, data.project)}</p>
          <PlaceDetails path={data.dataset} />
        </>
      )}
      {data.state === 'file' && (
        <p className="text-xs text-ink-3">
          前に置いたファイルがあります (書き出すと、確認してから上書きします)
        </p>
      )}
      {data.reason && <p className="mt-1 text-xs text-warning-text">{data.reason}</p>}
      {showStale && (
        <p id={staleId} className="mt-1 text-xs text-warning-text">
          {data.stale_summary}
        </p>
      )}
      {data.ready && (
        <Button
          variant={mainVariant}
          icon={FolderOutput}
          className="mt-3"
          // 書き出し先の様子を読み直す間は押せない (古い様子で置き換えを決めないように)
          disabled={exporter.isPending || place.isFetching}
          aria-describedby={showStale ? staleId : undefined}
          onClick={run}
        >
          {exporter.isPending ? '書き出し中…' : '学習のプロジェクトへ書き出す'}
        </Button>
      )}
      {exporter.error && <ErrorBox error={exporter.error} />}
      {done && (
        <p role="status" className="mt-3 text-sm text-good-text">
          {done.copied
            ? '学習のプロジェクトへ書き出しました: '
            : '書き出し先は登録した反応の表そのものなので、コピーせずにそのまま使います: '}
          {projectRelative(done.path, data.project)} (雛形が反応とみなす行{' '}
          {formatNumber(done.reactions)}、除く行 {formatNumber(done.dropped)})
        </p>
      )}
      {done && (
        <>
          <PlaceDetails path={done.path} />
          <p className="mt-2 text-xs text-ink-3">{nextStepText(stage)}</p>
          {onStageChange && nextStage && (
            <div className="mt-2">
              <Button onClick={() => onStageChange(nextStage)}>
                {STAGE_NAMES[nextStage]}の段階へ
              </Button>
            </div>
          )}
        </>
      )}
    </Card>
  )
}

/** ランキングの反応の表の分析 (ML-EDA の describe_reactions) と, プロジェクトへの書き出し */
export function ReactionsView({ source }: { source: Source }) {
  const short = useShortPath()
  const api = useApi()
  const [search, setSearch] = useSearchParams()
  const result = useQuery({
    queryKey: ['reactions', source.id],
    queryFn: () => api.reactions(source.id),
  })
  const data = result.data
  const items: TabItem<TabId>[] = [
    { id: 'overview', label: '概要と気付き', count: data?.summary.notes.length },
    { id: 'bias', label: '偏り' },
    { id: 'data', label: '表の中身' },
    { id: 'export', label: '書き出し' },
  ]
  const requested = (search.get('tab') as TabId | null) ?? 'overview'
  const tab = items.some((item) => item.id === requested) ? requested : 'overview'
  return (
    <>
      <PageHeader
        breadcrumb={<Link to="/">{STAGE_NAMES.data}</Link>}
        title={source.name}
        subtitle={
          <span className="font-mono" title={source.path}>
            {kindName(source.kind)} · {loaderName(source.loader)} · {short(source.path)}
          </span>
        }
      />
      {source.problem && (
        <p className="mb-3 truncate text-xs text-ink-3" title={source.problem}>
          ランキングの問題から始めました: <span className="font-mono">{source.problem}</span>
        </p>
      )}
      <Tabs
        items={items}
        value={tab}
        onChange={(next) => setSearch({ tab: next }, { replace: true })}
        idBase="reactions"
        label="反応の表の分析"
      />
      <div {...tabPanelProps('reactions', tab)} tabIndex={0} className="pt-4">
        {tab !== 'data' && tab !== 'export' && result.isPending && (
          <Spinner label="分析しています" />
        )}
        {tab !== 'data' && tab !== 'export' && result.error && <ErrorBox error={result.error} />}
        {data && tab === 'overview' && <OverviewPanel result={data} />}
        {data && tab === 'bias' && <BiasPanel summary={data.summary} />}
        {tab === 'data' && <DataTab sourceId={source.id} />}
        {tab === 'export' && <ExportPanel sourceId={source.id} />}
      </div>
    </>
  )
}
