import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, Database, Upload } from 'lucide-react'
import { Fragment } from 'react'
import { Link } from 'react-router'

import { useApi } from '../../api/client'
import type {
  DatasetSummary,
  GraphDataset,
  ItemsDataset,
  TableDataset,
  UnreadableDataset,
} from '../../api/types'
import { Card, EmptyState, ErrorBox, PageHeader, Spinner } from '../../components/common'
import { stepText } from '../../lib/entrySteps'
import { formatNumber } from '../../lib/format'
import {
  datasetFormName,
  entryName,
  kindName,
  originName,
  roleName,
  taskName,
} from '../../lib/names'
import { AnomalyRows } from '../source/AnomalyRows'
import { DemandRows } from '../source/DemandRows'
import { PriceRows } from '../source/PriceRows'
import { UpliftRows } from '../source/UpliftRows'
import { conventionText, depthConventionText, originNote } from '../../lib/pairs'
import { splitLabel } from '../../lib/recipe'
import { ModelNeeds } from './ModelNeeds'
import { useShortPath } from '../../lib/useShortPath'
import { STAGE_NAMES } from '../../lib/stage'

/** 分割ごとの数を 1 行にする */
function splitText(splits: Record<string, number>, unit: string): string {
  return Object.entries(splits)
    .map(([split, count]) => `${splitLabel(split)} ${formatNumber(count)}${unit}`)
    .join('、')
}

/** 場所と作った時刻 (どのバージョンにも共通) */
function Footer({ item }: { item: DatasetSummary }) {
  const short = useShortPath()
  return (
    <>
      <dt className="text-ink-3">場所</dt>
      <dd className="truncate font-mono text-xs" title={item.path}>
        {short(item.path)}
      </dd>
      <dt className="text-ink-3">作った時刻</dt>
      <dd>{item.created_at?.slice(0, 19).replace('T', ' ') ?? '-'}</dd>
    </>
  )
}

/** プロジェクトへ書き出したものの元 (登録したデータか問題の設定) */
function ProjectRow({ item }: { item: DatasetSummary }) {
  if (item.project === undefined) return null
  const from = item.project_from === 'problem' ? '問題' : 'データ'
  return (
    <>
      <dt className="text-ink-3">学習のプロジェクト</dt>
      <dd>
        {item.project
          ? `${from} ${item.project} から学習のプロジェクトへ書き出したもの`
          : '学習のプロジェクトへ書き出したもの'}
      </dd>
    </>
  )
}

/** バージョン 1 と 4 (1 件 = 1 行の表. 4 は 1 件に複数の入力がある) */
function TableCard({ item }: { item: TableDataset }) {
  return (
    <Card
      landmark={false}
      title={<span className="font-mono">{item.name}</span>}
      actions={
        <span className="flex gap-1">
          {item.project !== undefined && <Badge>学習のプロジェクト</Badge>}
          <Badge>{`バージョン ${String(item.format_version)} · ${datasetFormName('table')}`}</Badge>
        </span>
      }
    >
      <dl className="grid grid-cols-[7rem_minmax(0,1fr)] gap-1 text-sm">
        <dt className="text-ink-3">種類とタスク</dt>
        <dd>
          {kindName(item.kind)} · {taskName(item.task)}
        </dd>
        <dt className="text-ink-3">目的変数</dt>
        <dd>
          <span className="font-mono">{item.target ?? '-'}</span>
          {(item.target_count ?? 1) > 1 && ` など ${item.target_count} 列`}
        </dd>
        <dt className="text-ink-3">学習に使う列</dt>
        <dd>{item.features}</dd>
        <dt className="text-ink-3">分割</dt>
        <dd>{splitText(item.splits, '')}</dd>
        {item.anomaly && (
          <>
            <dt className="text-ink-3">正解と異常</dt>
            <dd>
              <AnomalyRows summary={item.anomaly} />
            </dd>
          </>
        )}
        {item.uplift && (
          <>
            <dt className="text-ink-3">処置群と対照群と結果の差</dt>
            <dd>
              <UpliftRows summary={item.uplift} />
            </dd>
          </>
        )}
        {item.price && (
          <>
            <dt className="text-ink-3">値段の範囲と販売数</dt>
            <dd>
              <PriceRows summary={item.price} />
            </dd>
          </>
        )}
        {item.demand && (
          <>
            <dt className="text-ink-3">発注を決める日と期間の合計</dt>
            <dd>
              <DemandRows summary={item.demand} />
            </dd>
          </>
        )}
        <dt className="text-ink-3">モデルに必要なもの</dt>
        <dd>
          <ModelNeeds model={item.model} />
        </dd>
        <ProjectRow item={item} />
        <Footer item={item} />
      </dl>
    </Card>
  )
}

/** バージョン 2 とバージョン 3 (入力と正解がファイルの組. バージョン 3 は項目ごとの中身の手順を持つ) */
function ItemsCard({ item }: { item: ItemsDataset }) {
  const origin = item.target.origin
  const note = originNote(origin)
  const settings = origin.settings ?? {}
  const stepped = item.entries.some((entry) => entry.steps && entry.steps.length > 0)
  // 群分けの表は正解を持たず, 入力の項目は表の列 (正解の出どころと座標の決まりは無い)
  const grouped = item.role === 'group'
  return (
    <Card
      landmark={false}
      title={<span className="font-mono">{item.name}</span>}
      actions={
        <span className="flex gap-1">
          {item.project !== undefined && <Badge>学習のプロジェクト</Badge>}
          <Badge>{`バージョン ${String(item.format_version)} · ${datasetFormName(grouped ? 'group' : 'items')}`}</Badge>
        </span>
      }
    >
      <dl className="grid grid-cols-[7rem_minmax(0,1fr)] gap-1 text-sm">
        <dt className="text-ink-3">役割と正解</dt>
        <dd>
          {item.role ? roleName(item.role) : '-'} ·{' '}
          {grouped
            ? originName('none')
            : item.target.kind
              ? `${entryName(item.target.kind)} (${item.target.kind})`
              : '-'}
        </dd>
        <dt className="text-ink-3">項目</dt>
        <dd>
          <table className="w-full text-xs">
            <thead className="text-left text-ink-3">
              <tr>
                <th className="pr-2 font-normal">名前</th>
                <th className="pr-2 font-normal">種類</th>
                <th className="pr-2 font-normal">単位</th>
                <th className={stepped ? 'pr-2 font-normal' : 'font-normal'}>座標の決まり</th>
                {stepped && <th className="font-normal">1 件ごとの前処理</th>}
              </tr>
            </thead>
            <tbody>
              {item.entries.map((entry) => (
                <tr key={entry.name} className="align-top">
                  <td className="pr-2 font-mono break-all">
                    {entry.name}
                    <span className="ml-1 text-ink-3">
                      ({entry.role === 'target' ? '正解' : '入力'})
                    </span>
                  </td>
                  <td className="pr-2">{entryName(entry.kind, 'その他の値')}</td>
                  <td className="pr-2 break-all">{entry.units ?? '-'}</td>
                  <td className={stepped ? 'break-all pr-2' : 'break-all'}>
                    <span className="font-mono">{conventionText(entry.convention)}</span>
                    {depthConventionText(entry.kind, entry.convention) && (
                      <div className="text-ink-2">
                        {depthConventionText(entry.kind, entry.convention)}
                      </div>
                    )}
                  </td>
                  {stepped && (
                    <td className="font-mono break-all">
                      {entry.steps && entry.steps.length > 0
                        ? entry.steps.map(stepText).join(' → ')
                        : '-'}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </dd>
        <dt className="text-ink-3">分割</dt>
        <dd>
          {splitText(item.splits, ' 件')} (全て {formatNumber(item.items)} 件)
        </dd>
        {!grouped && (
          <>
            <dt className="text-ink-3">正解の出どころ</dt>
            <dd>
              {originName(origin.type)} ({origin.type})
              {origin.name && <span className="ml-1 font-mono">{origin.name}</span>}
              {Object.keys(settings).length > 0 && (
                <div className="font-mono text-xs break-all text-ink-2">
                  {JSON.stringify(settings)}
                </div>
              )}
              {note && <p className="mt-1 text-xs text-warning-text">{note}</p>}
            </dd>
          </>
        )}
        {item.normalization && (
          <>
            <dt className="text-ink-3">正規化</dt>
            <dd>{item.normalization} (表の shift の列。推論のときは同じ正規化をかけます)</dd>
          </>
        )}
        {item.notes.length > 0 && (
          <>
            <dt className="text-ink-3">書き出しの注意</dt>
            <dd>
              <ul className="list-disc pl-4 text-xs text-warning-text">
                {item.notes.map((text) => (
                  <li key={text}>{text}</li>
                ))}
              </ul>
            </dd>
          </>
        )}
        <dt className="text-ink-3">モデルに必要なもの</dt>
        <dd>
          <ModelNeeds model={item.model} error={item.model_error} />
        </dd>
        <ProjectRow item={item} />
        <Footer item={item} />
      </dl>
    </Card>
  )
}

/** 1 枚の頂点か辺の数 (グラフごとに違えば, 最小から最大) */
function sizeText([low, high]: [number, number]): string {
  return low === high ? formatNumber(low) : `${formatNumber(low)}〜${formatNumber(high)}`
}

/** バージョン 5 (頂点と辺でできたグラフ) */
function GraphCard({ item }: { item: GraphDataset }) {
  const columns = [
    { label: '頂点ごとの値', names: item.columns.node },
    { label: '辺ごとの値', names: item.columns.edge },
    { label: 'グラフごとの値', names: item.columns.graph },
  ].filter(({ names }) => names.length > 0)
  return (
    <Card
      landmark={false}
      title={<span className="font-mono">{item.name}</span>}
      actions={
        <span className="flex gap-1">
          {item.project !== undefined && <Badge>学習のプロジェクト</Badge>}
          <Badge>{`バージョン ${String(item.format_version)} · ${kindName('graph')}`}</Badge>
        </span>
      }
    >
      <dl className="grid grid-cols-[7rem_minmax(0,1fr)] gap-1 text-sm">
        <dt className="text-ink-3">分割</dt>
        <dd>
          {item.unit === 'whole'
            ? '分けない (1 枚のグラフを毎回全て使う)'
            : splitText(item.splits, ' 枚')}
        </dd>
        <dt className="text-ink-3">1 枚の大きさ</dt>
        <dd>
          頂点 {sizeText(item.nodes)} 個、辺 {sizeText(item.edges)} 本
        </dd>
        {columns.map(({ label, names }) => (
          <Fragment key={label}>
            <dt className="text-ink-3">{label}</dt>
            <dd className="font-mono break-words">{names.join('、')}</dd>
          </Fragment>
        ))}
        {item.notes.length > 0 && (
          <>
            <dt className="text-ink-3">注意</dt>
            <dd>
              {item.notes.map((note) => (
                <p key={note}>{note}</p>
              ))}
            </dd>
          </>
        )}
        <ProjectRow item={item} />
        <Footer item={item} />
      </dl>
    </Card>
  )
}

/** 読めないもの (知らないバージョン, 壊れたもの). 一覧から消さずに理由を出す */
function UnreadableCard({ item }: { item: UnreadableDataset }) {
  return (
    <Card
      landmark={false}
      title={<span className="font-mono">{item.name}</span>}
      actions={
        <span className="flex items-center gap-1 text-xs text-critical-text">
          <AlertTriangle size={14} aria-hidden />
          {item.unknown_version ? '未対応のバージョン' : '読み取り不可'}
        </span>
      }
    >
      <dl className="grid grid-cols-[7rem_minmax(0,1fr)] gap-1 text-sm">
        <dt className="text-ink-3">バージョン</dt>
        <dd className="font-mono">{String(item.format_version ?? '-')}</dd>
        <dt className="text-ink-3">理由</dt>
        <dd className="break-words">{item.error}</dd>
        <Footer item={item} />
      </dl>
    </Card>
  )
}

function Badge({ children }: { children: string }) {
  return (
    <span className="rounded-full bg-surface-2 px-2 py-0.5 text-xs text-ink-2">{children}</span>
  )
}

/** 書き出した学習用のデータセットの一覧 */
export function DatasetsPage() {
  const api = useApi()
  const datasets = useQuery({ queryKey: ['datasets'], queryFn: api.datasets })
  return (
    <>
      <PageHeader
        breadcrumb={<Link to="/">{STAGE_NAMES.data}</Link>}
        title="書き出したデータセット"
        subtitle={
          <span
            title={`${datasetFormName('table')}と${kindName('graph')}は load_dataset、${datasetFormName('items')} (バージョン 2, 3) は load_items で読み込めます`}
          >
            {datasetFormName('table')}、{datasetFormName('items')}、{kindName('graph')}
            は、学習のプロジェクトの学習スクリプトで読み込めます ({datasetFormName('group')}
            は分析用です)。
          </span>
        }
        actions={
          <Link
            to="/datasets/export"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <Upload className="size-4" aria-hidden />
            ファイルの組を書き出す
          </Link>
        }
      />
      {datasets.isPending && <Spinner />}
      {datasets.error && <ErrorBox live={false} error={datasets.error} />}
      {datasets.data?.length === 0 && (
        <EmptyState icon={Database} title="まだ書き出していません">
          データの一覧からデータを開き、「保存と書き出し」で学習用に書き出すか、「ファイルの組を書き出す」で画像と領域、
          撮影と点群の組を書き出すと、ここに並びます。
        </EmptyState>
      )}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-3 md:grid-cols-2">
        {datasets.data?.map((item) =>
          item.form === 'table' ? (
            <TableCard key={item.path} item={item} />
          ) : item.form === 'items' ? (
            <ItemsCard key={item.path} item={item} />
          ) : item.form === 'graph' ? (
            <GraphCard key={item.path} item={item} />
          ) : (
            <UnreadableCard key={item.path} item={item} />
          ),
        )}
      </div>
    </>
  )
}
