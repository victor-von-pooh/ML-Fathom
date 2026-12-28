import type { EChartsOption } from 'echarts'
import { useState } from 'react'

import type { Profile, Source } from '../../api/types'
import { Card, EmptyState } from '../../components/common'
import { Chart } from '../../lib/chart'
import { cssVar } from '../../lib/chartTheme'
import { taskName } from '../../lib/names'
import { countsOption } from '../../lib/charts'
import { isAudioTarget, isSegmentTarget } from '../../lib/targetSteps'
import { Link2 } from 'lucide-react'

import { POINT_KINDS, ProjectionCard, ScatterCard } from './PointsCards'

/** 正方行列のヒートマップの設定 (-1 から 1 か 0 から 1. 色を CSS の変数から読むので描く時に呼ぶ) */
function heatmapOption(
  names: string[],
  matrix: (number | null)[][],
  signed: boolean,
): EChartsOption {
  const data: [number, number, number | null][] = []
  matrix.forEach((row, i) =>
    row.forEach((value, j) => data.push([j, i, value === null ? null : Number(value.toFixed(3))])),
  )
  const low = cssVar('--series-2')
  const high = cssVar('--series-1')
  const middle = cssVar('--surface-2')
  return {
    tooltip: {
      trigger: 'item',
      formatter: (params: unknown) => {
        const value = (params as { value: [number, number, number | null] }).value
        return `${names[value[1]]} × ${names[value[0]]}: ${value[2] ?? '-'}`
      },
    },
    grid: { left: 8, right: 8, top: 8, bottom: 8, containLabel: true },
    xAxis: {
      type: 'category',
      data: names,
      axisLabel: { rotate: 60, width: 90, overflow: 'truncate' },
    },
    // 上から下に並べ, 対角 (自分どうし) を左上から右下に
    yAxis: {
      type: 'category',
      data: names,
      inverse: true,
      axisLabel: { width: 110, overflow: 'truncate' },
    },
    visualMap: {
      min: signed ? -1 : 0,
      max: 1,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
      inRange: { color: signed ? [low, middle, high] : [middle, high] },
      show: false,
    },
    series: [
      {
        type: 'heatmap',
        data,
        // 列が少ない場合はマスに値を書く
        label: {
          show: names.length <= 12,
          formatter: (p: unknown) => {
            const value = (p as { value: [number, number, number | null] }).value[2]
            return value === null ? '' : value.toFixed(2)
          },
        },
        emphasis: { itemStyle: { borderColor: cssVar('--text') } },
      },
    ],
  }
}

/**
 * 目的の列との関係, 列の間の相関, 表と時系列では 2 つの列の散布図と行を 2 次元に縮めた図.
 * 散布図は目的変数が変わったら選んだ組を捨てて選び直す (key に目的変数を入れる)
 */
export function RelationsTab({
  profile,
  source,
  noTarget = false,
}: {
  profile: Profile
  source: Source
  /** 目的変数を使わない問題から始めたデータか (選ぶよう案内しない) */
  noTarget?: boolean
}) {
  const [method, setMethod] = useState<'pearson' | 'spearman'>('spearman')
  const target = profile.target
  const segmentTarget = isSegmentTarget(profile.summary.segments_column, target?.column ?? null)
  const audioTarget = isAudioTarget(profile.summary.target_audio_columns, target?.column ?? null)
  const correlations = profile.correlations
  const associations = profile.associations
  const size = (count: number) => Math.min(640, Math.max(240, count * 26 + 120))
  return (
    <div className="space-y-4">
      {target ? (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
          <Card
            name="目的変数"
            title={
              segmentTarget
                ? `目的変数 ${target.column} (区間)`
                : audioTarget
                  ? `目的変数 ${target.column} (正解の音声)`
                  : `目的変数 ${target.column} (${taskName(target.task)})`
            }
          >
            {/* 区間の列は音声ごとの区間の JSON で, 分析が分類と推定しても値はクラスではない */}
            {segmentTarget ? (
              <p className="text-sm text-ink-3">
                音声ごとの区間の列です。区間のクラスと刻みの数は、「区間の正解の手順」で書き出すと決まります。
              </p>
            ) : audioTarget ? (
              <p className="text-sm text-ink-3">
                正解の音声の場所の列です。正解の音声は「正解の音声の手順」で、入力と同じ形の波形にして書き出します。
              </p>
            ) : target.classes ? (
              <Chart
                label="クラスの件数"
                height={Math.max(160, target.classes.length * 24)}
                option={countsOption(target.classes.slice(0, 30))}
              />
            ) : (
              <p className="text-sm text-ink-3">回帰の目的変数の分布は「列」で見られます。</p>
            )}
          </Card>
          <Card title="目的変数との関連の強さ (強い順)">
            <Chart
              label="目的変数との関連の強さ"
              height={Math.max(160, Math.min(target.associations.length, 25) * 22)}
              option={countsOption(
                target.associations.slice(0, 25).map((item) => ({
                  value: item.column,
                  count: Number(item.strength.toFixed(3)),
                })),
              )}
            />
            <p className="mt-2 text-xs text-ink-3">
              数値どうしは順位の相関、数値とカテゴリは相関比、カテゴリどうしは Cramér の V (どれも 0
              から 1)。関係が強すぎる列はリークの疑いがあります。
            </p>
          </Card>
        </div>
      ) : noTarget ? (
        <p className="text-sm text-ink-2">
          この問題では目的変数を使わないので、列どうしの関係だけを出します。
        </p>
      ) : (
        <EmptyState icon={Link2} title="目的変数が決まっていません">
          上の「目的変数」で予測したい列を選ぶと、その列と各列の関係が出ます。
        </EmptyState>
      )}
      {correlations.columns.length >= 2 && (
        <Card
          title="数値の列の相関"
          actions={
            <select
              aria-label="相関の種類"
              value={method}
              onChange={(event) => setMethod(event.target.value as 'pearson' | 'spearman')}
              className="h-7 rounded border border-line bg-surface px-1 text-xs"
            >
              <option value="spearman">Spearman (順位)</option>
              <option value="pearson">Pearson (直線)</option>
            </select>
          }
        >
          <Chart
            label="相関のヒートマップ"
            height={size(correlations.columns.length)}
            option={() => heatmapOption(correlations.columns, correlations[method], true)}
          />
        </Card>
      )}
      {associations.columns.length >= 2 && (
        <Card title="カテゴリの列の関連 (Cramér の V)">
          <Chart
            label="カテゴリの列の関連のヒートマップ"
            height={size(associations.columns.length)}
            option={() => heatmapOption(associations.columns, associations.cramers_v, false)}
          />
        </Card>
      )}
      {POINT_KINDS.has(source.kind) && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
          <ScatterCard
            key={`${source.target ?? ''} ${JSON.stringify(source.options)}`}
            source={source}
            profile={profile}
          />
          <ProjectionCard source={source} />
        </div>
      )}
    </div>
  )
}
