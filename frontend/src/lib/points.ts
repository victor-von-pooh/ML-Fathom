import type { EChartsOption } from 'echarts'

import type { PlacedPoints, PlotPoint } from '../api/types'
import { cssVar, seriesColors } from './chartTheme'
import { formatNumber } from './format'

/** 点の大きさ (点が多いほど小さくし, 重なりで形が隠れないようにする) */
export function pointSize(count: number): number {
  if (count > 1000) return 4
  if (count > 300) return 6
  return 8
}

/**
 * クラスごとの点の形 (色を見分けにくい人も, 形でクラスを見分けられるように). ML-EDA が
 * 色分けするクラスの上限 (8) と同じ数
 */
export const CLASS_SYMBOLS = [
  'circle',
  'rect',
  'triangle',
  'diamond',
  'pin',
  'arrow',
  'roundRect',
  'emptyCircle',
]

/** 数の列の選び肢にできる pandas の型か (真偽値を除く整数と浮動小数) */
export function isNumberType(dtype: string): boolean {
  return /^(u?int|Int|UInt|float|Float)\d*$/.test(dtype)
}

/** 散布図に出す 1 つの点の説明 */
function pointText(point: PlotPoint, xName: string, yName: string, colorName?: string): string {
  const lines = [`${xName}: ${formatNumber(point[0])}`, `${yName}: ${formatNumber(point[1])}`]
  if (colorName !== undefined) lines.push(`${colorName}: ${formatNumber(point[2])}`)
  return lines.join('<br>')
}

/**
 * 点の並びを描く散布図の設定. 2 つの列の散布図と 2 次元の図で共通に使う
 * (画像の埋め込みを縮めた点も, 同じ形で渡せば描ける). 色を CSS の変数から読むので描く時に呼ぶ
 */
export function pointsOption(placed: PlacedPoints, xName: string, yName: string): EChartsOption {
  const size = pointSize(placed.points.length)
  const color = placed.color
  const axes = {
    xAxis: { type: 'value', name: xName, nameLocation: 'middle', nameGap: 28, scale: true },
    yAxis: { type: 'value', name: yName, nameLocation: 'middle', nameGap: 44, scale: true },
  } satisfies EChartsOption
  const tooltip = (name?: string) => ({
    trigger: 'item' as const,
    formatter: (params: unknown) =>
      pointText((params as { value: PlotPoint }).value, xName, yName, name),
  })

  // 色分けしない場合は 1 つの系列
  if (color === null) {
    return {
      ...axes,
      tooltip: tooltip(),
      grid: { left: 56, right: 16, top: 16, bottom: 44, containLabel: true },
      series: [{ type: 'scatter', data: placed.points, symbolSize: size }],
    }
  }

  // 数の色は 2 色の間の濃さ
  if (color.kind === 'number') {
    return {
      ...axes,
      tooltip: tooltip(color.column),
      grid: { left: 56, right: 72, top: 16, bottom: 44, containLabel: true },
      visualMap: {
        type: 'continuous',
        dimension: 2,
        min: color.min ?? 0,
        max: color.max ?? 1,
        text: [color.column, ''],
        right: 0,
        top: 'middle',
        calculable: false,
        inRange: { color: [cssVar('--series-1'), cssVar('--series-2')] },
        outOfRange: { color: cssVar('--text-3') },
      },
      series: [{ type: 'scatter', data: placed.points, symbolSize: size }],
    }
  }

  // クラスの色は, クラスごとの系列 (色と形) にして凡例を付ける
  const colors = seriesColors()
  return {
    ...axes,
    color: color.classes.map((_, index) => colors[index % colors.length] ?? ''),
    tooltip: tooltip(color.column),
    legend: { type: 'scroll', top: 0 },
    grid: { left: 56, right: 16, top: 40, bottom: 44, containLabel: true },
    series: color.classes.map((item, index) => ({
      type: 'scatter' as const,
      name: item.value,
      symbol: CLASS_SYMBOLS[index % CLASS_SYMBOLS.length],
      data: placed.points.filter((point) => String(point[2]) === item.value),
      symbolSize: size,
    })),
  }
}
