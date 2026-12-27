import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useId, useState } from 'react'

import { useApi } from '../../api/client'
import type { ArraySide, ItemsInfo } from '../../api/types'
import { ArrayCompare, type ArraySelection } from '../../components/array-view'
import {
  axisNames,
  clampSlice,
  formatArrayValue,
  sliceSizes,
} from '../../components/array-view-utils'
import { ErrorBox, Spinner, StatTile } from '../../components/common'
import { optionName } from '../../lib/stepNames'
import { formatCount } from '../../lib/format'

// 値の要約の表に並べるチャンネルの数の上限 (入力と正解のそれぞれ)
const STAT_CHANNELS = 8

/** 配列の形を「1×32×32」と書く (軸の名前は hint に出す) */
function shapeValue(side: ArraySide): string {
  return side.shape.join('×')
}

/** 形の軸の並びの説明 (「チャンネル、縦、横の順」) */
function axisHint(side: ArraySide): string {
  return `${side.name}。${axisNames(side.shape).join('、')}の順`
}

/** 入力か正解の配列の, チャンネルごとの値の要約の行 */
function StatRows({ title, side }: { title: string; side: ArraySide }) {
  const shown = side.stats.slice(0, STAT_CHANNELS)
  return (
    <>
      {shown.map((stat) => (
        <tr key={stat.name} className="border-t border-line first:border-t-0">
          <th scope="row" className="py-1 pr-3 text-left font-normal text-ink-2">
            {title}
          </th>
          <td className="py-1 pr-3 font-mono">{stat.name}</td>
          <td className="py-1 pr-3 text-right tabular-nums">{formatArrayValue(stat.min)}</td>
          <td className="py-1 pr-3 text-right tabular-nums">{formatArrayValue(stat.max)}</td>
          <td className="py-1 pr-3 text-right tabular-nums">{formatArrayValue(stat.mean)}</td>
          <td className="py-1 text-right tabular-nums">{formatArrayValue(stat.std)}</td>
        </tr>
      ))}
      {side.stats.length > shown.length && (
        <tr className="border-t border-line">
          <td colSpan={6} className="py-1 text-ink-3">
            {title}のチャンネルは全部で {side.stats.length} 個です。先頭の {shown.length}{' '}
            個を出しています。
          </td>
        </tr>
      )}
    </>
  )
}

/**
 * 数値の配列のデータの要約. 件数と入力と正解の形, チャンネルごとの値の範囲 (元の単位).
 * 単位の違うチャンネルが並ぶときに, 桁の違いが分かるように表にする
 */
export function ArrayStats({ items }: { items: ItemsInfo }) {
  const id = useId()
  const { input, target } = items
  if (!input) return null
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatTile label="件数" value={formatCount(items.count)} />
        <StatTile label="入力の形" value={shapeValue(input)} hint={axisHint(input)} />
        {target ? (
          <StatTile label="正解の形" value={shapeValue(target)} hint={axisHint(target)} />
        ) : (
          <StatTile label="正解の形" value="-" hint="正解の配列がありません" />
        )}
      </div>
      <div className="overflow-x-auto">
        <p id={id} className="mb-1 text-xs text-ink-3">
          チャンネルごとの値 (元の単位。{formatCount(items.stat_items)} 件から数えました)
        </p>
        <table aria-labelledby={id} className="w-full max-w-2xl text-xs whitespace-nowrap">
          <thead className="text-ink-3">
            <tr>
              <th scope="col" className="py-1 pr-3 text-left font-normal">
                配列
              </th>
              <th scope="col" className="py-1 pr-3 text-left font-normal">
                チャンネル
              </th>
              <th scope="col" className="py-1 pr-3 text-right font-normal">
                最小
              </th>
              <th scope="col" className="py-1 pr-3 text-right font-normal">
                最大
              </th>
              <th scope="col" className="py-1 pr-3 text-right font-normal">
                平均
              </th>
              <th scope="col" className="py-1 text-right font-normal">
                標準偏差
              </th>
            </tr>
          </thead>
          <tbody>
            <StatRows title="入力" side={input} />
            {target && <StatRows title="正解" side={target} />}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/** 入力か正解の 1 つのチャンネルと切り口を読む (選び直す間は前の絵を出したままにする) */
function useArrayView(
  sourceId: string,
  index: number,
  side: 'input' | 'target',
  selection: ArraySelection,
  enabled: boolean,
) {
  const api = useApi()
  return useQuery({
    queryKey: ['array', sourceId, index, side, selection.channel, selection.slice.join(',')],
    queryFn: () => api.itemArray(sourceId, index, { side, ...selection }),
    enabled,
    placeholderData: keepPreviousData,
  })
}

/**
 * 選んだ 1 件の入力と正解の配列を並べて描く. 入力と正解は単位が違うことがあるので, 色の範囲は
 * それぞれの値の範囲で塗る. チャンネルと切り口は入力と正解で別々に選ぶ
 */
export function ArrayItemView({
  sourceId,
  index,
  items,
}: {
  sourceId: string
  index: number
  items: ItemsInfo
}) {
  const [input, setInput] = useState<ArraySelection>({ channel: 0, slice: [] })
  const [target, setTarget] = useState<ArraySelection>({ channel: 0, slice: [] })
  const hasTarget = Boolean(items.target)
  const given = useArrayView(sourceId, index, 'input', input, true)
  const wanted = useArrayView(sourceId, index, 'target', target, hasTarget)
  const failure = given.error ?? wanted.error
  const ready = given.data && (!hasTarget || wanted.data)
  if (failure && !ready) return <ErrorBox error={failure} />
  if (!ready || !given.data) return <Spinner label="配列を読み込み中" />
  const panels = [
    {
      key: 'input',
      title: `入力 (${items.input?.name ?? ''})`,
      data: given.data,
      channel: input.channel,
      slice: clampSlice(input.slice, sliceSizes(given.data.shape)),
      onSelect: setInput,
    },
    ...(wanted.data
      ? [
          {
            key: 'target',
            title: `正解 (${items.target?.name ?? ''})`,
            data: wanted.data,
            channel: target.channel,
            slice: clampSlice(target.slice, sliceSizes(wanted.data.shape)),
            onSelect: setTarget,
          },
        ]
      : []),
  ]
  return (
    <div className="space-y-3">
      {failure && <ErrorBox error={failure} />}
      <ArrayCompare label="入力と正解" panels={panels} />
      {!hasTarget && (
        <p className="text-sm text-ink-3">
          正解の配列がありません。読み込みの設定の「{optionName('target')}
          」で選ぶと、並べて見られます。
        </p>
      )}
    </div>
  )
}
