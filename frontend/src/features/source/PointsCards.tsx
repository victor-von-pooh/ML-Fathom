import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useId, useState } from 'react'

import { ApiError, useApi } from '../../api/client'
import type { PlacedPoints, Profile, Source } from '../../api/types'
import { Card, ErrorBox, Spinner } from '../../components/common'
import { Chart } from '../../lib/chart'
import { formatPercent } from '../../lib/format'
import { isNumberType, pointsOption } from '../../lib/points'

/** 散布図と 2 次元の図を描くデータの種類 (ML-EDA が読むもの) */
export const POINT_KINDS = new Set(['table', 'timeseries'])

/** 図の高さ */
const HEIGHT = 360

/** 選んだ散布図の列 (color は空で色分けしない) */
interface Pair {
  x: string
  y: string
  color: string
}

/** 除いた行と抜き出した行の説明 (無ければ出さない) */
function RowsNote({ placed, missingText }: { placed: PlacedPoints; missingText: string }) {
  const lines: string[] = []
  if (placed.missing > 0) lines.push(missingText.replace('{n}', placed.missing.toLocaleString()))
  if (placed.sampled) {
    lines.push(
      `全 ${placed.used.toLocaleString()} 行のうち ${placed.shown.toLocaleString()} 行を抜き出して描いています。`,
    )
  }
  if (lines.length === 0) return null
  return (
    <ul className="mt-2 space-y-0.5 text-xs text-ink-3">
      {lines.map((line) => (
        <li key={line}>{line}</li>
      ))}
    </ul>
  )
}

/** 列を選ぶ欄 */
function ColumnSelect({
  label,
  value,
  options,
  onChange,
  none,
}: {
  label: string
  value: string
  options: string[]
  onChange: (value: string) => void
  /** 「なし」の選び肢の文 (省くと出さない) */
  none?: string
}) {
  const id = useId()
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <label htmlFor={id} className="text-xs text-ink-2">
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="h-8 min-w-0 rounded border border-line bg-surface px-1 text-sm"
      >
        {none !== undefined && <option value="">{none}</option>}
        {options.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
    </div>
  )
}

/**
 * 2 つの列の散布図. 開いたときは ML-EDA が目的変数との関係で選んだ組で描き, 列を選び替えられる.
 * 目的変数が変わったら選んだ組を捨てて選び直す (呼ぶ側が key に目的変数を入れる)
 */
export function ScatterCard({ source, profile }: { source: Source; profile: Profile }) {
  const api = useApi()
  const [chosen, setChosen] = useState<Pair | null>(null)
  const result = useQuery({
    queryKey: ['scatter', source.id, source.target ?? null, chosen],
    queryFn: () => api.scatter(source.id, chosen ?? undefined),
    // 選ぶ前は組を選ばせ, 選んだ後は横軸と縦軸が揃ったら描く
    enabled: chosen === null || (chosen.x !== '' && chosen.y !== ''),
    // 列を選び替える間も, 前の図を出したままにする
    placeholderData: keepPreviousData,
    retry: false,
  })
  const names = Object.keys(profile.columns)
  const numbers = names.filter((name) => isNumberType(profile.columns[name]?.dtype ?? ''))
  const scatter = result.data?.scatter ?? null
  const suggestion = result.data?.suggestion ?? null
  // 選んでいる組. 選ぶ前は選ばれた組で, 組が無いか読めなくても数の列が 2 つあれば空の欄を出す
  const current: Pair | null =
    chosen ??
    (scatter
      ? { x: scatter.x, y: scatter.y, color: scatter.color?.column ?? '' }
      : numbers.length >= 2 && !result.isPending
        ? { x: '', y: '', color: '' }
        : null)
  const unchosen = current !== null && (current.x === '' || current.y === '')
  const change = (field: keyof Pair) => (value: string) =>
    current && setChosen({ ...current, [field]: value })

  return (
    <Card title="2 つの列の散布図">
      {result.isPending && result.fetchStatus !== 'idle' && (
        <Spinner label="散布図を描いています" />
      )}
      {result.isError && <ErrorBox error={result.error} live={false} />}
      {chosen === null && result.data && !scatter && (
        <p className="mb-2 text-sm text-ink-3">
          {suggestion?.reason ?? '散布図を描ける列がありません。'}
        </p>
      )}
      {current && (
        <div className="mb-3 grid grid-cols-[repeat(3,minmax(0,1fr))] gap-3">
          <ColumnSelect
            label="横軸"
            value={current.x}
            options={numbers}
            onChange={change('x')}
            none={current.x === '' ? '選んでください' : undefined}
          />
          <ColumnSelect
            label="縦軸"
            value={current.y}
            options={numbers}
            onChange={change('y')}
            none={current.y === '' ? '選んでください' : undefined}
          />
          <ColumnSelect
            label="色分け"
            value={current.color}
            options={names}
            onChange={change('color')}
            none="なし"
          />
        </div>
      )}
      {unchosen && <p className="text-sm text-ink-3">横軸と縦軸の列を選ぶと描きます。</p>}
      {chosen === null && suggestion?.x && (
        <p className="mb-2 text-xs text-ink-2">{suggestion.reason}</p>
      )}
      {scatter && !unchosen && (
        <>
          <Chart
            label={`${scatter.x} と ${scatter.y} の散布図`}
            height={HEIGHT}
            option={() => pointsOption(scatter, scatter.x, scatter.y)}
          />
          <RowsNote placed={scatter} missingText="どちらかの値が欠けた {n} 行を除いています。" />
        </>
      )}
    </Card>
  )
}

/** 表の 1 行を, 数の列の主成分分析で 2 次元に縮めた図 (目的変数で色分けする) */
export function ProjectionCard({ source }: { source: Source }) {
  const api = useApi()
  const result = useQuery({
    queryKey: ['projection', source.id, source.target ?? null],
    queryFn: () => api.projection(source.id),
    retry: false,
  })
  const data = result.data
  const axisName = (index: number) =>
    data
      ? `第 ${index + 1} 主成分 (ばらつきの ${formatPercent(data.axes[index]?.explained ?? 0, 0)})`
      : ''
  return (
    <Card title="行を 2 次元に縮めた図 (主成分分析)">
      {result.isPending && <Spinner label="2 次元に縮めています" />}
      {result.isError &&
        // 描けない理由 (数の列が足りないなど) は普通の文で出し, 他のエラーだけを赤くする
        (result.error instanceof ApiError && result.error.status === 422 ? (
          <p className="text-sm text-ink-3">{result.error.message}</p>
        ) : (
          <ErrorBox error={result.error} live={false} />
        ))}
      {data && (
        <>
          <p className="mb-2 text-xs text-ink-2">
            目的変数を除く数の列 {data.columns.length} 個を標準化し、主成分分析で 2
            次元にしました。2 つの軸で、元のばらつきの{' '}
            {formatPercent((data.axes[0]?.explained ?? 0) + (data.axes[1]?.explained ?? 0), 0)}{' '}
            を表しています。
            {data.color === null
              ? '目的変数を選ぶと、点を目的変数で色分けします。'
              : data.color.kind === 'number'
                ? `点の色の濃さは目的変数 ${data.color.column} の値です。濃い点と薄い点が別々の所に集まって見えれば、数の列で予測できる見込みがあります。`
                : `点の色は目的変数 ${data.color.column} のクラスです。クラスが分かれて見えれば、数の列で見分けられる見込みがあります。`}
          </p>
          <Chart
            label="行を 2 次元に縮めた図"
            height={HEIGHT}
            option={() => pointsOption(data, axisName(0), axisName(1))}
          />
          <dl className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-0.5 text-xs text-ink-2">
            {data.axes.map((axis, index) => (
              <div key={index} className="contents">
                <dt>第 {index + 1} 主成分で重みの大きい列</dt>
                <dd className="break-words">
                  {axis.loadings
                    .map(
                      (item) =>
                        `${item.column} (${item.weight >= 0 ? '+' : ''}${item.weight.toFixed(2)})`,
                    )
                    .join('、')}
                </dd>
              </div>
            ))}
          </dl>
          {data.notes.length > 0 && (
            <ul className="mt-2 space-y-0.5 text-xs text-ink-3">
              {data.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          )}
        </>
      )}
    </Card>
  )
}
