import { useMutation } from '@tanstack/react-query'
import clsx from 'clsx'
import { Eye } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type {
  AudioPreviewItem,
  FeaturePreviewItem,
  ItemPreview,
  ItemPreviewItem,
  PointsItem,
  Recipe,
} from '../../api/types'
import { ArrayCompare, type ArraySelection } from '../../components/array-view'
import {
  axisNames,
  clampSlice,
  sliceSizes,
  type ArrayViewData,
} from '../../components/array-view-utils'
import { Button, Card, ErrorBox, Spinner } from '../../components/common'
import { formatCount, formatNumber } from '../../lib/format'
import { revisionLabel } from '../../lib/pretrained'
import { formatSeconds, WAVE, waveformPath } from '../../lib/waveform'
import { AudioPlayer } from './AudioView'
import { PointCloudView } from './PointCloudView'

// 文の後の番号の並びで見せる数
const TOKENS = 48

/** 形を (3, 32, 32) のように書く */
function shapeText(shape: number[]) {
  return `(${shape.join(', ')})`
}

/** 画像の前と後 */
function ImagePair({ item }: { item: ItemPreviewItem }) {
  return (
    <figure className="rounded-lg border border-line bg-surface p-2">
      <div className="grid grid-cols-2 gap-2">
        {(['before', 'after'] as const).map((side) => (
          <div key={side}>
            <img
              src={item[side] as string}
              alt={`#${item.index} の${side === 'before' ? '手順の前' : '手順の後'}`}
              className="aspect-square w-full rounded bg-surface-2 object-contain [image-rendering:pixelated]"
            />
            <div className="mt-0.5 text-center text-[10px] text-ink-3">
              {side === 'before' ? '前' : '後'}
            </div>
          </div>
        ))}
      </div>
      <figcaption className="mt-1 truncate text-xs">
        {item.label && <span className="font-semibold">{item.label} </span>}
        <span className="text-ink-3">
          #{item.index} {shapeText(item.shape)}
        </span>
      </figcaption>
    </figure>
  )
}

/** 文の前と, 後の番号の並び (語に戻したもの) */
function TextPair({ item }: { item: ItemPreviewItem }) {
  const tokens = item.after as [number, string][]
  // 後ろの詰め物 (<pad>) は 1 つにまとめる
  let end = tokens.length
  while (end > 0 && tokens[end - 1]![1] === '<pad>') end -= 1
  const shown = tokens.slice(0, Math.min(end, TOKENS))
  const pads = tokens.length - end
  return (
    <li className="px-4 py-2 text-sm">
      <div className="mb-1 flex gap-2 text-xs text-ink-3">
        <span className="tabular-nums">#{item.index}</span>
        {item.label && <span className="font-semibold text-ink-2">{item.label}</span>}
        <span>{shapeText(item.shape)}</span>
      </div>
      <p className="line-clamp-2 whitespace-pre-wrap">{item.before as string}</p>
      <ul aria-label="番号の並び" className="mt-1 flex flex-wrap gap-1">
        {shown.map(([id, word], at) => (
          <li
            key={at}
            title={`番号 ${id}`}
            className={clsx(
              'rounded px-1 font-mono text-[11px]',
              word === '<unk>'
                ? 'bg-surface-2 text-warning-text'
                : 'bg-accent-soft text-accent-text',
            )}
          >
            {word}
          </li>
        ))}
        {end > TOKENS && <li className="text-[11px] text-ink-3">… 他 {end - TOKENS}</li>}
        {pads > 0 && (
          <li
            title="長さをそろえるパディング (番号 0)"
            className="rounded bg-surface-2 px-1 font-mono text-[11px] text-ink-3"
          >
            {'<pad>'} × {pads}
          </li>
        )}
      </ul>
    </li>
  )
}

/** 前と後を見る 1 件を選ぶ欄 */
function ItemSelect({
  items,
  at,
  onChange,
}: {
  items: ItemPreviewItem[]
  at: number
  onChange: (at: number) => void
}) {
  return (
    <label className="flex items-center gap-2 text-sm">
      <span className="text-ink-3">件</span>
      <select
        value={at}
        onChange={(event) => onChange(Number(event.target.value))}
        className="h-8 rounded border border-line bg-surface px-2"
      >
        {items.map((entry, position) => (
          <option key={entry.index} value={position}>
            #{entry.index} {entry.label ?? ''}
          </option>
        ))}
      </select>
    </label>
  )
}

/** 点群の前と後 (選んだ 1 件) */
function CloudPair({ items }: { items: ItemPreviewItem[] }) {
  const [at, setAt] = useState(0)
  const item = items[Math.min(at, items.length - 1)]
  if (!item) return null
  const before = item.before as PointsItem
  const after = item.after as PointsItem
  return (
    <div className="space-y-2">
      <ItemSelect items={items} at={at} onChange={setAt} />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-3 md:grid-cols-2">
        <div>
          <p className="mb-1 text-xs text-ink-3">前 (点 {formatCount(before.count)})</p>
          <PointCloudView item={before} label={`#${item.index} の手順の前`} />
        </div>
        <div>
          <p className="mb-1 text-xs text-ink-3">
            後 (点 {formatCount(after.count)}、形 {shapeText(item.shape)})
          </p>
          <PointCloudView item={after} label={`#${item.index} の手順の後`} />
        </div>
      </div>
    </div>
  )
}

/** 学習済みのモデルの特徴の抽出の後か (音声ではなく特徴を返す) */
function isFeatures(after: ItemPreviewItem['after']): after is FeaturePreviewItem {
  return typeof after === 'object' && 'features' in after
}

/** 学習済みのモデルの特徴の抽出をかけた後の 1 件 (音ではないので鳴らさない) */
function FeaturesView({ view, name }: { view: FeaturePreviewItem; name: string }) {
  const { model, revision, sampling_rate: rate, local } = view.features
  const wave = view.waveform
  return (
    <div className="space-y-2">
      <p className="text-xs text-ink-3 [overflow-wrap:anywhere]">
        学習済みのモデル <span className="font-mono">{model}</span>
        {` で取り出した特徴です (${revisionLabel(revision, local)}、標本化の周波数 ${formatNumber(rate)} Hz)。音ではないので再生しません。`}
      </p>
      {view.image && (
        <figure>
          <img
            src={view.image}
            alt={`${name}の特徴`}
            className="h-24 w-full rounded-lg bg-surface-2 object-fill [image-rendering:pixelated]"
          />
          <figcaption className="mt-1 text-xs text-ink-3">
            縦は特徴の次元、横は時間。明るいほど値が大きい
          </figcaption>
        </figure>
      )}
      {wave && (
        <figure>
          <svg
            role="img"
            aria-label={`${name}の波形 (${formatSeconds(wave.seconds)})`}
            viewBox={`0 0 ${WAVE.width} ${WAVE.height}`}
            preserveAspectRatio="none"
            className="h-24 w-full rounded-lg bg-surface-2"
          >
            <line
              x1={0}
              y1={WAVE.height / 2}
              x2={WAVE.width}
              y2={WAVE.height / 2}
              className="stroke-line"
              vectorEffect="non-scaling-stroke"
            />
            <path d={waveformPath(wave.waveform.min, wave.waveform.max)} className="fill-accent" />
          </svg>
          <figcaption className="mt-1 text-xs text-ink-3">
            モデルに渡す波形。縦は振幅の最大を 1 にそろえ、横は 0 から {formatSeconds(wave.seconds)}
            {view.valid_seconds !== undefined &&
              `。パディングを除いた長さは ${formatSeconds(view.valid_seconds)}`}
          </figcaption>
        </figure>
      )}
    </div>
  )
}

/** 音声の前と後 (選んだ 1 件の再生と波形. 学習済みのモデルの特徴の抽出の後は特徴) */
function AudioPair({ items }: { items: ItemPreviewItem[] }) {
  const [at, setAt] = useState(0)
  const item = items[Math.min(at, items.length - 1)]
  if (!item) return null
  const features = isFeatures(item.after)
  return (
    <div className="space-y-2">
      <ItemSelect items={items} at={at} onChange={setAt} />
      <p className="text-xs text-ink-3">
        {features
          ? '前の再生と波形は先頭の 5 秒までです。'
          : '前も後も、再生と波形は先頭の 5 秒までです。'}
      </p>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-3 md:grid-cols-2">
        {(['before', 'after'] as const).map((side) => {
          const view = item[side]
          const name = `#${item.index} の手順の${side === 'before' ? '前' : '後'}`
          return (
            <div key={side}>
              <p className="mb-1 text-xs font-semibold text-ink-2">
                {side === 'before' ? '前' : `後 (形 ${shapeText(item.shape)})`}
              </p>
              {isFeatures(view) ? (
                <FeaturesView view={view} name={name} />
              ) : (
                // 件を変えたら再生した位置も戻す
                <AudioPlayer
                  key={`${item.index}-${side}`}
                  audio={view as AudioPreviewItem}
                  src={(view as AudioPreviewItem).src}
                  name={name}
                  height="h-24"
                />
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

/**
 * 格子を粗くして切り口の番号が前と変わったときの, 後の図の切り口 (同じなら無し). スライダーの番号は
 * 図より先に変わるので, 同じ結果の中の番号どうしを比べる
 */
function placeNote(before: ArrayViewData, after: ArrayViewData) {
  if (!after.slice || after.slice.every((at, axis) => at === before.slice?.[axis])) return undefined
  const names = axisNames(after.shape)
  const places = sliceSizes(after.shape).map(
    (size, axis) => `${names[axis + 1]} の位置 ${after.slice?.[axis]} / ${size - 1}`,
  )
  return `前と同じ場所です (${places.join('、')})。`
}

/**
 * 数値の配列の前と後 (選んだ 1 件). 前は元の単位, 後は手順をかけた値なので, 色の範囲はそれぞれの
 * 範囲で塗る. 前と後で同じチャンネルの同じ場所を見せ, 選び直すと呼び出し側が試し直す
 */
function ArrayPair({
  items,
  view,
  onView,
}: {
  items: ItemPreviewItem[]
  view: ArraySelection
  onView: (next: ArraySelection) => void
}) {
  const [at, setAt] = useState(0)
  const item = items[Math.min(at, items.length - 1)]
  if (!item) return null
  const before = item.before as ArrayViewData
  const after = item.after as ArrayViewData
  const slice = clampSlice(view.slice, sliceSizes(before.shape))
  return (
    <div className="space-y-2">
      <ItemSelect items={items} at={at} onChange={setAt} />
      <ArrayCompare
        label={`#${item.index} の前処理の前と後`}
        panels={[
          {
            key: 'before',
            title: '前',
            data: before,
            channel: view.channel,
            slice,
            onSelect: onView,
          },
          {
            key: 'after',
            title: '後',
            data: after,
            channel: view.channel,
            note: placeNote(before, after),
          },
        ]}
      />
    </div>
  )
}

/** 中身の手順を数件にかけた前と後 (押したときに読む) */
export function ItemPreviewCard({
  sourceId,
  kind,
  recipe,
  reasons,
}: {
  sourceId: string
  kind: string
  recipe: Recipe
  /** 試せない理由を並べた要素の id (理由があれば押せない) */
  reasons?: string
}) {
  const api = useApi()
  // 数値の配列だけ. 前と後を見せるチャンネルと切り口 (選び直すと同じ手順で試し直す)
  const [view, setView] = useState<ArraySelection>({ channel: 0, slice: [] })
  // 選び直して試し直す間も, 前の結果を出したままにする (数値の配列だけ)
  const [kept, setKept] = useState<ItemPreview | undefined>()
  const run = useMutation({
    mutationFn: (attempt: { recipe: Recipe; view: ArraySelection }) =>
      kind === 'array'
        ? api.itemPreview(sourceId, attempt.recipe, 8, attempt.view)
        : api.itemPreview(sourceId, attempt.recipe),
    onSuccess: setKept,
  })
  const data = run.data ?? (kind === 'array' ? kept : undefined)
  // 試した後に手順を変えた場合は, 古い結果だと分かるようにする
  const stale =
    run.variables !== undefined && JSON.stringify(run.variables.recipe) !== JSON.stringify(recipe)
  return (
    <Card
      title="1 件ごとの前処理の前と後"
      actions={
        <Button
          icon={Eye}
          disabled={run.isPending || reasons !== undefined}
          aria-describedby={reasons}
          onClick={() => run.mutate({ recipe, view })}
        >
          {data ? 'もう一度試す' : '数件で試す'}
        </Button>
      }
    >
      {!data && !run.isPending && !run.error && (
        <p className="text-sm text-ink-3">
          「数件で試す」で、学習用から選んだ数件に 1 件ごとの前処理をかけた前と後を見られます。
          値を学ぶ手順 (正規化、語彙) は学習用の少ない見本で当てはめます。
        </p>
      )}
      {run.isPending && !data && <Spinner label="中身を読んで試しています" />}
      {run.error && <ErrorBox error={run.error} />}
      {data && (
        <div className={clsx('space-y-2', stale && '[&>:not(:first-child)]:opacity-50')}>
          {stale ? (
            <p role="status" className="text-sm font-semibold text-warning-text">
              手順が変わりました。「もう一度試す」で今の手順の前と後を見られます
              (下は前の手順の結果)。
            </p>
          ) : (
            <p className="text-xs text-ink-3">
              学習用の {formatCount(data.fit_rows)} 件で当てはめた
              (書き出しではもっと多くの件で当てはめます)。
            </p>
          )}
          {kind === 'image' && (
            <ul className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {data.items.map((item) => (
                <li key={item.index}>
                  <ImagePair item={item} />
                </li>
              ))}
            </ul>
          )}
          {kind === 'text' && (
            <ul className="divide-y divide-line rounded-xl border border-line bg-surface">
              {data.items.map((item) => (
                <TextPair key={item.index} item={item} />
              ))}
            </ul>
          )}
          {kind === 'pointcloud' && <CloudPair items={data.items} />}
          {kind === 'audio' && <AudioPair items={data.items} />}
          {kind === 'array' && (
            <ArrayPair
              items={data.items}
              view={view}
              onView={(next) => {
                setView(next)
                // 試した手順のまま, 見せるチャンネルと切り口だけを替える
                run.mutate({ recipe: run.variables?.recipe ?? recipe, view: next })
              }}
            />
          )}
        </div>
      )}
    </Card>
  )
}
