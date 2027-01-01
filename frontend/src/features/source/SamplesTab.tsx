import { keepPreviousData, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { Play, Rotate3d, Square } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Material, PointsItem, Profile, Source } from '../../api/types'
import { Button, Card, Dialog, ErrorBox, Spinner, StatTile } from '../../components/common'
import { formatArrayValue } from '../../components/array-view-utils'
import { formatCount, formatNumber } from '../../lib/format'
import { isOptional, pointValues, seenPartners } from '../../lib/materials'
import { parseSegments, segmentText } from '../../lib/segments'
import { isComplex } from '../../lib/targetSteps'
import { useDebounced } from '../../lib/useDebounced'
import { formatSeconds } from '../../lib/waveform'
import { ArrayItemView, ArrayStats } from './ArrayItems'
import { AudioView } from './AudioView'
import { CaptureView } from './CaptureView'
import { PointCloudView } from './PointCloudView'

// 1 ページの件数
const PAGE = { image: 48, text: 30, pointcloud: 20, capture: 20, audio: 30, array: 30 } as Record<
  string,
  number
>

// 一覧の画像の長い辺 (画素)
const THUMBNAIL = 256

/** 1 点の値の, 選んだ番号の呼び方 (3 つの値なら「2 番目の値」, 行列なら「1 行 2 列の値」) */
function partName(shape: number[], part: number): string {
  if (shape.length !== 2) return `${part + 1} 番目の値`
  const columns = shape[1]!
  return `${Math.floor(part / columns) + 1} 行 ${(part % columns) + 1} 列の値`
}

/**
 * 1 つの点群の図と, 点の色分けに使う点ごとの値を選ぶ欄
 *
 * 値と点の順が合っているかを見られるように, 書き出す入力データに初めから入る値があれば, 初めからその色にする.
 * 1 点の値が 2 つ以上なら, どの値を見せるかも選べる
 */
function ShadedCloud({
  sourceId,
  index,
  choices,
  initial,
}: {
  sourceId: string
  index: number
  /** 色分けに使える値 (無ければ欄を出さない) */
  choices: Material[]
  /** 初めに色分けに使う値の列 (無ければ点群の色か高さ) */
  initial: string
}) {
  const api = useApi()
  const [column, setColumn] = useState(initial)
  const [part, setPart] = useState<number | null>(null)
  const item = useQuery({
    queryKey: ['item', sourceId, index, 'shade', column, part],
    queryFn: () =>
      column
        ? api.shadedPoints(sourceId, index, column, part)
        : api.item<PointsItem>(sourceId, index),
    // 見せる数を選び直す間も, 選ぶ欄を消さない
    placeholderData: keepPreviousData,
  })
  const shape = item.data?.shape ?? []
  const parts = shape.reduce((product, size) => product * size, 1)
  const field = 'h-8 min-w-0 rounded border border-line bg-surface px-2'
  return (
    <>
      {choices.length > 0 && (
        <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
          <label className="flex items-center gap-2">
            <span className="shrink-0 text-ink-3">色で見せる値</span>
            <select
              value={column}
              onChange={(event) => {
                setColumn(event.target.value)
                setPart(null)
              }}
              className={field}
            >
              {choices.map((choice) => (
                <option key={choice.column} value={choice.column}>
                  {choice.name}
                </option>
              ))}
              <option value="">選ばない</option>
            </select>
          </label>
          {column && parts > 1 && (
            <label className="flex items-center gap-2">
              <span className="shrink-0 text-ink-3">見せる数</span>
              <select
                value={part ?? ''}
                onChange={(event) =>
                  setPart(event.target.value === '' ? null : Number(event.target.value))
                }
                className={field}
              >
                <option value="">大きさ (二乗の和の平方根)</option>
                {Array.from({ length: parts }, (_, at) => (
                  <option key={at} value={at}>
                    {partName(shape, at)}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      )}
      <CloudFigure
        item={item.isPlaceholderData ? undefined : item.data}
        error={item.error}
        label={`${index} 番目の点群`}
        shade={choices.find((choice) => choice.column === column)?.name}
      />
    </>
  )
}

/** 組の相手の点群を読んで 3D で描く */
function PartnerCloudItem({
  sourceId,
  index,
  column,
  label,
}: {
  sourceId: string
  index: number
  /** 相手の場所の列 */
  column: string
  label: string
}) {
  const api = useApi()
  const item = useQuery({
    queryKey: ['item', sourceId, index, column],
    queryFn: () => api.partner<PointsItem>(sourceId, index, column),
  })
  return <CloudFigure item={item.data} error={item.error} label={label} />
}

/** 点の数と, 点群の図 (読み終わるまでは, 読み込み中の印) */
function CloudFigure({
  item,
  error,
  label,
  shade,
}: {
  item: PointsItem | undefined
  error: Error | null
  label: string
  /** 色分けに使う値の名前 */
  shade?: string
}) {
  if (error) return <ErrorBox error={error} />
  if (!item) return <Spinner label="点群を読み込み中" />
  return (
    <div>
      <p className="mb-2 text-xs text-ink-3">
        点 {formatCount(item.count)} 個
        {item.points.length / 3 < item.count &&
          ` (表示は ${formatCount(item.points.length / 3)} 個。間引きと、座標が数でない点を除きます)`}
      </p>
      <PointCloudView item={item} label={label} shade={shade} />
    </div>
  )
}

/** 表の値を数にする (数でなければ null) */
function numberOf(value: unknown): number | null {
  return typeof value === 'number' ? value : null
}

/** 表の error の値 (読めない理由. 無ければ null) */
function reasonOf(value: unknown): string | null {
  return typeof value === 'string' && value !== '' ? value : null
}

/** 読めない件の理由 (一覧の 1 件の下に. 長い理由は 2 行で切り, 全文は title に) */
function Reason({ reason }: { reason: string }) {
  return (
    <span className="line-clamp-2 text-xs text-critical-text" title={reason}>
      読めません: {reason}
    </span>
  )
}

/**
 * 一覧の 1 枚の画像 (表に読めない理由があれば読まずに理由を, 読めなければ代わりの表示.
 * 小さな画像は画素をぼかさない)
 */
function Thumbnail({ src, alt, reason }: { src: string; alt: string; reason: string | null }) {
  const [failed, setFailed] = useState(false)
  const [small, setSmall] = useState(false)
  if (reason) {
    return (
      <div className="flex aspect-square w-full items-center justify-center rounded bg-surface-2 p-1 text-center">
        <Reason reason={reason} />
      </div>
    )
  }
  if (failed) {
    return (
      <div className="flex aspect-square w-full items-center justify-center rounded bg-surface-2 text-xs text-ink-3">
        読めません
      </div>
    )
  }
  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      onError={() => setFailed(true)}
      onLoad={(event) => setSmall(event.currentTarget.naturalWidth < 128)}
      className={clsx(
        'aspect-square w-full rounded bg-surface-2 object-contain',
        small && '[image-rendering:pixelated]',
      )}
    />
  )
}

/** 一覧の 1 枚の画像の, 組の相手 (相手の無い件では, 無いことを出す) */
function Partner({ src, name, place }: { src: string; name: string; place: unknown }) {
  if (typeof place !== 'string') {
    return (
      <div className="flex aspect-square w-full items-center justify-center rounded bg-surface-2 text-xs text-warning-text">
        相手がありません
      </div>
    )
  }
  return <Thumbnail src={src} alt={`${name}: ${place}`} reason={null} />
}

/**
 * 一覧の 1 枚の画像の, 組の相手の音声 (相手の無い件では, 無いことを出す)
 *
 * ブラウザの再生の部品は, 一覧の幅では再生のボタンが消えるので, 押すと鳴るボタンだけを出す. 音は
 * 押したときに初めて読む
 */
function PartnerSound({
  src,
  name,
  place,
  playing,
  onPlay,
}: {
  src: string
  name: string
  place: unknown
  /** 今これを鳴らしているか (一覧で鳴らすのは 1 つだけ) */
  playing: boolean
  /** 鳴らし始めるか, 止める */
  onPlay: (playing: boolean) => void
}) {
  const [failed, setFailed] = useState(false)
  if (typeof place !== 'string' || failed) {
    return (
      <p className="py-1.5 text-center text-xs text-warning-text">
        {failed ? '再生できません' : '相手がありません'}
      </p>
    )
  }
  return (
    <>
      <Button
        icon={playing ? Square : Play}
        aria-label={`${name}: ${place} を${playing ? '停止' : '再生'}`}
        onClick={() => onPlay(!playing)}
        className="w-full"
      >
        {playing ? '停止' : '再生'}
      </Button>
      {playing && (
        <audio
          autoPlay
          src={src}
          onEnded={() => onPlay(false)}
          onError={() => {
            setFailed(true)
            onPlay(false)
          }}
        />
      )}
    </>
  )
}

/**
 * 一覧の 1 枚の画像の, 組の相手の点群 (相手の無い件では, 無いことを出す)
 *
 * 点群は一覧の幅では形が分からないので, 押すとダイアログで画像と並べて見せる. 点は開いたときに初めて
 * 読む
 */
function PartnerCloud({
  sourceId,
  index,
  column,
  name,
  place,
  picture,
  path,
}: {
  sourceId: string
  index: number
  /** 相手の場所の列 */
  column: string
  name: string
  place: unknown
  /** 件の画像の URL と場所 */
  picture: string
  path: string
}) {
  const [open, setOpen] = useState(false)
  if (typeof place !== 'string') {
    return <p className="py-1.5 text-center text-xs text-warning-text">相手がありません</p>
  }
  return (
    <>
      <Button
        icon={Rotate3d}
        aria-label={`${name}: ${place} を 3D で見る`}
        onClick={() => setOpen(true)}
        className="w-full"
      >
        3D
      </Button>
      {open && (
        <Dialog title="組の画像と点群" onClose={() => setOpen(false)}>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 sm:grid-cols-2">
            <div>
              <p className="mb-2 font-mono text-xs break-all text-ink-3">{path}</p>
              <Thumbnail src={picture} alt={path} reason={null} />
            </div>
            <div>
              <p className="mb-2 font-mono text-xs break-all text-ink-3">{place}</p>
              <PartnerCloudItem
                sourceId={sourceId}
                index={index}
                column={column}
                label={`${name}: ${place}`}
              />
            </div>
          </div>
        </Dialog>
      )}
    </>
  )
}

/** 件数の多い順に「値 (件数)」を並べる */
function breakdown(counts: Record<string, number>, unit: string): string {
  return Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .map(([value, count]) => `${value}${unit} (${count})`)
    .join('、')
}

/**
 * 選んだ音声の, 区間の表から読んだ区間 (始まりの順). 波形と聞き比べて区間の秒を確かめられるように.
 * 区間の列が無いか, 選んだ音声が今のページに無ければ出さない
 */
function SelectedSegments({ value }: { value: unknown }) {
  const segments = parseSegments(value)
  if (!segments) return null
  if (segments.length === 0) {
    return <p className="mt-3 text-sm text-ink-3">区間の表に、この音声の区間はありません。</p>
  }
  const ordered = [...segments].sort((a, b) => a.start - b.start || a.end - b.end)
  return (
    <div className="mt-3">
      <p className="text-xs text-ink-3">{`区間の表の区間 (${ordered.length} 区間)`}</p>
      <ul aria-label="区間" className="mt-1 space-y-0.5 text-sm">
        {ordered.map((segment, at) => (
          <li key={at} className="tabular-nums">
            {segmentText(segment)}
          </li>
        ))}
      </ul>
    </div>
  )
}

/** 画像, 文, 点群, 多視点の撮影, 音声, 数値の配列の中身を 1 件ずつ見る */
export function SamplesTab({ source, profile }: { source: Source; profile: Profile }) {
  const api = useApi()
  const kind = source.kind
  const page = PAGE[kind] ?? 30
  const [offset, setOffset] = useState(0)
  const [query, setQuery] = useState('')
  const search = useDebounced(query)
  const [selected, setSelected] = useState<number | null>(null)
  // 一覧で鳴らしている組の相手の音声 (行と列の名前. 鳴らしていなければ null)
  const [playing, setPlaying] = useState<string | null>(null)
  // 一覧のページを替える (戻ったときに, 前に鳴らした音が鳴り出さないように止める)
  const turn = (next: number) => {
    setOffset(next)
    setPlaying(null)
  }
  const rows = useQuery({
    queryKey: ['rows', source.id, offset, search, page],
    queryFn: () => api.rows(source.id, { offset, limit: page, query: search }),
    placeholderData: keepPreviousData,
  })
  const data = rows.data
  const items = profile.items
  // 件と組にした画像か音声か点群 (きれいな画像, 元の音など). 件と並べて, 組が合っているかを見られるように
  const partners = seenPartners(kind, profile)
  const shades = pointValues(kind, profile)
  // 区間の表から読んだ区間の列 (区間の表の無いフォルダは null)
  const segmentsColumn = profile.summary.segments_column ?? null
  // 列の位置 (行の値を名前で取り出すため)
  const position = (name: string) => data?.columns.findIndex((column) => column.name === name) ?? -1
  const valueOf = (row: unknown[], name: string) => {
    const at = position(name)
    return at >= 0 ? row[at] : undefined
  }
  // 選んだ件の行 (今のページに無ければ undefined)
  const chosen = selected === null ? undefined : data?.rows[data.index.indexOf(selected)]
  // 数値の配列は, 初めから先頭の件を並べて見せる (選ぶ前から入力と正解の絵が分かるように)
  const shown = kind === 'array' ? (selected ?? data?.index[0] ?? null) : selected
  return (
    <div className="space-y-4">
      {items && kind === 'array' && <ArrayStats items={items} />}
      {items && kind !== 'array' && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <StatTile label="件数" value={formatCount(items.count)} />
          {items.sizes && items.sizes[0] && (
            <StatTile
              label="最も多い大きさ"
              value={`${items.sizes[0].width}×${items.sizes[0].height}`}
              hint={`${items.sizes.length} 種類`}
            />
          )}
          {items.modes && <StatTile label="色の形式" value={Object.keys(items.modes).join('、')} />}
          {items.brightness !== undefined && (
            <StatTile
              label="明るさの平均"
              value={formatNumber(items.brightness)}
              hint="0 から 255"
            />
          )}
          {items.frames && (
            <StatTile
              label="1 回の撮影の枚数"
              value={formatNumber(items.frames.median)}
              hint={`中央値。${items.frames.min} から ${items.frames.max}`}
            />
          )}
          {items.depth && items.depth.confident !== null && (
            <StatTile
              label="信頼できる深度の画素"
              value={`${(items.depth.confident * 100).toFixed(1)} %`}
              hint="撮影ごとの割合の中央値"
            />
          )}
          {items.distance && items.distance.min !== null && items.distance.max !== null && (
            <StatTile
              label="撮影距離"
              value={`${items.distance.min.toFixed(2)}–${items.distance.max.toFixed(2)} m`}
              hint="枚ごとの深度の中央値の範囲"
            />
          )}
          {items.sample_rates && Object.keys(items.sample_rates).length > 0 && (
            <StatTile
              label="標本化の周波数"
              value={breakdown(items.sample_rates, ' Hz')}
              hint="括弧は件数"
            />
          )}
          {items.channels && Object.keys(items.channels).length > 0 && (
            <StatTile
              label="チャンネルの数"
              value={breakdown(items.channels, '')}
              hint="括弧は件数"
            />
          )}
          {items.duration && (
            <StatTile
              label="長さ"
              value={formatSeconds(items.duration.median)}
              hint={`中央値。${formatSeconds(items.duration.min)} から ${formatSeconds(items.duration.max)}`}
            />
          )}
          {items.unreadable !== undefined && (
            <StatTile
              label={kind === 'capture' ? '読めない撮影' : '読めないファイル'}
              value={items.unreadable}
            />
          )}
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <label className="sr-only" htmlFor="sample-query">
          絞り込む
        </label>
        <input
          id="sample-query"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value)
            turn(0)
            setSelected(null)
          }}
          placeholder="ラベルやファイルの名前で絞り込む"
          className="h-8 w-72 rounded-lg border border-line bg-surface px-2 text-sm"
        />
        {data && (
          <span className="text-sm text-ink-3">
            {data.total === 0
              ? '合う件がありません'
              : `${formatNumber(data.total)} 件のうち ${data.offset + 1}–${Math.min(data.offset + page, data.total)}`}
          </span>
        )}
        <div className="ml-auto flex gap-2">
          <Button disabled={offset === 0} onClick={() => turn(Math.max(0, offset - page))}>
            前へ
          </Button>
          <Button
            disabled={!data || offset + page >= data.total}
            onClick={() => turn(offset + page)}
          >
            次へ
          </Button>
        </div>
      </div>
      {rows.isPending && <Spinner />}
      {rows.error && <ErrorBox error={rows.error} />}
      {data && kind === 'image' && (
        <ul
          aria-label="画像"
          className="grid grid-cols-3 gap-3 sm:grid-cols-4 md:grid-cols-6 xl:grid-cols-8"
        >
          {data.rows.map((row, at) => {
            const index = data.index[at]!
            const label = valueOf(row, 'label')
            const path = String(valueOf(row, 'path') ?? index)
            return (
              <li key={index}>
                <figure className="rounded-lg border border-line bg-surface p-1.5">
                  <Thumbnail
                    src={`${api.itemUrl(source.id, index)}?size=${THUMBNAIL}`}
                    alt={`${path}${label ? ` (${label})` : ''}`}
                    reason={reasonOf(valueOf(row, 'error'))}
                  />
                  {partners.map((partner) => (
                    <div key={partner.column} className="mt-1">
                      <p className="truncate font-mono text-xs text-ink-3">{partner.name}</p>
                      {partner.kind === 'audio' ? (
                        <PartnerSound
                          src={api.partnerAudioUrl(source.id, index, partner.column!)}
                          name={partner.name}
                          place={valueOf(row, partner.column!)}
                          playing={playing === `${index}:${partner.column}`}
                          onPlay={(on) => setPlaying(on ? `${index}:${partner.column}` : null)}
                        />
                      ) : partner.kind === 'pointcloud' ? (
                        <PartnerCloud
                          sourceId={source.id}
                          index={index}
                          column={partner.column!}
                          name={partner.name}
                          place={valueOf(row, partner.column!)}
                          picture={api.itemUrl(source.id, index)}
                          path={path}
                        />
                      ) : (
                        <Partner
                          src={`${api.partnerUrl(source.id, index, partner.column!)}&size=${THUMBNAIL}`}
                          name={partner.name}
                          place={valueOf(row, partner.column!)}
                        />
                      )}
                    </div>
                  ))}
                  <figcaption className="mt-1 truncate text-xs" title={path}>
                    {label ? <span className="font-semibold">{String(label)} </span> : null}
                    <span className="text-ink-3">
                      {String(valueOf(row, 'width'))}×{String(valueOf(row, 'height'))}
                    </span>
                  </figcaption>
                </figure>
              </li>
            )
          })}
        </ul>
      )}
      {data && kind === 'text' && (
        <ul
          aria-label="文"
          className="divide-y divide-line rounded-xl border border-line bg-surface"
        >
          {data.rows.map((row, at) => {
            const label = valueOf(row, 'label')
            return (
              <li key={data.index[at]} className="px-4 py-2 text-sm">
                <div className="mb-1 flex gap-2 text-xs text-ink-3">
                  <span className="tabular-nums">#{data.index[at]}</span>
                  {label !== undefined && (
                    <span className="font-semibold text-ink-2">{String(label)}</span>
                  )}
                  <span>{String(valueOf(row, 'length'))} 文字</span>
                </div>
                <p className="line-clamp-3 whitespace-pre-wrap">{String(valueOf(row, 'text'))}</p>
              </li>
            )
          })}
        </ul>
      )}
      {data && kind === 'pointcloud' && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
          <ul
            aria-label="点群"
            className="max-h-[70vh] relative overflow-auto rounded-xl border border-line bg-surface"
          >
            {data.rows.map((row, at) => {
              const index = data.index[at]!
              const label = valueOf(row, 'label')
              const reason = reasonOf(valueOf(row, 'error'))
              return (
                <li key={index}>
                  <button
                    type="button"
                    aria-current={selected === index}
                    onClick={() => setSelected(index)}
                    className={clsx(
                      'flex w-full flex-col px-3 py-1.5 text-left text-sm hover:bg-surface-2',
                      selected === index && 'bg-accent-soft',
                    )}
                  >
                    <span className="truncate font-mono">{String(valueOf(row, 'path'))}</span>
                    <span className="text-xs text-ink-3">
                      {label !== undefined && `${String(label)} · `}点{' '}
                      {formatNumber(valueOf(row, 'points'))}
                    </span>
                    {reason && <Reason reason={reason} />}
                  </button>
                </li>
              )
            })}
          </ul>
          <Card
            name="選んだ点群"
            title={selected === null ? '点群を選んでください' : `${selected} 番目の点群`}
          >
            {selected === null ? (
              <p className="text-sm text-ink-3">左の一覧から選ぶと、3D で表示します。</p>
            ) : (
              <ShadedCloud
                sourceId={source.id}
                index={selected}
                choices={shades}
                initial={shades.find((item) => !isOptional(profile, item))?.column ?? ''}
              />
            )}
          </Card>
        </div>
      )}
      {data && kind === 'audio' && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
          <ul
            aria-label="音声"
            className="max-h-[70vh] relative overflow-auto rounded-xl border border-line bg-surface"
          >
            {data.rows.map((row, at) => {
              const index = data.index[at]!
              const label = valueOf(row, 'label')
              const duration = valueOf(row, 'duration')
              const reason = reasonOf(valueOf(row, 'error'))
              // 区間の表から読んだ区間の数 (区間の表の無いフォルダは列が無い)
              const segments = segmentsColumn ? parseSegments(valueOf(row, segmentsColumn)) : null
              return (
                <li key={index}>
                  <button
                    type="button"
                    aria-current={selected === index}
                    onClick={() => setSelected(index)}
                    className={clsx(
                      'flex w-full flex-col px-3 py-1.5 text-left text-sm hover:bg-surface-2',
                      selected === index && 'bg-accent-soft',
                    )}
                  >
                    <span className="truncate font-mono">{String(valueOf(row, 'path'))}</span>
                    <span className="text-xs text-ink-3">
                      {label !== undefined && label !== null && `${String(label)} · `}
                      {segments &&
                        `${segments.length === 0 ? '区間なし' : `${segments.length} 区間`} · `}
                      {!reason &&
                        `${formatNumber(valueOf(row, 'sample_rate'))} Hz · ${formatNumber(
                          valueOf(row, 'channels'),
                        )} ch · ${formatSeconds(typeof duration === 'number' ? duration : null)}`}
                    </span>
                    {reason && <Reason reason={reason} />}
                  </button>
                </li>
              )
            })}
          </ul>
          <Card
            name="選んだ音声"
            title={selected === null ? '音声を選んでください' : `${selected} 番目の音声`}
          >
            {selected === null ? (
              <p className="text-sm text-ink-3">
                左の一覧から選ぶと、再生できるようにし、波形を表示します。
              </p>
            ) : (
              <>
                <AudioView key={selected} sourceId={source.id} index={selected} />
                {partners.map((partner) => (
                  <section
                    key={`${selected}-${partner.column}`}
                    aria-label={partner.name}
                    className="mt-4 border-t border-line pt-3"
                  >
                    <h3 className="mb-1 font-mono text-sm">{partner.name}</h3>
                    {partner.kind === 'image' ? (
                      <div className="max-w-80">
                        <Partner
                          src={api.partnerUrl(source.id, selected, partner.column!)}
                          name={partner.name}
                          place={chosen ? valueOf(chosen, partner.column!) : ''}
                        />
                      </div>
                    ) : (
                      <AudioView
                        sourceId={source.id}
                        index={selected}
                        partner={{ column: partner.column!, name: partner.name }}
                      />
                    )}
                  </section>
                ))}
                <SelectedSegments
                  value={chosen && segmentsColumn ? valueOf(chosen, segmentsColumn) : undefined}
                />
              </>
            )}
          </Card>
        </div>
      )}
      {data && kind === 'array' && items && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[14rem_minmax(0,1fr)]">
          <ul
            aria-label="件"
            className="max-h-[70vh] relative overflow-auto rounded-xl border border-line bg-surface"
          >
            {data.rows.map((row, at) => {
              const index = data.index[at]!
              const reason = reasonOf(valueOf(row, 'error'))
              return (
                <li key={index}>
                  <button
                    type="button"
                    aria-current={shown === index}
                    onClick={() => setSelected(index)}
                    className={clsx(
                      'flex w-full flex-col px-3 py-1.5 text-left text-sm hover:bg-surface-2',
                      shown === index && 'bg-accent-soft',
                    )}
                  >
                    <span className="truncate font-mono">{String(valueOf(row, 'path'))}</span>
                    <span className="text-xs text-ink-3">
                      {isComplex(items.input?.dtype) ? '入力の大きさ' : '入力'}{' '}
                      {formatArrayValue(numberOf(valueOf(row, 'min')))} から{' '}
                      {formatArrayValue(numberOf(valueOf(row, 'max')))}
                    </span>
                    {reason && <Reason reason={reason} />}
                  </button>
                </li>
              )
            })}
          </ul>
          <Card
            name="選んだ件"
            title={
              shown === null
                ? '件を選んでください'
                : `${shown} 番目の件${(() => {
                    const at = data.index.indexOf(shown)
                    const label = at >= 0 ? valueOf(data.rows[at]!, 'target') : undefined
                    return label ? ` (${String(label)})` : ''
                  })()}`
            }
          >
            {shown === null ? (
              <p className="text-sm text-ink-3">
                左の一覧から選ぶと、入力と正解の配列を並べて表示します。
              </p>
            ) : (
              <ArrayItemView sourceId={source.id} index={shown} items={items} />
            )}
          </Card>
        </div>
      )}
      {data && kind === 'capture' && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
          <ul
            aria-label="撮影"
            className="max-h-[70vh] relative overflow-auto rounded-xl border border-line bg-surface"
          >
            {data.rows.map((row, at) => {
              const index = data.index[at]!
              const confident = valueOf(row, 'depth_confident')
              const gap = valueOf(row, 'view_gap')
              const reason = reasonOf(valueOf(row, 'error'))
              return (
                <li key={index}>
                  <button
                    type="button"
                    aria-current={selected === index}
                    onClick={() => setSelected(index)}
                    className={clsx(
                      'flex w-full flex-col px-3 py-1.5 text-left text-sm hover:bg-surface-2',
                      selected === index && 'bg-accent-soft',
                    )}
                  >
                    <span className="truncate font-mono">{String(valueOf(row, 'path'))}</span>
                    <span className="text-xs text-ink-3">
                      {!reason && `${formatNumber(valueOf(row, 'frames'))} 枚`}
                      {typeof confident === 'number' &&
                        ` · 信頼できる深度 ${(confident * 100).toFixed(1)} %`}
                      {typeof gap === 'number' && ` · 隙間 ${gap.toFixed(0)} 度`}
                    </span>
                    {reason && <Reason reason={reason} />}
                  </button>
                </li>
              )
            })}
          </ul>
          <Card
            name="選んだ撮影"
            title={selected === null ? '撮影を選んでください' : `${selected} 番目の撮影`}
          >
            {selected === null ? (
              <p className="text-sm text-ink-3">
                左の一覧から選ぶと、上から見たカメラの配置と各枚の画像を表示します。
              </p>
            ) : (
              <CaptureView sourceId={source.id} index={selected} />
            )}
          </Card>
        </div>
      )}
    </div>
  )
}
