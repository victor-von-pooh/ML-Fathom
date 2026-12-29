import type { ColumnInfo, GraphsInfo, Profile } from '../api/types'
import { formatCount, formatNumber } from './format'

/** 「要点」に並べる 1 つの数. note は数の下に小さく添える説明 */
export interface ProfileFact {
  label: string
  value: string
  note?: string
}

/** 頂点, 辺, グラフのどれかの値として読んだ列 */
export interface GraphValues {
  /** 頂点, 辺, グラフ */
  part: string
  columns: Record<string, ColumnInfo>
  /** 値の表の行の数 */
  rows: number
}

/** グラフ 1 枚を 1 行にした表のうち, ML-EDA が数えて作った列 (graphset の COUNTED) */
const COUNTED = ['graph', 'nodes', 'edges', 'network']

/** 欠損した値のある列を, 名前で出す数の上限 */
const NAMED_MISSING = 2

/** 値の列を, 名前で出す数の上限 */
const NAMED_VALUES = 8

/** 頂点か辺の表の行の数 (全てのグラフが同じ表を使うなら, 1 枚分) */
function rowsOf(graphs: GraphsInfo, part: 'nodes' | 'edges'): number {
  return graphs.shared.includes(part) ? graphs[part].max : graphs[part].total
}

/** 1 枚のグラフに頂点か辺がいくつあるかの説明 (1 枚だけのデータには要らない) */
function perGraph(
  graphs: GraphsInfo,
  part: 'nodes' | 'edges',
  name: string,
  unit: string,
): string | undefined {
  if (graphs.count === 1) return undefined
  if (graphs.shared.includes(part)) return `どのグラフも同じ${name}`
  const { min, max } = graphs[part]
  const range = min === max ? formatNumber(min) : `${formatNumber(min)}〜${formatNumber(max)}`
  return `1 枚に ${range} ${unit}`
}

/** 頂点, 辺, グラフの値として読んだ列 (グラフの値は, 列があるときだけ) */
export function graphValues(profile: Profile, graphs: GraphsInfo): GraphValues[] {
  // 1 枚の中で値が変わらない頂点と辺の列は, グラフの表にも同じ名前で入っている
  const held = new Set([
    ...COUNTED,
    ...Object.keys(graphs.node_columns),
    ...Object.keys(graphs.edge_columns),
  ])
  const own = Object.entries(profile.columns).filter(([name]) => !held.has(name))
  return [
    { part: '頂点', columns: graphs.node_columns, rows: rowsOf(graphs, 'nodes') },
    { part: '辺', columns: graphs.edge_columns, rows: rowsOf(graphs, 'edges') },
    ...(own.length > 0
      ? [{ part: 'グラフ', columns: Object.fromEntries(own), rows: graphs.count }]
      : []),
  ]
}

/** 値の列の名前を並べた文 (多ければ, 先頭だけと列の数) */
export function valueNames(columns: Record<string, ColumnInfo>): string {
  const names = Object.keys(columns)
  if (names.length === 0) return 'なし'
  const shown = names.slice(0, NAMED_VALUES).join('、')
  return names.length > NAMED_VALUES ? `${shown} など ${formatNumber(names.length)} 列` : shown
}

/** 頂点, 辺, グラフの値を合わせた, 欠損した値の数と, どの列にあるか */
function missingFact(values: GraphValues[]): ProfileFact {
  const found = values.flatMap(({ part, columns }) =>
    Object.entries(columns)
      .filter(([, info]) => info.missing > 0)
      .map(([name, info]) => ({ place: `${part}の「${name}」`, missing: info.missing })),
  )
  const places = found
    .slice(0, NAMED_MISSING)
    .map((item) => item.place)
    .join('、')
  const sampled = values.some(({ columns, rows }) =>
    Object.values(columns).some((info) => info.count < rows),
  )
  const notes = [
    found.length > NAMED_MISSING ? `${places} など ${formatNumber(found.length)} 列` : places,
    sampled ? '見本の行で数えた数' : '',
  ].filter(Boolean)
  return {
    label: '欠損した値',
    value: formatCount(found.reduce((sum, item) => sum + item.missing, 0)),
    note: notes.join('。') || undefined,
  }
}

/** 「要点」に並べる数. グラフのときは, 1 枚を 1 行にした表でなく, 頂点と辺を数える */
export function profileFacts(profile: Profile): ProfileFact[] {
  const { overview, graphs } = profile
  if (!graphs) {
    return [
      { label: '行', value: formatCount(overview.rows) },
      { label: '列', value: formatCount(overview.columns) },
      { label: '欠損したセル', value: formatCount(overview.missing_cells) },
      { label: '重複した行', value: formatCount(overview.duplicate_rows) },
    ]
  }
  return [
    { label: 'グラフ', value: `${formatCount(graphs.count)} 枚` },
    {
      label: '頂点',
      value: `${formatCount(rowsOf(graphs, 'nodes'))} 個`,
      note: perGraph(graphs, 'nodes', '頂点', '個'),
    },
    {
      label: '辺',
      value: `${formatCount(rowsOf(graphs, 'edges'))} 本`,
      note: perGraph(graphs, 'edges', '辺', '本'),
    },
    missingFact(graphValues(profile, graphs)),
    { label: '重複した辺', value: formatCount(graphs.repeated_edges.rows) },
  ]
}
