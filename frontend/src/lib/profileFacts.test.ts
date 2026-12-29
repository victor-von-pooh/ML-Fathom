import { expect, test } from 'vitest'

import type { ColumnInfo, GraphsInfo, Profile, Spread } from '../api/types'
import { graphValues, profileFacts, valueNames } from './profileFacts'

const column = (count: number, missing = 0): ColumnInfo =>
  ({ type: 'numeric', count, missing }) as unknown as ColumnInfo

const spread = (min: number, max: number, total: number): Spread => ({
  min,
  max,
  total,
  median: min,
  mean: min,
})

/** 3 枚のグラフ (頂点は合わせて 12 個, 辺は 15 本) */
const TOWNS: GraphsInfo = {
  count: 3,
  shared: [],
  nodes: spread(3, 5, 12),
  edges: spread(5, 5, 15),
  node_columns: { 駅: column(12), 道のり: column(12) },
  edge_columns: { 長さ: column(15) },
  repeated_edges: { rows: 0, same_values: 0 },
}

/** グラフ 1 枚を 1 行にした表と, グラフの分析 */
const profileOf = (graphs?: GraphsInfo, own: Record<string, ColumnInfo> = {}): Profile =>
  ({
    overview: { rows: 3, columns: 4, missing_cells: 0, duplicate_rows: 2 },
    columns: {
      graph: column(3),
      nodes: column(3),
      edges: column(3),
      network: column(3),
      ...own,
    },
    graphs,
    findings: [],
  }) as unknown as Profile

const factOf = (profile: Profile, label: string) =>
  profileFacts(profile).find((fact) => fact.label === label)

test('グラフでないデータは, 行, 列, 欠損したセル, 重複した行を並べる', () => {
  expect(profileFacts(profileOf())).toEqual([
    { label: '行', value: '3' },
    { label: '列', value: '4' },
    { label: '欠損したセル', value: '0' },
    { label: '重複した行', value: '2' },
  ])
})

test('グラフは枚数と, 頂点と辺の数を, 1 枚あたりの数と並べる', () => {
  expect(profileFacts(profileOf(TOWNS))).toEqual([
    { label: 'グラフ', value: '3 枚', note: undefined },
    { label: '頂点', value: '12 個', note: '1 枚に 3〜5 個' },
    { label: '辺', value: '15 本', note: '1 枚に 5 本' },
    { label: '欠損した値', value: '0', note: undefined },
    { label: '重複した辺', value: '0' },
  ])
})

test('1 枚だけのグラフには 1 枚あたりの数を出さず, 全てのグラフが使う表は 1 枚分を数える', () => {
  const one = { ...TOWNS, count: 1, nodes: spread(12, 12, 12) }
  expect(factOf(profileOf(one), '頂点')).toEqual({ label: '頂点', value: '12 個' })
  // 同じ辺の表を 3 枚が使うと, 合計は 3 回重ねた数になる
  const shared: GraphsInfo = { ...TOWNS, shared: ['edges'] }
  expect(factOf(profileOf(shared), '辺')).toEqual({
    label: '辺',
    value: '5 本',
    note: 'どのグラフも同じ辺',
  })
})

test('欠損した値は頂点, 辺, グラフを合わせて数え, どの列にあるかを添える', () => {
  const empty = { ...TOWNS, edge_columns: { 長さ: column(15, 1) } }
  expect(factOf(profileOf(empty), '欠損した値')).toMatchObject({
    value: '1',
    note: '辺の「長さ」',
  })
  const many = {
    ...TOWNS,
    node_columns: { 駅: column(12, 2), 道のり: column(12, 3) },
    edge_columns: { 長さ: column(15, 1) },
  }
  expect(factOf(profileOf(many, { 人口: column(3, 1) }), '欠損した値')).toMatchObject({
    value: '7',
    note: '頂点の「駅」、頂点の「道のり」 など 4 列',
  })
})

test('見本の行で求めた統計なら, 欠損した値の数が見本の数だと伝える', () => {
  // 頂点 12 個のうち 10 個だけを数えたもの
  const sampled = { ...TOWNS, node_columns: { 駅: column(10, 1) } }
  expect(factOf(profileOf(sampled), '欠損した値')?.note).toBe('頂点の「駅」。見本の行で数えた数')
  const none = { ...TOWNS, node_columns: { 駅: column(10) } }
  expect(factOf(profileOf(none), '欠損した値')?.note).toBe('見本の行で数えた数')
  // 全てのグラフが同じ頂点の表を使うと, 統計は 1 枚分の行で求める
  const shared: GraphsInfo = {
    ...TOWNS,
    shared: ['nodes'],
    nodes: spread(5, 5, 15),
    node_columns: { 駅: column(5) },
  }
  expect(factOf(profileOf(shared), '欠損した値')?.note).toBeUndefined()
})

test('グラフの値は, 数えて作った列と, 頂点か辺の値と同じ列を除く', () => {
  const values = graphValues(profileOf(TOWNS, { 人口: column(3), 長さ: column(3) }), TOWNS)
  expect(values.map(({ part, columns }) => [part, Object.keys(columns)])).toEqual([
    ['頂点', ['駅', '道のり']],
    ['辺', ['長さ']],
    ['グラフ', ['人口']],
  ])
  // グラフの表が無ければ, 頂点と辺だけ
  expect(graphValues(profileOf(TOWNS), TOWNS).map((item) => item.part)).toEqual(['頂点', '辺'])
})

test('値の列の名前は, 多ければ先頭だけと列の数にし, 無ければ「なし」にする', () => {
  expect(valueNames(TOWNS.node_columns)).toBe('駅、道のり')
  expect(valueNames({})).toBe('なし')
  const words = Object.fromEntries(
    Array.from({ length: 1433 }, (_, index) => [`w${index}`, column(12)]),
  )
  expect(valueNames(words)).toBe('w0、w1、w2、w3、w4、w5、w6、w7 など 1,433 列')
})
