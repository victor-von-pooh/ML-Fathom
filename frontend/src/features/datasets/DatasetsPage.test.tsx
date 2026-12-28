import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { DatasetSummary } from '../../api/types'
import { DatasetsPage } from './DatasetsPage'

afterEach(() => {
  vi.restoreAllMocks()
})

const DATASETS: DatasetSummary[] = [
  {
    form: 'items',
    name: 'objects',
    path: '/home/datasets/objects',
    format_version: 3,
    created_at: '2026-11-19T10:00:00+09:00',
    role: 'predict',
    target: {
      kind: 'point_cloud',
      entries: ['cloud'],
      origin: { type: 'process', name: 'fusion', settings: { voxel: 0.01 } },
    },
    entries: [
      {
        name: 'capture',
        kind: 'capture',
        role: 'input',
        units: 'meter',
        convention: { pose: 'camera_to_world', depth: 'z', pixel_center: 0.5 },
        shape: [8, 24, 32],
        formats: ['transforms.json'],
        steps: [{ op: 'resize', width: 32, height: 24 }, { op: 'grayscale' }],
      },
      {
        name: 'cloud',
        kind: 'point_cloud',
        role: 'target',
        units: 'meter',
        convention: { frame: 'capture' },
        shape: [null, 3],
        formats: ['ply'],
        steps: null,
      },
    ],
    splits: { train: 3, valid: 1 },
    items: 4,
    normalization: 'view_center',
    notes: ['点群の無い撮影が 1 件あり, 除きました'],
    model: {
      inputs: [{ name: 'capture', shape: [null, 512, 3], dtype: 'float32' }],
      task: null,
      target: 'cloud',
      classes: null,
      target_kind: 'point_cloud',
      outputs: 1024,
    },
    model_error: null,
  },
  {
    form: 'items',
    name: 'shapes',
    path: '/home/datasets/shapes',
    format_version: 2,
    created_at: '2026-11-19T09:00:00+09:00',
    role: 'predict',
    target: { kind: 'mask', entries: ['mask'], origin: { type: 'human' } },
    entries: [
      {
        name: 'image',
        kind: 'image',
        role: 'input',
        units: null,
        convention: null,
        shape: [null, null, 3],
        formats: ['png'],
        steps: null,
      },
      {
        name: 'mask',
        kind: 'mask',
        role: 'target',
        units: 'pixel',
        convention: { origin: 'top_left' },
        shape: [null, null],
        formats: ['png'],
        steps: null,
      },
    ],
    splits: { train: 8, valid: 2 },
    items: 10,
    normalization: null,
    notes: [],
    model: {
      inputs: [{ name: 'image', shape: [null, 3, null, null], dtype: 'float32' }],
      task: null,
      target: 'mask',
      classes: ['background', 'circle', 'square'],
      target_kind: 'mask',
      outputs: 3,
    },
    model_error: null,
  },
  {
    form: 'table',
    name: 'people',
    path: '/home/datasets/people',
    format_version: 1,
    created_at: '2026-11-18T10:00:00+09:00',
    kind: 'table',
    task: 'classification',
    target: 'bought',
    splits: { train: 150, valid: 50 },
    features: 4,
    model: {
      inputs: [{ name: 'x', shape: [null, 4], dtype: 'float32' }],
      task: 'classification',
      target: 'bought',
      classes: ['no', 'yes'],
      outputs: 2,
    },
  },
  {
    form: 'table',
    name: 'dataset',
    path: '/work/sales/data/dataset',
    format_version: 1,
    created_at: '2026-11-17T10:00:00+09:00',
    kind: 'timeseries',
    task: 'forecasting',
    target: 'sales',
    splits: { train: 100, valid: 20 },
    features: 6,
    model: {
      inputs: [{ name: 'x', shape: [null, 6], dtype: 'float32' }],
      task: 'forecasting',
      target: 'sales',
      classes: null,
      outputs: 1,
    },
    project: '総菜を作る量',
  },
  {
    form: 'table',
    name: 'reviews',
    path: '/home/datasets/reviews',
    format_version: 1,
    created_at: '2026-11-17T11:00:00+09:00',
    kind: 'text',
    task: 'classification',
    target: 'label',
    splits: { train: 40, valid: 10 } as Record<string, number>,
    features: 0,
    model: {
      inputs: [{ name: 'x', shape: [null, 16], dtype: 'int64', vocabulary: 321 }],
      task: 'classification',
      target: 'label',
      classes: ['bad', 'good'],
      outputs: 2,
    },
  },
  {
    form: 'unreadable',
    name: 'future',
    path: '/home/datasets/future',
    format_version: 9,
    created_at: null,
    unknown_version: true,
    error:
      'format_version 9 は組み込んだ ML-EDA が読めるバージョン (1, 2, 3, 4, 5) ではありません。',
  },
]

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <DatasetsPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

test('知っているバージョンでも読めないデータセットは「読み取り不可」として理由を出す', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'unreadable',
      name: 'broken',
      path: '/home/datasets/broken',
      format_version: 1,
      created_at: null,
      unknown_version: false,
      error: 'dataset.yaml を読めません',
    },
  ])
  renderPage()

  const broken = within((await screen.findByText('broken')).closest('section')!)
  expect(broken.getByText('読み取り不可')).toBeInTheDocument()
  expect(broken.queryByText('未対応のバージョン')).not.toBeInTheDocument()
  expect(broken.getByText(/dataset.yaml を読めません/)).toBeInTheDocument()
})

test('バージョン 3 は項目と 1 件ごとの前処理と出どころ, バージョン 1 は表, 知らないバージョンは「未対応のバージョン」として並べる', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue(DATASETS)
  renderPage()

  // バージョン 3: 役割, 正解の種類, 項目の単位と座標の決まりと中身の手順, 分割, 出どころの注意
  const objects = (await screen.findByText('objects')).closest('section')!
  const card = within(objects)
  expect(card.getByText('バージョン 3 · ファイルの組')).toBeInTheDocument()
  expect(card.getByText('画像のリサイズ (幅 32, 高さ 24) → グレースケール化')).toBeInTheDocument()
  expect(card.getByText(/予測する · 点群 \(point_cloud\)/)).toBeInTheDocument()
  expect(card.getByText('pose=camera_to_world')).toBeInTheDocument()
  expect(
    card.getByText(/深度 z \(カメラの前の軸に沿った距離\) · 画素の中心 \+0\.5/),
  ).toBeInTheDocument()
  expect(card.getByText(/train 3 件、valid 1 件 \(全て 4 件\)/)).toBeInTheDocument()
  expect(card.getByText(/今ある処理の出力 \(process\)/)).toBeInTheDocument()
  expect(card.getByText('{"voxel":0.01}')).toBeInTheDocument()
  expect(card.getByText(/処理 fusion を超えられません/)).toBeInTheDocument()
  expect(card.getByText(/点群の無い撮影/)).toBeInTheDocument()
  // ファイルの組のモデルに要るもの (入力の形と型, 出す点の数)
  expect(card.getByText('[バッチ, 512, 3] float32')).toBeInTheDocument()
  expect(card.getByText(/1024 \(出す点の数/)).toBeInTheDocument()

  // 画像と領域は背景を含むクラスの数. 決まらない大きさは「不定」
  const shapes = within(screen.getByText('shapes').closest('section')!)
  expect(shapes.getByText('[バッチ, 3, 不定, 不定] float32')).toBeInTheDocument()
  expect(
    shapes.getByText(/3 \(背景を含む領域のクラスの数: background、circle、square\)/),
  ).toBeInTheDocument()

  // バージョン 1 は表と, モデルに要るもの (入力の形と型, 出す値の数)
  const people = within(screen.getByText('people').closest('section')!)
  expect(people.getByText('バージョン 1 · 表')).toBeInTheDocument()
  expect(people.getByText('bought')).toBeInTheDocument()
  expect(people.getByText('[バッチ, 4] float32')).toBeInTheDocument()
  expect(people.getByText(/2 \(クラスの数\)/)).toBeInTheDocument()
  expect(people.queryByText(/語彙の大きさ/)).not.toBeInTheDocument()

  // 文のデータセットは語彙の大きさも
  const reviews = within(screen.getByText('reviews').closest('section')!)
  expect(reviews.getByText('[バッチ, 16] int64')).toBeInTheDocument()
  expect(reviews.getByText(/語彙の大きさ 321/)).toBeInTheDocument()
  expect(people.queryByText('学習のプロジェクト')).not.toBeInTheDocument()

  // プロジェクトへ書き出したものは目印を付ける
  const project = within(screen.getByText('dataset').closest('section')!)
  expect(project.getAllByText('学習のプロジェクト')).toHaveLength(2)
  expect(project.getByText(/データ 総菜を作る量 から学習のプロジェクトへ/)).toBeInTheDocument()
  expect(project.getByText(/1 \(予測する列の数。列ごとに値を 1 つ出す\)/)).toBeInTheDocument()

  // 知らないバージョンも消さずに理由を出す
  const future = within(screen.getByText('future').closest('section')!)
  expect(future.getByText('未対応のバージョン')).toBeInTheDocument()
  expect(future.getByText(/読めるバージョン \(1, 2, 3, 4, 5\) ではありません/)).toBeInTheDocument()

  // データセットごとの欄は数が決まらないので区域にせず, 見出しは h2 のまま
  expect(screen.queryByRole('region')).toBeNull()
  expect(screen.getByRole('heading', { level: 2, name: 'people' })).toBeInTheDocument()
})

test('クラスタリングの表は正解なしと列の項目を出し, 正解の出どころを出さない', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'items',
      name: 'customers_groups',
      path: '/home/datasets/customers_groups',
      format_version: 2,
      created_at: '2026-11-20T10:00:00+09:00',
      role: 'group',
      target: { kind: 'none', entries: [], origin: { type: 'unknown' } },
      entries: [
        {
          name: 'spend',
          kind: 'value',
          role: 'input',
          units: null,
          convention: null,
          shape: null,
          formats: null,
          steps: null,
        },
        {
          name: 'region',
          kind: 'class',
          role: 'input',
          units: null,
          convention: null,
          shape: null,
          formats: null,
          steps: null,
        },
        {
          name: 'when',
          kind: 'future_kind',
          role: 'input',
          units: null,
          convention: null,
          shape: null,
          formats: null,
          steps: null,
        },
      ],
      splits: { train: 72, valid: 18 },
      items: 90,
      normalization: null,
      notes: ['グループを作る列に欠損値のある行が 5 行あります'],
      model: null,
      model_error: 'クラスタリングの表は学習に使わないので, モデルの入力はありません',
    },
  ])
  renderPage()
  const card = within((await screen.findByText('customers_groups')).closest('section')!)
  expect(card.getByText('バージョン 2 · クラスタリングの表')).toBeInTheDocument()
  expect(card.getByText('クラスタリング · 正解なし')).toBeInTheDocument()
  expect(card.getByText('数の値')).toBeInTheDocument()
  expect(card.getByText('種類の値')).toBeInTheDocument()
  expect(card.getByText('その他の値')).toBeInTheDocument()
  expect(card.queryByText('future_kind')).not.toBeInTheDocument()
  expect(card.queryByText('正解の出どころ')).not.toBeInTheDocument()
  expect(card.getByText(/欠損値のある行が 5 行/)).toBeInTheDocument()
  // モデルの入力は無く, 理由を出す
  expect(card.getByText(/^- \(クラスタリングの表は学習に使わないので/)).toBeInTheDocument()
})

test('異常の検知のデータセットは, 正解の数と異常の割合と分割ごとの行の数を出す', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'table',
      name: 'readings',
      path: '/home/datasets/readings',
      format_version: 1,
      created_at: '2026-11-21T10:00:00+09:00',
      kind: 'table',
      task: 'anomaly',
      target: 'is_anomaly',
      splits: { train: 60, valid: 25, test: 15 },
      features: 2,
      model: {
        inputs: [{ name: 'x', shape: [null, 2], dtype: 'float32' }],
        task: 'anomaly',
        target: 'is_anomaly',
        classes: [],
        outputs: 2,
      },
      anomaly: {
        id: 'reading_id',
        labeled: true,
        unlabeled: 'normal',
        rows: {
          train: { normal: 20, presumed: 40, anomaly: 0, unlabeled: 0 },
          valid: { normal: 5, presumed: 14, anomaly: 6, unlabeled: 0 },
          test: { normal: 3, presumed: 8, anomaly: 4, unlabeled: 0 },
        },
      },
    },
  ])
  renderPage()
  const card = within((await screen.findByText('readings')).closest('section')!)
  expect(card.getByText(/異常の検知/)).toBeInTheDocument()
  // 正解の付いた行は正常と異常の正解の行, 割合は正常と見なした行も含めた 100 行に対して
  expect(card.getByText('正解の付いた行 38')).toBeInTheDocument()
  expect(card.getByText('異常の行 10')).toBeInTheDocument()
  expect(card.getByText('異常の割合 10.0%')).toBeInTheDocument()
  expect(card.getByText('正常と見なした行 62')).toBeInTheDocument()
  expect(card.getByText(/2 \(モデルが入力を作り直す値の数/)).toBeInTheDocument()
  expect(card.getByRole('table').textContent).toContain('14')
})

test('「効果を見積もる」のデータセットは, 分割ごとの処置群と対照群の数と結果の差を出す', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'table',
      name: 'coupons',
      path: '/home/datasets/coupons',
      format_version: 1,
      created_at: '2026-11-21T10:00:00+09:00',
      kind: 'table',
      task: 'uplift',
      target: 'purchased',
      splits: { train: 120, valid: 40, test: 40 },
      features: 2,
      model: {
        inputs: [{ name: 'x', shape: [null, 2], dtype: 'float32' }],
        task: 'uplift',
        target: 'purchased',
        classes: [],
        outputs: 1,
      },
      anomaly: null,
      uplift: {
        id: 'customer_id',
        treatment: 'coupon',
        outcome: 'binary',
        unlabeled: 'drop',
        splits: {
          train: { treated: 61, control: 59, treated_mean: 0.4, control_mean: 0.2, effect: 0.2 },
          valid: { treated: 21, control: 19, treated_mean: 0.38, control_mean: 0.21, effect: 0.17 },
          test: { treated: 20, control: 20, treated_mean: 0.45, control_mean: 0.15, effect: 0.3 },
        },
      },
    },
  ])
  renderPage()
  const card = within((await screen.findByText('coupons')).closest('section')!)
  expect(card.getByText(/効果を見積もる/)).toBeInTheDocument()
  expect(card.getByText(/1 \(処置したときの予測と、しないときの予測で/)).toBeInTheDocument()
  const table = card.getByRole('table', {
    name: '分割ごとの処置群と対照群の行の数、処置群と対照群それぞれの結果の平均と差',
  })
  expect(table.textContent).toContain('0.17')
  expect(card.getByText(/処置の列:/).textContent).toContain('coupon')
})

test('価格の最適化のデータセットは, 分割ごとの値段の範囲と販売数を出す', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'table',
      name: 'sales',
      path: '/home/datasets/sales',
      format_version: 1,
      created_at: '2026-11-21T10:00:00+09:00',
      kind: 'table',
      task: 'price',
      target: 'units',
      splits: { train: 144, valid: 48, test: 48 },
      features: 2,
      model: {
        inputs: [{ name: 'x', shape: [null, 2], dtype: 'float32' }],
        task: 'price',
        target: 'units',
        classes: [],
        outputs: 1,
      },
      anomaly: null,
      uplift: null,
      price: {
        id: 'record_id',
        price: 'price',
        raw: 'price_raw',
        cost: 'unit_cost',
        product: 'product_id',
        unlabeled: 'drop',
        steps: ['standardize'],
        splits: {
          train: {
            rows: 144,
            products: 10,
            price_min: 80,
            price_max: 324,
            prices: 38,
            units_mean: 21.5,
            cost_mean: 132,
          },
        },
      },
    },
  ])
  renderPage()
  const card = within((await screen.findByText('sales')).closest('section')!)
  expect(card.getByText(/価格の最適化/)).toBeInTheDocument()
  expect(card.getByText(/1 \(販売数の予測/)).toBeInTheDocument()
  const table = card.getByRole('table', {
    name: '分割ごとの行と商品の数、元の値段の範囲と種類の数、販売数と原価の平均',
  })
  expect(table.textContent).toContain('324')
  expect(card.getByText(/値段の列:/).textContent).toContain('standardize')
})

test('需要の予測と発注のデータセットは, 分割ごとの発注を決める日の範囲と期間の合計を出す', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'table',
      name: 'daily',
      path: '/home/datasets/daily',
      format_version: 1,
      created_at: '2026-11-21T10:00:00+09:00',
      kind: 'timeseries',
      task: 'demand',
      target: 'demand',
      splits: { train: 20, valid: 11, test: 8 },
      features: 3,
      model: {
        inputs: [{ name: 'x', shape: [null, 3], dtype: 'float32' }],
        task: 'demand',
        target: 'demand',
        classes: [],
        outputs: 1,
      },
      anomaly: null,
      uplift: null,
      price: null,
      demand: {
        id: 'row_id',
        product: 'product_id',
        date: 'date',
        units: 'units',
        stock: null,
        target: 'demand',
        previous: 'demand_previous',
        horizon: 7,
        interval: 7,
        unlabeled: 'drop',
        skipped: { previous: 8, boundary: 0 },
        splits: {
          train: {
            rows: 20,
            products: 4,
            date_min: '2025-01-13',
            date_max: '2025-02-17',
            demand_mean: 78.95,
            previous_mean: 79.3,
            stockout: null,
          },
        },
      },
    },
  ])
  renderPage()
  const card = within((await screen.findByText('daily')).closest('section')!)
  expect(card.getByText(/需要の予測と発注/)).toBeInTheDocument()
  expect(card.getByText(/1 \(予測期間の需要の/)).toBeInTheDocument()
  const table = card.getByRole('table', { name: /分割ごとの行と商品の数、発注を決める日/ })
  expect(table.textContent).toContain('2025-02-17')
  expect(table.textContent).toContain('78.95')
  expect(card.getByText(/在庫の数の列:/).textContent).toMatch(/在庫の数の列: -。行の id の列/)
})

test('1 件に複数の入力がある表 (バージョン 4) は, 全ての入力と正解の列の数を出す', async () => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'table',
      name: 'robot',
      path: '/home/datasets/robot',
      format_version: 4,
      created_at: null,
      kind: 'image',
      task: 'regression',
      target: 'action_0_dx',
      target_count: 32,
      splits: { train: 144, valid: 48 },
      features: 2,
      model: {
        inputs: [
          { name: 'x', shape: [null, 3, 48, 64], dtype: 'float32' },
          { name: 'robot_state', shape: [null, 2], dtype: 'float32' },
        ],
        task: 'regression',
        target: 'action_0_dx',
        classes: [],
        outputs: 32,
      },
    },
  ])
  renderPage()

  const robot = within((await screen.findByText('robot')).closest('section')!)
  expect(robot.getByText('バージョン 4 · 表')).toBeInTheDocument()
  expect(robot.getByText(/など 32 列/)).toHaveTextContent('action_0_dx など 32 列')
  expect(robot.getByText('[バッチ, 3, 48, 64] float32')).toBeInTheDocument()
  expect(robot.getByText('[バッチ, 2] float32')).toBeInTheDocument()
})

test.each([
  {
    unit: 'graph' as const,
    splits: { train: 40, valid: 10 } as Record<string, number>,
    split: 'train 40 枚、valid 10 枚',
    nodes: [4, 1200] as [number, number],
    size: '頂点 4〜1,200 個、辺 9 本',
  },
  {
    unit: 'whole' as const,
    splits: {},
    split: '分けない (1 枚のグラフを毎回全て使う)',
    nodes: [30, 30] as [number, number],
    size: '頂点 30 個、辺 9 本',
  },
])('グラフのデータセットは, 分割と大きさと値の名前を並べる ($unit)', async (given) => {
  vi.spyOn(api, 'datasets').mockResolvedValue([
    {
      form: 'graph',
      name: 'roads',
      path: '/home/datasets/roads',
      format_version: 5,
      created_at: null,
      unit: given.unit,
      splits: given.splits,
      nodes: given.nodes,
      edges: [9, 9],
      columns: { node: ['道のり'], edge: ['長さ', '幅'], graph: [] },
      notes: ['同じ網の記録は、同じ分割にまとめました。'],
    },
  ])
  renderPage()

  const roads = within((await screen.findByText('roads')).closest('section')!)
  expect(roads.getByText('バージョン 5 · グラフ')).toBeInTheDocument()
  expect(roads.getByText(given.split)).toBeInTheDocument()
  expect(roads.getByText(given.size)).toBeInTheDocument()
  expect(roads.getByText('長さ、幅')).toBeInTheDocument()
  expect(roads.queryByText('グラフごとの値')).toBeNull()
  expect(roads.getByText('同じ網の記録は、同じ分割にまとめました。')).toBeInTheDocument()
})
