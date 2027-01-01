import type { ColumnInfo, Finding, Profile } from '../api/types'
import { defaultDatasetName } from './format'
import {
  autoItemSteps,
  autoRecipe,
  replacesSafely,
  keepAnswerSteps,
  suggestSteps,
  unreadableFilter,
} from './suggest'

/** 分析の結果の列の情報を作る */
function column(type: string, extra: Partial<ColumnInfo> = {}): ColumnInfo {
  return {
    type,
    dtype: type === 'numeric' ? 'float64' : 'str',
    count: 100,
    missing: 0,
    missing_ratio: 0,
    unique: 3,
    ...extra,
  }
}

const columns: Record<string, ColumnInfo> = {
  id: column('id', { dtype: 'int64', unique: 100 }),
  age: column('numeric', { missing: 40, missing_ratio: 0.4, min: 1 }),
  income: column('numeric', { min: 0 }),
  name: column('text'),
  city: column('categorical', { missing: 2 }),
  shop: column('categorical', { unique: 80 }),
  label: column('boolean'),
}

const findings: Finding[] = [
  { severity: 'warning', code: 'id_like', message: '', columns: ['id'] },
  { severity: 'warning', code: 'high_missing', message: '', columns: ['age'] },
  { severity: 'info', code: 'skewed', message: '', columns: ['income'] },
]

test('気付きから, 列を削除する手順と型に合う補完の手順を作る', () => {
  const steps = suggestSteps(findings, 'label', columns)
  expect(steps[0]).toEqual({ op: 'drop_columns', columns: ['id'] })
  expect(steps).toContainEqual(
    expect.objectContaining({ op: 'impute', columns: ['age'], strategy: 'median' }),
  )
  expect(steps).toContainEqual({ op: 'log', columns: ['income'] })
})

test('手順を通した後の列で決め, 消した列には手順を作らず, 残る欠損を埋める手順を作る', () => {
  const after = {
    columns: ['age', 'income', 'city', 'label', 'income_lag1'],
    missing: ['income', 'income_lag1'],
  }
  const steps = suggestSteps(
    [...findings, { severity: 'info', code: 'high_cardinality', message: '', columns: ['shop'] }],
    'label',
    columns,
    {},
    null,
    after,
  )
  // 前の手順で消した id と shop には手順を作らない
  expect(steps.map((step) => step.op)).not.toContain('drop_columns')
  expect(steps.map((step) => step.op)).not.toContain('label_encode')
  // 欠損の多い age でも, 手順の後に欠損が残らなければ埋めない. 少なくても残る income は埋める
  expect(steps).not.toContainEqual(expect.objectContaining({ op: 'impute', columns: ['age'] }))
  expect(steps).toContainEqual({
    op: 'impute',
    columns: ['income'],
    strategy: 'median',
    indicator: true,
  })
  expect(steps).toContainEqual({ op: 'log', columns: ['income'] })
  // 手順で足した過去の値の列の欠損は, 埋めずに行を削除する
  expect(steps).toContainEqual({ op: 'drop_missing', columns: ['income_lag1'] })
})

test('列の型から, 全て数値で欠損の無い形にする手順を作る', () => {
  const steps = autoRecipe(columns, 'label', findings, {})
  const ops = steps.map((step) => step.op)
  expect(steps[0]).toEqual({ op: 'drop_columns', columns: ['id', 'name'] })
  expect(ops.at(-1)).toBe('standardize')
  expect(steps).toContainEqual({ op: 'one_hot', columns: ['city'] })
  expect(steps).toContainEqual({ op: 'label_encode', columns: ['shop'] })
  expect(steps).toContainEqual({ op: 'impute', columns: ['city'], strategy: 'most_frequent' })
  // 目的の列は手順に入れない
  const used = steps.flatMap((step) => (Array.isArray(step.columns) ? step.columns : []))
  expect(used).not.toContain('label')
})

test('処置の後に決まる列の気付きの列を削除し, 他の気付きだけなら手順を変えない', () => {
  const uplift = {
    used: { type: 'numeric', dtype: 'int64', count: 10, missing: 0, unique: 2 },
    age: { type: 'numeric', dtype: 'float64', count: 10, missing: 0, unique: 9 },
  } as unknown as Record<string, ColumnInfo>
  const post = [{ severity: 'warning', code: 'post_treatment', message: '', columns: ['used'] }]
  const steps = autoRecipe(uplift, 'y', post as Finding[], {})
  expect(steps[0]).toEqual({ op: 'drop_columns', columns: ['used'] })
  // 否定: 他の気付き (skewed) だけなら used を落とさず, 他の型の結果は変わらない
  const skewed = [{ severity: 'info', code: 'skewed', message: '', columns: ['age'] }]
  const others = autoRecipe(uplift, 'y', skewed as Finding[], {})
  expect(others.map((step) => step.op)).not.toContain('drop_columns')
  expect(autoRecipe(uplift, 'y', [], {}).map((step) => step.op)).not.toContain('drop_columns')
  expect(autoRecipe(columns, 'label', findings, {})[0]).toEqual({
    op: 'drop_columns',
    columns: ['id', 'name'],
  })
})

describe('autoItemSteps', () => {
  /** 中身の分析の結果だけを持つ分析の結果を作る */
  const profile = (extra: Partial<Profile>) => ({ columns: {}, ...extra }) as Profile

  it('大きな写真は長い辺を 224 までに縮める', () => {
    const steps = autoItemSteps(
      'image',
      profile({
        items: { kind: 'image', count: 3, sizes: [{ width: 4000, height: 3000, count: 3 }] },
      }),
    )
    expect(steps[0]).toEqual({ op: 'resize', width: 224, height: 168 })
  })

  it('空白で区切らない文は文字ごと, 点の数が 1 種類の点群は最も多い値', () => {
    const text = autoItemSteps(
      'text',
      profile({
        columns: {
          words: column('numeric', { q3: 1 }),
          length: column('numeric', { q3: 40 }),
        },
      }),
    )
    expect(text[0]).toMatchObject({ unit: 'char', length: 60 })
    // 英語 (1 語 5 文字ほど) は語ごと
    const english = autoItemSteps(
      'text',
      profile({
        columns: { words: column('numeric', { q3: 25 }), length: column('numeric', { q3: 140 }) },
      }),
    )
    expect(english[0]).toEqual({ op: 'vocabulary', length: 38, max_tokens: 20000 })
    const cloud = autoItemSteps(
      'pointcloud',
      profile({
        columns: { points: column('constant', { top: [{ value: '512', count: 9 }] }) },
      }),
    )
    expect(cloud[0]).toEqual({ op: 'sample_points', points: 512 })
  })

  it('音声は最も多い周波数とチャンネル, 長さの中央値 (30 秒まで) にそろえる', () => {
    const steps = autoItemSteps(
      'audio',
      profile({
        items: {
          kind: 'audio',
          count: 6,
          // 同じ数なら大きい周波数
          sample_rates: { '8000': 3, '22050': 3 },
          channels: { '2': 4, '1': 2 },
          duration: { min: 0.2, median: 1.234, max: 3, total: 7 },
        },
      }),
    )
    expect(steps).toEqual([
      { op: 'resample', rate: 22050 },
      { op: 'mix_channels', channels: 2 },
      { op: 'fix_length', seconds: 1.23 },
    ])
    // 長い録音は 30 秒で切る. 読めた件が無ければ手順を作れない
    const long = autoItemSteps(
      'audio',
      profile({
        items: {
          kind: 'audio',
          count: 2,
          sample_rates: { '16000': 2 },
          channels: { '1': 2 },
          duration: { min: 60, median: 600, max: 900, total: 1200 },
        },
      }),
    )
    expect(long.at(-1)).toEqual({ op: 'fix_length', seconds: 30 })
    const empty = autoItemSteps(
      'audio',
      profile({
        items: { kind: 'audio', count: 1, sample_rates: {}, channels: {}, duration: null },
      }),
    )
    expect(empty).toEqual([])
  })
})

test('読めない件があれば, 画像は大きさ, 点群は error で除く手順を作る', () => {
  const items = { kind: 'image', count: 3, unreadable: 1 }
  const image = { columns: { width: column('numeric') }, items } as unknown as Profile
  expect(unreadableFilter('image', image)).toEqual({
    op: 'filter_rows',
    column: 'width',
    compare: 'notna',
  })
  const cloud = { columns: { error: column('text') }, items } as unknown as Profile
  expect(unreadableFilter('pointcloud', cloud)).toMatchObject({ column: 'error', compare: 'isna' })
  expect(unreadableFilter('audio', cloud)).toMatchObject({ column: 'error', compare: 'isna' })
  expect(
    unreadableFilter('image', { columns: {}, items: { kind: 'image', count: 3 } } as Profile),
  ).toBe(null)
})

test('時系列は過去の値と移動平均の列を足し, 始めの行を落としてから標準化する', () => {
  const series = { time: column('datetime'), y: column('numeric') }
  const steps = autoRecipe(series, 'y', [], { time: 'time' }, 24)
  expect(steps.map((step) => step.op)).toEqual([
    'lag',
    'drop_missing',
    'datetime_parts',
    'standardize',
  ])
  expect(steps[0]).toEqual({ op: 'lag', columns: ['y'], lags: [1, 24], windows: [24] })
})

test('文の重複, 空の文, 目的変数の表記のゆれから手順を作る', () => {
  const found: Finding[] = [
    { severity: 'warning', code: 'duplicate_items', message: '', columns: ['review'] },
    { severity: 'info', code: 'empty_items', message: '', columns: ['review'] },
    {
      severity: 'warning',
      code: 'mixed_forms',
      message: 'normalize_text (columns: [label], lowercase: true)',
      columns: ['label'],
    },
  ]
  expect(suggestSteps(found, 'label', {}, { length: 'length.1' })).toEqual([
    { op: 'drop_duplicates', columns: ['review'] },
    { op: 'filter_rows', column: 'length.1', compare: '>', value: 0 },
    { op: 'normalize_text', columns: ['label'], lowercase: true },
  ])
})

test('店ごとの系列は, 重複と表記をそろえてから系列ごとにずらし, その後にエンコードする', () => {
  const panel = {
    date: column('datetime'),
    store: column('categorical'),
    sales: column('numeric'),
  }
  const found: Finding[] = [
    { severity: 'warning', code: 'duplicate_rows', message: '', columns: [] },
    { severity: 'warning', code: 'mixed_forms', message: '', columns: ['store'] },
  ]
  const steps = autoRecipe(panel, 'sales', found, { time: 'date' }, 7, 'store')
  expect(steps.map((step) => step.op)).toEqual([
    'normalize_text',
    'drop_duplicates',
    'lag',
    'drop_missing',
    'datetime_parts',
    'one_hot',
    'standardize',
  ])
  expect(steps[2]).toEqual({
    op: 'lag',
    columns: ['sales'],
    lags: [1, 7],
    windows: [7],
    by: ['store'],
  })
  // 系列を分ける列は ID らしくても落とさない
  const idLike = { ...panel, store: column('id') }
  expect(autoRecipe(idLike, 'sales', [], { time: 'date' }, 7, 'store')[0]?.op).toBe('lag')
})

test('書き出しの名前の既定は, 日本語の名前ならファイルの名前から作る', () => {
  expect(defaultDatasetName('churn.csv', '/a/churn.csv')).toBe('churn')
  expect(defaultDatasetName('日本語のレビュー', '/a/data/reviews_ja.csv')).toBe('reviews_ja')
  expect(defaultDatasetName('顧客の解約 (表)', '/a/samples/churn.csv')).toBe('churn')
  expect(defaultDatasetName('my data v2', '/x/y.csv')).toBe('my_data_v2')
  expect(defaultDatasetName('名前', '/x/データ.csv')).toBe('dataset')
  expect(defaultDatasetName('images', '/x/images/')).toBe('images')
  expect(defaultDatasetName('sales (2024)', '/x/q.csv')).toBe('sales_2024')
  expect(defaultDatasetName('-foo.csv', '/x/-foo.csv')).toBe('foo')
})

test('系列が多ければ, 系列を分ける列は番号付けにする', () => {
  const many = {
    date: column('datetime'),
    item: column('categorical', { unique: 600 }),
    sales: column('numeric'),
  }
  const steps = autoRecipe(many, 'sales', [], { time: 'date', series: 'item' }, 7, 'item', 86400)
  expect(steps.find((step) => step.op === 'label_encode')).toMatchObject({ columns: ['item'] })
  expect(steps.some((step) => step.op === 'one_hot')).toBe(false)
  expect(steps.find((step) => step.op === 'lag')).toMatchObject({ by: ['item'] })
})

test('異常の検知では, 目的変数の無い行を削除する手順を作らない', () => {
  const missing = { ...columns, label: column('boolean', { missing: 90, missing_ratio: 0.9 }) }
  const found: Finding[] = [
    { severity: 'warning', code: 'target_missing', message: '', columns: ['label'] },
  ]
  const dropsTarget = (steps: { op: string; columns?: unknown }[]) =>
    steps.some((step) => step.op === 'drop_missing' && JSON.stringify(step.columns) === '["label"]')
  expect(dropsTarget(suggestSteps(found, 'label', missing, {}, 'classification'))).toBe(true)
  expect(suggestSteps(found, 'label', missing, {}, 'anomaly')).toEqual([])
  expect(dropsTarget(autoRecipe(missing, 'label', found, {}))).toBe(true)
  expect(dropsTarget(autoRecipe(missing, 'label', found, {}, null, null, null, 'anomaly'))).toBe(
    false,
  )
})

test('今の手順に先へずらす手順があれば, 列の型から作った手順でもそれと列の形を決める手順を残す', () => {
  // 問題から始めた手順 (天気概況を削除し, 前の日の値を足して, 3 日先の降水量を当てる)
  const current = [
    { op: 'drop_columns', columns: ['天気概況'] },
    { op: 'lag', columns: ['降水量'], lags: [1], time: '日付', freq: '86400s' },
    { op: 'lead', horizon: 3, time: '日付', freq: '86400s' },
    { op: 'drop_missing' },
    { op: 'condition', column: '降水量', compare: '>=', value: 1 },
  ]
  // 列の型から作った手順 (過去の値と, 削除した列の符号化を含む)
  const made = [
    { op: 'impute', columns: ['日照時間'], strategy: 'median', indicator: true },
    { op: 'lag', columns: ['降水量', '気温'], lags: [1] },
    { op: 'drop_missing' },
    { op: 'label_encode', columns: ['天気概況'] },
    { op: 'one_hot', columns: ['天気概況', '風向'] },
    { op: 'standardize', columns: 'auto' },
  ]
  expect(keepAnswerSteps(current, made)).toEqual([
    ...current,
    made[0],
    { op: 'one_hot', columns: ['風向'] },
    made[5],
  ])
})

test('今の手順に正解の作り方を決める手順が無ければ, 列の削除だけを残して列の型から作った手順を続ける', () => {
  const made = [
    { op: 'lag', columns: ['rain', 'temp'], lags: [1] },
    { op: 'drop_missing' },
    { op: 'standardize', columns: 'auto' },
  ]
  const current = [
    { op: 'drop_columns', columns: ['rain'] },
    { op: 'standardize', columns: 'auto' },
  ]
  expect(keepAnswerSteps(current, made)).toEqual([
    current[0],
    { op: 'lag', columns: ['temp'], lags: [1] },
    made[1],
    made[2],
  ])
  // 残す手順が無ければ, 作った手順をそのまま使う
  expect(keepAnswerSteps([{ op: 'standardize', columns: 'auto' }], made)).toBe(made)
})

describe('replacesSafely', () => {
  it('テンプレートの列の削除と, 型から列を選ぶ標準化は置き換えても失わない', () => {
    const current = [
      { op: 'drop_columns', columns: ['id'] },
      { op: 'standardize', columns: 'auto' },
    ]
    const made = [
      { op: 'drop_columns', columns: ['id'] },
      { op: 'one_hot', columns: ['plan'] },
      { op: 'standardize', columns: ['age'] },
    ]
    expect(replacesSafely(current, made)).toBe(true)
    // 作った手順に標準化が無いときと, 列を名前で選んだ標準化は失う
    expect(replacesSafely(current, made.slice(0, 2))).toBe(false)
    expect(replacesSafely([{ op: 'standardize', columns: ['age'] }], made)).toBe(false)
  })
})

describe('autoRecipe の文の列', () => {
  it('文として読んだ列 (役割 text) は削除しない', () => {
    const table: Record<string, ColumnInfo> = {
      label: column('categorical', { unique: 2 }),
      text: column('text', { unique: 90 }),
      memo: column('text', { unique: 90 }),
    }
    const steps = autoRecipe(table, 'label', [], { text: 'text' })
    const drops = steps.filter((step) => step.op === 'drop_columns')
    expect(drops).toEqual([{ op: 'drop_columns', columns: ['memo'] }])
  })
})
