import { describe, expect, test } from 'vitest'

import type { ColumnInfo, Finding, Profile, Recipe, RecipeStep, WrittenSplit } from '../api/types'
import {
  addDrop,
  autoLag,
  adviseNotes,
  findDecisions,
  removeDrop,
  toFreq,
  undecidedRecords,
  type Decision,
  withGivenSplit,
} from './decisions'
import { autoItemSteps } from './suggest'

/** 分析の結果の列の情報を作る */
function column(type: string): ColumnInfo {
  return { type, dtype: 'str', count: 10, missing: 0, missing_ratio: 0, unique: 3 }
}

/** 分析の結果を作る */
function profileOf(
  columns: Record<string, ColumnInfo>,
  findings: Finding[] = [],
  extra: Partial<Profile> = {},
): Profile {
  return {
    summary: { kind: 'table', rows: 10, roles: {}, has_items: false, segments_column: null },
    columns,
    findings,
    overview: { roles: {} },
    ...extra,
  } as unknown as Profile
}

const recipe: Recipe = {
  format_version: 1,
  target: null,
  task: 'classification',
  steps: [],
  split: { method: 'random', valid: 0.2 },
}

/** 決めてほしいことの ID の並び */
function ids(...args: Parameters<typeof findDecisions>): string[] {
  return findDecisions(...args).map((item) => item.id)
}

const base = { kind: 'table', loader: 'csv', options: {}, decided: new Set<string>() }

describe('決めてほしいこと', () => {
  test('目的変数が無ければ, よくある名前の列を先に候補にする', () => {
    const profile = profileOf({
      id: column('id'),
      age: column('numeric'),
      label: column('categorical'),
    })
    const [decision] = findDecisions({ ...base, profile, recipe, target: null })
    expect(decision!.id).toBe('target')
    expect(decision!.choices[0]).toMatchObject({
      label: 'label',
      primary: true,
      action: { kind: 'source', target: 'label' },
    })
    expect(decision!.choices.map((choice) => choice.label)).not.toContain('id')
    // 決めたものは出さない
    expect(ids({ ...base, profile, recipe, target: null, decided: new Set(['target']) })).toEqual(
      [],
    )
  })

  test('分け方を書いた列は, 目的変数の候補に出さない', () => {
    const splits: WrittenSplit[] = [
      {
        column: 'subset',
        counts: { train: 80, test: 20 },
        split: { method: 'given', column: 'subset' },
      },
    ]
    const columns = {
      memo: column('text'),
      load: column('numeric'),
      shape: column('categorical'),
      subset: column('categorical'),
    }
    /** 目的変数の候補のボタンの名前 */
    const labels = (more: Partial<Profile>, textTarget = false) =>
      findDecisions({
        ...base,
        profile: profileOf(columns, [], more),
        recipe,
        target: null,
        textTarget,
      })
        .find((item) => item.id === 'target')!
        .choices.map((choice) => choice.label)
    expect(labels({ splits })).toEqual(['shape', 'load', '目的なしで進める'])
    expect(labels({ splits }, true)).toEqual(['memo', 'shape', '目的なしで進める'])
    // 部品が分け方の列を返さなければ, いつもの候補
    expect(labels({})).toEqual(['subset', 'shape', 'load', '目的なしで進める'])
  })

  test('正解が文の問題なら, 正解の文の列を文の列から先に候補にする', () => {
    const profile = profileOf({
      path: column('categorical'),
      duration: column('numeric'),
      speaker: column('categorical'),
      transcription: column('text'),
    })
    profile.overview.roles = { path: 'path' }
    const [decision] = findDecisions({
      ...base,
      kind: 'audio',
      profile,
      recipe: { ...recipe, task: 'none' },
      target: null,
      textTarget: true,
    })
    expect(decision!.title).toBe('正解の文の列を選んでください')
    expect(decision!.choices.map((choice) => choice.label)).toEqual([
      'transcription',
      'speaker',
      '目的なしで進める',
    ])
    // 正解が文の問題でなければ (画像の生成やラベルの無い画像など), いつもの目的変数のカード
    const [other] = findDecisions({
      ...base,
      kind: 'audio',
      profile,
      recipe: { ...recipe, task: 'none' },
      target: null,
    })
    expect(other!.title).toBe('目的変数を選んでください')
  })

  test('正解の表に正解の音声の列のある音声のフォルダなら, その列を先に候補にする', () => {
    const profile = profileOf({
      path: column('categorical'),
      label: column('categorical'),
      clean: column('categorical'),
    })
    profile.overview.roles = { path: 'path' }
    profile.summary.target_audio_columns = ['clean']
    const [decision] = findDecisions({
      ...base,
      kind: 'audio',
      profile,
      recipe: { ...recipe, task: 'none' },
      target: null,
    })
    expect(decision!.message).toContain('正解の音声を指す列 clean を選ぶと')
    expect(decision!.choices[0]!.label).toBe('clean')
  })

  test('区間の表のある音声のフォルダなら, 区間の列を先に候補にする', () => {
    const profile = profileOf({
      path: column('categorical'),
      label: column('categorical'),
      segments: column('text'),
    })
    profile.overview.roles = { path: 'path' }
    profile.summary.segments_column = 'segments'
    const [decision] = findDecisions({
      ...base,
      kind: 'audio',
      profile,
      recipe: { ...recipe, task: 'none' },
      target: null,
    })
    expect(decision!.title).toBe('目的変数を選んでください')
    expect(decision!.message).toContain('区間の表から読んだ列 segments を選ぶと')
    expect(decision!.choices.map((choice) => choice.label)).toEqual([
      'segments',
      'label',
      '目的なしで進める',
    ])
    // 区間の表の無いフォルダは, いつもの候補
    const [plain] = findDecisions({
      ...base,
      kind: 'audio',
      profile: profileOf({ path: column('categorical'), label: column('categorical') }),
      recipe: { ...recipe, task: 'none' },
      target: null,
    })
    expect(plain!.message).not.toContain('区間')
  })

  test('表の中の文の列は, 文として読むかを聞く (他の読み方の設定は外す)', () => {
    const profile = profileOf({ review: column('text'), label: column('categorical') })
    const options = { encoding: 'cp932', time_column: 'posted' }
    const [decision] = findDecisions({ ...base, options, profile, recipe, target: 'label' })
    expect(decision!.id).toBe('text_column:review')
    expect(decision!.choices[0]!.action).toEqual({
      kind: 'source',
      options: { encoding: 'cp932', text_column: 'review' },
    })
    // 読み方を選べない読み込みでは聞かない
    expect(ids({ ...base, loader: 'npy', profile, recipe, target: 'label' })).toEqual([])
  })

  test('リークの疑いの列は, 削除するか残すかをレシピに反映する', () => {
    const findings: Finding[] = [
      { severity: 'warning', code: 'target_leak', message: '列 a は…', columns: ['a', 'y'] },
    ]
    const profile = profileOf({ a: column('numeric'), y: column('numeric') }, findings)
    const withOther = {
      ...recipe,
      steps: [{ op: 'drop_columns', columns: ['b'] }, { op: 'standardize' }],
    }
    const [decision] = findDecisions({ ...base, profile, recipe: withOther, target: 'y' })
    expect(decision!.id).toBe('leak:y:a')
    const [drop, keep] = decision!.choices
    expect(drop!.action).toMatchObject({
      kind: 'recipe',
      recipe: { steps: [{ op: 'drop_columns', columns: ['b', 'a'] }, { op: 'standardize' }] },
    })
    expect(keep!.action).toMatchObject({ kind: 'recipe', recipe: withOther })
    // レシピで既に削除している列は聞き直さない
    const withDrop = {
      ...recipe,
      steps: [{ op: 'drop_columns', columns: ['a'] }, { op: 'standardize' }],
    }
    expect(ids({ ...base, profile, recipe: withDrop, target: 'y' })).toEqual([])
    // 前の目的の列の気付き (目的の列を含まない) と, 役割の列は出さない
    expect(ids({ ...base, profile, recipe, target: 'z' })).toEqual([])
    const timed = profileOf({ a: column('numeric'), y: column('numeric') }, findings, {
      overview: { roles: { time: 'a' } },
    } as unknown as Partial<Profile>)
    expect(ids({ ...base, profile: timed, recipe, target: 'y' })).toEqual([])
    // 落とす手順が無ければ先頭に作る
    const [fresh] = findDecisions({ ...base, profile, recipe, target: 'y' })
    expect(fresh!.choices[0]!.action).toMatchObject({
      recipe: { steps: [{ op: 'drop_columns', columns: ['a'] }] },
    })
  })

  test('系列を分ける列は, 止めるときは分け方だけを聞き, 聞くだけのときは分けない選択肢も出す', () => {
    const profile = profileOf({ y: column('numeric') })
    const split: Recipe = {
      ...recipe,
      steps: [{ op: 'lag', columns: ['y'], by: ['shop', 'item'] }],
    }
    const series = {
      time: 'date',
      refused: true,
      message: '理由の文',
      choices: [{ by: ['shop', 'item'], recipe: split }],
    }
    const of = (more: Partial<typeof series>, decided: ReadonlySet<string> = new Set()) =>
      findDecisions({
        ...base,
        profile,
        recipe,
        target: 'y',
        decided,
        series: { ...series, ...more },
      })
    const [stopped] = of({})
    expect(stopped!.title).toBe('同じ date の行が何行もあります。どの列で分かれていますか')
    expect(stopped!.message).toBe('理由の文')
    expect(stopped!.choices).toEqual([
      {
        label: 'shop と item で分ける',
        primary: true,
        action: { kind: 'recipe', recipe: split },
      },
    ])
    const [asked] = of({ refused: false })
    expect(asked!.choices.map((item) => item.label)).toEqual([
      'shop と item で分ける',
      '分けない (1 つの系列です)',
    ])
    // 「分けない」にした後でも, 止める理由が出れば聞き直す
    const decided = new Set([asked!.id])
    expect(of({ refused: false }, decided)).toEqual([])
    expect(of({}, decided)).toHaveLength(1)
    expect(findDecisions({ ...base, profile, recipe, target: 'y', series: null })).toEqual([])
  })

  test('目的変数を決める列は, 削除するだけを聞き, 同じ列のリークの疑いは聞かない', () => {
    const findings: Finding[] = [
      { severity: 'warning', code: 'target_leak', message: '列 a は…', columns: ['a', 'y'] },
    ]
    const profile = profileOf({ a: column('numeric'), y: column('numeric') }, findings)
    const decisive = [
      { column: 'a', rule: 'a が 1 以上なら y は 1、0.5 以下なら 0 です。', message: '理由' },
    ]
    const found = findDecisions({ ...base, profile, recipe, target: 'y', decisive })
    expect(found.map((item) => item.id)).toEqual(['decisive:y:a'])
    const [decision] = found
    expect(decision!.title).toBe('a の値で目的変数 y が決まります')
    expect(decision!.choices).toHaveLength(1)
    expect(decision!.choices[0]!.remember).toBeUndefined()
    expect(decision!.choices[0]!.action).toMatchObject({
      recipe: { steps: [{ op: 'drop_columns', columns: ['a'] }] },
    })
  })

  test('削除する列は, 後の手順の列の並びからも外す (ワンホットにした列でも前処理が失敗しない)', () => {
    const profile = profileOf({ plan: column('categorical'), y: column('categorical') }, [])
    const decisive = [{ column: 'plan', rule: '', message: '理由' }]
    const encoded = {
      ...recipe,
      steps: [
        { op: 'drop_columns', columns: ['id'] },
        { op: 'label_encode', columns: ['plan', 'shop'] },
        { op: 'one_hot', columns: ['plan'] },
        { op: 'standardize', columns: 'auto' },
      ],
    }
    const [decision] = findDecisions({ ...base, profile, recipe: encoded, target: 'y', decisive })
    expect(decision!.choices[0]!.action).toMatchObject({
      recipe: {
        steps: [
          { op: 'drop_columns', columns: ['id', 'plan'] },
          { op: 'label_encode', columns: ['shop'] },
          { op: 'standardize', columns: 'auto' },
        ],
      },
    })
    const fresh = { ...recipe, steps: [{ op: 'one_hot', columns: ['plan'] }] }
    const [made] = findDecisions({ ...base, profile, recipe: fresh, target: 'y', decisive })
    const action = made!.choices[0]!.action as { recipe: Recipe }
    expect(action.recipe.steps).toEqual([{ op: 'drop_columns', columns: ['plan'] }])
  })

  test('列の並びでない引数で使う列は, 使う手順の後ろで削除する', () => {
    // 目的変数を条件の手順で作る元の列は, 作った後で消す
    const made = {
      ...recipe,
      steps: [
        { op: 'drop_columns', columns: ['id'] },
        { op: 'condition', column: 'rain', compare: '>=', value: 1, name: 'umbrella' },
        { op: 'lag', columns: ['rain', 'temp'], lags: [1] },
        { op: 'standardize', columns: 'auto' },
      ],
    }
    expect(addDrop(made, 'rain').steps).toEqual([
      { op: 'drop_columns', columns: ['id'] },
      { op: 'condition', column: 'rain', compare: '>=', value: 1, name: 'umbrella' },
      { op: 'drop_columns', columns: ['rain'] },
      { op: 'lag', columns: ['temp'], lags: [1] },
      { op: 'standardize', columns: 'auto' },
    ])
    // 系列を分ける列と時刻の列も, 使う手順の直後に落とす手順を作る
    const lagged = {
      ...recipe,
      steps: [
        { op: 'lag', columns: ['sales'], by: ['store'], time: 'date', lags: [1] },
        { op: 'drop_columns', columns: ['memo'] },
        { op: 'one_hot', columns: ['store', 'city'] },
      ],
    }
    expect(addDrop(lagged, 'store').steps).toEqual([
      lagged.steps[0],
      { op: 'drop_columns', columns: ['store'] },
      { op: 'drop_columns', columns: ['memo'] },
      { op: 'one_hot', columns: ['city'] },
    ])
    expect(addDrop(lagged, 'date').steps[1]).toEqual({ op: 'drop_columns', columns: ['date'] })
  })

  test('削除を外して戻す列は, 列の型から作る手順に通し直す', () => {
    const encoded = {
      ...recipe,
      steps: [
        { op: 'impute', columns: ['shop'], strategy: 'most_frequent' },
        { op: 'one_hot', columns: ['plan', 'shop'] },
        { op: 'standardize', columns: 'auto' },
      ],
    }
    const plan = { ...column('categorical'), dtype: 'object', missing: 2 }
    const dropped = addDrop(encoded, 'plan')
    expect(dropped.steps[2]).toEqual({ op: 'one_hot', columns: ['shop'] })
    // 戻すと, 欠損を埋める手順とワンホットに戻る
    expect(removeDrop(dropped, 'plan', plan).steps).toEqual([
      { op: 'impute', columns: ['shop', 'plan'], strategy: 'most_frequent' },
      { op: 'one_hot', columns: ['shop', 'plan'] },
      { op: 'standardize', columns: 'auto' },
    ])
    // 同じ種類の手順が無ければ, 最初の符号化か標準化の前に置く. 値が多ければ番号にする
    const many = { ...column('categorical'), dtype: 'object', unique: 50 }
    expect(removeDrop(dropped, 'plan', many).steps).toEqual([
      { op: 'impute', columns: ['shop'], strategy: 'most_frequent' },
      { op: 'label_encode', columns: ['plan'] },
      { op: 'one_hot', columns: ['shop'] },
      { op: 'standardize', columns: 'auto' },
    ])
    // 欠損を埋める手順が無ければ, 符号化より前に置く (後ろだと埋める列が無くなる)
    const plain = addDrop(
      {
        ...recipe,
        steps: [
          { op: 'one_hot', columns: ['plan', 'shop'] },
          { op: 'standardize', columns: 'auto' },
        ],
      },
      'plan',
    )
    expect(removeDrop(plain, 'plan', plan).steps).toEqual([
      { op: 'impute', columns: ['plan'], strategy: 'most_frequent' },
      { op: 'one_hot', columns: ['shop', 'plan'] },
      { op: 'standardize', columns: 'auto' },
    ])
    // 落とす型の列と, 列の情報が無いときは削除を外すだけ
    const bare = removeDrop(dropped, 'plan', column('text'))
    expect(bare.steps).toEqual([encoded.steps[0], ...dropped.steps.slice(2)])
    expect(removeDrop(dropped, 'plan').steps).toEqual(bare.steps)
  })

  test('戻す列は今の型から作り直し, 引数の違う手順や auto の手順には足さない', () => {
    const steps = [
      { op: 'drop_columns', columns: ['when', 'income', 'user', 'city'] },
      { op: 'datetime_parts', columns: ['date'], parts: ['weekday'], drop: false },
      { op: 'one_hot', columns: 'auto' },
      { op: 'standardize', columns: 'auto' },
    ]
    const base2 = { ...recipe, steps }
    // 日時の列は, 引数の違う日時の分解に足さず, 自分の手順を作る
    const when = { ...column('datetime'), dtype: 'datetime64[ns]' }
    expect(removeDrop(base2, 'when', when).steps.slice(1, 3)).toEqual([
      steps[1],
      { op: 'datetime_parts', columns: ['when'] },
    ])
    // 型から列を選ぶ (auto) ワンホットがあれば, 何も足さない
    const city = { ...column('categorical'), dtype: 'object' }
    expect(removeDrop(base2, 'city', city).steps.slice(1)).toEqual(steps.slice(1))
    // 偏った数値の列は対数を取り直す
    const income = { ...column('numeric'), dtype: 'float64', min: 1 }
    const skewed: Finding[] = [
      { severity: 'info', code: 'skewed', message: '', columns: ['income'] },
    ]
    expect(removeDrop(base2, 'income', income, skewed).steps[2]).toEqual({
      op: 'log',
      columns: ['income'],
    })
    expect(removeDrop(base2, 'income', income).steps.slice(1)).toEqual(steps.slice(1))
    // 文字列の ID の列は番号にする
    const user = { ...column('id'), dtype: 'object' }
    expect(removeDrop(base2, 'user', user).steps[2]).toEqual({
      op: 'label_encode',
      columns: ['user'],
    })
  })

  test('列の並びでない引数で使う手順があれば, その直後に削除を置き, 間の手順からも外す', () => {
    const filtered = {
      ...recipe,
      steps: [
        { op: 'filter_rows', column: 'plan', compare: '!=', value: 'x' },
        { op: 'one_hot', columns: ['plan', 'city'] },
        { op: 'drop_columns', columns: ['memo'] },
      ],
    }
    expect(addDrop(filtered, 'plan').steps).toEqual([
      filtered.steps[0],
      { op: 'drop_columns', columns: ['plan'] },
      { op: 'one_hot', columns: ['city'] },
      { op: 'drop_columns', columns: ['memo'] },
    ])
  })

  test('同じ値の行ごとに決まる列は, グループの列にして削除する選択肢を先に出す', () => {
    const profile = profileOf({ customer_id: column('categorical'), y: column('categorical') })
    const decisive = [{ column: 'customer_id', rule: '', message: '理由', kind: 'group' as const }]
    const [decision] = findDecisions({ ...base, profile, recipe, target: 'y', decisive })
    expect(decision!.choices.map((choice) => [choice.label, choice.primary])).toEqual([
      ['customer_id をグループの列にして削除する', true],
      ['customer_id を削除する', false],
    ])
    expect(decision!.choices[0]!.action).toMatchObject({
      recipe: {
        steps: [{ op: 'drop_columns', columns: ['customer_id'] }],
        split: { method: 'stratified_group', column: 'customer_id', valid: 0.2 },
      },
    })
    const timed = { ...recipe, split: { method: 'time', valid: 0.2 } }
    const [later] = findDecisions({ ...base, profile, recipe: timed, target: 'y', decisive })
    expect(later!.choices[0]!.action).toMatchObject({
      recipe: { split: { method: 'group_time', column: 'customer_id' } },
    })
  })

  test('時系列の自動の手順では, 戻した列を過去の値より前で埋め, 過去の値にも戻す', () => {
    const steps = [
      { op: 'impute', columns: ['sales', 'temp'], strategy: 'median', indicator: true },
      { op: 'log', columns: ['sales'] },
      { op: 'lag', columns: ['sales', 'temp'], lags: [1, 7], windows: [7] },
      { op: 'drop_missing' },
      { op: 'one_hot', columns: ['shop', 'city'] },
      { op: 'standardize', columns: 'auto' },
    ]
    const timed = { ...recipe, steps }
    // 数の列は, 欠損を埋める手順と過去の値に戻る
    const temp = { ...column('numeric'), dtype: 'float64', missing: 3 }
    const dropped = addDrop(timed, 'temp')
    expect(dropped.steps[3]).toEqual({ op: 'lag', columns: ['sales'], lags: [1, 7], windows: [7] })
    expect(removeDrop(dropped, 'temp', temp).steps).toEqual(steps)
    // 埋め方の違うカテゴリの列は, 列を指定しない欠損のある行の削除より前 (過去の値の前) に置く
    const city = { ...column('categorical'), dtype: 'object', missing: 2 }
    const restored = removeDrop(addDrop(timed, 'city'), 'city', city).steps
    expect(restored.map((step) => step.op)).toEqual([
      'impute',
      'log',
      'impute',
      'lag',
      'drop_missing',
      'one_hot',
      'standardize',
    ])
    expect(restored[2]).toEqual({ op: 'impute', columns: ['city'], strategy: 'most_frequent' })
    expect(restored[5]).toEqual({ op: 'one_hot', columns: ['shop', 'city'] })
  })

  test('過去の値の手順ごと消えた数の列を戻すと, 列の型から作る過去の値の手順を作り直す', () => {
    const profile = profileOf(
      {
        date: { ...column('datetime'), dtype: 'datetime64[ns]' },
        temp: { ...column('numeric'), dtype: 'float64' },
        y: { ...column('numeric'), dtype: 'float64' },
      },
      [],
      {
        overview: { roles: { time: 'date' } },
        timeseries: { columns: { y: { period: 7 } }, series_by: null, interval_seconds: 86400 },
      } as unknown as Partial<Profile>,
    )
    const timed = {
      ...recipe,
      target: 'y',
      task: 'regression',
      steps: [
        { op: 'lag', columns: ['temp'], lags: [1, 7], windows: [7] },
        { op: 'drop_missing' },
        { op: 'standardize', columns: 'auto' },
      ],
    }
    const lag = autoLag(profile, timed)
    expect(lag).toMatchObject({ op: 'lag', lags: [1, 7], windows: [7] })
    const dropped = addDrop(timed, 'temp')
    expect(dropped.steps.map((step) => step.op)).toEqual([
      'drop_columns',
      'drop_missing',
      'standardize',
    ])
    const restored = removeDrop(dropped, 'temp', profile.columns.temp, [], lag)
    expect(restored.steps).toEqual([{ ...lag, columns: ['temp'] }, ...timed.steps.slice(1)])
    // 時系列でなければ作り直さない
    const plain = profileOf({ temp: profile.columns.temp!, y: profile.columns.y! })
    expect(autoLag(plain, timed)).toBeNull()
  })

  test('auto の手順は引数まで同じときだけ拾うとみなす', () => {
    const steps = [
      { op: 'drop_columns', columns: ['plan'] },
      { op: 'impute', columns: 'auto', strategy: 'median' },
      { op: 'one_hot', columns: 'auto' },
    ]
    const plan = { ...column('categorical'), dtype: 'object', missing: 2 }
    expect(removeDrop({ ...recipe, steps }, 'plan', plan).steps).toEqual([
      { op: 'impute', columns: 'auto', strategy: 'median' },
      { op: 'impute', columns: ['plan'], strategy: 'most_frequent' },
      { op: 'one_hot', columns: 'auto' },
    ])
  })

  test('グループの列にする選択肢は, 決まった分割を上書きしない', () => {
    const profile = profileOf({ customer_id: column('categorical'), y: column('categorical') })
    const decisive = [
      { column: 'customer_id', rule: '', message: '理由。', kind: 'group' as const },
    ]
    const labels = (next: Recipe, problemGroup?: string | null) => {
      const [decision] = findDecisions({
        ...base,
        profile,
        recipe: next,
        target: 'y',
        decisive,
        problemGroup,
      })
      return { labels: decision!.choices.map((choice) => choice.label), decision: decision! }
    }
    const offered = ['customer_id をグループの列にして削除する', 'customer_id を削除する']
    // 既に別の列でグループに分けていれば出さず, 文で知らせる
    const other = labels({ ...recipe, split: { method: 'group', column: 'shop', valid: 0.2 } })
    expect(other.labels).toEqual(['customer_id を削除する'])
    expect(other.decision.choices[0]!.primary).toBe(true)
    expect(other.decision.message).toBe(
      '理由。分割は既に shop でグループに分けているので、グループの列は変えません。',
    )
    // 分けない分割には勧めない. 既にその列で分けていれば出さない
    expect(labels({ ...recipe, split: { method: 'none' } }).labels).toEqual([offered[1]])
    const same = { ...recipe, split: { method: 'group', column: 'customer_id' } }
    expect(labels(same).labels).toEqual([offered[1]])
    // group は group のまま列だけを替える
    const bare = labels({ ...recipe, split: { method: 'group' } })
    expect(bare.labels).toEqual(offered)
    expect(bare.decision.choices[0]!.action).toMatchObject({
      recipe: { split: { method: 'group', column: 'customer_id' } },
    })
    // 問題で決めたグループの列が別の列なら出さない. 決めていないか同じ列なら出す
    const decided = labels(recipe, 'shop')
    expect(decided.labels).toEqual([offered[1]])
    expect(decided.decision.message).toBe(
      '理由。問題で相手をまとめる列が shop に決まっているので、グループの列は変えません。',
    )
    expect(labels(recipe, null).labels).toEqual(offered)
    expect(labels(recipe, 'customer_id').labels).toEqual(offered)
  })

  test('選んであった目的変数の列が無くなっていたら, 外すかを聞く', () => {
    const profile = profileOf({ x: column('numeric') }, [], { target: null })
    const table = { ...base, profile, recipe }
    const [decision] = findDecisions({ ...table, target: 'label' })
    expect(decision!.title).toBe('目的変数の列「label」がありません')
    expect(decision!.choices.map((choice) => choice.action)).toEqual([
      { kind: 'source', target: null },
    ])
    // 列があるときと, 外した後は聞かない (外した後は, 今までどおり選ぶように聞く)
    expect(ids({ ...table, target: 'x' })).toEqual([])
    expect(ids({ ...table, target: null })).toEqual(['target'])
  })

  test('分け方を書いた列があれば, そのとおりに分けるかを聞き, 選ぶと列を入力から外す', () => {
    const splits: WrittenSplit[] = [
      {
        column: 'part',
        counts: { train: 1200, test: 300 },
        split: { method: 'given', column: 'part', from_train: { method: 'random', valid: 0.2 } },
      },
      {
        column: 'fold',
        counts: { train: 1000, valid: 200, test: 300 },
        split: { method: 'given', column: 'fold' },
      },
    ]
    const profile = profileOf({ x: column('numeric') }, [], { splits })
    const table = { ...base, profile, recipe, target: 'x' }
    const [decision] = findDecisions(table)
    expect(decision!.id).toBe('split:given')
    expect(decision!.message).toContain(
      '列「part」 (学習用 1,200 件、テスト用 300 件) と列「fold」 (学習用 1,000 件、検証用 200 件、テスト用 300 件) に',
    )
    expect(decision!.message).toContain('検証用が無いので、学習用の一部を検証用にします。')
    expect(decision!.choices.map((choice) => choice.label)).toEqual([
      'part のとおりに分ける',
      'fold のとおりに分ける',
      'このまま',
    ])
    const { action } = decision!.choices[0]!
    if (action.kind !== 'recipe') throw new Error('レシピを変える選択肢ではありません')
    expect(action.recipe.split).toEqual({
      method: 'given',
      valid: 0.2,
      column: 'part',
      from_train: { method: 'random', valid: 0.2 },
    })
    expect(action.recipe.steps).toEqual([{ op: 'drop_columns', columns: ['part'] }])
    expect(ids({ ...table, recipe: action.recipe })).toEqual([])

    // 画像や点群では, 列は入力に入らないので, 列を削除する手順は足さない
    const cloud = withGivenSplit(
      { ...recipe, split: { method: 'time', time: 'day', from_train: { valid: 0.1 } } },
      'audio',
      splits[1]!,
    )
    expect(cloud).toEqual({ ...recipe, split: { method: 'given', column: 'fold' } })
    // 分け方の決まったタスクと, 式で組み立てる問題では聞かない. 時系列でも, 時刻の順を勧めない
    expect(ids({ ...table, recipe: { ...recipe, task: 'anomaly' } })).not.toContain('split:given')
    expect(ids({ ...table, formula: true })).not.toContain('split:given')
    expect(ids({ ...table, kind: 'timeseries', recipe: action.recipe })).not.toContain('split:time')
    // 目的変数の列は, 分け方の列の候補にしない
    expect(
      ids({ ...table, profile: { ...profile, splits: [splits[0]!] }, target: 'part' }),
    ).not.toContain('split:given')
  })

  test('時系列の分割, 偏ったクラスの分割, 時刻の欠損と過去の値の列', () => {
    const findings: Finding[] = [
      { severity: 'info', code: 'irregular_interval', message: '', columns: ['date'] },
    ]
    const profile = profileOf({ sales: column('numeric') }, findings)
    const lagged = { ...recipe, steps: [{ op: 'lag', columns: ['sales'] }] }
    const found = findDecisions({
      ...base,
      kind: 'timeseries',
      profile,
      recipe: lagged,
      target: 'sales',
    })
    expect(found.map((item) => item.id)).toEqual(['split:time', 'gaps'])
    expect(found[0]!.choices[0]!.action).toMatchObject({
      recipe: { split: { method: 'time', valid: 0.2 } },
    })
    expect(found[1]!.choices.map((choice) => choice.label)).toEqual([
      'このまま (行でずらす)',
      '過去の値の列を外す',
    ])
    expect(found[1]!.choices[1]!.action).toMatchObject({ recipe: { steps: [] } })

    // グループと時刻の組も時刻の順に分けるので, 時刻の順を勧めない
    const groupTime = {
      ...lagged,
      split: { ...lagged.split, method: 'group_time', column: 'store' },
    }
    expect(
      findDecisions({
        ...base,
        kind: 'timeseries',
        profile,
        recipe: groupTime,
        target: 'sales',
      }).map((item) => item.id),
    ).not.toContain('split:time')

    // 時刻の列と間隔が分かれば日付でずらせる. ずらした後は聞かない
    const daily = profileOf({ sales: column('numeric') }, findings, {
      overview: { roles: { time: 'date' } },
      timeseries: { interval_seconds: 86400 },
    } as unknown as Partial<Profile>)
    const timed = { ...base, kind: 'timeseries', profile: daily, target: 'sales' }
    const gaps = findDecisions({ ...timed, recipe: lagged }).find((item) => item.id === 'gaps')!
    const byDate = gaps.choices.find((choice) => choice.label.startsWith('日付'))!
    expect(byDate.label).toBe('日付でずらす (1 つ = 1 日)')
    expect(byDate.action).toMatchObject({
      recipe: { steps: [{ op: 'lag', columns: ['sales'], time: 'date', freq: '1D' }] },
    })
    const after = (byDate.action as { recipe: Recipe }).recipe
    expect(ids({ ...timed, recipe: after })).not.toContain('gaps')
    expect(toFreq(3600)).toBe('1h')
    expect(toFreq(1800)).toBe('30min')
    expect(toFreq(604800)).toBe('7D')
    expect(toFreq(15)).toBe('15s')
    expect(toFreq(0.5)).toBe('500ms')
    expect(toFreq(0.0004)).toBe('400us')
    // 月ごと (31 日) は日付でずらせない
    const monthly = profileOf({ sales: column('numeric') }, findings, {
      overview: { roles: { time: 'date' } },
      timeseries: { interval_seconds: 31 * 86400 },
    } as unknown as Partial<Profile>)
    const month = findDecisions({ ...timed, profile: monthly, recipe: lagged }).find(
      (item) => item.id === 'gaps',
    )!
    expect(month.choices.some((choice) => choice.label.startsWith('日付'))).toBe(false)

    const imbalance = profileOf({}, [
      { severity: 'warning', code: 'class_imbalance', message: '', columns: ['y'] },
    ])
    expect(ids({ ...base, profile: imbalance, recipe, target: 'y' })).toEqual(['split:stratified'])
  })

  test('文は 1 件ごとの前処理が無ければ作り, 区切り方が勧めと違えば聞く', () => {
    const tokenizers = {
      candidates: [],
      recommended: { op: 'vocabulary', unit: 'subword', length: 16, max_tokens: 500 },
      reason: '部分語が短い',
      notes: [],
    }
    const profile = profileOf({}, [], { items: { kind: 'text', count: 9, tokenizers } })
    const text = { ...base, kind: 'text', profile, target: 'label' }
    const [items] = findDecisions({ ...text, recipe })
    expect(items!.id).toBe('items')
    // 作る手順は勧めた区切り方
    expect(autoItemSteps('text', profile)).toEqual([tokenizers.recommended])

    const byChar = { ...recipe, item_steps: [{ op: 'vocabulary', unit: 'char', length: 64 }] }
    const [unit] = findDecisions({ ...text, recipe: byChar })
    expect(unit!.id).toBe('tokenizer:char->subword')
    expect(unit!.choices[0]!.action).toMatchObject({
      recipe: { item_steps: [{ op: 'vocabulary', unit: 'subword', length: 16, max_tokens: 500 }] },
    })
    const same = { ...recipe, item_steps: [tokenizers.recommended] }
    expect(ids({ ...text, recipe: same })).toEqual([])
  })

  test('組にも見える画像のフォルダは, 似ているときだけ, クラスか組かを先に聞く', () => {
    const finding = (severity: 'warning' | 'info'): Finding => ({
      severity,
      code: 'pairable_files',
      message: 'クラスとして読みました。',
      columns: ['label'],
    })
    const items = { kind: 'image', count: 9 }
    const image = { ...base, kind: 'image', target: 'label', options: { digest: false } }
    const ready = { ...recipe, item_steps: [{ op: 'normalize' }] }
    const [decision] = findDecisions({
      ...image,
      recipe: ready,
      profile: profileOf({}, [finding('warning')], { items }),
    })
    expect(decision!.id).toBe('folders')
    expect(decision!.message).toBe('クラスとして読みました。')
    expect(decision!.choices.map((choice) => choice.action)).toEqual([
      { kind: 'source', options: { digest: false, folders: 'pair' } },
      { kind: 'source', options: { digest: false, folders: 'class' } },
    ])
    const plain = profileOf({}, [finding('info')], { items })
    expect(ids({ ...image, recipe: ready, profile: plain })).toEqual([])
  })

  test('組に種類の違うファイルも足せるときは, 組として読んだときだけ, まとめて読み直すかを聞く', () => {
    const finding = (severity: 'warning' | 'info'): Finding => ({
      severity,
      code: 'unread_partners',
      message: '点群も 9 件分ありますが、読んでいません。',
      columns: [],
    })
    const items = { kind: 'image', count: 9 }
    const options = { folders: 'pair', digest: false }
    const image = { ...base, kind: 'image', target: null, options }
    const ready = { ...recipe, item_steps: [{ op: 'normalize' }] }
    const [decision] = findDecisions({
      ...image,
      recipe: ready,
      profile: profileOf({}, [finding('warning')], { items }),
    })
    expect(decision!.id).toBe('folders:all')
    expect(decision!.message).toBe('点群も 9 件分ありますが、読んでいません。')
    expect(decision!.choices.map((choice) => choice.action)).toEqual([
      { kind: 'source', options: { folders: 'pair_all', digest: false } },
      { kind: 'dismiss' },
    ])
    const plain = profileOf({}, [finding('info')], { items })
    expect(ids({ ...image, recipe: ready, profile: plain })).not.toContain('folders:all')
  })

  test('組の配列は, 種類と件が件の多さだけで決まったときだけ, 入れ替えて読み直すかを先に聞く', () => {
    const finding = (severity: 'warning' | 'info'): Finding => ({
      severity,
      code: 'array_kinds_swapped',
      message: 'alpha、bravo は、配列の種類の名前ですか。',
      columns: [],
    })
    const profile = (severity: 'warning' | 'info', swap: Record<string, string> | null) =>
      profileOf({}, [finding(severity)], {
        summary: {
          kind: 'array',
          rows: 4,
          roles: {},
          has_items: true,
          array_kinds: { names: ['alpha', 'bravo'], swap },
        },
      })
    const runs = {
      ...base,
      kind: 'array',
      target: 'target',
      recipe: { ...recipe, item_steps: [{ op: 'standardize_array' }] },
      options: { folders: 'pair', target: 'bravo', follow_links: true },
    }
    const [decision] = findDecisions({
      ...runs,
      profile: profile('warning', { folders: 'pair_file' }),
    })
    expect(decision!.message).toBe('alpha、bravo は、配列の種類の名前ですか。')
    expect(decision!.choices.map((choice) => choice.action)).toEqual([
      { kind: 'source', options: { folders: 'pair_file', follow_links: true } },
      { kind: 'dismiss' },
    ])
    const [named] = findDecisions({ ...runs, profile: profile('warning', { input: 'push' }) })
    expect(named!.choices[0]!.action).toEqual({
      kind: 'source',
      options: { folders: 'pair', input: 'push', follow_links: true },
    })
    expect(ids({ ...runs, profile: profile('info', { folders: 'pair_file' }) })).toEqual([])
    expect(
      ids({
        ...runs,
        profile: profile('warning', { folders: 'pair_file' }),
        decided: new Set([decision!.id]),
      }),
    ).toEqual([])
  })

  test('組の画像は, 大きさがそろっていれば何も聞かず, そろっていなければ正規化の無い手順を作る', () => {
    const items = { kind: 'image', count: 9, sizes: [{ width: 32, height: 32, count: 9 }] }
    const pairs = {
      ...base,
      kind: 'image',
      target: null,
      recipe: { ...recipe, task: 'none', materials: [{ name: 'sharp', kind: 'image' }] },
    }
    const columns = { width: column('numeric') }
    expect(ids({ ...pairs, profile: profileOf(columns, [], { items }) })).toEqual([])
    const uneven = {
      items: { ...items, sizes: [...items.sizes, { width: 48, height: 32, count: 1 }] },
    }
    const [decision] = findDecisions({ ...pairs, profile: profileOf(columns, [], uneven) })
    expect(decision!.choices[0]!.action).toMatchObject({
      recipe: { item_steps: [{ op: 'resize', width: 32, height: 32 }] },
    })
  })

  test('写真と音の組は, 目的変数が無ければ何も聞かず, あれば写真の正規化も勧める', () => {
    const items = { kind: 'image', count: 9, sizes: [{ width: 32, height: 32, count: 9 }] }
    const mixed = { ...recipe, task: 'none', materials: [{ name: 'sound', kind: 'audio' }] }
    const profile = profileOf({ width: column('numeric') }, [], { items })
    const pairs = { ...base, kind: 'image', target: null, recipe: mixed, profile }
    expect(ids(pairs)).toEqual([])
    const labelled = { ...pairs, target: 'label', recipe: { ...mixed, target: 'label' } }
    const [decision] = findDecisions(labelled)
    expect(decision!.id).toBe('items')
    const { action } = decision!.choices[0]!
    expect(JSON.stringify(action)).toContain('"op":"normalize"')
  })

  test('写真と点群の組は, 写真と音の組と同じように聞き, 点の数の違う点群は何も聞かない', () => {
    const size = { width: 32, height: 32, count: 9 }
    const items = { kind: 'image', count: 9, sizes: [size] }
    const asked = (kind: string, item_steps: RecipeStep[], more: (typeof size)[] = []) => {
      const sizes = { ...items, sizes: [size, ...more] }
      const uneven = { code: 'paired_shapes', columns: ['side'] } as unknown as Finding
      const materials = [{ name: 'side', kind, column: 'side', item_steps }]
      return ids({
        ...base,
        kind: 'image',
        target: null,
        recipe: { ...recipe, task: 'none', materials },
        profile: profileOf({ width: column('numeric') }, [uneven], { items: sizes }),
      })
    }
    const cloud = [{ op: 'sample_points', points: 64 }]
    expect(asked('pointcloud', cloud)).toEqual([])
    expect(asked('audio', [{ op: 'fix_length', seconds: 1 }])).toEqual([])
    // 写真の大きさが違えば, どちらの組でも写真をそろえる手順だけを聞く
    const wide = { ...size, width: 48 }
    expect(asked('pointcloud', cloud, [wide])).toEqual(['items'])
    expect(asked('audio', [{ op: 'fix_length', seconds: 1 }], [wide])).toEqual(['items'])
  })

  test('点群と点ごとの値の組は, 点の数がそろっていれば何も聞かず, 違えばそろえる手順だけを聞く', () => {
    const items = { kind: 'pointcloud', count: 9 }
    const valued = {
      ...recipe,
      task: 'none',
      materials: [{ name: 'pressure', kind: 'array', column: 'pressure', align: true }],
    }
    const columns = { points: { ...column('numeric'), median: 300 } }
    const cloud = { ...base, kind: 'pointcloud', target: null, recipe: valued }
    expect(ids({ ...cloud, profile: profileOf(columns, [], { items }) })).toEqual([])
    const mixed = { code: 'mixed_points', columns: ['points'] } as unknown as Finding
    const uneven = profileOf(columns, [mixed], { items })
    expect(ids({ ...cloud, profile: uneven })).toEqual(['items'])
    // 値を入力データから外すと, 今までどおり目的変数を聞く
    expect(ids({ ...cloud, recipe, profile: uneven })).toEqual(['target', 'items'])
  })

  test('音声は 1 件ごとの前処理が無ければ, 読めない件を除いて形をそろえる手順を作る', () => {
    const items = {
      kind: 'audio',
      count: 9,
      unreadable: 1,
      sample_rates: { '16000': 6, '44100': 2 },
      channels: { '1': 8 },
      duration: { min: 0.5, median: 1, max: 2, total: 9 },
    }
    const profile = profileOf({ error: column('text') }, [], { items })
    const audio = { ...base, kind: 'audio', profile, target: 'label' }
    const [card] = findDecisions({ ...audio, recipe })
    expect(card!.id).toBe('items')
    expect(card!.choices[0]!.action).toMatchObject({
      recipe: {
        steps: [{ op: 'filter_rows', column: 'error', compare: 'isna' }],
        item_steps: [
          { op: 'resample', rate: 16000 },
          { op: 'mix_channels', channels: 1 },
          { op: 'fix_length', seconds: 1 },
        ],
      },
    })
    const made = { ...recipe, item_steps: [{ op: 'fix_length', seconds: 1 }] }
    expect(ids({ ...audio, recipe: made })).toEqual([])
  })

  test('Excel に他のシートがあれば, シートを選ぶかを聞く', () => {
    const profile = profileOf({ a: column('numeric') }, [], {
      overview: { roles: {}, sheets: ['表紙', '売上'], sheet: '表紙' },
    } as unknown as Partial<Profile>)
    const [decision] = findDecisions({ ...base, loader: 'excel', profile, recipe, target: 'a' })
    expect(decision!.choices.map((choice) => choice.label)).toEqual(['表紙 (このまま)', '売上'])
    expect(decision!.choices[1]!.action).toEqual({ kind: 'source', options: { sheet: '売上' } })
    // シートを選んだ後 (最初のシートを番号で選んだ場合も) は聞かない
    for (const sheet of ['売上', 0]) {
      expect(
        ids({ ...base, loader: 'excel', options: { sheet }, profile, recipe, target: 'a' }),
      ).toEqual([])
    }
    // 8 枚以上は 6 枚まで出し, 残りは読み込みの設定で選ぶことを書く
    const names = ['0', '1', '2', '3', '4', '5', '6', '7']
    const many = profileOf({ a: column('numeric') }, [], {
      overview: { roles: {}, sheets: names, sheet: '0' },
    } as unknown as Partial<Profile>)
    const [wide] = findDecisions({ ...base, loader: 'excel', profile: many, recipe, target: 'a' })
    expect(wide!.choices).toHaveLength(7)
    expect(wide!.message).toContain('読み込みの設定')
    expect(wide!.choices[1]!.action).toEqual({ kind: 'source', options: { sheet: '1' } })
  })
})

test('backend に送る件は, 100 件, 目印 200 字, 題 500 字に切り詰める', () => {
  const many = Array.from(
    { length: 120 },
    (_, index) => ({ id: `sheet:${'x'.repeat(300)}${index}`, title: 'あ'.repeat(600) }) as Decision,
  )
  const records = undecidedRecords(many)
  expect(records).toHaveLength(100)
  expect(records[0]!.id).toHaveLength(200)
  expect(records[0]!.title).toHaveLength(500)
  expect(Object.keys(records[0]!)).toEqual(['id', 'title'])
})

describe('adviseNotes', () => {
  /**
   * ML-EDA の数値でない列の注意. ML-EDA の src/ml_eda/pipeline.py の prepare が, 学習に使う列が
   * 数値でないときに notes に足す文 (「列 <列> は数値ではありません (<型>)。学習の前に…」)
   */
  const eda = (name: string) =>
    `列 ${name} は数値ではありません (str)。学習の前に「ワンホットエンコード」か「ラベルエンコード」か「日時の分解」のどれかを足してください。`
  const columns = {
    title: column('text'),
    plan: column('categorical'),
    day: column('datetime'),
    code: column('id'),
  }

  test('決めてほしいことで聞いている文の列には, 別の手順を勧めず, 決めてほしいことへ寄せる', () => {
    const decisions = findDecisions({ profile: profileOf(columns), recipe, target: 'y', ...base })
    expect(adviseNotes([eda('title')], columns, decisions)).toEqual([
      '列 title は文です。どう使うかは、「決めてほしいこと」で決めてください。',
    ])
  })

  test('削除すると決めた文の列には, 列の削除だけを勧める (日時の分解を勧めない)', () => {
    expect(adviseNotes([eda('title')], columns, [])).toEqual([
      '列 title は文なので、このままでは学習に使えません。「列の削除」の手順を足して、削除してください。',
    ])
  })

  test('カテゴリの列にはエンコードだけを, 日時の列には日時の分解だけを勧める', () => {
    expect(adviseNotes([eda('plan'), eda('day')], columns, [])).toEqual([
      '列 plan は数値ではありません。「ワンホットエンコード」か「ラベルエンコード」の手順を足してください。',
      '列 day は日時です。「日時の分解」の手順を足してください。',
    ])
  })

  test('種類から手順が決まらない列, 分析に無い列, 別の注意は元の文のまま', () => {
    const notes = [
      eda('code'),
      eda('made'),
      '列 plan に欠損が残っています (「欠損の補完」で埋める)。',
    ]
    expect(adviseNotes(notes, columns, [])).toEqual(notes)
  })
})

test('レシピが正解の列の並びを持てば (ロボットの実演), 目的変数を聞かない', () => {
  const profile = profileOf({ action_dx: column('numeric'), action_dy: column('numeric') })
  const robot = { ...recipe, task: 'regression', targets: ['action_dx', 'action_dy'] }
  expect(ids({ ...base, profile, recipe: robot, target: null })).toEqual([])
})

describe('数値の配列の決めてほしいこと', () => {
  /** 件ごとの列にグループの列を持つ配列のデータの分析の結果 */
  const arrays = (groups: string[]) =>
    profileOf({}, [], {
      items: { kind: 'array', count: 200, groups },
    } as unknown as Partial<Profile>)
  const arrayRecipe: Recipe = {
    ...recipe,
    task: 'regression',
    target: 'target',
    item_steps: [{ op: 'standardize_array' }],
  }
  const arrayBase = { ...base, kind: 'array', loader: 'array_file', target: 'target' }

  test('グループの列があり無作為に分けていれば, グループごとに分けるかを聞く', () => {
    const [decision] = findDecisions({
      ...arrayBase,
      profile: arrays(['run']),
      recipe: arrayRecipe,
    })
    expect(decision!.id).toBe('split:array_group')
    expect(decision!.title).toBe('同じ計算や同じ対象から取った件はありますか')
    expect(decision!.choices[0]).toMatchObject({
      label: 'run でグループごとに分ける',
      primary: true,
      action: {
        kind: 'recipe',
        recipe: { split: { method: 'group', column: 'run', valid: 0.2 } },
      },
    })
    // 同じ計算の件が無いと答えれば, 無作為のまま
    expect(decision!.choices.at(-1)).toMatchObject({ action: { kind: 'dismiss' } })
  })

  test('グループごとに分けた後と, グループの列が無いときは聞かない', () => {
    const grouped = { ...arrayRecipe, split: { method: 'group', column: 'run' } }
    expect(ids({ ...arrayBase, profile: arrays(['run']), recipe: grouped })).not.toContain(
      'split:array_group',
    )
    expect(ids({ ...arrayBase, profile: arrays([]), recipe: arrayRecipe })).toEqual([])
    // 他の種類の分析には使わない
    expect(
      ids({ ...base, profile: arrays(['run']), recipe: arrayRecipe, target: 'target' }),
    ).not.toContain('split:array_group')
  })

  test('配列は 1 件ごとの前処理が無ければ, 分析が勧める手順から作ることを聞く', () => {
    const profile = profileOf({}, [], {
      items: {
        kind: 'array',
        count: 200,
        recommended: {
          task: 'regression',
          target: 'target',
          item_steps: [{ op: 'standardize_array' }],
          target_steps: [{ op: 'align_array' }],
        },
      },
    } as unknown as Partial<Profile>)
    const found = findDecisions({
      ...arrayBase,
      profile,
      recipe: { ...arrayRecipe, item_steps: [] },
    })
    expect(found.map((item) => item.id)).toEqual(['items'])
    expect(found[0]!.choices[0]!.action).toMatchObject({
      kind: 'recipe',
      recipe: { item_steps: [{ op: 'standardize_array' }] },
    })
    expect(autoItemSteps('array', profile)).toEqual([{ op: 'standardize_array' }])
    expect(autoItemSteps('array', profileOf({}))).toEqual([])
  })

  test('正解の配列が無い配列のデータは, 目的の列も手順も聞かない', () => {
    // 分析が前処理を勧めなければ, 手順の案内も出さない
    const profile = profileOf({ mean: column('numeric'), max: column('numeric') }, [], {
      items: { kind: 'array', count: 200, groups: [], recommended: null },
    } as unknown as Partial<Profile>)
    expect(
      ids({
        ...arrayBase,
        target: null,
        profile,
        recipe: { ...arrayRecipe, target: null, item_steps: [] },
      }),
    ).toEqual([])
  })
})

describe('式で組み立てる問題では, 式で使う値, 列, 行の分け方を変える選択を勧めない', () => {
  const formula = { noTarget: true, formula: true, target: null }
  const whole: Recipe = { ...recipe, task: 'none', split: { method: 'none' } }

  test('目的変数と, 文の列の読み方を聞かない', () => {
    const profile = profileOf({ memo: column('text'), sales: column('numeric') })
    const given = { ...base, profile, recipe: whole, target: null }
    expect(ids(given)).toEqual(['target', 'text_column:memo'])
    expect(ids({ ...given, ...formula })).toEqual([])
  })

  test('全ての行で答えを決めるときは, 時刻の順やグループで分けることを勧めない', () => {
    const times = { ...base, kind: 'timeseries', profile: profileOf({}), recipe: whole }
    expect(ids({ ...times, target: 'sales' })).toEqual(['split:time'])
    expect(ids({ ...times, ...formula })).toEqual([])
    // モデルで学習する式の問題は, 学習用と検証用に分けるので, 今までどおり勧める
    const split = { method: 'random', valid: 0.2 }
    expect(ids({ ...times, ...formula, recipe: { ...whole, split } })).toEqual(['split:time'])

    const grouped = profileOf({}, [], {
      items: { kind: 'array', count: 200, groups: ['case'], recommended: null },
    } as unknown as Partial<Profile>)
    const arrays = { ...base, kind: 'array', loader: 'array_file', profile: grouped, recipe: whole }
    expect(ids({ ...arrays, target: null })).toEqual(['split:array_group'])
    expect(ids({ ...arrays, ...formula })).toEqual([])
  })

  test('標準化や正規化の手順は勧めず, 文を番号の並びにする手順だけを勧める', () => {
    const profile = profileOf({}, [], {
      items: {
        kind: 'array',
        count: 200,
        groups: [],
        recommended: { item_steps: [{ op: 'standardize_array' }] },
      },
    } as unknown as Partial<Profile>)
    for (const kind of ['array', 'image', 'audio', 'pointcloud']) {
      const given = { ...base, kind, loader: 'folder', profile, recipe: whole, target: null }
      expect(ids(given)).toContain('items')
      expect(ids({ ...given, ...formula })).toEqual([])
    }
    const text = { ...base, kind: 'text', loader: 'folder', profile: profileOf({}), recipe: whole }
    expect(ids({ ...text, ...formula })).toEqual(['items'])
  })
})
