import type { ColumnInfo, Finding, Profile, RecipeStep } from '../api/types'

/** 今の手順を全て通した後の様子 (前と後の様子の API の全ての手順の後の結果から作る) */
export interface AfterSteps {
  /** 全ての手順の後の列 */
  columns: string[]
  /** 学習に使う列のうち, 欠損の残る数値の列 */
  missing: string[]
}

/**
 * 気付きから作る手順の候補. タスクが異常の検知なら, 目的の列の欠けた行を落とす手順を作らない
 * (正解の欠けた行を正常と見なして残すため. タスクを変えた直後の前の分析の気付きにも効かせる)
 *
 * 今の手順を通した後の様子 (after) があれば, その列に対して決める. 前の手順で消した列への手順は作らず,
 * 欠損の手順は分析の気付き (欠損の多い列) ではなく, 学習に使う列に残る欠損から作る
 * (欠損が少なくても学習の loss が nan になるため)
 */
export function suggestSteps(
  findings: Finding[],
  target: string | null,
  columns: Record<string, ColumnInfo>,
  roles: Record<string, string> = {},
  task: string | null = null,
  after: AfterSteps | null = null,
): RecipeStep[] {
  const drop = new Set<string>()
  const steps: RecipeStep[] = []
  const present = after ? new Set(after.columns) : null
  // 役割のある列 (文, 長さ, 時刻など) は落とさず符号化もしない
  const reserved = new Set(Object.values(roles))
  for (const item of findings) {
    const [column] = item.columns
    // 目的の列には, 欠損の行を落とすことと表記をそろえること以外の手順を作らない
    if (column === target && !['target_missing', 'mixed_forms'].includes(item.code)) continue
    if (!column) {
      if (item.code === 'duplicate_rows') steps.push({ op: 'drop_duplicates' })
      continue
    }
    // 前の手順で消した列 (や名前の変わった列) には手順を作らない
    if (present && !present.has(column)) continue
    if (
      reserved.has(column) &&
      ['id_like', 'constant', 'target_leak', 'high_cardinality'].includes(item.code)
    ) {
      continue
    }
    if (['id_like', 'constant', 'target_leak'].includes(item.code) && column !== target) {
      drop.add(column)
    } else if (item.code === 'high_missing') {
      // 手順の後の様子があれば, 残る欠損から作る (下)
      if (after) continue
      // 数値は中央値, それ以外は最も多い値で埋める
      const numeric = columns[column]?.type === 'numeric'
      steps.push({
        op: 'impute',
        columns: [column],
        strategy: numeric ? 'median' : 'most_frequent',
        indicator: true,
      })
    } else if (item.code === 'skewed') {
      steps.push({ op: 'log', columns: [column] })
    } else if (item.code === 'outliers') {
      steps.push({ op: 'clip', columns: [column] })
    } else if (item.code === 'high_cardinality') {
      steps.push({ op: 'label_encode', columns: [column] })
    } else if (item.code === 'target_missing') {
      if (task === 'anomaly') continue
      steps.push({ op: 'drop_missing', columns: [column] })
    } else if (item.code === 'mixed_forms') {
      // 大文字と小文字だけが違う組があれば小文字にもそろえる
      steps.push(
        item.message.includes('lowercase: true')
          ? { op: 'normalize_text', columns: [column], lowercase: true }
          : { op: 'normalize_text', columns: [column] },
      )
    } else if (item.code === 'duplicate_items') {
      steps.push({ op: 'drop_duplicates', columns: [column] })
    } else if (item.code === 'empty_items') {
      steps.push({ op: 'filter_rows', column: roles.length ?? 'length', compare: '>', value: 0 })
    }
  }
  // 学習に使う列に残る欠損. 元のデータにある列は中央値で埋める (列ごとに. 押すたびに同じ手順が
  // 増えないように見分けるため). 手順で足した列 (過去の値など) の欠損は, ずらして過去が足りない
  // 始めの行なので, 埋めずにその行を削除する (作り物の値で学習しないため. 列の型から作る手順と同じ)
  const shifted: string[] = []
  for (const name of after?.missing ?? []) {
    if (drop.has(name)) continue
    if (columns[name]) {
      steps.push({ op: 'impute', columns: [name], strategy: 'median', indicator: true })
    } else {
      shifted.push(name)
    }
  }
  if (shifted.length > 0) steps.push({ op: 'drop_missing', columns: shifted })
  if (drop.size > 0) steps.unshift({ op: 'drop_columns', columns: [...drop] })
  return steps
}

/**
 * 列の型から, 学習できる形 (全て数値, 欠損なし) にする手順の並びを作る
 *
 * 文, ID, 定数, 目的の列の漏れと処置の後に決まる列は落とし, 日時は分解し,
 * カテゴリはワンホット (値が多い場合は番号付け), 欠損は埋め, 偏った数値は対数を取り, 最後に標準化する.
 * 目的の列の欠けた行は落とす (タスクが異常の検知なら正常と見なして残すので落とさない)
 */
export function autoRecipe(
  columns: Record<string, ColumnInfo>,
  target: string | null,
  findings: Finding[],
  roles: Record<string, string>,
  period: number | null = null,
  seriesBy: string | null = null,
  interval: number | null = null,
  task: string | null = null,
): RecipeStep[] {
  const drop: string[] = []
  const oneHot: string[] = []
  const encode: string[] = []
  const dates: string[] = []
  const numericMissing: string[] = []
  const categoryMissing: string[] = []
  const skewed = new Set(
    findings.filter((item) => item.code === 'skewed').flatMap((item) => item.columns),
  )
  const leaks = new Set(
    findings
      .filter((item) => item.code === 'target_leak' || item.code === 'post_treatment')
      .flatMap((item) => item.columns),
  )
  // ずらす数値の列 (目的の列も. 欠損の目印や日時の部分の列は含めない)
  const numeric: string[] = []
  if (target && columns[target]?.type === 'numeric') numeric.push(target)
  for (const [name, info] of Object.entries(columns)) {
    // 文として読んだ列 (役割 text) は文のモデルが読むので落とさない
    if (name === target || name === roles.time || name === roles.text) continue
    // 系列を分ける列は, 落とさず埋めず, ずらした後に符号化する (文字の場合.
    // 商品ごとのように系列が多ければ, 列が増えすぎないように番号付け)
    if (name === seriesBy) {
      if (!/int|float|bool/.test(info.dtype)) (info.unique > 20 ? encode : oneHot).push(name)
      continue
    }
    if (['text', 'id', 'constant', 'empty', 'other'].includes(info.type) || leaks.has(name)) {
      drop.push(name)
      continue
    }
    if (info.type === 'datetime') {
      dates.push(name)
      continue
    }
    const stringLike = !/int|float|bool/.test(info.dtype)
    if ((info.type === 'categorical' || info.type === 'boolean') && stringLike) {
      if (info.missing) categoryMissing.push(name)
      if (info.unique > 20) encode.push(name)
      else oneHot.push(name)
      continue
    }
    if (info.missing) numericMissing.push(name)
    if (info.type === 'numeric') numeric.push(name)
  }
  const steps: RecipeStep[] = []
  // 表記のゆれをそろえてから重複した行を落とす (系列や符号化の前に)
  for (const item of findings.filter((entry) => entry.code === 'mixed_forms')) {
    steps.push(
      item.message.includes('lowercase: true')
        ? { op: 'normalize_text', columns: item.columns, lowercase: true }
        : { op: 'normalize_text', columns: item.columns },
    )
  }
  if (findings.some((item) => item.code === 'duplicate_rows')) steps.push({ op: 'drop_duplicates' })
  if (drop.length) steps.push({ op: 'drop_columns', columns: drop })
  // 異常の検知は正解の欠けた行を正常と見なして残すので落とさない
  if (target && columns[target]?.missing && task !== 'anomaly') {
    steps.push({ op: 'drop_missing', columns: [target] })
  }
  if (dates.length) steps.push({ op: 'datetime_parts', columns: dates })
  if (numericMissing.length)
    steps.push({ op: 'impute', columns: numericMissing, strategy: 'median', indicator: true })
  if (categoryMissing.length)
    steps.push({ op: 'impute', columns: categoryMissing, strategy: 'most_frequent' })
  const logs = [...skewed].filter(
    (name) =>
      name !== target &&
      typeof columns[name]?.min === 'number' &&
      (columns[name]!.min as number) >= 0,
  )
  if (logs.length) steps.push({ op: 'log', columns: logs })
  // 時系列は, 数値の列 (目的の列も) の 1 つ前と 1 周期前の値, 1 周期の移動平均を足し,
  // 過去が足りない始めの行を落とす. 店ごとのような複数の系列は系列ごとにずらす
  // (系列を分ける列を符号化する前に)
  if (roles.time) {
    const lag: RecipeStep = {
      op: 'lag',
      columns: numeric.length ? numeric : 'auto',
      lags: period && period > 1 ? [1, period] : [1],
    }
    if (period && period > 1) lag.windows = [period]
    if (seriesBy) lag.by = [seriesBy]
    steps.push(lag)
    steps.push({ op: 'drop_missing' })
    // 曜日と月 (1 日より細かい間隔なら時と曜日). 時刻の列は分割に使うので残す
    steps.push({
      op: 'datetime_parts',
      columns: [roles.time],
      parts: interval !== null && interval < 86400 ? ['hour', 'weekday'] : ['weekday', 'month'],
      drop: false,
    })
  }
  if (encode.length) steps.push({ op: 'label_encode', columns: encode })
  if (oneHot.length) steps.push({ op: 'one_hot', columns: oneHot })
  steps.push({ op: 'standardize', columns: 'auto' })
  return steps
}

/** 1 件ずつの中身を持ち, 中身の手順を組み立てる種類 */
export const ITEM_KINDS = ['image', 'text', 'pointcloud', 'audio', 'array']

/**
 * 分析から, 画像, 文, 点群, 音声, 数値の配列を学習用の配列にする中身の手順を作る
 *
 * 画像は最も多い大きさにそろえ (色の形式が混ざれば RGB に), 正規化する.
 * 文は分析が比べて勧めた区切り方 (無ければ語の数の多めの値を長さ) の語彙で番号にする. 点群は点の数の中央値
 * (1024 まで) にそろえて正規化する. 音声は最も多い標本化の周波数とチャンネルの数, 長さの中央値 (0.01 秒に
 * 丸め, 30 秒まで) にそろえる. 数値の配列は分析が勧める手順 (入力をチャンネルごとに標準化する) を使う
 */
export function autoItemSteps(kind: string, profile: Profile): RecipeStep[] {
  if (kind === 'image') {
    const size = profile.items?.sizes?.[0]
    const steps: RecipeStep[] = []
    if (size) {
      // 写真のような大きな画像は, 長い辺を 224 までに縮める (配列が大きくなりすぎない)
      const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(size.width, size.height))
      steps.push({
        op: 'resize',
        width: Math.max(1, Math.round(size.width * scale)),
        height: Math.max(1, Math.round(size.height * scale)),
      })
    }
    if (Object.keys(profile.items?.modes ?? {}).length > 1) steps.push({ op: 'rgb' })
    steps.push({ op: 'normalize' })
    return steps
  }
  if (kind === 'text') {
    // 区切り方を比べた結果があれば, 勧めたものを使う
    const recommended = profile.items?.tokenizers?.recommended
    if (recommended) return [{ ...recommended }]
    // 空白で区切らない文 (日本語など) は, 1 語あたりの文字が多い (英語は 5 から 6 文字) ので文字ごとに
    const roles: Record<string, string> = profile.overview?.roles ?? {}
    const words = typical(profile.columns[roles.words ?? 'words'], 32)
    const letters = typical(profile.columns[roles.length ?? 'length'], 128)
    const byChar = letters > words * 8
    const length = Math.min(512, Math.max(8, Math.ceil((byChar ? letters : words) * 1.5)))
    return [
      byChar
        ? { op: 'vocabulary', length, max_tokens: 20000, unit: 'char' }
        : { op: 'vocabulary', length, max_tokens: 20000 },
    ]
  }
  if (kind === 'pointcloud') {
    const points = Math.min(
      1024,
      Math.max(64, Math.round(typical(profile.columns.points, 1024, 'median'))),
    )
    return [{ op: 'sample_points', points }, { op: 'normalize_cloud' }]
  }
  if (kind === 'audio') {
    // そろっていても足す (推論で読む新しい音声も同じ形にするため. 画像の resize と同じ).
    // 順は周波数, チャンネル, 長さ
    const steps: RecipeStep[] = []
    const rate = mostCommon(profile.items?.sample_rates)
    const channels = mostCommon(profile.items?.channels)
    if (rate) steps.push({ op: 'resample', rate })
    if (channels) steps.push({ op: 'mix_channels', channels })
    const median = profile.items?.duration?.median
    if (median !== undefined && median > 0) {
      // 長い録音は配列が大きくなりすぎないように切る
      const seconds = Math.min(MAX_AUDIO_SECONDS, Math.max(0.01, Math.round(median * 100) / 100))
      steps.push({ op: 'fix_length', seconds })
    }
    return steps
  }
  if (kind === 'array') {
    return (profile.items?.recommended?.item_steps ?? []).map((step) => ({ ...step }))
  }
  return []
}

/** 読めない件 (画像は大きさが欠損, 点群と音声などは error がある件) を除く表の手順 (無ければ null) */
export function unreadableFilter(kind: string, profile: Profile): RecipeStep | null {
  if (!profile.items?.unreadable) return null
  if (kind === 'image' && profile.columns.width) {
    return { op: 'filter_rows', column: 'width', compare: 'notna' }
  }
  if (profile.columns.error) return { op: 'filter_rows', column: 'error', compare: 'isna' }
  return null
}

// 画像を縮める長い辺の上限
const MAX_IMAGE_SIDE = 224

// 音声をそろえる長さの上限 (秒)
const MAX_AUDIO_SECONDS = 30

/** 値ごとの件数 ({"16000": 12}) から, 最も多い値 (同じ数なら大きい値. 無ければ null) */
function mostCommon(counts: Record<string, number> | undefined): number | null {
  const entries = Object.entries(counts ?? {})
    .map(([value, count]) => [Number(value), count] as const)
    .filter(([value]) => Number.isFinite(value) && value > 0)
  if (entries.length === 0) return null
  entries.sort((a, b) => b[1] - a[1] || b[0] - a[0])
  return entries[0]![0]
}

/** 列のよくある大きさ (数値なら第 3 四分位か中央値, 種類が少なければ最も多い値) */
function typical(
  column: ColumnInfo | undefined,
  fallback: number,
  key: 'q3' | 'median' = 'q3',
): number {
  if (!column) return fallback
  const stat = column[key]
  if (typeof stat === 'number') return stat
  const top = Number(column.top?.[0]?.value)
  return Number.isFinite(top) ? top : fallback
}

/**
 * 今の手順を, 列の型から作った手順に置き換えても失うものが無いか
 *
 * 今の手順が列を削除する手順と, 型から列を選ぶ標準化 (`columns: auto`) だけで, 削除する列が全て
 * 作った手順でも削除され, 作った手順にも標準化があるときに限る (問題から始めたときのテンプレートの,
 * 予測の時点で分からない列などの削除を失わないため. テンプレートは最後に数の列を標準化する)
 *
 * @param current - 今の手順
 * @param made - 列の型から作った手順
 */
export function replacesSafely(current: RecipeStep[], made: RecipeStep[]): boolean {
  const standardized = made.some((step) => step.op === 'standardize')
  const dropped = new Set(
    made.flatMap((step) =>
      step.op === 'drop_columns' && Array.isArray(step.columns) ? (step.columns as string[]) : [],
    ),
  )
  return current.every(
    (step) =>
      (step.op === 'standardize' && step.columns === 'auto' && standardized) ||
      (step.op === 'drop_columns' &&
        Array.isArray(step.columns) &&
        (step.columns as string[]).every((name) => dropped.has(name))),
  )
}

/** 正解の作り方を決める手順 (先へずらす, 条件で作る) */
const ANSWER_OPS = new Set(['lead', 'condition'])

/** 正解の作り方を決める手順と一緒に残す, 列と行の形を決める手順 */
const SHAPE_OPS = new Set([
  'drop_columns',
  'filter_rows',
  'lag',
  'lead',
  'drop_missing',
  'condition',
])

/**
 * 列の型から作った手順に, 今の手順のうち正解の作り方を決める手順と列の削除を残す
 *
 * 今の手順に先へずらす手順 (lead) か条件の手順 (condition) があれば, それと列と行の形を決める手順
 * (列の削除, 行の絞り込み, 過去の値, 欠損のある行の削除) を今の順のまま先に置き, 作った手順のうち
 * 過去の値と, その欠けた行の削除を除いたものを後に続ける. 置き換えると, 問題から入れた「N 期先の値を
 * 当てる表」が「その日の値を当てる表」に戻るため. 正解の作り方の手順が無くても, 今の手順の列の削除は
 * 先に残す (問題から入れた, 予測の時点で分からない列と使ってよいか決めていない列の削除を失うと,
 * 気付かないまま答えが漏れるため). 今の手順で削除した列は, 後の手順から外す. 残す手順が無ければ,
 * 作った手順をそのまま返す
 *
 * @param current - 今の手順
 * @param made - 列の型から作った手順
 * @returns 置き換える手順
 */
export function keepAnswerSteps(current: RecipeStep[], made: RecipeStep[]): RecipeStep[] {
  const answered = current.some((step) => ANSWER_OPS.has(step.op))
  const kept = current.filter((step) =>
    answered ? SHAPE_OPS.has(step.op) : step.op === 'drop_columns',
  )
  if (kept.length === 0) return made
  const dropped = new Set(
    kept.flatMap((step) =>
      step.op === 'drop_columns' && Array.isArray(step.columns) ? (step.columns as string[]) : [],
    ),
  )
  const tail = made.flatMap((step) => {
    // 過去の値は今の手順のまま (lead の後に目的の列の過去の値を読むと ML-EDA が止めるため)
    if (
      answered &&
      (step.op === 'lag' || (step.op === 'drop_missing' && step.columns === undefined))
    ) {
      return []
    }
    if (!Array.isArray(step.columns)) return [step]
    const columns = (step.columns as string[]).filter((name) => !dropped.has(name))
    return columns.length ? [{ ...step, columns }] : []
  })
  return [...kept, ...tail]
}
