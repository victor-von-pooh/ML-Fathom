import type { Material, Profile, Recipe, RecipeStep } from '../api/types'
import { MEAN, RAW_STEP, RESIZE_STEP } from './stepChoices'

/** 組の相手を画面で見比べられる件 (画像か音声) の種類 */
const SEEN_KINDS = ['image', 'audio']

/** 件と並べて見せられる相手の種類 (数値の配列は, 絵や音として見せられない) */
const PARTNER_KINDS = [...SEEN_KINDS, 'pointcloud']

/** 点群の 1 点ずつの値 (面の圧力や温度など) の入力データか */
const isPointValues = (material: Material) => material.kind === 'array' && material.align === true

/**
 * 画像か音声の 1 件ごとに組にしたもの (相手の画像と音声と点群, 数値の配列) か, 点群の 1 点ずつの値.
 * 書き出す入力データに選べる
 *
 * @param kind - データの種類
 * @param profile - 分析の結果
 */
export function partnerChoices(kind: string, profile: Profile): Material[] {
  if (!PARTNER_KINDS.includes(kind)) return []
  const { recommended, optional } = profile.items ?? {}
  return [...(recommended?.materials ?? []), ...(optional?.materials ?? [])]
}

/** 初めの入力データには入れていない, 選べば書き出せる組の配列か (理由は分析の気付きにある) */
export function isOptional(profile: Profile, material: Material): boolean {
  return (profile.items?.optional?.materials ?? []).some((item) => item.column === material.column)
}

/** 組にしたもののうち, 見本に並べて見せる画像か音声か点群 (写真と音の組のように, 件と種類が違ってもよい) */
export function seenPartners(kind: string, profile: Profile): Material[] {
  return partnerChoices(kind, profile).filter(
    (item) => PARTNER_KINDS.includes(item.kind) && item.column,
  )
}

/** 点群の図を色分けできる, 1 点ずつの値 (点群でなければ空) */
export function pointValues(kind: string, profile: Profile): Material[] {
  if (kind !== 'pointcloud') return []
  return partnerChoices(kind, profile).filter((item) => isPointValues(item) && item.column)
}

/**
 * レシピの入力データに, 正解にできる相手 (きれいな画像, 元の音, 写真と同じ所で録った音, 写真の物の点群, 点群
 * の 1 点ずつの値など) があるか
 *
 * ロボットの実演の 2 台目からのカメラは, 同じ画像でも相手ではなく入力なので数えない
 */
export function hasPartner(recipe: Recipe, kind: string, profile: Profile): boolean {
  if (profile.demonstrations) return false
  const materials = recipe.materials ?? []
  if (kind === 'pointcloud') return materials.some(isPointValues)
  return (
    SEEN_KINDS.includes(kind) && materials.some((material) => PARTNER_KINDS.includes(material.kind))
  )
}

/**
 * 件の値を正規化せずにそのままにするか
 *
 * 同じ種類の組では, 片方だけを正規化すると値を比べられない. 種類の違う組でも, 目的変数が無ければ件の方
 * が正解になることがある (音から絵を作る課題など). 目的変数があれば, 件も相手も入力なので正規化してよい
 */
export function keepsValues(recipe: Recipe, kind: string, profile: Profile): boolean {
  if (!hasPartner(recipe, kind, profile)) return false
  return !recipe.target || recipe.materials!.some((material) => material.kind === kind)
}

/**
 * 組の画像か音声か点群を, 手順無しでそのまま書き出せるか
 *
 * 組では, 片方だけの値を変えないように, 手順を足さずに書き出せるようにする. 大きさ, 色の形式, 音声の
 * 長さ, 点群の点の数などがそろっていなければ, そろえる手順が要るので false. 件と種類の違う相手には件の
 * 手順がかからないので, その入力データだけの手順でもうそろえてあれば, 相手がそろっていなくてもよい
 */
export function plainPair(recipe: Recipe, kind: string, profile: Profile): boolean {
  if (!keepsValues(recipe, kind, profile)) return false
  const items = profile.items
  const kinds = (counts?: Record<string, number>) => Object.keys(counts ?? {}).length
  const matched = (recipe.materials ?? [])
    .filter((material) => material.kind !== kind && material.item_steps?.length)
    .map((material) => material.column)
  const uneven =
    (items?.sizes?.length ?? 0) > 1 ||
    kinds(items?.modes) > 1 ||
    kinds(items?.sample_rates) > 1 ||
    kinds(items?.channels) > 1 ||
    (items?.duration ? items.duration.min !== items.duration.max : false) ||
    profile.findings.some((item) => kind === 'pointcloud' && item.code === 'mixed_points') ||
    profile.findings.some(
      (item) =>
        ['paired_shapes', 'paired_rates'].includes(item.code) &&
        !(item.columns.length > 0 && item.columns.every((column) => matched.includes(column))),
    )
  return !uneven
}

// 件と種類の違う相手の, そろえる手順を伝える気付き
const FITTED_FINDINGS = ['paired_shapes', 'paired_rates', 'paired_large']

/**
 * 件と種類の違う相手をそろえる手順の理由と, 切る件や無音を足す件の数の文 (分析の気付きから)
 *
 * 数は下書きの手順のときのものなので, 手順の値を変えた後は出さない
 *
 * @param kind - データの種類
 * @param profile - 分析の結果
 * @param draft - partnerChoices の 1 つ
 * @param current - レシピに入っている, その入力データ
 */
export function fittedNotes(
  kind: string,
  profile: Profile,
  draft: Material,
  current: Material,
): string[] {
  if (draft.kind === kind || !current.item_steps?.length) return []
  if (!same(current.item_steps, draft.item_steps)) return []
  return profile.findings
    .filter(
      (item) => FITTED_FINDINGS.includes(item.code) && item.columns.includes(draft.column ?? ''),
    )
    .map((item) => item.message)
}

/** 相手の無い件を除く手順 (分析の下書きから. 要らなければ null) */
function missingFilter(profile: Profile, material: Material): RecipeStep | null {
  const { recommended, optional } = profile.items ?? {}
  const steps = [...(recommended?.steps ?? []), ...(optional?.steps ?? [])]
  return steps.find((step) => step.column === material.column) ?? null
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/**
 * 組にしたものを書き出す入力データに足すか, 入力データから外したレシピ
 *
 * 足すときは, 相手の無い件を除く手順も足す (無いと書き出しが止まるため). 外すときは, 足した手順も消す
 *
 * @param recipe - 今のレシピ
 * @param profile - 分析の結果
 * @param material - partnerChoices の 1 つ
 * @param on - 足すか
 */
export function withMaterial(
  recipe: Recipe,
  profile: Profile,
  material: Material,
  on: boolean,
): Recipe {
  const filter = missingFilter(profile, material)
  const steps = recipe.steps.filter((step) => !filter || !same(step, filter))
  const rest = (recipe.materials ?? []).filter((item) => item.column !== material.column)
  if (on) {
    return {
      ...recipe,
      steps: filter ? [filter, ...steps] : steps,
      materials: [...rest, { ...material }],
    }
  }
  const { materials: _materials, ...others } = recipe
  return { ...others, steps, ...(rest.length > 0 && { materials: rest }) }
}

/** 大きさをそろえる手順 (無ければ undefined) */
function resizeOf(steps: RecipeStep[] | undefined): RecipeStep | undefined {
  return (steps ?? []).filter((step) => step.op === RESIZE_STEP).at(-1)
}

/**
 * 件と同じ大きさに, 測れた画素の平均で縮める入力データか. 件の手順を写す align では縮め方を選べない
 * (ML-EDA が写さない) ので, 入力データだけの手順に件と同じ大きさを書いて表す
 */
export function shrinksByMean(recipe: Recipe, material: Material): boolean {
  const [shared, own] = [resizeOf(recipe.item_steps), resizeOf(material.item_steps)]
  if (material.align || !shared || own?.method !== MEAN) return false
  return own.width === shared.width && own.height === shared.height
}

/** 縮め方を選べる入力データか (元の数で使う画像で, 件に大きさをそろえる手順があるとき) */
export function canShrink(recipe: Recipe, material: Material): boolean {
  const raw = (material.item_steps ?? []).some((step) => step.op === RAW_STEP)
  return raw && resizeOf(recipe.item_steps) !== undefined
}

/** 自分の大きさをそろえる手順を外した入力データ */
function withoutSize(item: Material): Material {
  return { ...item, item_steps: item.item_steps!.filter((step) => step.op !== RESIZE_STEP) }
}

/** 件と同じ大きさに, 測れた画素の平均で縮める入力データ */
function sizedByMean(item: Material, shared: RecipeStep): Material {
  const kept = withoutSize(item)
  const step = { ...shared, method: MEAN }
  return { ...kept, align: false, item_steps: [...kept.item_steps!, step] }
}

/**
 * 入力データの大きさを件とそろえるかと, 縮め方を変えたレシピ
 *
 * @param recipe - 今のレシピ
 * @param column - 入力データの列
 * @param align - 件と同じ大きさにそろえるか
 * @param mean - 測れた画素の平均で縮めるか (canShrink の入力データだけ)
 */
export function withAligned(recipe: Recipe, column: string, align: boolean, mean = false): Recipe {
  const materials = (recipe.materials ?? []).map((item) => {
    if (item.column !== column) return item
    if (align && mean) return sizedByMean(item, resizeOf(recipe.item_steps)!)
    return { ...(shrinksByMean(recipe, item) ? withoutSize(item) : item), align }
  })
  return { ...recipe, materials }
}

/**
 * 件の大きさを変えたときに, 件と同じ大きさに平均で縮める入力データの大きさも合わせたレシピ.
 * 件の大きさをそろえる手順を消したときは, 入力データも縮めない
 *
 * @param before - 変える前のレシピ
 * @param after - 変えた後のレシピ
 */
export function followSize(before: Recipe, after: Recipe): Recipe {
  const shared = resizeOf(after.item_steps)
  if (!after.materials?.some((item) => shrinksByMean(before, item))) return after
  const materials = after.materials.map((item) => {
    if (!shrinksByMean(before, item)) return item
    return shared ? sizedByMean(item, shared) : { ...withoutSize(item), align: true }
  })
  return { ...after, materials }
}

/** 入力データだけにかける手順の 1 つを変えたレシピ (index は入力データの手順の位置) */
export function withMaterialStep(
  recipe: Recipe,
  column: string,
  index: number,
  step: RecipeStep,
): Recipe {
  return {
    ...recipe,
    materials: (recipe.materials ?? []).map((item) =>
      item.column === column
        ? {
            ...item,
            item_steps: (item.item_steps ?? []).map((one, at) => (at === index ? step : one)),
          }
        : item,
    ),
  }
}
