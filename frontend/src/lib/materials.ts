import type { Material, Profile, Recipe, RecipeStep } from '../api/types'

/** 画面で見比べられる相手 (画像か音声) の種類 */
const SEEN_KINDS = ['image', 'audio']

/**
 * 画像か音声の 1 件ごとに組にしたもの (相手の画像と音声, 数値の配列). 書き出す材料に選べる
 *
 * @param kind - データの種類
 * @param profile - 分析の結果
 */
export function partnerChoices(kind: string, profile: Profile): Material[] {
  if (!SEEN_KINDS.includes(kind)) return []
  return profile.items?.recommended?.materials ?? []
}

/** 組にしたもののうち, 見本に並べて見せる画像か音声 */
export function seenPartners(kind: string, profile: Profile): Material[] {
  return partnerChoices(kind, profile).filter((item) => item.kind === kind && item.column)
}

/**
 * レシピの材料に, 件と同じ種類の相手 (きれいな画像や元の音など) があるか
 *
 * ロボットの実演の 2 台目からのカメラは, 同じ画像でも相手ではなく入力なので数えない
 */
export function hasPartner(recipe: Recipe, kind: string, profile: Profile): boolean {
  if (!SEEN_KINDS.includes(kind) || profile.demonstrations) return false
  return (recipe.materials ?? []).some((material) => material.kind === kind)
}

/**
 * 組の画像か音声を, 手順無しでそのまま書き出せるか
 *
 * 組では, 片方だけの値を変えないように, 手順を足さずに書き出せるようにする. 大きさ, 色の形式, 音声の
 * 長さなどがそろっていなければ, そろえる手順が要るので false
 */
export function plainPair(recipe: Recipe, kind: string, profile: Profile): boolean {
  if (!hasPartner(recipe, kind, profile)) return false
  const items = profile.items
  const kinds = (counts?: Record<string, number>) => Object.keys(counts ?? {}).length
  const uneven =
    (items?.sizes?.length ?? 0) > 1 ||
    kinds(items?.modes) > 1 ||
    kinds(items?.sample_rates) > 1 ||
    kinds(items?.channels) > 1 ||
    (items?.duration ? items.duration.min !== items.duration.max : false) ||
    profile.findings.some((item) => ['paired_shapes', 'paired_rates'].includes(item.code))
  return !uneven
}

/** 相手の無い件を除く手順 (分析の下書きから. 要らなければ null) */
function missingFilter(profile: Profile, material: Material): RecipeStep | null {
  return (
    (profile.items?.recommended?.steps ?? []).find((step) => step.column === material.column) ??
    null
  )
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/**
 * 組にしたものを書き出す材料に足すか, 材料から外したレシピ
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

/** 材料の大きさを, 件と同じ手順でそろえるかを変えたレシピ */
export function withAligned(recipe: Recipe, column: string, align: boolean): Recipe {
  return {
    ...recipe,
    materials: (recipe.materials ?? []).map((item) =>
      item.column === column ? { ...item, align } : item,
    ),
  }
}

/** 材料だけにかける手順の 1 つを変えたレシピ (index は材料の手順の位置) */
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
