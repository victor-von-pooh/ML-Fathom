import type { Recipe } from '../api/types'
import { demandStepErrors, priceStepErrors } from './recipe'

/**
 * 前処理の欄のうち, 既定のままでは書き出しか段階の済みに進めないもの (R32 の「既定で済むかが
 * 問題によるもの」). true の欄は ① 決める欄に出し, false の欄は ② 調整する欄に置く
 */
export type Unsettled = {
  /** 目的と分割の欄 (分割の方法と列, タスクごとの列) */
  split: boolean
  /** 手順の欄 */
  steps: boolean
  /** 1 件ごとの前処理の欄 (画像, 文, 点群, 音声) */
  items: boolean
}

/** グループの列で分ける分割 (列が要る) */
const GROUP_SPLITS = ['group', 'group_time', 'stratified_group']

/**
 * 目的と分割の欄で, 既定のままでは ML-EDA が止める所 (欄の下のエラーと同じ判定).
 * グループで分けるのにグループの列が無い, 時刻で分けるのに時刻の列が無い (読み方が表のとき),
 * タスクと合わない分割, タスクに要る列 (処置の列, 値段の列, 商品の id と日付の列) が無い
 */
export function splitUnsettled(recipe: Recipe, timeRole: string | null | undefined): boolean {
  const { method } = recipe.split
  const task = recipe.task
  if (GROUP_SPLITS.includes(method) && !recipe.split.column) return true
  if (
    task !== 'demand' &&
    ['time', 'group_time'].includes(method) &&
    !timeRole &&
    !recipe.split.time
  )
    return true
  if (task === 'anomaly' && method !== 'random') return true
  if ((task === 'uplift' || task === 'price') && method !== 'stratified') return true
  if (task === 'demand' && method !== 'time') return true
  if (method === 'stratified_group' && ['regression', 'forecasting'].includes(task)) return true
  if (task === 'uplift' && !recipe.treatment) return true
  if (task === 'price' && !recipe.price) return true
  if (task === 'demand' && (!recipe.product || !recipe.date)) return true
  return false
}

/**
 * 分割と手順が既定で済むかを判定する関数
 *
 * - recipe: 判定するレシピ (保存したもの. 編集中の下書きで判定すると, 触っている間に欄が動くため)
 * - timeRole: 読み方の日時の列 (時系列として読んだときだけ)
 * - fits: 値を学ぶ手順か (需要の予測と発注の手順の確認に使う)
 * - autoStuck: 列の型から作った手順のままでも, 数値でない列か欠損が残るか (手で直すしかない)
 * - media: 1 件ごとの中身を持つデータか
 * - autoItems: 分析から作れる 1 件ごとの前処理の数
 */
export function unsettledParts({
  recipe,
  timeRole,
  fits,
  autoStuck,
  media,
  autoItems,
}: {
  recipe: Recipe
  timeRole: string | null | undefined
  fits: (op: string) => boolean
  autoStuck: boolean
  media: boolean
  autoItems: number
}): Unsettled {
  return {
    split: splitUnsettled(recipe, timeRole),
    steps:
      autoStuck || priceStepErrors(recipe).length > 0 || demandStepErrors(recipe, fits).length > 0,
    items: media && (recipe.item_steps ?? []).length === 0 && autoItems === 0,
  }
}
