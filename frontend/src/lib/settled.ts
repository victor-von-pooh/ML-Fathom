import type { Recipe } from '../api/types'
import { GIVEN } from './givenSplit'
import { demandStepErrors, priceStepErrors } from './recipe'

/**
 * 前処理の欄のうち, 既定のままでは書き出しか段階の済みに進めないもの. 済まない欄は, 何を決めるのかの理由の文 (画面の文) を持つ. 文のある欄は
 * ① 決める欄に出し, null の欄は ② 調整する欄に置く
 */
export type Unsettled = {
  /** 目的と分割の欄 (分割の方法と列, タスクごとの列) */
  split: string | null
  /** 手順の欄 */
  steps: string | null
  /** 1 件ごとの前処理の欄 (画像, 文, 点群, 音声) */
  items: string | null
}

/** グループの列で分ける分割 (列が要る) */
export const GROUP_SPLITS = ['group', 'group_time', 'stratified_group']

/**
 * 目的と分割の欄で, 既定のままでは ML-EDA が止める所 (欄の下のエラーと同じ判定) の理由の文.
 * グループで分けるのにグループの列が無い, 列に書いた分け方で分けるのに列が無い, 時刻で分けるのに時刻の
 * 列が無い (読み方が表のとき), タスクと合わない分割, タスクに要る列 (処置の列, 値段の列, 商品の id と
 * 日付の列) が無い.
 * 済むときは null
 */
export function splitUnsettled(recipe: Recipe, timeRole: string | null | undefined): string | null {
  const { method } = recipe.split
  const task = recipe.task
  if (GROUP_SPLITS.includes(method) && !recipe.split.column)
    return 'グループごとに分けるので、同じグループの行が学習用と検証用に分かれないよう、グループの列を選んでください。'
  if (method === GIVEN && !recipe.split.column)
    return '列に書いた分け方で分けるので、train、valid、test と書いた列を選んでください。'
  if (
    task !== 'demand' &&
    ['time', 'group_time'].includes(method) &&
    !timeRole &&
    !recipe.split.time
  )
    return '時刻の順に分けるので、日付か日時の列を選んでください。'
  if (
    (task === 'anomaly' && method !== 'random') ||
    ((task === 'uplift' || task === 'price') && method !== 'stratified') ||
    (task === 'demand' && method !== 'time') ||
    (method === 'stratified_group' && ['regression', 'forecasting'].includes(task))
  )
    return 'このタスクでは、この分け方は使えません。分割の下の説明を見て、分け方を選び直してください。'
  if (task === 'uplift' && !recipe.treatment)
    return '処置を受けた行と受けていない行を比べるので、処置の列を選んでください。'
  if (task === 'price' && !recipe.price)
    return '値段ごとの売れ行きを学ぶので、値段の列を選んでください。'
  if (task === 'demand' && (!recipe.product || !recipe.date))
    return '商品ごとに日付の順で予測するので、商品の id の列と日付の列を選んでください。'
  return null
}

/**
 * 分割と手順が既定で済むかを判定し, 済まない欄の理由の文を返す関数
 *
 * - recipe: 判定するレシピ
 * - timeRole: 読み方の日時の列 (時系列として読んだときだけ)
 * - fits: 値を学ぶ手順か (需要の予測と発注の手順の確認に使う)
 * - autoStuck: 列の型から作った手順のままでも, 数値でない列または欠損が残るか (手で直すしかない)
 * - media: 1 件ごとの中身を持つデータか
 * - autoItems: 分析から作れる 1 件ごとの前処理の数
 * - targetMissing: 正解の手順を組めるのに無いときの, 組む手順 (text は正解の文の手順. 目的変数の
 *   文を番号にしないと, 文を出すモデルの正解にならない. segments は区間の正解の手順. 区間の列を
 *   刻みごとのクラスにしないと, 区間を出すモデルの正解にならない. audio は正解の音声の手順.
 *   正解の音声を入力と同じ形にそろえないと, 雑音を除くモデルの正解にならない). 無いものが無ければ null
 */
export function unsettledParts({
  recipe,
  timeRole,
  fits,
  autoStuck,
  media,
  autoItems,
  targetMissing = null,
}: {
  recipe: Recipe
  timeRole: string | null | undefined
  fits: (op: string) => boolean
  autoStuck: boolean
  media: boolean
  autoItems: number
  targetMissing?: 'text' | 'segments' | 'audio' | null
}): Unsettled {
  const steps = autoStuck
    ? '列の型から作った手順では、数値でない列または欠損が残ります。手順を直してください。'
    : priceStepErrors(recipe).length > 0
      ? '価格の最適化では使えない手順があります。手順の下のエラーを見て直してください。'
      : demandStepErrors(recipe, fits).length > 0
        ? '需要の予測と発注では使えない手順があります。手順の下のエラーを見て直してください。'
        : null
  return {
    split: splitUnsettled(recipe, timeRole),
    steps,
    items:
      media && (recipe.item_steps ?? []).length === 0 && autoItems === 0
        ? '分析から 1 件ごとの前処理を作れませんでした。「追加する 1 件ごとの前処理を選ぶ」から手で足してください。'
        : targetMissing === 'text'
          ? '正解の文を番号の並びにする手順がありません。「正解の文の手順」で、学習済みのモデルの tokenizer を選んでください。'
          : targetMissing === 'segments'
            ? '区間を刻みごとのクラスにする手順がありません。「区間の正解の手順」で手順を足してください。'
            : targetMissing === 'audio'
              ? '正解の音声を入力にそろえる手順がありません。「正解の音声の手順」で手順を足してください。'
              : null,
  }
}
