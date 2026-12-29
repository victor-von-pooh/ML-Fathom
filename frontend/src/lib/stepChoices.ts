import type { RecipeStep } from '../api/types'
import { stepName } from './names'

/** 値を打ち込まずに, 決まった値から選ぶ手順の引数 */
export interface StepChoice {
  /** 値と画面の名前. 先頭が既定で, 選ぶと手順から引数を消す */
  values: [string, string][]
  /** 欄の下の説明 */
  about: string
}

/** 1 色の画像を元の数で使う手順 */
export const RAW_STEP = 'raw_values'

/** 画像の大きさをそろえる手順 */
export const RESIZE_STEP = 'resize'

/** 測れた画素だけを平均する縮め方 (手順 RESIZE_STEP の引数 method の値) */
export const MEAN = 'mean'

// どちらも測っていない値を作る. 正解や 3D の点の計算に混ざると間違った値になるので, 使わない場面も
// 選ぶ欄の下に書く
const KEEP_MEASURED =
  '深度を正解にするときと、深度から 3D の点を求めるときは、既定のままにしてください。'

/** 手順の名前と引数の名前から, 選び方を引く表 (値は ML-EDA の NUMBER_CHOICES と同じ) */
const STEP_CHOICES: Record<string, Record<string, StepChoice>> = {
  [RAW_STEP]: {
    fill: {
      values: [
        ['zero', '0 のまま'],
        ['near', '周りの測れた値で埋める'],
      ],
      about: `測れなかった所は、0 の画素と、「測れなかった所の印」に書いた数の画素です。深度をモデルの入力だけに使うときは、埋めると学習しやすくなることがあります。埋めた値は測った値ではないので、${KEEP_MEASURED}`,
    },
  },
  [RESIZE_STEP]: {
    method: {
      values: [
        ['nearest', '最も近い 1 画素を選ぶ'],
        ['mean', '測れた画素だけを平均する'],
      ],
      about: `深度のように元の数で使う画像の大きさを変えるときの、値の決め方です。深度をモデルの入力だけに使うときは、平均すると学習しやすくなることがあります。平均すると物の境目に間の値ができるので、${KEEP_MEASURED}`,
    },
  },
}

/** 決まった値から選ぶ引数なら, その選び方 (打ち込む引数なら null) */
export function stepChoice(op: string, name: string): StepChoice | null {
  return STEP_CHOICES[op]?.[name] ?? null
}

/** 決まった値から選ぶ引数の値の, 画面の名前 (打ち込む引数と知らない値は null) */
export function choiceName(op: string, name: string, value: unknown): string | null {
  return stepChoice(op, name)?.values.find(([known]) => known === value)?.[1] ?? null
}

/**
 * 引数の欄の下の説明. 縮め方で平均を選べないときは, 何のための設定かと理由にする (ふつうの写真の
 * リサイズでも同じ欄が出るため)
 */
export function paramAbout(
  op: string,
  name: string,
  description: string,
  before: RecipeStep[],
): string {
  const choice = stepChoice(op, name)
  if (!choice) return description
  const blocked = meanBlocked(op, before)
  return blocked
    ? `深度のように元の数で使う画像のための設定です。写真では、このままでかまいません。${blocked}`
    : choice.about
}

/**
 * 平均の縮め方を選べない理由 (選べれば null). 元の数にする手順が前に無いと, 測れなかった所が
 * 分からないまま縮めることになり, ML-EDA がエラーにする
 *
 * @param op - 縮め方を選ぶ手順の名前
 * @param before - その手順より前の手順
 */
export function meanBlocked(op: string, before: RecipeStep[]): string | null {
  if (op !== RESIZE_STEP || before.some((step) => step.op === RAW_STEP)) return null
  return `「${choiceName(RESIZE_STEP, 'method', MEAN)}」は、この手順より前に「${stepName(RAW_STEP)}」を置くと選べます。`
}
