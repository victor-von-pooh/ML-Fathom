import type { ProjectPlace, Recipe } from '../api/types'
import { STAGE_NAMES, type StageValue } from './stage'

/** 前に書き出した学習のコードを, 今のレシピに合わせるための案内 */
export interface CodeAdvice {
  /** 今のままだと起きることと, 次にすること */
  text: string
  /** 先に, 問題の設定への反映が要るか */
  reflect: boolean
}

/**
 * 学習のコードを書き出し直す場所と操作. ボタンの名前は ML-Pathfinder の画面のもの
 *
 * 段に分けた問題では, 段ごとに書き出す欄が別にあるので, ボタンの名前を書かない
 */
function rewriteText(stage: Pick<StageValue, 'onStageChange' | 'part'>): string {
  const place = `${STAGE_NAMES.problem}の段階`
  const mark = '「上書きする」に印を付けて、書き出し直してください。'
  if (stage.part) return `${place}で、この段の学習のプロジェクトを、${mark}`
  return stage.onStageChange
    ? `${place}で「書き出し直す」を押し、${mark}`
    : `${place} (ML-Pathfinder) でこの問題を開き、「学習のプロジェクトを書き出す」を押して、${mark}`
}

/**
 * 前に書き出した学習のコードが, 今のレシピの入力データに合わないときの案内 (合っていれば null)
 *
 * 入力データを足してもコードは自動では変わらない. エラーも出ずに, 足した入力データを使わないまま学習が終わるので,
 * 入力データを足した所から, 反映して書き出し直すまでを案内する
 *
 * @param code - 書き出したコードと, 反映したレシピが入力データを使うか
 * @param recipe - 今のレシピ
 * @param stage - ML-Studio とのやり取り
 */
export function codeAdvice(
  code: ProjectPlace['code'],
  recipe: Recipe,
  stage: Pick<StageValue, 'onStageChange' | 'part'>,
): CodeAdvice | null {
  const wanted = (recipe.materials ?? []).length > 0
  if (!code || code.written === wanted) return null
  const old = `前に書き出した学習のコードは、入力データを${wanted ? '足す' : '外す'}前のものです。`
  if (code.reflected !== wanted) {
    return {
      text: `${old}今の入力データで学習するには、「問題の設定に反映する」を押してから、学習のコードを書き出し直してください。`,
      reflect: true,
    }
  }
  const result = wanted
    ? 'このまま学習すると、足した入力データは使われません。'
    : 'このままでは、今のレシピで書き出すデータセットと合いません。'
  return { text: `${old}${result}${rewriteText(stage)}`, reflect: false }
}
