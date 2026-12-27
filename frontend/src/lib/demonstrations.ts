import type { DemonstrationsInfo } from '../api/types'

/** 名前を文に出す数 (関節の多いロボットで文が長くなりすぎないように) */
const SHOWN_NAMES = 3

/** 名前の並びの頭だけを文にする */
function shownNames(names: string[]): string {
  const shown = names.slice(0, SHOWN_NAMES).join('、')
  return names.length > SHOWN_NAMES ? `${shown} など` : shown
}

/** 正解にする行動の文 (「2 個の行動 (dx、dy) を 16 歩分」) */
export function actionsText(demonstrations: DemonstrationsInfo): string {
  const { names, steps } = demonstrations.action
  return `${names.length} 個の行動 (${shownNames(names)}) を ${steps} 歩分`
}

/** 下書きのレシピで入力にするものの文 (「2 台のカメラ、6 個の状態、指示の文」) */
export function inputsText(demonstrations: DemonstrationsInfo): string {
  const { cameras, state, recommended } = demonstrations
  return [
    cameras.length > 0 && `${cameras.length} 台のカメラ`,
    state.length > 0 && `${state.length} 個の状態`,
    // 指示が 1 種類だけなら, どの行も同じなので入力にしない (ML-EDA の下書きの決まり)
    recommended.materials?.some((item) => item.kind === 'text') && '指示の文',
  ]
    .filter(Boolean)
    .join('、')
}
