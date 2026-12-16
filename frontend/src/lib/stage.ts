import { createContext, useContext } from 'react'

import type { Source } from '../api/types'
import names from '../components/stage-names.json' with { type: 'json' }

/** 段階の鍵 (ML-Studio の段階の並びと同じ) */
export type StageKey = 'problem' | 'data' | 'model' | 'train' | 'infer'

/** 文字列が段階の鍵か */
export function isStageKey(value: string | null): value is StageKey {
  return value !== null && Object.hasOwn(STAGE_NAMES, value)
}

/** 段階の名前. 正は ML-Studio の parts/stage-names.json で, components/stage-names.json はそのコピー */
export const STAGE_NAMES: Record<StageKey, string> = names.stages

/**
 * 書き出した後の, 次にすることの文
 *
 * ML-Studio に載せたとき nextStage があれば次の段階の名前で, null なら後ろに要る段階が無いと書く.
 * 単独では, 次の段階を名前で書く
 */
export function nextStepText(stage: Pick<StageValue, 'onStageChange' | 'nextStage'>): string {
  if (stage.onStageChange === undefined) {
    return `次にすること: ${STAGE_NAMES.model}の段階でモデルを組み (不要な問題ではこの段階を飛ばし)、${STAGE_NAMES.train}の段階で学習します。`
  }
  if (!stage.nextStage) return '次にすること: 必要な後続の段階はありません。'
  return `次にすること: ${STAGE_NAMES[stage.nextStage]}の段階へ進みます。`
}

/** ルートの部品が受け取った, ML-Studio とのやり取り (単独では選びを持たず, 通知はどこにも届かない) */
export interface StageValue {
  /** ML-Studio で選んだ問題の設定の識別子 (null は選んでいない) */
  project: string | null
  /** 部品の中で保存場所の問題の設定から始めたときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さない) */
  embedded: boolean
  /** 段階をまたいで移ってほしいときに呼ぶ (単独では無い) */
  onStageChange?: (stage: StageKey) => void
  /** 次の段階の行き先 (null は後ろに要る段階が無い. 単独では無い) */
  nextStage?: StageKey | null
  /** 段階の物が変わったときに呼ぶ (単独では何もしない) */
  onProgressChange: () => void
  /** ML-Studio で選んだ段の名前 (段に分けた問題のときだけ. 単独では無い) */
  part?: string | null
}

export const StageContext = createContext<StageValue>({
  project: null,
  onProjectChange: () => {},
  embedded: false,
  onProgressChange: () => {},
})

/** ルートの部品が受け取った, ML-Studio とのやり取りを使う */
export function useStage(): StageValue {
  return useContext(StageContext)
}

/**
 * 画面の主なボタンの見た目. 緑のボタンは 1 画面に 1 つで, ML-Studio の下で問題を選んでいる間は
 * 次にすることのバーが緑のボタンを持つので, 画面の中ではほかの操作の見た目
 */
export function useMainVariant(): 'primary' | 'secondary' {
  const { embedded, project } = useStage()
  return embedded && project !== null ? 'secondary' : 'primary'
}

/**
 * problem.yaml の場所から, 問題の設定の識別子 (親のディレクトリの名前) を取る
 *
 * @param path - problem.yaml の場所 (区切りは `/` か `\`)
 */
export function problemIdOf(path: string): string | null {
  const parts = path.split(/[\\/]/).filter((part) => part !== '')
  return parts.length >= 2 ? (parts[parts.length - 2] ?? null) : null
}

/**
 * データが ML-Studio で選んだ問題から始めたものか (一覧の絞りと, データの画面の食い違いの表示が同じ規則を使う)
 *
 * @param source - 登録したデータ
 * @param project - ML-Studio で選んだ問題の識別子
 * @param part - ML-Studio で選んだ段の名前 (段に分けた問題のときだけ)
 */
export function belongsToProject(
  source: Source,
  project: string,
  part: string | null = null,
): boolean {
  // 段に分けた問題では, 選んだ段を記録に持つデータだけ (段の記録が無いデータは段を選ぶ前のもので,
  // どの段のものか分からないので混ぜない)
  const samePart = part === null || source.problem_part === part
  return source.problem != null && problemIdOf(source.problem) === project && samePart
}

/**
 * データが選んだ問題から段を選ぶ前に始めたもので, どの段のものか分からないか
 *
 * @param source - 登録したデータ
 * @param project - ML-Studio で選んだ問題の識別子
 * @param part - ML-Studio で選んだ段の名前 (段に分けた問題のときだけ)
 */
export function hasUnknownPart(
  source: Source,
  project: string,
  part: string | null = null,
): boolean {
  return (
    part !== null &&
    source.problem != null &&
    problemIdOf(source.problem) === project &&
    source.problem_part == null
  )
}
