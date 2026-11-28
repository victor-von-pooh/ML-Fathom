import { STAGE_NAMES, useStage } from '../lib/stage'
import { Button } from './common'

/**
 * 学習のプロジェクトへ書き出した後の, 次にすることの文と次の段階へのボタン
 *
 * 殻の下 (`onStageChange` がある) では, `nextStage` があれば「<次の段階の名前>の段階へ」の
 * ボタンを出し, null なら何も出さない. 単独では, ボタンを出さずに次の段階を名前で書いた文だけを出す
 */
export function NextStep() {
  const { onStageChange, nextStage } = useStage()
  if (onStageChange === undefined) {
    return (
      <p className="text-xs text-ink-3">
        次にすること: モデルの作成・選定の段階で, 書き出したデータに合わせてモデルを組み,
        学習・評価の段階で学習します.
      </p>
    )
  }
  if (!nextStage) return null
  return (
    <div className="mt-2 space-y-2">
      <p className="text-xs text-ink-3">次にすること: {STAGE_NAMES[nextStage]}の段階へ進みます.</p>
      <Button variant="primary" onClick={() => onStageChange(nextStage)}>
        {STAGE_NAMES[nextStage]}の段階へ
      </Button>
    </div>
  )
}
