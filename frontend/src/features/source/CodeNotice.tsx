import { Button } from '../../components/common'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import type { CodeAdvice } from '../../lib/writtenCode'

/** 前に書き出した学習のコードが古いことと, 書き出し直す場所へ移るボタン */
export function CodeNotice({ advice }: { advice: CodeAdvice }) {
  const { onStageChange } = useStage()
  return (
    <div className="space-y-2">
      <p className="text-xs text-warning-text">{advice.text}</p>
      {!advice.reflect && onStageChange && (
        <Button onClick={() => onStageChange('problem')}>{STAGE_NAMES.problem}の段階へ</Button>
      )}
    </div>
  )
}
