import { useId, useRef } from 'react'

import { Button, Dialog } from '../../components/common'
import type { Decision } from '../../lib/decisions'
import { STAGE_NAMES } from '../../lib/stage'

/**
 * 「学習のプロジェクトへ書き出す」の確認. 決めてほしいことの残りと, 前に書き出したデータセットの
 * 上書きを 1 回で聞く (続けて 2 回聞くと, 2 回目を読まずに押してしまうため). 当てはまるものだけを出す
 */
export function ExportConfirm({
  decisions,
  dataset,
  onCancel,
  onConfirm,
}: {
  /** 決めていないこと (無ければ空) */
  decisions: Decision[]
  /** 上書きする前のデータセットの場所 (上書きしなければ null) */
  dataset: string | null
  onCancel: () => void
  onConfirm: () => void
}) {
  // 開いたときは「やめる」に focus を置く (Enter で上書きしないため)
  const cancelRef = useRef<HTMLButtonElement>(null)
  const base = useId()
  return (
    <Dialog title="学習のプロジェクトへ書き出す" onClose={onCancel} initialFocus={cancelRef}>
      <div className="flex flex-col gap-4 text-sm">
        {decisions.length > 0 && (
          <section aria-labelledby={`${base}-undecided`} className="flex flex-col gap-1">
            <h3 id={`${base}-undecided`} className="font-medium text-warning-text">
              決めてほしいことが {decisions.length} 件残っています
            </h3>
            <ul className="list-disc pl-5">
              {decisions.map((item) => (
                <li key={item.id}>{item.title}</li>
              ))}
            </ul>
            <p className="text-ink-2">
              決めないまま書き出すと、今のレシピのまま{STAGE_NAMES.train}の段階で使われます。
            </p>
          </section>
        )}
        {dataset !== null && (
          <section aria-labelledby={`${base}-overwrite`} className="flex flex-col gap-1">
            <h3 id={`${base}-overwrite`} className="font-medium text-warning-text">
              前に書き出したデータセットを上書きします
            </h3>
            <p className="font-mono text-xs break-all">{dataset}</p>
            <p className="text-ink-2">
              この場所には前に書き出したデータセットがあります。書き出すと、新しい中身で上書きします。
            </p>
          </section>
        )}
        <div className="flex flex-wrap items-center gap-2 border-t border-line pt-3">
          <Button variant="primary" onClick={onConfirm}>
            {dataset !== null ? '上書きして書き出す' : 'このまま書き出す'}
          </Button>
          <Button ref={cancelRef} variant="ghost" onClick={onCancel}>
            やめる
          </Button>
        </div>
      </div>
    </Dialog>
  )
}
