import { useId, type ReactNode } from 'react'

import { Button } from '../../components/common'

/**
 * ① の「要点」のカードに並べる数字の枠と, 気付きの件数 (データごとの画面の要点と同じ並び).
 * 気付きの中身はたたんだ ③ にあるので, 1 件以上あれば ③ の気付きへ移るボタンを出す (R32)
 */
export function KeyFacts({
  facts,
  notes,
  onNotes,
}: {
  facts: { label: string; value: ReactNode }[]
  /** 気付きの件数 */
  notes: number
  /** 「気付きを開く」を押したとき */
  onNotes: () => void
}) {
  const countId = useId()
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] sm:gap-x-6">
      {facts.map(({ label, value }) => (
        <div key={label}>
          <dt className="text-[13px] text-ink-2">{label}</dt>
          <dd className="text-xl font-semibold tabular-nums">{value}</dd>
        </div>
      ))}
      <div>
        <dt className="text-[13px] text-ink-2">気付き</dt>
        <dd className="flex flex-col items-start gap-1">
          <span id={countId} className="text-xl font-semibold tabular-nums">
            {notes} 件
          </span>
          {notes > 0 && (
            <Button aria-describedby={countId} onClick={onNotes}>
              気付きを開く
            </Button>
          )}
        </dd>
      </div>
    </dl>
  )
}
