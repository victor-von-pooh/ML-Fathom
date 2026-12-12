import { useEffect, useRef, useState } from 'react'

import type { Profile, Source } from '../../api/types'
import { Button } from '../../components/common'
import { readAsLabel } from '../../lib/readAs'
import { ReadAsControl } from './ReadAsControl'

/**
 * 要点の頭の, 目的変数と読み方. 目的変数を決めたデータは「目的変数 <列> ・ 読み方 <読み方> ・
 * 変える」の 1 行にし, 「変える」で選ぶ欄を開く (一度決めた欄が, 開くたびに気付きを読む
 * 邪魔をしないように). 目的変数を決めていないデータは, 初めから欄を開く.
 * データごとに作り直す (key に ID を渡す)
 */
export function TargetChoice({
  source,
  profile,
  onTarget,
}: {
  source: Source
  profile: Profile
  onTarget: (target: string | null) => void
}) {
  // 多視点の撮影は前処理と書き出しを扱わないので, 目的の列の選択は無し
  const hasTarget = source.kind !== 'capture'
  // 開いたときに目的変数を決めていなければ開いたままにする (選んだ途端に欄が消えないように)
  const [open, setOpen] = useState(!hasTarget || source.target == null)
  // 「変える」を押した後は, 消えたボタンの代わりに目的変数の欄へ移る
  const [moved, setMoved] = useState(false)
  const selectRef = useRef<HTMLSelectElement>(null)
  useEffect(() => {
    if (moved) selectRef.current?.focus()
  }, [moved])
  const readAs = readAsLabel(source)
  const folded = !open && hasTarget && source.target != null
  if (folded) {
    return (
      <p className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-1 text-sm">
        <span className="min-w-0 break-all">
          目的変数 <span className="font-mono font-semibold">{source.target}</span>
        </span>
        {/* 区切りの「・」は後ろの項目と同じ行に置く (行の終わりに「・」だけが残らないように) */}
        {readAs && (
          <span className="flex min-w-0 items-center gap-1.5">
            <span aria-hidden className="text-ink-3">
              ・
            </span>
            <span className="min-w-0">
              読み方 <span className="font-semibold">{readAs}</span>
            </span>
          </span>
        )}
        <span className="flex items-center gap-1">
          <span aria-hidden className="text-ink-3">
            ・
          </span>
          <Button
            variant="ghost"
            aria-expanded={false}
            onClick={() => {
              setOpen(true)
              setMoved(true)
            }}
            className="h-7 px-1 text-sm text-accent-text underline"
          >
            変える
          </Button>
        </span>
      </p>
    )
  }
  return (
    <div className="flex flex-wrap items-start gap-x-6 gap-y-3">
      {hasTarget && (
        <label className="flex min-w-0 max-w-full items-center gap-2 text-sm whitespace-nowrap">
          目的変数
          <select
            ref={selectRef}
            value={source.target ?? ''}
            onChange={(event) => onTarget(event.target.value || null)}
            className="h-8 min-w-0 max-w-full rounded-lg border border-line bg-surface px-2 font-mono"
          >
            <option value="">-</option>
            {Object.keys(profile.columns).map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
      )}
      <ReadAsControl source={source} profile={profile} />
      {hasTarget && source.target != null && open && (
        <Button
          variant="ghost"
          aria-expanded
          onClick={() => {
            setOpen(false)
            setMoved(false)
          }}
          className="h-8 px-2 text-sm"
        >
          閉じる
        </Button>
      )}
    </div>
  )
}
