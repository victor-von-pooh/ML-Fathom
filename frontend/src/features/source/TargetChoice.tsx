import { useEffect, useId, useRef, useState } from 'react'

import type { Profile, Source } from '../../api/types'
import { Button } from '../../components/common'
import { actionsText, inputsText } from '../../lib/demonstrations'
import { readAsLabel } from '../../lib/readAs'
import { optionName } from '../../lib/stepNames'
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
  noTarget = false,
}: {
  source: Source
  profile: Profile
  onTarget: (target: string | null) => void
  /**
   * 目的変数を使わないデータか (クラスタリングの問題と, 式で組み立てる問題から始めたデータ.
   * 読み方だけを出す)
   */
  noTarget?: boolean
}) {
  // 多視点の撮影はデータの画面で前処理と書き出しをしないので, 目的の列の選択は無し.
  // クラスタリングの問題と, 式で組み立てる問題は目的変数を使わないので, 同じく無し
  const hasTarget = source.kind !== 'capture' && !noTarget
  // 開いたときに目的変数を決めていなければ開いたままにする (選んだ途端に欄が消えないように).
  // 多視点の撮影は目的変数が無いので, open によらず欄を出す (下の folded を見る)
  const [open, setOpen] = useState(source.target == null)
  // 開け閉めの後に移る先. 「変える」の後は目的変数の欄へ, 「閉じる」の後は「変える」へ
  // (押したボタンが消えて, フォーカスが画面の頭に落ちないように)
  const [focusTo, setFocusTo] = useState<'select' | 'toggle' | null>(null)
  const selectRef = useRef<HTMLSelectElement>(null)
  const toggleRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (focusTo === 'select') selectRef.current?.focus()
    if (focusTo === 'toggle') toggleRef.current?.focus()
  }, [focusTo])
  const panelId = useId()
  const readAs = readAsLabel(source)
  const folded = !open && hasTarget && source.target != null
  // 数値の配列は, 目的の列を選ばない (正解の配列が目的の列になる). 読み込んだ入力と正解の配列の
  // 名前を出し, 選び直すときは読み込みの設定へ導く
  if (source.kind === 'array') {
    // 分析がまだなら items が無い. 「正解の配列が無い」と言い切らないよう分ける
    const analyzed = profile.items != null
    const given = profile.items?.input
    const wanted = profile.items?.target
    return (
      <p className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-1 text-sm">
        {given && (
          <span>
            入力の配列 <span className="font-mono font-semibold">{given.name}</span>
          </span>
        )}
        {given && (wanted || !analyzed || !noTarget) && (
          <span aria-hidden className="text-ink-3">
            ・
          </span>
        )}
        {wanted ? (
          <span>
            正解の配列 <span className="font-mono font-semibold">{wanted.name}</span>
          </span>
        ) : analyzed ? (
          // 正解の無い配列も, 復元や式の課題ではそのまま使えるので, 注意の色にはしない
          !noTarget && (
            <span className="text-ink-2">
              正解の配列は選んでいません。予測の正解にする配列があるときは、「調整する」の読み込みの設定の「
              {optionName('target')}」で選びます。
            </span>
          )
        ) : (
          <span className="text-ink-3">正解の配列は、分析すると分かります。</span>
        )}
      </p>
    )
  }
  // ロボットの実演も目的の列を選ばない (まとめた何歩分かの行動が正解になる). 何を入力に何を出す
  // データになるかを出し, 変えるときは読み込みの設定へ導く
  const demonstrations = profile.demonstrations
  if (demonstrations) {
    return (
      <div className="text-sm">
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1">
          <dt className="text-ink-2">入力</dt>
          <dd className="font-semibold">{inputsText(demonstrations)}</dd>
          <dt className="text-ink-2">正解</dt>
          <dd className="font-semibold">{actionsText(demonstrations)}</dd>
          <dt className="text-ink-2">実演</dt>
          <dd className="font-semibold">{demonstrations.episodes} 本</dd>
        </dl>
        <p className="mt-2 text-[13px] text-ink-2">
          行動の歩数と使うカメラは、「調整する」の読み込みの設定で変えられます。
        </p>
      </div>
    )
  }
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
            ref={toggleRef}
            variant="ghost"
            aria-expanded={false}
            aria-controls={panelId}
            onClick={() => {
              setOpen(true)
              setFocusTo('select')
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
    <div id={panelId} className="flex flex-wrap items-start gap-x-6 gap-y-3">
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
          aria-controls={panelId}
          onClick={() => {
            setOpen(false)
            setFocusTo('toggle')
          }}
          className="h-8 px-2 text-sm"
        >
          閉じる
        </Button>
      )}
    </div>
  )
}
