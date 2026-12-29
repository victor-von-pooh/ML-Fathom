import YAML from 'yaml'

import type { RecipeStep } from '../../api/types'

/** 手順の引数の値を, 入力の文字にする */
function toText(value: unknown): string {
  if (value === undefined) return ''
  if (typeof value === 'string') return value
  return YAML.stringify(value, { flow: true } as never).trim()
}

/** 入力の文字を, YAML として値にする (読めなければ文字のまま) */
function fromText(text: string): unknown {
  if (text.trim() === '') return undefined
  try {
    return YAML.parse(text) as unknown
  } catch {
    return text
  }
}

/** 手順の引数 1 つの欄. 空にすると, 手順からその引数を消す */
export function StepParamInput({
  id,
  step,
  name,
  label,
  disabled,
  describedBy,
  onChange,
}: {
  id: string
  step: RecipeStep
  /** 引数の名前 (英語の識別子) */
  name: string
  /** 同じ名前の欄が画面に並ぶときの, 読み上げで区別する名前 */
  label?: string
  disabled?: boolean
  describedBy?: string
  onChange: (step: RecipeStep) => void
}) {
  return (
    // 欄は作ったときの値を持ち続けるので, 「店 で分ける」のように欄の外で値が
    // 変わったら作り直す. 古い値のままだと, 欄に触れただけで手順を書き戻すため
    <input
      key={toText(step[name])}
      id={id}
      disabled={disabled}
      aria-label={label}
      aria-describedby={describedBy}
      defaultValue={toText(step[name])}
      onBlur={(event) => {
        const value = fromText(event.target.value)
        const next = { ...step }
        if (value === undefined) delete next[name]
        else next[name] = value
        onChange(next)
      }}
      className="h-7 w-full rounded border border-line bg-surface px-2 font-mono text-xs disabled:opacity-60"
    />
  )
}
