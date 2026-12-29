import YAML from 'yaml'

import type { RecipeStep } from '../../api/types'
import { MEAN, meanBlocked, stepChoice, type StepChoice } from '../../lib/stepChoices'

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

/**
 * 決まった値から選ぶ欄. 既定を選ぶと undefined を渡す. 保存した知らない値も, 選んだまま見せる
 * (ML-EDA が理由を返す)
 */
export function ChoiceSelect({
  id,
  choice,
  value,
  label,
  blocked,
  disabled,
  describedBy,
  onChange,
}: {
  id: string
  choice: StepChoice
  value: unknown
  label?: string
  /** 選べない値 */
  blocked?: string
  disabled?: boolean
  describedBy?: string
  onChange: (value: string | undefined) => void
}) {
  const usual = choice.values[0]![0]
  const current = value === undefined || value === null ? usual : toText(value)
  return (
    <select
      id={id}
      value={current}
      disabled={disabled}
      aria-label={label}
      aria-describedby={describedBy}
      onChange={(event) => onChange(event.target.value === usual ? undefined : event.target.value)}
      className="h-7 w-full rounded border border-line bg-surface px-1 text-xs disabled:opacity-60"
    >
      {choice.values.map(([known, name]) => (
        <option key={known} value={known} disabled={known === blocked && known !== current}>
          {known === usual ? `${name} (既定)` : name}
        </option>
      ))}
      {!choice.values.some(([known]) => known === current) && (
        <option value={current}>{current}</option>
      )}
    </select>
  )
}

/**
 * 手順の引数 1 つの欄 (決まった値の引数は選ぶ欄, 他は打ち込む欄). 空にするか既定を選ぶと, 手順から
 * その引数を消す
 */
export function StepParamInput({
  id,
  step,
  name,
  before,
  label,
  disabled,
  describedBy,
  onChange,
}: {
  id: string
  step: RecipeStep
  /** 引数の名前 (英語の識別子) */
  name: string
  /** この手順より前の手順 (選べない値を決める) */
  before: RecipeStep[]
  /** 同じ名前の欄が画面に並ぶときの, 読み上げで区別する名前 */
  label?: string
  disabled?: boolean
  describedBy?: string
  onChange: (step: RecipeStep) => void
}) {
  const put = (value: unknown) => {
    const next = { ...step }
    if (value === undefined) delete next[name]
    else next[name] = value
    onChange(next)
  }
  const choice = stepChoice(step.op, name)
  if (choice) {
    return (
      <ChoiceSelect
        id={id}
        choice={choice}
        value={step[name]}
        label={label}
        blocked={meanBlocked(step.op, before) === null ? undefined : MEAN}
        disabled={disabled}
        describedBy={describedBy}
        onChange={put}
      />
    )
  }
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
      onBlur={(event) => put(fromText(event.target.value))}
      className="h-7 w-full rounded border border-line bg-surface px-2 font-mono text-xs disabled:opacity-60"
    />
  )
}
