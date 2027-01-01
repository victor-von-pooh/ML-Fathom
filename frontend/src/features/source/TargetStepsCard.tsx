import { useMutation } from '@tanstack/react-query'
import { Calculator, Plus, Trash2 } from 'lucide-react'
import { useId, useLayoutEffect, useRef } from 'react'

import { useApi } from '../../api/client'
import type { Recipe, RecipeStep, TargetLength, TargetStepInfo } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { describedBy } from '../../components/common-utils'
import { formatNumber } from '../../lib/format'
import { paramName, stepName } from '../../lib/stepNames'
import {
  AUDIO_STEP,
  DEFAULT_SEGMENT_STEP,
  SEGMENT_STEP,
  TARGET_LANGUAGES,
  TARGET_STEP,
  TARGET_TASKS,
  audioAlignIssue,
  audioAlignValues,
  frameCount,
  pretrainedItem,
  segmentSeconds,
  targetStepOf,
  withTargetStep,
} from '../../lib/targetSteps'

/** 欄の入力の見た目 */
const FIELD = 'h-7 w-full rounded border border-line bg-surface px-2 font-mono text-xs'

/** 正解の手順の欄の引数 */
interface TargetStepsProps {
  sourceId: string
  recipe: Recipe
  /** 目的変数 (正解の文の列, 区間の列, 正解の音声の列のどれか) */
  target: string
  /** 組む正解の手順の説明 (API の info の target_steps の 1 つ) */
  info: TargetStepInfo
  /** 正解の手順を置き換えたレシピ */
  onChange: (recipe: Recipe) => void
}

/**
 * 正解の手順 (レシピの target_steps) を組む欄. 区間の列を目的変数にしたときは区間の正解の手順,
 * 正解の音声の列を目的変数にしたときは正解の音声の手順, 他は正解の文の手順を組む (どれも
 * 1 件ごとの前処理の欄の下の同じ場所に出す)
 */
export function TargetStepsCard(props: TargetStepsProps) {
  if (props.info.op === SEGMENT_STEP) return <SegmentStepCard {...props} />
  if (props.info.op === AUDIO_STEP) return <AudioStepCard {...props} />
  return <TextStepCard {...props} />
}

/**
 * 正解の文の手順 (レシピの target_steps の pretrained_tokenizer) を組む欄
 *
 * 目的変数の文を, 学習済みのモデルの tokenizer で番号の並びにする. 文を出すモデル
 * (文字起こし, 翻訳, 画像の説明文など) の正解になる. 学習済みのモデルは, 1 件ごとの前処理の学習済みのモデルと
 * 同じものを既定にする (1 つのモデルで入力を読み文を出すと, 別のモデルでは後の段階で
 * 止まるため)
 */
function TextStepCard({ sourceId, recipe, target, info, onChange }: TargetStepsProps) {
  const api = useApi()
  const idBase = useId()
  // 長さを求め終えたときに, その間の編集を消さないよう最新のレシピに入れる
  const latest = useRef(recipe)
  useLayoutEffect(() => {
    latest.current = recipe
  }, [recipe])
  const step = targetStepOf(recipe)
  const item = pretrainedItem(recipe)
  const itemModel = typeof item?.model === 'string' ? item.model : null
  // 正解の文から勧める長さ (押したときと, 手順を足したときに求める)
  const suggest = useMutation({
    mutationFn: (asked: RecipeStep) =>
      api.targetLength(sourceId, {
        model: String(asked.model ?? ''),
        revision: typeof asked.revision === 'string' ? asked.revision : null,
        language: typeof asked.language === 'string' ? asked.language : null,
        task: typeof asked.task === 'string' ? asked.task : null,
      }),
  })
  const setStep = (next: RecipeStep | null) => {
    suggest.reset()
    onChange(withTargetStep(recipe, next))
  }
  // 引数を 1 つ変える (空にすると消す)
  const setParam = (name: string, value: unknown) => {
    if (!step) return
    const next: RecipeStep = { ...step }
    if (value === undefined || value === '') delete next[name]
    else next[name] = value
    setStep(next)
  }
  // 勧める長さを求め, 長さを書いていなければ入れる (求める間にモデルを変えたか長さを
  // 書いていれば入れない)
  const askLength = (asked: RecipeStep, fill: boolean) => {
    suggest.mutate(asked, {
      onSuccess: (found) => {
        const now = targetStepOf(latest.current)
        if (
          fill &&
          found.over === 0 &&
          now &&
          now.model === asked.model &&
          now.length === undefined
        ) {
          onChange(withTargetStep(latest.current, { ...now, length: found.length }))
        }
      },
    })
  }
  const limit = info.limits.length
  const length = typeof step?.length === 'number' ? step.length : null
  const overLimit = length !== null && limit !== undefined && length > limit
  const ids = {
    model: `${idBase}-model`,
    modelNote: `${idBase}-model-note`,
    revision: `${idBase}-revision`,
    language: `${idBase}-language`,
    languages: `${idBase}-languages`,
    task: `${idBase}-task`,
    prefixNote: `${idBase}-prefix-note`,
    length: `${idBase}-length`,
    lengthNote: `${idBase}-length-note`,
    lengthError: `${idBase}-length-error`,
  }
  const differs = step && itemModel && step.model !== itemModel
  return (
    <Card name="正解の文の手順" title="正解の文の手順">
      <p className="mb-2 text-xs text-ink-3">
        {`正解の文の列 ${target} を、学習済みのモデルの tokenizer で番号の並びにします。文を出すモデル (文字起こし、翻訳、画像の説明文など) の正解になります。推論ではかけません。`}
      </p>
      {!step ? (
        <div className="flex flex-wrap items-center gap-2">
          <Button
            icon={Plus}
            onClick={() => {
              // 1 件ごとの前処理の学習済みのモデルと同じモデルとリビジョンで始める
              const made: RecipeStep = { op: TARGET_STEP }
              if (itemModel) made.model = itemModel
              if (typeof item?.revision === 'string') made.revision = item.revision
              setStep(made)
              if (itemModel) askLength(made, true)
            }}
          >
            正解の文の手順を足す
          </Button>
          <span className="text-xs text-ink-3">
            {itemModel
              ? `1 件ごとの前処理と同じモデル ${itemModel} で始めます。`
              : '学習済みのモデルの名前を入れて使います。'}
          </span>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-2 sm:grid-cols-[9rem_minmax(0,1fr)]">
            <label htmlFor={ids.model} className="pt-1 text-xs text-ink-2">
              {paramName('model', TARGET_STEP)}
            </label>
            <div>
              <input
                key={`model-${String(step.model ?? '')}`}
                id={ids.model}
                aria-describedby={ids.modelNote}
                aria-invalid={!step.model || undefined}
                defaultValue={typeof step.model === 'string' ? step.model : ''}
                onBlur={(event) => {
                  const value = event.target.value.trim()
                  if (value !== (step.model ?? '')) setParam('model', value)
                }}
                className={FIELD}
              />
              <p
                id={ids.modelNote}
                className={
                  differs ? 'mt-0.5 text-[11px] text-warning-text' : 'mt-0.5 text-[11px] text-ink-3'
                }
              >
                {!step.model
                  ? '学習済みのモデルの名前 (Hugging Face の名前か、手元のディレクトリ) を入れてください。'
                  : differs
                    ? `1 件ごとの前処理のモデル ${itemModel} と違います。1 つの学習済みのモデルで入力を読み文を出すなら (Whisper、wav2vec 2.0 などの CTC のモデル、Marian、画像の説明文の VisionEncoderDecoder など)、文を出すモデルと同じ学習済みのモデルの tokenizer にしてください。`
                    : itemModel
                      ? '1 件ごとの前処理と同じモデルです。'
                      : info.params.model}
              </p>
              {differs && (
                <Button
                  className="mt-1"
                  onClick={() => {
                    const next: RecipeStep = { ...step, model: itemModel }
                    if (typeof item?.revision === 'string') next.revision = item.revision
                    else delete next.revision
                    setStep(next)
                  }}
                >
                  {`${itemModel} にそろえる`}
                </Button>
              )}
            </div>
            <label htmlFor={ids.revision} className="pt-1 text-xs text-ink-2">
              {paramName('revision', TARGET_STEP)}
            </label>
            <div>
              <input
                key={`revision-${String(step.revision ?? '')}`}
                id={ids.revision}
                defaultValue={typeof step.revision === 'string' ? step.revision : ''}
                onBlur={(event) => {
                  const value = event.target.value.trim()
                  if (value !== (step.revision ?? '')) setParam('revision', value)
                }}
                className={FIELD}
              />
              <p className="mt-0.5 text-[11px] text-ink-3">{info.params.revision}</p>
            </div>
            <label htmlFor={ids.language} className="pt-1 text-xs text-ink-2">
              {paramName('language', TARGET_STEP)}
            </label>
            <div>
              <input
                key={`language-${String(step.language ?? '')}`}
                id={ids.language}
                list={ids.languages}
                aria-describedby={ids.prefixNote}
                placeholder="付けない"
                defaultValue={typeof step.language === 'string' ? step.language : ''}
                onBlur={(event) => {
                  const value = event.target.value.trim()
                  if (value !== (step.language ?? '')) setParam('language', value)
                }}
                className={FIELD}
              />
              <datalist id={ids.languages}>
                {TARGET_LANGUAGES.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </datalist>
            </div>
            <label htmlFor={ids.task} className="pt-1 text-xs text-ink-2">
              {paramName('task', TARGET_STEP)}
            </label>
            <div>
              <select
                id={ids.task}
                aria-describedby={ids.prefixNote}
                value={typeof step.task === 'string' ? step.task : ''}
                onChange={(event) => setParam('task', event.target.value)}
                className="h-7 w-full rounded border border-line bg-surface px-2 text-xs"
              >
                <option value="">付けない</option>
                {TARGET_TASKS.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
                {typeof step.task === 'string' &&
                  !TARGET_TASKS.some(([value]) => value === step.task) && (
                    <option value={step.task}>{step.task}</option>
                  )}
              </select>
              <p id={ids.prefixNote} className="mt-0.5 text-[11px] text-ink-3">
                言語と課題は、Whisper のように文の先頭に言語と課題の番号を付ける tokenizer
                で使います。付けられない tokenizer (翻訳や画像の説明文の学習済みのモデル、wav2vec
                2.0 などの CTC で文を出すモデルなど)
                では書き出しで止まるので、空のままにしてください。Whisper のように 1
                語ずつ文を出す文字起こしのモデルを微調整するなら、学習したときと同じ形の先頭にするため、言語と課題を選んでください。
              </p>
            </div>
            <label htmlFor={ids.length} className="pt-1 text-xs text-ink-2">
              {paramName('length', TARGET_STEP)}
            </label>
            <div>
              <div className="flex items-center gap-2">
                <input
                  key={`length-${String(step.length ?? '')}`}
                  id={ids.length}
                  type="number"
                  min={1}
                  aria-invalid={overLimit || undefined}
                  aria-describedby={describedBy(ids.lengthNote, overLimit && ids.lengthError)}
                  defaultValue={length ?? ''}
                  onBlur={(event) => {
                    const text = event.target.value.trim()
                    const value = text === '' ? undefined : Number(text)
                    if (value !== (length ?? undefined)) {
                      setParam(
                        'length',
                        value !== undefined && Number.isFinite(value) ? value : undefined,
                      )
                    }
                  }}
                  className={`${FIELD} max-w-32`}
                />
                <Button
                  icon={Calculator}
                  disabled={!step.model || suggest.isPending}
                  onClick={() => askLength(step, false)}
                >
                  正解の文から長さを求める
                </Button>
              </div>
              <p id={ids.lengthNote} className="mt-0.5 text-[11px] text-ink-3">
                正解の文は切らずに書き出すので、最も長い文が収まる長さにします (空なら 128)。
              </p>
              {overLimit && (
                <p id={ids.lengthError} className="mt-0.5 text-[11px] text-critical-text">
                  {`並びの長さは ${formatNumber(limit!)} 以下にしてください。`}
                </p>
              )}
              {suggest.error && <ErrorBox error={suggest.error} />}
              {suggest.data && (
                <LengthAdvice
                  found={suggest.data}
                  current={length}
                  onUse={(value) => setParam('length', value)}
                />
              )}
            </div>
          </div>
          <div className="mt-3">
            <Button variant="danger" icon={Trash2} onClick={() => setStep(null)}>
              正解の文の手順を外す
            </Button>
          </div>
        </>
      )}
    </Card>
  )
}

/**
 * 区間の正解の手順 (レシピの target_steps の segment_frames) を組む欄
 *
 * 区間の表から読んだ音声ごとの区間を, 決まった秒の刻みごとのクラスの 0 と 1 の並びにする.
 * 刻みの数は 1 件ごとの前処理で音声をそろえる秒数から決まるので, その秒数と刻みの数を欄に出し,
 * 秒数が決まらないときは置く手順を案内する (書き出すと ML-EDA が同じ理由で止めるため)
 */
function SegmentStepCard({ recipe, target, info, onChange }: TargetStepsProps) {
  const idBase = useId()
  const step = targetStepOf(recipe)
  const setStep = (next: RecipeStep | null) => onChange(withTargetStep(recipe, next))
  const value = typeof step?.step === 'number' ? step.step : null
  // 刻みの秒の下限は ML-EDA の決まり (書き出しも同じ値で止める)
  const minimum = info.minimums?.step ?? 0
  const invalid = value !== null && !(value > 0 && value >= minimum)
  const { seconds, center } = segmentSeconds(recipe)
  const ids = {
    step: `${idBase}-step`,
    stepNote: `${idBase}-step-note`,
    stepError: `${idBase}-step-error`,
    frames: `${idBase}-frames`,
  }
  return (
    <Card name="区間の正解の手順" title="区間の正解の手順">
      <p className="mb-2 text-xs text-ink-3">
        {`区間の列 ${target} の区間を、決まった秒の刻みごとに、どのクラスの区間に入るかの 0 と 1 の並びにします。刻みの時間の半分以上が区間に入るクラスを 1 にします。時間の区間を出すモデルの正解になります。推論ではかけません。`}
      </p>
      {!step ? (
        <div className="flex flex-wrap items-center gap-2">
          <Button
            icon={Plus}
            onClick={() => setStep({ op: SEGMENT_STEP, step: DEFAULT_SEGMENT_STEP })}
          >
            区間の正解の手順を足す
          </Button>
          <span className="text-xs text-ink-3">
            {`刻みの秒 ${DEFAULT_SEGMENT_STEP} で始めます。`}
          </span>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-2 sm:grid-cols-[9rem_minmax(0,1fr)]">
            <label htmlFor={ids.step} className="pt-1 text-xs text-ink-2">
              {paramName('step', SEGMENT_STEP)}
            </label>
            <div>
              <input
                key={`step-${String(step.step ?? '')}`}
                id={ids.step}
                type="number"
                min={minimum}
                step="any"
                placeholder={String(DEFAULT_SEGMENT_STEP)}
                aria-invalid={invalid || undefined}
                aria-describedby={describedBy(ids.stepNote, ids.frames, invalid && ids.stepError)}
                defaultValue={value ?? ''}
                onBlur={(event) => {
                  const text = event.target.value.trim()
                  const next = text === '' ? undefined : Number(text)
                  if (next === (value ?? undefined)) return
                  const made: RecipeStep = { ...step }
                  if (next !== undefined && Number.isFinite(next)) made.step = next
                  else delete made.step
                  setStep(made)
                }}
                className={`${FIELD} max-w-32`}
              />
              <p id={ids.stepNote} className="mt-0.5 text-[11px] text-ink-3">
                {`区間の正解の細かさです (空なら ${DEFAULT_SEGMENT_STEP} 秒)。モデルが出す刻みの細かさとは別で、学習するときに合わせます。`}
              </p>
              {invalid && (
                <p id={ids.stepError} className="mt-0.5 text-[11px] text-critical-text">
                  {minimum > 0
                    ? `刻みの秒は ${minimum} 以上にしてください。モデルが出す刻みは多くが ${DEFAULT_SEGMENT_STEP} 秒で、それより細かい正解は学べません。`
                    : '刻みの秒は 0 より大きい数にしてください。'}
                </p>
              )}
              <p
                id={ids.frames}
                className={
                  center || seconds === null
                    ? 'mt-1 text-xs text-warning-text'
                    : 'mt-1 text-xs text-ink-2'
                }
              >
                {center
                  ? `${stepName('fix_length')}が音声の真ん中を残す設定です。区間は音声の先頭から数えるので、残す位置を start にしてください。`
                  : seconds === null
                    ? `音声の長さをそろえる秒数がありません。刻みの数はこの秒数から決まるので、1 件ごとの前処理に「${stepName('fix_length')}」を置くか、「${stepName('pretrained_feature_extractor')}」に長さの秒数を書いてください。`
                    : invalid
                      ? `1 件ごとの前処理で音声を ${formatNumber(seconds)} 秒にそろえます。`
                      : `1 件ごとの前処理で音声を ${formatNumber(seconds)} 秒にそろえるので、1 件の正解は ${formatNumber(frameCount(seconds, value ?? DEFAULT_SEGMENT_STEP))} 個の刻みになります。`}
              </p>
            </div>
          </div>
          <div className="mt-3">
            <Button variant="danger" icon={Trash2} onClick={() => setStep(null)}>
              区間の正解の手順を外す
            </Button>
          </div>
        </>
      )}
    </Card>
  )
}

/**
 * 正解の音声の手順 (レシピの target_steps の align_audio) を組む欄
 *
 * 正解の表の列が指す正解の音声を, 1 件ごとの前処理と同じ周波数, チャンネル数, 秒数で処理し,
 * 入力と同じ形の波形にする. 手順は引数を持たないので, そろえる値と, 書き出しで止まる理由
 * (値を読む手順が無い, 一緒に使えない手順がある) を欄に出す (書き出すと ML-EDA が同じ理由で止めるため)
 */
function AudioStepCard({ recipe, target, onChange }: TargetStepsProps) {
  const step = targetStepOf(recipe)
  const setStep = (next: RecipeStep | null) => onChange(withTargetStep(recipe, next))
  const issue = audioAlignIssue(recipe)
  const { rate, channels, seconds } = audioAlignValues(recipe)
  const quoted = (ops: string[]) => ops.map((op) => `「${stepName(op)}」`).join('')
  return (
    <Card name="正解の音声の手順" title="正解の音声の手順">
      <p className="mb-2 text-xs text-ink-3">
        {`正解の音声の列 ${target} が指す音声を、1 件ごとの前処理と同じ周波数、チャンネル数、秒数で処理し、入力と同じ形の波形にします。雑音を除くように音声を出すモデルの正解になります。推論ではかけません。`}
      </p>
      {!step ? (
        <Button icon={Plus} onClick={() => setStep({ op: AUDIO_STEP })}>
          正解の音声の手順を足す
        </Button>
      ) : (
        <>
          <p className={issue ? 'text-xs text-warning-text' : 'text-xs text-ink-2'}>
            {issue?.conflict
              ? `1 件ごとの前処理の「${stepName(issue.conflict)}」とは一緒に使えません (入力が波形でなくなり、正解の音声と同じ形にならないため)。1 件ごとの前処理から除いてください。`
              : issue
                ? `正解の音声も 1 件ごとの前処理と同じ値でそろえるので、1 件ごとの前処理に${quoted(issue.absent)}を置いてください。`
                : `入力と同じく、正解の音声を ${rate !== null ? `${formatNumber(rate)} Hz、` : ''}${channels !== null ? `${formatNumber(channels)} チャンネル、` : ''}${seconds !== null ? `${formatNumber(seconds)} 秒` : '同じ長さ'}にそろえます。`}
          </p>
          <div className="mt-3">
            <Button variant="danger" icon={Trash2} onClick={() => setStep(null)}>
              正解の音声の手順を外す
            </Button>
          </div>
        </>
      )}
    </Card>
  )
}

/** 正解の文から求めた長さの勧め */
function LengthAdvice({
  found,
  current,
  onUse,
}: {
  found: TargetLength
  current: number | null
  onUse: (length: number) => void
}) {
  if (found.count === 0) {
    return <p className="mt-1 text-xs text-warning-text">正解の文が 1 件もありません。</p>
  }
  return (
    <div className="mt-1 text-xs" role="status">
      <p>
        {`${formatNumber(found.count)} 件の正解の文のうち、最も長い文は ${formatNumber(found.longest)} トークンです (モデルが先頭と終わりに付ける特別な番号があれば、それも含みます)。`}
        {found.over === 0 && `勧める長さは ${formatNumber(found.length)} です。`}
      </p>
      {found.over > 0 && (
        <p className="text-critical-text">
          {`学習済みのモデルの上限 ${formatNumber(found.limit ?? 0)} を超える文が ${formatNumber(found.over)} 件あります。正解の文は切らずに書き出すので、その件を正解の表から除いてください。`}
        </p>
      )}
      {found.over === 0 && current !== found.length && (
        <Button className="mt-1" onClick={() => onUse(found.length)}>
          {`長さを ${formatNumber(found.length)} にする`}
        </Button>
      )}
    </div>
  )
}
