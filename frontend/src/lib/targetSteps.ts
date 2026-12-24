import type { Profile, Recipe, RecipeStep, TargetSegments, TargetText } from '../api/types'
import { formatNumber } from './format'
import { paramName } from './names'
import { isPinned, revisionLabel } from './pretrained'
import { STAGE_NAMES } from './stage'

/** 正解の文の手順の名前 (ML-EDA の target_steps の 1 つ) */
export const TARGET_STEP = 'pretrained_tokenizer'

/** 区間の正解の手順の名前 (ML-EDA の target_steps の 1 つ. 音声の区間を刻みごとのクラスにする) */
export const SEGMENT_STEP = 'segment_frames'

/** 刻みの秒の既定 (ML-EDA の segment_frames の既定と同じ. 多くの既製の音声のモデルの出力の 1 刻み) */
export const DEFAULT_SEGMENT_STEP = 0.02

/**
 * 1 件ごとの前処理のうち, 既製のモデルを読む手順 (正解の文の tokenizer の既定のモデルにする.
 * 文の tokenizer, 音声の特徴の抽出, 画像の前処理)
 */
const PRETRAINED_ITEM_STEPS = [
  'pretrained_tokenizer',
  'pretrained_feature_extractor',
  'pretrained_image_processor',
]

/**
 * 正解の文の先頭に付ける言語の候補 (Whisper の言語の名前. 値と画面の名前).
 * 欄には他の言語も書ける
 */
export const TARGET_LANGUAGES: [string, string][] = [
  ['japanese', '日本語'],
  ['english', '英語'],
  ['chinese', '中国語'],
  ['korean', '韓国語'],
  ['french', 'フランス語'],
  ['german', 'ドイツ語'],
  ['spanish', 'スペイン語'],
]

/** 正解の文の先頭に付ける課題 (Whisper の課題. 値と画面の名前) */
export const TARGET_TASKS: [string, string][] = [
  ['transcribe', 'transcribe (書き起こし)'],
  ['translate', 'translate (音声から英語への翻訳)'],
]

/** レシピの正解の手順 (最後のもの. 正解の文の手順か区間の正解の手順. 無ければ null) */
export function targetStepOf(recipe: Recipe): RecipeStep | null {
  const steps = (recipe.target_steps ?? []).filter(
    (step) => step.op === TARGET_STEP || step.op === SEGMENT_STEP,
  )
  return steps.at(-1) ?? null
}

/**
 * 目的変数が, 区間の表から読んだ区間の列か. segmentsColumn は分析の結果の概要の
 * segments_column (ML-EDA の SEGMENTS_COLUMN. 区間の表の無いデータは null)
 */
export function isSegmentTarget(
  segmentsColumn: string | null | undefined,
  target: string | null,
): boolean {
  return !!segmentsColumn && target === segmentsColumn
}

/** 目的変数に合う正解の手順の名前 (区間の列なら区間の正解の手順, 他は正解の文の手順) */
export function targetOpFor(
  segmentsColumn: string | null | undefined,
  target: string | null,
): string {
  return isSegmentTarget(segmentsColumn, target) ? SEGMENT_STEP : TARGET_STEP
}

/** 1 件ごとの前処理のうち, 最後の既製のモデルの手順 (無ければ null) */
export function pretrainedItem(recipe: Recipe): RecipeStep | null {
  const steps = (recipe.item_steps ?? []).filter((step) => PRETRAINED_ITEM_STEPS.includes(step.op))
  return steps.at(-1) ?? null
}

/** 正解の手順を置き換えたレシピ (null なら欄ごと消す) */
export function withTargetStep(recipe: Recipe, step: RecipeStep | null): Recipe {
  const next = { ...recipe }
  if (step) next.target_steps = [step]
  else delete next.target_steps
  return next
}

/** 文字の列の分析の型 (正解の文の列になれる列) */
const TEXT_TYPES = ['text', 'categorical', 'id']

/**
 * 正解の手順を組めるレシピか. 手順の書けるデータの種類で, タスクを決めないもの (ML-EDA の
 * target_steps の決まり). 正解の文の手順は目的変数が文字の列のとき, 区間の正解の手順は
 * 目的変数が区間の列 (分析の結果の概要の segments_column) のとき
 */
export function targetStepsFit(
  recipe: Recipe,
  target: string | null,
  kind: string,
  kinds: string[],
  profile: Pick<Profile, 'columns'> & { summary?: Pick<Profile['summary'], 'segments_column'> },
  op: string = TARGET_STEP,
): boolean {
  if (!kinds.includes(kind) || recipe.task !== 'none') return false
  if (op === SEGMENT_STEP) return isSegmentTarget(profile.summary?.segments_column, target)
  const type = target ? profile.columns[target]?.type : undefined
  return type !== undefined && TEXT_TYPES.includes(type)
}

/**
 * 1 件ごとの前処理で音声の長さをそろえる秒数 (区間の正解の刻みの数を決める). ML-EDA と同じく,
 * 最後に長さをそろえる手順 (長さの統一か, 秒数を書いた既製のモデルの特徴の抽出) の秒数.
 * 長さの統一が真ん中を残すなら center. 決めるのは書き出すときの ML-EDA で, ここは欄の案内に使う
 */
export function segmentSeconds(recipe: Recipe): { seconds: number | null; center: boolean } {
  let seconds: number | null = null
  let center = false
  for (const step of recipe.item_steps ?? []) {
    if (step.op === 'fix_length') {
      center = (step.align ?? 'start') !== 'start'
      seconds = typeof step.seconds === 'number' && step.seconds > 0 ? step.seconds : null
    } else if (step.op === 'pretrained_feature_extractor' && step.seconds != null) {
      center = false
      seconds = typeof step.seconds === 'number' && step.seconds > 0 ? step.seconds : null
    }
  }
  return { seconds, center }
}

/**
 * そろえた秒数を刻みの秒で割った刻みの数 (ML-EDA の数え方. 割り切れなければ切り上げ,
 * 3 ÷ 0.02 のような丸めの誤差は割り切れたとみなす. 1 以上)
 */
export function frameCount(seconds: number, step: number): number {
  const ratio = seconds / step
  const nearest = Math.round(ratio)
  return Math.max(Math.abs(ratio - nearest) < 1e-6 ? nearest : Math.ceil(ratio), 1)
}

/**
 * 区間の正解の手順で書き出したデータセットの, 区間の正解の行 (区間の列, クラス, 刻みの秒,
 * 1 件の正解の形)
 */
export function targetSegmentRows(segments: TargetSegments): [string, string, string][] {
  const { classes, step, seconds, frames } = segments
  const rows: [string, string, string][] = [
    [
      '区間の列',
      segments.column ?? '-',
      '音声ごとの区間 (秒)。分割の表に残るので、推論の段階で予測した区間と秒で比べる。',
    ],
    [
      '区間のクラス',
      classes.join(', ') || '-',
      'この順がクラスの番号。学習用の区間に出た種類を名前の順に並べたもの。',
    ],
  ]
  if (step !== null) {
    rows.push([
      // 項目の名前は ML-EDA の手順の引数の名前 (正解の手順の欄と同じ語)
      paramName('step', SEGMENT_STEP),
      String(step),
      [
        seconds !== null && frames !== null
          ? `${formatNumber(seconds)} 秒にそろえた音声を ${formatNumber(frames)} 個の刻みに分けた。`
          : '',
        '区間の正解の細かさ。学習するときに、モデルが出す刻みの細かさに合わせる。',
      ].join(''),
    ])
  }
  if (frames !== null) {
    rows.push([
      '1 件の正解',
      `[${frames}, ${classes.length}]`,
      'uint8。刻みの時間の半分以上がそのクラスの区間なら 1。区間が重なる刻みは 2 つ以上のクラスが 1。',
    ])
  }
  return rows
}

/**
 * 正解の文の手順で書き出したデータセットの, 文の正解の行 (正解の文の列, tokenizer,
 * 先頭の番号, 並びの長さ). 問題のカードでも同じ行を出す
 */
export function targetTextRows(text: TargetText): [string, string, string][] {
  const rows: [string, string, string][] = []
  rows.push(['正解の文の列', text.column ?? '-', '文を出すモデルの正解。'])
  if (text.model) {
    rows.push([
      '正解の tokenizer',
      text.model,
      [
        `${revisionLabel(text.revision, text.local)}。`,
        '正解の文を番号の並びにしたモデル。',
        `${STAGE_NAMES.model}の段階で、文を出す部品のモデルと食い違いを確かめる。`,
        text.local || isPinned(text.revision)
          ? ''
          : 'リビジョンがコミットのハッシュではないので、配布元が更新すると正解の番号が変わることがある。',
      ].join(''),
    ])
  }
  // CTC で文を出すモデルは先頭の番号を付けない (空の並び) ので, 行を出さない
  if (text.prefix && text.prefix.length > 0) {
    const added = [
      text.language && `言語 ${text.language}`,
      text.task && `課題 ${text.task}`,
    ].filter(Boolean)
    rows.push([
      '先頭の番号',
      `[${text.prefix.join(', ')}]`,
      `全ての件の先頭に付く特別な番号。学習と推論はこの番号から文を作り始める。${
        added.length ? `${added.join('、')} の番号を含む。` : '言語と課題の番号は付けていない。'
      }`,
    ])
  }
  if (text.length !== null) {
    rows.push([
      '正解の並びの長さ',
      String(text.length),
      '1 件の正解は [2, 長さ] の int64。0 行目が番号の並び、1 行目が注意のマスク (詰め物の位置が 0)。',
    ])
  }
  return rows
}
