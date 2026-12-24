import type { Profile, Recipe, RecipeStep, TargetText } from '../api/types'
import { isPinned, revisionLabel } from './pretrained'
import { STAGE_NAMES } from './stage'

/** 正解の文の手順の名前 (ML-EDA の target_steps に書ける唯一の手順) */
export const TARGET_STEP = 'pretrained_tokenizer'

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

/** レシピの正解の文の手順 (最後のもの. 無ければ null) */
export function targetStepOf(recipe: Recipe): RecipeStep | null {
  const steps = (recipe.target_steps ?? []).filter((step) => step.op === TARGET_STEP)
  return steps.at(-1) ?? null
}

/** 1 件ごとの前処理のうち, 最後の既製のモデルの手順 (無ければ null) */
export function pretrainedItem(recipe: Recipe): RecipeStep | null {
  const steps = (recipe.item_steps ?? []).filter((step) => PRETRAINED_ITEM_STEPS.includes(step.op))
  return steps.at(-1) ?? null
}

/** 正解の文の手順を置き換えたレシピ (null なら欄ごと消す) */
export function withTargetStep(recipe: Recipe, step: RecipeStep | null): Recipe {
  const next = { ...recipe }
  if (step) next.target_steps = [step]
  else delete next.target_steps
  return next
}

/** 文字の列の分析の型 (正解の文の列になれる列) */
const TEXT_TYPES = ['text', 'categorical', 'id']

/**
 * 正解の文の手順を組めるレシピか. 中身のあるデータ (ML-EDA の手順の書ける種類) で,
 * 目的変数が文字の列で, タスクを決めないもの (ML-EDA の target_steps の決まり)
 */
export function targetStepsFit(
  recipe: Recipe,
  target: string | null,
  kind: string,
  kinds: string[],
  profile: Pick<Profile, 'columns'>,
): boolean {
  const type = target ? profile.columns[target]?.type : undefined
  return (
    kinds.includes(kind) &&
    type !== undefined &&
    TEXT_TYPES.includes(type) &&
    recipe.task === 'none'
  )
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
