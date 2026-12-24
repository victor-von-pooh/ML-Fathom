import { expect, test } from 'vitest'

import type { Profile, Recipe } from '../api/types'
import {
  pretrainedItem,
  targetStepOf,
  targetStepsFit,
  targetTextRows,
  withTargetStep,
} from './targetSteps'

const RECIPE: Recipe = {
  format_version: 1,
  target: 'transcription',
  task: 'none',
  steps: [],
  item_steps: [
    { op: 'resample', rate: 16000 },
    { op: 'pretrained_feature_extractor', model: 'openai/whisper-tiny' },
  ],
  split: { method: 'random' },
}

test('1 件ごとの前処理の既製のモデルの手順を探す', () => {
  expect(pretrainedItem(RECIPE)?.model).toBe('openai/whisper-tiny')
  expect(pretrainedItem({ ...RECIPE, item_steps: [] })).toBeNull()
  // 文の tokenizer と画像の前処理も既製のモデルの手順 (翻訳と画像の説明文)
  for (const op of ['pretrained_tokenizer', 'pretrained_image_processor']) {
    expect(pretrainedItem({ ...RECIPE, item_steps: [{ op, model: 'org/m' }] })?.model).toBe('org/m')
  }
})

test('正解の文の手順を置き換え, null なら欄ごと消す', () => {
  const added = withTargetStep(RECIPE, { op: 'pretrained_tokenizer', model: 'm' })
  expect(targetStepOf(added)?.model).toBe('m')
  expect('target_steps' in withTargetStep(added, null)).toBe(false)
})

test('正解の文の手順は, 中身のあるデータで目的変数が文字の列で, タスクを決めないときだけ組める', () => {
  const kinds = ['image', 'text', 'pointcloud', 'audio']
  const profile = {
    columns: {
      transcription: { type: 'text' },
      score: { type: 'numeric' },
    },
  } as unknown as Pick<Profile, 'columns'>
  expect(targetStepsFit(RECIPE, 'transcription', 'audio', kinds, profile)).toBe(true)
  expect(targetStepsFit(RECIPE, null, 'audio', kinds, profile)).toBe(false)
  expect(targetStepsFit(RECIPE, 'score', 'audio', kinds, profile)).toBe(false)
  expect(targetStepsFit(RECIPE, 'transcription', 'table', kinds, profile)).toBe(false)
  expect(
    targetStepsFit({ ...RECIPE, task: 'classification' }, 'transcription', 'audio', kinds, profile),
  ).toBe(false)
})

test('CTC で文を出すモデルの正解の文は, 先頭の番号の行を出さない', () => {
  const text = {
    column: 'transcription',
    model: 'facebook/wav2vec2-base-960h',
    revision: 'a'.repeat(40),
    local: false,
    length: 64,
    prefix: [],
    language: null,
    task: null,
    vocabulary: 32,
  }
  const names = (prefix: number[]) => targetTextRows({ ...text, prefix }).map(([name]) => name)
  expect(names([])).toEqual(['正解の文の列', '正解の tokenizer', '正解の並びの長さ'])
  expect(names([1])).toContain('先頭の番号')
})
