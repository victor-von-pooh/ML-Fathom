import { expect, test } from 'vitest'

import type { Recipe } from '../api/types'
import { pretrainedItem, targetStepOf, targetStepsFit, withTargetStep } from './targetSteps'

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
})

test('正解の文の手順を置き換え, null なら欄ごと消す', () => {
  const added = withTargetStep(RECIPE, { op: 'pretrained_tokenizer', model: 'm' })
  expect(targetStepOf(added)?.model).toBe('m')
  expect('target_steps' in withTargetStep(added, null)).toBe(false)
})

test('正解の文の手順は, 中身のあるデータで目的変数があり, タスクを決めないときだけ組める', () => {
  const kinds = ['image', 'text', 'pointcloud', 'audio']
  expect(targetStepsFit(RECIPE, 'transcription', 'audio', kinds)).toBe(true)
  expect(targetStepsFit(RECIPE, null, 'audio', kinds)).toBe(false)
  expect(targetStepsFit(RECIPE, 'transcription', 'table', kinds)).toBe(false)
  expect(
    targetStepsFit({ ...RECIPE, task: 'classification' }, 'transcription', 'audio', kinds),
  ).toBe(false)
})
