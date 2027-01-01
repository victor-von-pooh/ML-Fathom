import { expect, test } from 'vitest'

import type { Profile, Recipe } from '../api/types'
import {
  audioAlignIssue,
  audioAlignValues,
  frameCount,
  isAudioTarget,
  isSegmentTarget,
  pretrainedItem,
  segmentSeconds,
  targetArrayRows,
  targetAudioRows,
  targetOpFor,
  targetSegmentRows,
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

test('1 件ごとの前処理の学習済みのモデルの手順を探す', () => {
  expect(pretrainedItem(RECIPE)?.model).toBe('openai/whisper-tiny')
  expect(pretrainedItem({ ...RECIPE, item_steps: [] })).toBeNull()
  // 文の tokenizer と画像の前処理も学習済みのモデルの手順 (翻訳と画像の説明文)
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

test('区間の列は分析の結果が区間の列とした列で, 区間の正解の手順を組む', () => {
  expect(isSegmentTarget('segments', 'segments')).toBe(true)
  expect(isSegmentTarget(null, 'segments')).toBe(false)
  expect(isSegmentTarget(undefined, 'segments')).toBe(false)
  expect(isSegmentTarget('segments', 'transcription')).toBe(false)
  expect(isSegmentTarget('segments', null)).toBe(false)
  expect(targetOpFor('segments', 'segments')).toBe('segment_frames')
  expect(targetOpFor(null, 'segments')).toBe('pretrained_tokenizer')
  expect(targetOpFor('segments', 'transcription')).toBe('pretrained_tokenizer')
  // 区間の正解の手順も正解の手順として探す
  const added = withTargetStep(RECIPE, { op: 'segment_frames', step: 0.1 })
  expect(targetStepOf(added)?.op).toBe('segment_frames')
})

test('区間の正解の手順は, 音声のデータで目的変数が区間の列で, タスクを決めないときだけ組める', () => {
  const profile = {
    columns: { segments: { type: 'text' } },
    summary: { segments_column: 'segments' },
  } as unknown as Pick<Profile, 'columns' | 'summary'>
  const recipe = { ...RECIPE, target: 'segments' }
  const fit = (target: string | null, kind: string, task = 'none', of = profile) =>
    targetStepsFit({ ...recipe, task }, target, kind, ['audio'], of, 'segment_frames')
  expect(fit('segments', 'audio')).toBe(true)
  expect(fit('transcription', 'audio')).toBe(false)
  expect(fit('segments', 'image')).toBe(false)
  expect(fit('segments', 'audio', 'classification')).toBe(false)
  // 区間の表を読んでいないデータの同じ名前の列は区間の列でない
  const plain = { ...profile, summary: { ...profile.summary, segments_column: null } }
  expect(fit('segments', 'audio', 'none', plain)).toBe(false)
})

test('音声をそろえる秒数は, 最後に長さをそろえる手順の秒数', () => {
  const seconds = (item_steps: Recipe['item_steps']) => segmentSeconds({ ...RECIPE, item_steps })
  expect(seconds([{ op: 'fix_length', seconds: 3 }])).toEqual({ seconds: 3, center: false })
  expect(seconds([{ op: 'fix_length', seconds: 3, align: 'center' }])).toEqual({
    seconds: 3,
    center: true,
  })
  // 秒数を書いていない学習済みのモデルの特徴の抽出は, 長さをそろえない
  expect(
    seconds([
      { op: 'fix_length', seconds: 3 },
      { op: 'pretrained_feature_extractor', model: 'm' },
    ]),
  ).toEqual({ seconds: 3, center: false })
  expect(
    seconds([
      { op: 'fix_length', seconds: 3, align: 'center' },
      { op: 'pretrained_feature_extractor', model: 'm', seconds: 10 },
    ]),
  ).toEqual({ seconds: 10, center: false })
  expect(seconds([{ op: 'resample', rate: 16000 }])).toEqual({ seconds: null, center: false })
  expect(seconds(undefined)).toEqual({ seconds: null, center: false })
})

test('刻みの数は割り切れなければ切り上げ, 丸めの誤差は割り切れたとみなす', () => {
  expect(frameCount(3, 0.02)).toBe(150)
  expect(frameCount(1, 0.3)).toBe(4)
  expect(frameCount(0.01, 0.02)).toBe(1)
})

test('区間の正解の行に, クラス, 刻みの秒, 1 件の正解の形を出す', () => {
  const rows = targetSegmentRows({
    column: 'segments',
    classes: ['music', 'speech'],
    step: 0.02,
    seconds: 3,
    frames: 150,
  })
  expect(rows.map(([name, value]) => [name, value])).toEqual([
    ['区間の列', 'segments'],
    ['区間のクラス', 'music, speech'],
    ['刻みの秒', '0.02'],
    ['1 件の正解', '[150, 2]'],
  ])
  expect(rows[2]![2]).toContain('3 秒にそろえた音声を 150 個の刻みに分けた。')
  // 読めなかった値の行は出さない
  const names = targetSegmentRows({
    column: 'segments',
    classes: ['speech'],
    step: null,
    seconds: null,
    frames: null,
  }).map(([name]) => name)
  expect(names).toEqual(['区間の列', '区間のクラス'])
})

test('正解の音声の列を目的変数にすると, 正解の音声の手順を組める', () => {
  const recipe: Recipe = {
    format_version: 1,
    target: 'clean',
    task: 'none',
    steps: [],
    item_steps: [
      { op: 'resample', rate: 16000 },
      { op: 'mix_channels', channels: 1 },
      { op: 'fix_length', seconds: 4 },
    ],
    target_steps: [{ op: 'align_audio' }],
    split: { method: 'group', column: 'clean' },
  }
  const profile = {
    columns: {},
    summary: { segments_column: null, target_audio_columns: ['clean'] },
  }
  expect(isAudioTarget(['clean'], 'clean')).toBe(true)
  expect(isAudioTarget(['clean'], 'path')).toBe(false)
  expect(isAudioTarget(undefined, 'clean')).toBe(false)
  expect(targetOpFor(null, 'clean', ['clean'])).toBe('align_audio')
  expect(targetOpFor(null, 'clean')).toBe('pretrained_tokenizer')
  expect(targetStepOf(recipe)).toEqual({ op: 'align_audio' })
  expect(targetStepsFit(recipe, 'clean', 'audio', ['audio'], profile, 'align_audio')).toBe(true)
  expect(targetStepsFit(recipe, 'path', 'audio', ['audio'], profile, 'align_audio')).toBe(false)
  // そろえる値と, 書き出せない理由
  expect(audioAlignValues(recipe)).toEqual({ rate: 16000, channels: 1, seconds: 4 })
  expect(audioAlignIssue(recipe)).toBeNull()
  expect(audioAlignIssue({ ...recipe, item_steps: [{ op: 'resample', rate: 16000 }] })).toEqual({
    absent: ['mix_channels', 'fix_length'],
    conflict: null,
  })
  expect(
    audioAlignIssue({
      ...recipe,
      item_steps: [...(recipe.item_steps ?? []), { op: 'pretrained_feature_extractor' }],
    }),
  ).toEqual({ absent: [], conflict: 'pretrained_feature_extractor' })
  // 書き出した正解の音声の行
  expect(
    targetAudioRows({ column: 'clean', channels: 1, samples: 64000 }).map((row) => row[1]),
  ).toEqual(['clean', '1', '[1, 64000]'])
  expect(targetAudioRows({ column: 'clean', channels: null, samples: null })).toHaveLength(1)
})

test('書き出した正解の配列の行 (列, 1 件の正解の形, チャンネル数, 入力の標準化の値)', () => {
  const rows = targetArrayRows({
    column: 'target',
    shape: [2, 32, 32],
    channels: 2,
    input_scale: { center: [300, 0.01], scale: [11.5, 0.003] },
    dtype: 'float32',
    input_dtype: 'float32',
  })
  expect(rows.map((row) => row[0])).toEqual([
    '正解の配列の列',
    '1 件の正解',
    'チャンネル数',
    '入力の標準化',
  ])
  expect(rows.map((row) => row[1])).toEqual([
    'target',
    '[2, 32, 32]',
    '2',
    '平均 300, 0.01、標準偏差 11.5, 0.003',
  ])
  expect(rows[1]![2]).toMatch(/^float32。/)
  expect(rows[3]![2]).toContain('平均を引いて標準偏差で割った値')
  // 読めない値の行は出さない
  expect(
    targetArrayRows({
      column: null,
      shape: null,
      channels: null,
      input_scale: null,
      dtype: 'float32',
      input_dtype: 'float32',
    }),
  ).toEqual([['正解の配列の列', '-', expect.any(String)]])
})

test('複素数の配列は型を complex64 と書き, 標準化で平均を引いたとは書かない', () => {
  const array = {
    column: 'target',
    shape: [2, 32],
    channels: 2,
    input_scale: { center: [0, 0], scale: [3, 0.02] },
    dtype: 'complex64',
    input_dtype: 'complex64',
  }
  const [, shape, , scale] = targetArrayRows(array)
  expect(shape![2]).toMatch(/^complex64 \(複素数\)。/)
  expect(scale![1]).toBe('大きさの二乗平均平方根 3, 0.02')
  expect(scale![2]).toContain('平均を引かずに')
  // 標準化の文は入力の型で, 正解の型の文は正解の型で決める
  const mixed = targetArrayRows({ ...array, input_dtype: 'float32' })
  expect(mixed[1]![2]).toMatch(/^complex64/)
  expect(mixed[3]![1]).toBe('平均 0, 0、標準偏差 3, 0.02')
})
