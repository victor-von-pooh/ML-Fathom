import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { Recipe, TargetStepInfo } from '../../api/types'
import { TargetStepsCard } from './TargetStepsCard'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 正解の文の手順の説明 (API の info の target_steps) */
const INFO: TargetStepInfo = {
  op: 'pretrained_tokenizer',
  kinds: ['image', 'text', 'pointcloud', 'audio'],
  params: {
    model: '学習済みのモデルの名前 (Hugging Face の名前)',
    revision: 'リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)',
    length: 'トークン列の長さ (既定 128)',
    language: '先頭に付ける言語',
    task: '先頭に付ける課題',
  },
  description: '学習済みのモデルの tokenizer で、正解の文を番号の並びにする',
  required: ['model'],
  limits: { length: 65536 },
}

/** 学習済みの音声のモデルの特徴を取り出す, 正解の文の列のあるレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: 'transcription',
  task: 'none',
  steps: [],
  item_steps: [
    { op: 'resample', rate: 16000 },
    { op: 'pretrained_feature_extractor', model: 'openai/whisper-tiny', revision: 'abc' },
  ],
  split: { method: 'random' },
}

/** 編集したレシピを持ち続けて欄を描く (最後のレシピを返す) */
function renderCard(start: Recipe = RECIPE) {
  const latest: { recipe: Recipe } = { recipe: start }
  function Holder() {
    const [recipe, setRecipe] = useState(start)
    return (
      <TargetStepsCard
        sourceId="s1"
        recipe={recipe}
        target="transcription"
        info={INFO}
        onChange={(next) => {
          latest.recipe = next
          setRecipe(next)
        }}
      />
    )
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Holder />
    </QueryClientProvider>,
  )
  return latest
}

test('足すと 1 件ごとの前処理と同じモデルで始め, 勧める長さを入れる', async () => {
  const call = vi.spyOn(api, 'targetLength').mockResolvedValue({
    count: 12,
    longest: 21,
    limit: 448,
    over: 0,
    length: 24,
  })
  const latest = renderCard()
  expect(
    screen.getByText('1 件ごとの前処理と同じモデル openai/whisper-tiny で始めます。'),
  ).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: '正解の文の手順を足す' }))
  await waitFor(() =>
    expect(call).toHaveBeenCalledWith('s1', {
      model: 'openai/whisper-tiny',
      revision: 'abc',
      language: null,
      task: null,
    }),
  )
  await waitFor(() =>
    expect(latest.recipe.target_steps).toEqual([
      { op: 'pretrained_tokenizer', model: 'openai/whisper-tiny', revision: 'abc', length: 24 },
    ]),
  )
  expect(screen.getByText('1 件ごとの前処理と同じモデルです。')).toBeTruthy()
  expect(screen.getByText(/最も長い文は 21 トークンです/)).toBeTruthy()
  // CTC で文を出すモデルには先頭と終わりの番号が無いので, 含むとは言い切らない
  expect(screen.getByText(/特別な番号があれば、それも含みます/)).toBeTruthy()
  // 言語と課題の欄は, CTC のモデルでは空のままにするよう書く
  expect(screen.getByText(/CTC で文を出すモデルなど\) では書き出しで止まる/)).toBeTruthy()
})

test('言語と課題を選べ, 外すと欄ごと消える', () => {
  const latest = renderCard({
    ...RECIPE,
    target_steps: [{ op: 'pretrained_tokenizer', model: 'openai/whisper-tiny', length: 64 }],
  })
  const language = screen.getByLabelText('言語')
  fireEvent.change(language, { target: { value: 'japanese' } })
  fireEvent.blur(language)
  fireEvent.change(screen.getByLabelText('課題'), { target: { value: 'transcribe' } })
  expect(latest.recipe.target_steps?.[0]).toMatchObject({
    language: 'japanese',
    task: 'transcribe',
  })
  fireEvent.change(screen.getByLabelText('課題'), { target: { value: '' } })
  expect(latest.recipe.target_steps?.[0]?.task).toBeUndefined()
  fireEvent.click(screen.getByRole('button', { name: '正解の文の手順を外す' }))
  expect(latest.recipe.target_steps).toBeUndefined()
})

test('1 件ごとの前処理と違うモデルは注意し, そろえられる', () => {
  const latest = renderCard({
    ...RECIPE,
    target_steps: [{ op: 'pretrained_tokenizer', model: 'org/other', length: 64 }],
  })
  expect(screen.getByText(/1 件ごとの前処理のモデル openai\/whisper-tiny と違います/)).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'openai/whisper-tiny にそろえる' }))
  expect(latest.recipe.target_steps?.[0]).toEqual({
    op: 'pretrained_tokenizer',
    model: 'openai/whisper-tiny',
    revision: 'abc',
    length: 64,
  })
})

test('上限を超える文があれば, 長さを勧めずに件を除くよう伝える', async () => {
  vi.spyOn(api, 'targetLength').mockResolvedValue({
    count: 12,
    longest: 500,
    limit: 448,
    over: 2,
    length: 448,
  })
  renderCard({
    ...RECIPE,
    target_steps: [{ op: 'pretrained_tokenizer', model: 'openai/whisper-tiny', length: 64 }],
  })
  fireEvent.click(screen.getByRole('button', { name: '正解の文から長さを求める' }))
  expect(await screen.findByText(/上限 448 を超える文が 2 件あります/)).toBeTruthy()
  expect(screen.queryByRole('button', { name: /長さを .* にする/ })).toBeNull()
})

test('上限を超える長さは理由を出す', () => {
  renderCard({
    ...RECIPE,
    target_steps: [{ op: 'pretrained_tokenizer', model: 'openai/whisper-tiny', length: 70000 }],
  })
  expect(screen.getByText('並びの長さは 65,536 以下にしてください。')).toBeTruthy()
  expect(screen.getByLabelText('並びの長さ').getAttribute('aria-invalid')).toBe('true')
})

/** 区間の正解の手順の説明 (API の info の target_steps) */
const SEGMENT_INFO: TargetStepInfo = {
  op: 'segment_frames',
  kinds: ['audio'],
  params: { step: '刻みの秒 (0.005 以上。既定 0.02)' },
  description:
    '区間の表 (segments.csv) から読んだ区間を、決まった秒の刻みごとのクラスの 0 と 1 の並びにする',
  required: [],
  limits: {},
  minimums: { step: 0.005 },
}

/** 区間の列を目的変数にし, 音声を 3 秒にそろえるレシピ */
const SEGMENT_RECIPE: Recipe = {
  format_version: 1,
  target: 'segments',
  task: 'none',
  steps: [],
  item_steps: [
    { op: 'resample', rate: 16000 },
    { op: 'fix_length', seconds: 3 },
  ],
  split: { method: 'random' },
}

/** 区間の正解の手順の欄を描く (最後のレシピを返す) */
function renderSegmentCard(start: Recipe = SEGMENT_RECIPE) {
  const latest: { recipe: Recipe } = { recipe: start }
  function Holder() {
    const [recipe, setRecipe] = useState(start)
    return (
      <TargetStepsCard
        sourceId="s1"
        recipe={recipe}
        target="segments"
        info={SEGMENT_INFO}
        onChange={(next) => {
          latest.recipe = next
          setRecipe(next)
        }}
      />
    )
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Holder />
    </QueryClientProvider>,
  )
  return latest
}

test('区間の列では区間の正解の手順を組み, 刻みの秒と刻みの数を出す', () => {
  const latest = renderSegmentCard()
  expect(screen.getByRole('heading', { name: '区間の正解の手順' })).toBeTruthy()
  // 正解の文の手順の欄 (tokenizer のモデル) は出さない
  expect(screen.queryByLabelText('学習済みのモデルの名前')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '区間の正解の手順を足す' }))
  expect(latest.recipe.target_steps).toEqual([{ op: 'segment_frames', step: 0.02 }])
  // 3 秒を 0.02 秒で刻むと 150 個 (3 ÷ 0.02 の丸めの誤差は割り切れたとみなす)
  const field = screen.getByLabelText('刻みの秒')
  expect(field).toHaveAccessibleDescription(
    expect.stringContaining('1 件の正解は 150 個の刻みになります。'),
  )
  fireEvent.change(field, { target: { value: '0.1' } })
  fireEvent.blur(field)
  expect(latest.recipe.target_steps).toEqual([{ op: 'segment_frames', step: 0.1 }])
  expect(screen.getByText(/1 件の正解は 30 個の刻みになります。/)).toBeTruthy()
  // ML-EDA の下限より細かい刻みは理由を出す (書き出すと ML-EDA も止める)
  const again = screen.getByLabelText('刻みの秒')
  expect(again).toHaveAttribute('min', '0.005')
  fireEvent.change(again, { target: { value: '0.001' } })
  fireEvent.blur(again)
  expect(
    screen.getByText(
      '刻みの秒は 0.005 以上にしてください。モデルが出す刻みは多くが 0.02 秒で、それより細かい正解は学べません。',
    ),
  ).toBeTruthy()
  expect(screen.getByLabelText('刻みの秒')).toHaveAttribute('aria-invalid', 'true')
  // 空にすると引数を消す (ML-EDA の既定の 0.02)
  const empty = screen.getByLabelText('刻みの秒')
  fireEvent.change(empty, { target: { value: '' } })
  fireEvent.blur(empty)
  expect(latest.recipe.target_steps).toEqual([{ op: 'segment_frames' }])
  fireEvent.click(screen.getByRole('button', { name: '区間の正解の手順を外す' }))
  expect('target_steps' in latest.recipe).toBe(false)
})

test('音声の長さをそろえる秒数が無いか, 真ん中を残すなら, 直し方を出す', () => {
  const step = [{ op: 'segment_frames', step: 0.02 }]
  renderSegmentCard({
    ...SEGMENT_RECIPE,
    item_steps: [{ op: 'resample', rate: 16000 }],
    target_steps: step,
  })
  expect(
    screen.getByText(
      '音声の長さをそろえる秒数がありません。刻みの数はこの秒数から決まるので、1 件ごとの前処理に「長さの統一」を置くか、「学習済みのモデルの特徴の抽出」に長さの秒数を書いてください。',
    ),
  ).toBeTruthy()
})

test('真ん中を残す長さの統一には, 残す位置を start にするよう出す', () => {
  renderSegmentCard({
    ...SEGMENT_RECIPE,
    item_steps: [{ op: 'fix_length', seconds: 3, align: 'center' }],
    target_steps: [{ op: 'segment_frames' }],
  })
  expect(screen.getByText(/残す位置を start にしてください。/)).toBeTruthy()
})

test('学習済みのモデルの特徴の抽出の秒数でも刻みの数を出す', () => {
  renderSegmentCard({
    ...SEGMENT_RECIPE,
    item_steps: [
      { op: 'fix_length', seconds: 3 },
      { op: 'pretrained_feature_extractor', model: 'facebook/wav2vec2-base', seconds: 10 },
    ],
    target_steps: [{ op: 'segment_frames', step: 0.02 }],
  })
  expect(
    screen.getByText(/音声を 10 秒にそろえるので、1 件の正解は 500 個の刻みになります。/),
  ).toBeTruthy()
})

/** 正解の音声の手順の説明 (API の info の target_steps) */
const AUDIO_INFO: TargetStepInfo = {
  op: 'align_audio',
  kinds: ['audio'],
  params: {},
  description: '正解の音声を、1 件ごとの前処理と同じ値で入力と同じ形にそろえる',
  required: [],
  limits: {},
}

/** 正解の音声の列を目的変数にし, 音声を 16 kHz, 1 チャンネル, 4 秒にそろえるレシピ */
const AUDIO_RECIPE: Recipe = {
  format_version: 1,
  target: 'clean',
  task: 'none',
  steps: [],
  item_steps: [
    { op: 'resample', rate: 16000 },
    { op: 'mix_channels', channels: 1 },
    { op: 'fix_length', seconds: 4 },
  ],
  split: { method: 'group', column: 'clean' },
}

/** 正解の音声の手順の欄を描く (最後のレシピを返す) */
function renderAudioCard(start: Recipe = AUDIO_RECIPE) {
  const latest: { recipe: Recipe } = { recipe: start }
  function Holder() {
    const [recipe, setRecipe] = useState(start)
    return (
      <TargetStepsCard
        sourceId="s1"
        recipe={recipe}
        target="clean"
        info={AUDIO_INFO}
        onChange={(next) => {
          latest.recipe = next
          setRecipe(next)
        }}
      />
    )
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Holder />
    </QueryClientProvider>,
  )
  return latest
}

test('正解の音声の列では正解の音声の手順を組み, そろえる値を出す', () => {
  const latest = renderAudioCard()
  expect(screen.getByRole('heading', { name: '正解の音声の手順' })).toBeTruthy()
  // 正解の文の手順の欄 (tokenizer のモデル) と刻みの秒は出さない
  expect(screen.queryByLabelText('学習済みのモデルの名前')).toBeNull()
  expect(screen.queryByLabelText('刻みの秒')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '正解の音声の手順を足す' }))
  expect(latest.recipe.target_steps).toEqual([{ op: 'align_audio' }])
  expect(
    screen.getByText('入力と同じく、正解の音声を 16,000 Hz、1 チャンネル、4 秒にそろえます。'),
  ).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: '正解の音声の手順を外す' }))
  expect(latest.recipe.target_steps).toBeUndefined()
})

test('正解の音声の手順は, 値を読む手順が無いか一緒に使えない手順があれば直し方を出す', () => {
  // 長さの統一が無い
  renderAudioCard({
    ...AUDIO_RECIPE,
    item_steps: [
      { op: 'resample', rate: 16000 },
      { op: 'mix_channels', channels: 1 },
    ],
    target_steps: [{ op: 'align_audio' }],
  })
  expect(
    screen.getByText(
      '正解の音声も 1 件ごとの前処理と同じ値でそろえるので、1 件ごとの前処理に「長さの統一」を置いてください。',
    ),
  ).toBeTruthy()
})

test('正解の音声の手順は, 学習済みのモデルの特徴の抽出とは一緒に使えないと伝える', () => {
  renderAudioCard({
    ...AUDIO_RECIPE,
    item_steps: [
      ...(AUDIO_RECIPE.item_steps ?? []),
      { op: 'pretrained_feature_extractor', model: 'openai/whisper-tiny' },
    ],
    target_steps: [{ op: 'align_audio' }],
  })
  expect(screen.getByText(/「学習済みのモデルの特徴の抽出」とは一緒に使えません/)).toBeTruthy()
})
