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
    model: '既製のモデルの名前 (Hugging Face の名前)',
    revision: 'リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)',
    length: 'トークン列の長さ (既定 128)',
    language: '先頭に付ける言語',
    task: '先頭に付ける課題',
  },
  description: '既製のモデルの tokenizer で、正解の文を番号の並びにする',
  required: ['model'],
  limits: { length: 65536 },
}

/** 既製の音声のモデルの特徴を取り出す, 正解の文の列のあるレシピ */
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
