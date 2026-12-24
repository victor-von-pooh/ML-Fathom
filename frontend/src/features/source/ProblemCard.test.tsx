import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import { Shell } from '../../test/stage'
import type { ProblemCheck, Recipe } from '../../api/types'
import { ProblemCard } from './ProblemCard'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 作るものが表の問題の設定から始めた, 目的の列の無いレシピ */
const RECIPE: Recipe = {
  format_version: 1,
  target: null,
  task: 'none',
  steps: [{ op: 'drop_columns', columns: ['id'] }],
  split: { method: 'random', valid: 0.15, test: 0.15, seed: 0 },
}

const CHECKED: ProblemCheck = {
  name: '顧客の表',
  path: '/work/problem/problem.yaml',
  version: 'abc',
  changes: [],
  conflicts: [],
  choices: [],
}

/** カードを描く */
function renderCard(notes?: string[], onRecipe: (recipe: Recipe) => void = () => undefined) {
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <ProblemCard
        sourceId="s1"
        notes={notes}
        recipe={RECIPE}
        latest={RECIPE}
        onRecipe={onRecipe}
        onWritten={() => undefined}
      />
    </QueryClientProvider>,
  )
}

test('始めたときの通知を並べ, 食い違いが無ければ反映できる', async () => {
  const call = vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  renderCard(['書き出した列を全て作ります。ID のような列は drop_columns で削除してください'])
  const notes = screen.getByRole('region', { name: '始めたときの通知' })
  expect(within(notes).getByText(/ID のような列は drop_columns/)).toBeTruthy()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(call).toHaveBeenCalledWith('s1', RECIPE)
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  expect((button as HTMLButtonElement).disabled).toBe(false)
})

test('問題の設定の場所は, たたんだ「問題の設定の場所」の中に出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  renderCard()
  const summary = await screen.findByText('問題の設定の場所')
  const details = summary.closest('details')
  expect(details).toBeTruthy()
  expect(details?.open).toBe(false)
  expect(within(details as HTMLElement).getByText(CHECKED.path)).toBeTruthy()
})

test('反映する差が無ければ, 食い違いが無いことだけを出し, 反映のボタンを出さない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ ...CHECKED, differs: false })
  renderCard()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(screen.queryByRole('button', { name: '問題の設定に反映する' })).toBeNull()
})

test('差が無くても, エラーの食い違いがあれば反映のボタンを押せないまま出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    differs: false,
    conflicts: [{ level: 'error', id: 'x', message: '使ってはいけない列を使っています' }],
  })
  renderCard()
  const button = await screen.findByRole('button', { name: '問題の設定に反映する' })
  expect((button as HTMLButtonElement).disabled).toBe(true)
  expect(screen.getByText('エラーの食い違いを直すと反映できます。')).toBeTruthy()
})

test('通知が無ければ通知の欄を出さない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  renderCard()
  expect(await screen.findByText('問題との食い違いはありません。')).toBeTruthy()
  expect(screen.queryByRole('region', { name: '始めたときの通知' })).toBeNull()
})

test('分かる列をレシピで削除していれば, 食い違いとして聞き, レシピで使うはその場で削除を外す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    choices: [
      {
        column: 'id',
        options: ['use', 'unknown'],
        message:
          'id は問題では予測の時点で分かる列ですが、レシピで削除しているので、学習に使いません。',
      },
    ],
  })
  const onRecipe = vi.fn()
  renderCard(undefined, onRecipe)
  expect(await screen.findByText(/レシピで削除しているので/)).toBeTruthy()
  expect(screen.queryByText('問題との食い違いはありません。')).toBeNull()
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  expect((button as HTMLButtonElement).disabled).toBe(true)

  // レシピで使うは編集中のレシピから削除を外す (答えとしては記録しない)
  fireEvent.click(screen.getByRole('button', { name: 'レシピで使う' }))
  expect(onRecipe).toHaveBeenCalledWith({ ...RECIPE, steps: [] })
  expect((button as HTMLButtonElement).disabled).toBe(true)

  // 分からない列にするは答えとして選び, 反映できるようになる
  fireEvent.click(screen.getByRole('button', { name: '予測の時点で分からない列にする' }))
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
})

test('反映できたら onProgressChange を呼び, 失敗したら呼ばない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  const write = vi
    .spyOn(api, 'writeProblem')
    .mockRejectedValueOnce(new Error('書けません'))
    .mockResolvedValue({
      name: '顧客の表',
      path: '/work/problem/problem.yaml',
      version: 'def',
      changes: [],
      conflicts: [],
      recipe: RECIPE,
    } as unknown as Awaited<ReturnType<typeof api.writeProblem>>)
  const onProgressChange = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Shell onProgressChange={onProgressChange}>
        <ProblemCard
          sourceId="s1"
          recipe={RECIPE}
          latest={RECIPE}
          onRecipe={() => undefined}
          onWritten={() => undefined}
        />
      </Shell>
    </QueryClientProvider>,
  )
  await screen.findByText('問題との食い違いはありません。')
  const button = screen.getByRole('button', { name: '問題の設定に反映する' })
  fireEvent.click(button)
  await waitFor(() => expect(write).toHaveBeenCalledTimes(1))
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
  expect(onProgressChange).not.toHaveBeenCalled()
  fireEvent.click(button)
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
})

test('反映できたら, 変えた項目の数の比べる先 (問題の既定) を読み直す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  vi.spyOn(api, 'writeProblem').mockResolvedValue({
    name: '顧客の表',
    path: '/work/problem/problem.yaml',
    version: 'def',
    changes: [],
    conflicts: [],
    recipe: RECIPE,
  } as unknown as Awaited<ReturnType<typeof api.writeProblem>>)
  const client = new QueryClient()
  // 反映の前の問題の既定 (古い既定)
  client.setQueryData(['problem_recipe', 's1'], { recipe: { ...RECIPE, steps: [] } })
  render(
    <QueryClientProvider client={client}>
      <ProblemCard
        sourceId="s1"
        recipe={RECIPE}
        latest={RECIPE}
        onRecipe={() => undefined}
        onWritten={() => undefined}
      />
    </QueryClientProvider>,
  )
  await screen.findByText('問題との食い違いはありません。')
  expect(client.getQueryState(['problem_recipe', 's1'])?.isInvalidated).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: '問題の設定に反映する' }))
  await waitFor(() =>
    expect(client.getQueryState(['problem_recipe', 's1'])?.isInvalidated).toBe(true),
  )
})

test('正解が文の問題では, 書き出したデータセットの文の正解を出し, 手順が違えば添える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_text: {
      column: 'transcription',
      planned: {
        model: 'openai/whisper-tiny',
        revision: null,
        length: 64,
        language: 'japanese',
        task: 'transcribe',
      },
      exported: {
        column: 'transcription',
        model: 'openai/whisper-tiny',
        revision: 'a'.repeat(40),
        local: false,
        length: 128,
        prefix: [1, 2, 3, 4],
        language: 'japanese',
        task: 'transcribe',
        vocabulary: 51865,
      },
    },
  })
  renderCard()
  const section = await screen.findByRole('region', { name: '正解の文' })
  expect(within(section).getByText(/文の正解 \(番号の並び\) を持っています/)).toBeTruthy()
  expect(within(section).getByText('[1, 2, 3, 4]')).toBeTruthy()
  expect(within(section).getByText('128')).toBeTruthy()
  expect(within(section).getByText(/書き出し直すと変わります/)).toBeTruthy()
})

test('正解が文の問題で書き出す前は, 編集中の手順で書き出すものを出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_text: {
      column: 'transcription',
      planned: { model: 'org/asr', revision: null, length: null, language: null, task: null },
      exported: null,
    },
  })
  renderCard()
  const section = await screen.findByRole('region', { name: '正解の文' })
  expect(
    within(section).getByText(
      '書き出すと、正解の文の列 transcription を、既製のモデル org/asr (リビジョンの指定なし) の tokenizer で長さ 128 の番号の並びにします。先頭と終わりに付く特別な番号は、書き出すときに既製のモデルから決まります (CTC で文を出すモデルでは付けません)。',
    ),
  ).toBeTruthy()
})

test('書き出す前の文は, 先頭の言語の値と「と」の間を空け, 手元のモデルはリビジョンを書かない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_text: {
      column: 'transcription',
      planned: {
        model: './asr',
        revision: null,
        length: 64,
        language: 'japanese',
        task: 'transcribe',
        local: true,
      },
      exported: null,
    },
  })
  renderCard()
  const section = await screen.findByRole('region', { name: '正解の文' })
  expect(
    within(section).getByText(
      '書き出すと、正解の文の列 transcription を、既製のモデル ./asr (手元のディレクトリのモデル) の tokenizer で長さ 64 の番号の並びにします (先頭に言語 japanese と課題 transcribe の番号を付けます)。先頭と終わりに付く特別な番号は、書き出すときに既製のモデルから決まります (CTC で文を出すモデルでは付けません)。',
    ),
  ).toBeTruthy()
})
