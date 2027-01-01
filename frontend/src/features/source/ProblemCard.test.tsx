import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import { Shell } from '../../test/stage'
import type { ProblemCheck, ProjectPlace, Recipe } from '../../api/types'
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

/** 正解が時間の区間の問題の設定から始めたレシピ (ML-Quest の下書きのまま) */
const SEGMENTS_RECIPE: Recipe = {
  format_version: 1,
  target: 'segments',
  task: 'none',
  steps: [],
  split: { method: 'random', valid: 0.15, test: 0.15, seed: 0 },
  target_steps: [{ op: 'segment_frames' }],
  item_steps: [
    { op: 'resample', rate: 16000 },
    { op: 'mix_channels', channels: 1 },
    { op: 'pretrained_feature_extractor', model: 'facebook/wav2vec2-base', seconds: 10 },
  ],
}

/** カードを描く */
function renderCard(
  notes?: string[],
  onRecipe: (recipe: Recipe) => void = () => undefined,
  recipe: Recipe = RECIPE,
  outdated = false,
) {
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <ProblemCard
        sourceId="s1"
        notes={notes}
        outdated={outdated}
        recipe={recipe}
        latest={recipe}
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

test('通知の後に読み込みの設定を変えたら, 通知をたたみ, 消さずに開いて読めるようにする', () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue(CHECKED)
  const text = '分割は、グループごとにしてあります。'
  renderCard([text], undefined, RECIPE, true)
  const notes = screen.getByRole('region', { name: '始めたときの通知' })
  expect(within(notes).getByText(/今の注意は「気付き」を見てください。/)).toBeTruthy()
  const details = within(notes).getByText(text).closest('details') as HTMLDetailsElement
  expect(details.open).toBe(false)
  fireEvent.click(within(details).getByText('始めたときの通知'))
  expect(details.open).toBe(true)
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
      '書き出すと、正解の文の列 transcription を、学習済みのモデル org/asr (リビジョンの指定なし) の tokenizer で長さ 128 の番号の並びにします。先頭と終わりに付く特別な番号は、書き出すときに学習済みのモデルから決まります (CTC で文を出すモデルでは付けません)。',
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
      '書き出すと、正解の文の列 transcription を、学習済みのモデル ./asr (手元のディレクトリのモデル) の tokenizer で長さ 64 の番号の並びにします (先頭に言語 japanese と課題 transcribe の番号を付けます)。先頭と終わりに付く特別な番号は、書き出すときに学習済みのモデルから決まります (CTC で文を出すモデルでは付けません)。',
    ),
  ).toBeTruthy()
})

test('正解が時間の区間の問題で書き出す前は, 問題の設定から来たそろえる秒と刻みで書き出すものを出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_segments: { column: 'segments', exported: null },
  })
  renderCard(undefined, undefined, SEGMENTS_RECIPE)
  const section = await screen.findByRole('region', { name: '区間の正解' })
  // 刻みの秒を書いていない手順は, ML-EDA の既定の 0.02 秒で数える
  expect(
    within(section).getByText(
      /書き出すと、音声を 10 秒にそろえ、区間の列 segments を 0\.02 秒の刻みごとのクラスにします。1 件の正解は 500 個の刻みです。/,
    ),
  ).toBeTruthy()
  expect(within(section).getByText(/学習用の分割に出た区間の種類を名前の順に/)).toBeTruthy()
})

test('正解が時間の区間の問題で長さをそろえる秒が無ければ, 刻みの数は秒から決まると伝える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_segments: { column: 'segments', exported: null },
  })
  renderCard(undefined, undefined, {
    ...SEGMENTS_RECIPE,
    target_steps: [{ op: 'segment_frames', step: 0.05 }],
    item_steps: [{ op: 'resample', rate: 16000 }],
  })
  const section = await screen.findByRole('region', { name: '区間の正解' })
  expect(
    within(section).getByText(
      /区間の列 segments を 0\.05 秒の刻みごとのクラスにします。刻みの数は、1 件ごとの前処理で音声をそろえる秒から決まります。/,
    ),
  ).toBeTruthy()
})

test('正解が時間の区間の問題で手順が無ければ, 手順を組むと書き出すものが出ると伝える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_segments: { column: 'segments', exported: null },
  })
  const { target_steps: _, ...recipe } = SEGMENTS_RECIPE
  renderCard(undefined, undefined, recipe)
  const section = await screen.findByRole('region', { name: '区間の正解' })
  expect(
    within(section).getByText(
      '区間の列は segments です。区間の正解の手順を組むと、書き出すものがここに出ます。',
    ),
  ).toBeTruthy()
})

test('正解が時間の区間の問題では, 書き出したデータセットの区間の正解を出し, 手順が違えば添える', async () => {
  const exported = {
    column: 'segments',
    classes: ['music', 'talk'],
    step: 0.02,
    seconds: 10,
    frames: 500,
  }
  const call = vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_segments: { column: 'segments', exported },
  })
  renderCard(undefined, undefined, SEGMENTS_RECIPE)
  const section = await screen.findByRole('region', { name: '区間の正解' })
  expect(
    within(section).getByText(/区間の正解 \(刻みごとのクラスの並び\) を持っています/),
  ).toBeTruthy()
  expect(within(section).getByText('music, talk')).toBeTruthy()
  expect(within(section).getByText('[500, 2]')).toBeTruthy()
  // 書き出したときと同じ手順なら, 違うとは言わない
  expect(within(section).queryByText(/書き出し直すと変わります/)).toBeNull()
  expect(call).toHaveBeenCalledWith('s1', SEGMENTS_RECIPE)
})

test('書き出した後にそろえる秒を変えると, 区間の正解は書き出し直すと変わると添える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_segments: {
      column: 'segments',
      exported: { column: 'segments', classes: ['talk'], step: 0.02, seconds: 10, frames: 500 },
    },
  })
  renderCard(undefined, undefined, {
    ...SEGMENTS_RECIPE,
    item_steps: [
      { op: 'resample', rate: 16000 },
      { op: 'pretrained_feature_extractor', model: 'facebook/wav2vec2-base', seconds: 5 },
    ],
  })
  const section = await screen.findByRole('region', { name: '区間の正解' })
  expect(within(section).getByText(/書き出し直すと変わります/)).toBeTruthy()
})

/** 正解が音声の問題の設定から始めたレシピ (ML-Quest の下書きのまま) */
const AUDIO_RECIPE: Recipe = {
  format_version: 1,
  target: 'clean',
  task: 'none',
  steps: [],
  split: { method: 'group', valid: 0.15, test: 0.15, seed: 0, column: 'clean' },
  target_steps: [{ op: 'align_audio' }],
  item_steps: [
    { op: 'resample', rate: 16000 },
    { op: 'mix_channels', channels: 1 },
    { op: 'fix_length', seconds: 4 },
  ],
}

test('正解が音声の問題で書き出す前は, 正解の音声の列と数と, そろえる値を出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_audio: { column: 'clean', files: 12, missing: 0, exported: null },
  })
  renderCard(undefined, undefined, AUDIO_RECIPE)
  const section = await screen.findByRole('region', { name: '音声の正解' })
  expect(
    within(section).getByText(
      '正解の音声の列は clean です。この列が指す 12 件の音声を正解として読み、入力の件にしていません。',
    ),
  ).toBeTruthy()
  expect(
    within(section).getByText(
      '書き出すと、正解の音声を入力と同じく 16,000 Hz、1 チャンネル、4 秒にそろえた波形にします。1 件の正解は入力と同じ形です。',
    ),
  ).toBeTruthy()
  // 見つからない音声が無ければ, その行は出さない
  expect(within(section).queryByText(/見つからない音声/)).toBeNull()
})

test('正解が音声の問題で見つからない音声があれば行の数を出し, 書き出せない前処理なら直し方を伝える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_audio: { column: 'clean', files: 10, missing: 2, exported: null },
  })
  renderCard(undefined, undefined, {
    ...AUDIO_RECIPE,
    item_steps: [{ op: 'resample', rate: 16000 }],
  })
  const section = await screen.findByRole('region', { name: '音声の正解' })
  expect(
    within(section).getByText(
      '見つからない音声を指す行が 2 行あります。その件は正解の無い件になります。',
    ),
  ).toBeTruthy()
  expect(within(section).getByText(/正解の音声の手順のままでは書き出せません/)).toBeTruthy()
})

test('正解が音声の問題で手順が無ければ, 手順を組むと書き出すものが出ると伝える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_audio: { column: 'clean', files: null, missing: null, exported: null },
  })
  const { target_steps: _, ...recipe } = AUDIO_RECIPE
  renderCard(undefined, undefined, recipe)
  const section = await screen.findByRole('region', { name: '音声の正解' })
  expect(within(section).getByText('正解の音声の列は clean です。')).toBeTruthy()
  expect(
    within(section).getByText('正解の音声の手順を組むと、書き出すものがここに出ます。'),
  ).toBeTruthy()
})

test('正解が音声の問題では, 書き出したデータセットの正解の音声を出し, 列が違えば添える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_audio: {
      column: 'clean',
      files: 12,
      missing: 0,
      exported: { column: 'clean', channels: 1, samples: 64000 },
    },
  })
  renderCard(undefined, undefined, AUDIO_RECIPE)
  const section = await screen.findByRole('region', { name: '音声の正解' })
  expect(within(section).getByText(/音声の正解 \(入力と同じ形の波形\) を持っています/)).toBeTruthy()
  expect(within(section).getByText('[1, 64000]')).toBeTruthy()
  expect(within(section).queryByText(/書き出し直すと変わります/)).toBeNull()
})

test('書き出した後にチャンネル数を変えると, 正解の音声は書き出し直すと変わると添える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_audio: {
      column: 'clean',
      files: 12,
      missing: 0,
      exported: { column: 'clean', channels: 1, samples: 64000 },
    },
  })
  renderCard(undefined, undefined, {
    ...AUDIO_RECIPE,
    item_steps: [
      { op: 'resample', rate: 16000 },
      { op: 'mix_channels', channels: 2 },
      { op: 'fix_length', seconds: 4 },
    ],
  })
  const section = await screen.findByRole('region', { name: '音声の正解' })
  expect(within(section).getByText(/書き出し直すと変わります/)).toBeTruthy()
})

const ARRAY_RECIPE: Recipe = {
  format_version: 1,
  target: 'target',
  task: 'regression',
  steps: [],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
  target_steps: [{ op: 'align_array' }],
  item_steps: [{ op: 'standardize_array' }],
}

test('正解が数値の配列の問題で書き出す前は, 正解の配列の列と, 書き出すと出ることを伝える', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_array: { column: 'target', exported: null },
  })
  renderCard(undefined, undefined, ARRAY_RECIPE)
  const section = await screen.findByRole('region', { name: '配列の正解' })
  expect(within(section).getByText(/正解の配列を指す列は target です/)).toBeTruthy()
  expect(
    within(section).getByText('学習のプロジェクトに書き出すと、書き出した正解の形がここに出ます。'),
  ).toBeTruthy()
})

test('正解が数値の配列の問題で書き出した後は, 1 件の正解の形と入力の標準化の値を出す', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    target_array: {
      column: 'target',
      exported: {
        column: 'target',
        shape: [2, 32, 32],
        channels: 2,
        input_scale: { center: [300, 0.01], scale: [11.5, 0.003] },
        dtype: 'float32',
        input_dtype: 'float32',
      },
    },
  })
  renderCard(undefined, undefined, ARRAY_RECIPE)
  const section = await screen.findByRole('region', { name: '配列の正解' })
  expect(within(section).getByText(/配列の正解を持っています/)).toBeTruthy()
  expect(within(section).getByText('[2, 32, 32]')).toBeTruthy()
  expect(within(section).getByText('平均 300, 0.01、標準偏差 11.5, 0.003')).toBeTruthy()
})

/** 表の列を入力データに足した, 音声のレシピ */
const COLUMN_RECIPE: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [{ op: 'standardize', columns: ['声の高さ'] }],
  split: { method: 'random', valid: 0.2, test: 0, seed: 0 },
  materials: [{ name: 'pitch', kind: 'table', columns: ['声の高さ'] }],
}

/** 書き出し先の様子 */
const PLACE: ProjectPlace = {
  project: '/work/project',
  dataset: '/work/project/data/dataset',
  state: 'missing',
  ready: true,
  reason: null,
  stale: false,
  stale_summary: null,
  code: { written: false, reflected: false },
}

/** ML-Studio の段階として, カードを描く */
function renderStage(recipe: Recipe, onStageChange?: (stage: string) => void) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Shell onStageChange={onStageChange}>
        <ProblemCard
          sourceId="s1"
          recipe={recipe}
          latest={recipe}
          onRecipe={() => undefined}
          onWritten={() => undefined}
        />
      </Shell>
    </QueryClientProvider>,
  )
}

/** 書き出し先の様子を読み終えて, 画面に出るまで待つ (出ないことを確かめる前に使う) */
async function settle(place: { mock: { results: { value: unknown }[] } }) {
  await act(async () => {
    await place.mock.results.at(-1)!.value
    await new Promise((resolve) => setTimeout(resolve, 20))
  })
}

test('入力データを足すと, 反映してから学習のコードを書き出し直すことを伝え, 反映すると, その場所へ移れる', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ ...CHECKED, differs: true })
  const place = vi.spyOn(api, 'project').mockResolvedValue(PLACE)
  const write = vi.spyOn(api, 'writeProblem').mockResolvedValue({
    recipe: COLUMN_RECIPE,
    changes: [],
    path: CHECKED.path,
  } as unknown as Awaited<ReturnType<typeof api.writeProblem>>)
  const onStageChange = vi.fn()
  renderStage(COLUMN_RECIPE, onStageChange)
  expect(await screen.findByText(/「問題の設定に反映する」を押してから/)).toBeInTheDocument()
  // 反映する前に前の段階へ移ると, 反映を忘れるので, 移るボタンは出さない
  expect(screen.queryByRole('button', { name: '問題の設定の段階へ' })).toBeNull()

  place.mockResolvedValue({ ...PLACE, code: { written: false, reflected: true } })
  fireEvent.click(screen.getByRole('button', { name: '問題の設定に反映する' }))
  const text = await screen.findByText(/足した入力データは使われません/)
  expect(write).toHaveBeenCalledTimes(1)
  expect(text.closest('[role="status"]')).not.toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '問題の設定の段階へ' }))
  expect(onStageChange).toHaveBeenCalledWith('problem')
})

test('ML-Fathom だけで開いたときは, 書き出し直すアプリの名前を伝え, 移るボタンを出さない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ ...CHECKED, differs: false })
  vi.spyOn(api, 'project').mockResolvedValue({
    ...PLACE,
    code: { written: false, reflected: true },
  })
  renderStage(COLUMN_RECIPE)
  expect(await screen.findByText(/ML-Pathfinder/)).toHaveTextContent('書き出し直してください。')
  expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
})

test('入力データを足していないか, コードが合っているときは, 学習のコードの案内を出さない', async () => {
  vi.spyOn(api, 'checkProblem').mockResolvedValue({ ...CHECKED, differs: false })
  const place = vi.spyOn(api, 'project').mockResolvedValue(PLACE)
  renderStage(RECIPE)
  expect(await screen.findByText('問題との食い違いはありません。')).toBeInTheDocument()
  await settle(place)
  expect(screen.queryByText(/学習のコード/)).toBeNull()
  cleanup()

  place.mockResolvedValue({ ...PLACE, code: { written: true, reflected: true } })
  renderStage(COLUMN_RECIPE)
  expect(await screen.findByText('問題との食い違いはありません。')).toBeInTheDocument()
  expect(place).toHaveBeenCalledTimes(2)
  await settle(place)
  expect(screen.queryByText(/学習のコード/)).toBeNull()
})

test('学習のコードを書き出せないレシピでは, 理由だけを出し, 書き出し直すようには伝えない', async () => {
  const message = 'このレシピでは、学習のコードを書き出せません。'
  vi.spyOn(api, 'checkProblem').mockResolvedValue({
    ...CHECKED,
    differs: true,
    conflicts: [{ level: 'warning', id: 'data.code', message }],
  })
  const place = vi.spyOn(api, 'project').mockResolvedValue(PLACE)
  renderStage(COLUMN_RECIPE)
  expect(await screen.findByText(message)).toBeInTheDocument()
  await settle(place)
  expect(screen.queryByText(/書き出し直してください/)).toBeNull()
  // 注意なので, 反映は止めない
  expect(screen.getByRole('button', { name: '問題の設定に反映する' })).toBeEnabled()
})
