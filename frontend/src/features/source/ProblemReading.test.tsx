import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { ApiError, api } from '../../api/client'
import type { ProblemCheck, Recipe, Source } from '../../api/types'
import { clearDraft, readDraft, writeDraft } from '../../lib/drafts'
import { projectKey } from '../../lib/progress'
import { ProblemCard } from './ProblemCard'
import { ProblemReading } from './ProblemReading'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 問題の設定から始めたデータ (傘の決め方を 1 mm 以上で読んだもの) */
const SOURCE: Source = {
  id: 's1',
  name: '3 日後に折り畳み傘を持っていくか',
  path: '/work/jma.csv',
  loader: 'csv',
  kind: 'timeseries',
  options: { derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }] },
  target: 'umbrella',
  created_at: '2026-01-01T00:00:00',
  exists: true,
  problem: '/work/problem/problem.yaml',
}

const RECIPE: Recipe = {
  format_version: 1,
  target: 'umbrella',
  task: 'classification',
  steps: [],
  split: { method: 'time', valid: 0.15, test: 0.15, seed: 0 },
}

/** 部品を描く */
function renderReading(source: Source = SOURCE) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ProblemReading source={source} />
    </QueryClientProvider>,
  )
  return client
}

test('問題の設定で読み方が変わっていれば, 開いたときに自動で読み直して伝える', async () => {
  const reading = vi
    .spyOn(api, 'problemReading')
    .mockResolvedValueOnce({ changed: true })
    .mockResolvedValue({ changed: false })
  const reread = vi.spyOn(api, 'rereadProblem').mockResolvedValue({
    source: {
      ...SOURCE,
      options: { derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value: '5' }] },
    },
    notes: [],
    split: null,
  })
  renderReading()
  expect(
    await screen.findByText(
      '問題の設定で変えた読み方で、データを読み直しました。前処理の手順はそのまま残しています。',
    ),
  ).toBeTruthy()
  expect(reread).toHaveBeenCalledTimes(1)
  expect(reread).toHaveBeenCalledWith('s1')
  // 読み直した後に確認し直し, 変わっていなければ読み直さない
  await waitFor(() => expect(reading).toHaveBeenCalledTimes(2))
  expect(reread).toHaveBeenCalledTimes(1)
  expect(screen.queryByRole('button', { name: '新しい読み方で読み直す' })).toBeNull()
})

/** 書き出し先の欄と同じ鍵で, 書き出せるかを出す部品 (ProjectExport の代わり) */
function PlaceProbe({ fetchPlace }: { fetchPlace: () => Promise<{ ready: boolean }> }) {
  const place = useQuery({ queryKey: projectKey('s1'), queryFn: fetchPlace })
  if (!place.data) return null
  return <p>{place.data.ready ? '書き出せます' : '書き出せません'}</p>
}

test('開いた直後の書き出し先の取得が読み直しと重なっても, 読み直す前の「書き出せません」を残さない', async () => {
  vi.spyOn(api, 'problemReading')
    .mockResolvedValueOnce({ changed: true })
    .mockResolvedValue({ changed: false })
  // 読み直しより先に始まり, 読み直しの後に読み直す前の答えを返す最初の取得
  let answerFirst: (value: { ready: boolean }) => void = () => undefined
  const fetchPlace = vi
    .fn<() => Promise<{ ready: boolean }>>()
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          answerFirst = resolve
        }),
    )
    .mockResolvedValue({ ready: true })
  let finishReread: () => void = () => undefined
  vi.spyOn(api, 'rereadProblem').mockImplementation(
    () =>
      new Promise((resolve) => {
        finishReread = () => resolve({ source: SOURCE, notes: [], split: null })
      }),
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ProblemReading source={SOURCE} />
      <PlaceProbe fetchPlace={fetchPlace} />
    </QueryClientProvider>,
  )
  await screen.findByText('問題の設定で読み方が変わったので、データを読み直しています…')
  expect(fetchPlace).toHaveBeenCalledTimes(1)
  finishReread()
  await screen.findByText(
    '問題の設定で変えた読み方で、データを読み直しました。前処理の手順はそのまま残しています。',
  )
  // 最初の取得が読み直す前の答えを遅れて返しても, 取り直した答えを出す
  answerFirst({ ready: false })
  expect(await screen.findByText('書き出せます')).toBeTruthy()
  expect(screen.queryByText('書き出せません')).toBeNull()
  expect(fetchPlace).toHaveBeenCalledTimes(2)
})

test('録音を区間に分けて分割が替わったら伝え, 編集中のレシピの分割も, 選んでいなければ替える', async () => {
  const before = { method: 'random', valid: 0.15, test: 0.15, seed: 0 }
  const after = { ...before, method: 'group', column: 'file' }
  const note =
    '録音を短い区間に分ける読み方に変わったので、分割を「無作為」から「グループごと」 (列 file) に変えました。'
  vi.spyOn(api, 'problemReading')
    .mockResolvedValueOnce({ changed: true })
    .mockResolvedValue({ changed: false })
  vi.spyOn(api, 'rereadProblem').mockResolvedValue({
    source: SOURCE,
    notes: [],
    split: { before, after, note },
  })
  const steps = [{ op: 'drop_duplicates' }]
  writeDraft('s1', { ...RECIPE, steps, split: { ...before, valid: 0.3 } })
  renderReading()
  expect(
    await screen.findByText(new RegExp(`残しています。${note.replace(/[()]/g, '\\$&')}$`)),
  ).toBeTruthy()
  expect(readDraft('s1')).toEqual({ ...RECIPE, steps, split: { ...after, valid: 0.3 } })
  clearDraft('s1')
})

test('開いたまま 2 回目に読み方が変わっても, また自動で読み直す', async () => {
  const reading = vi
    .spyOn(api, 'problemReading')
    .mockResolvedValueOnce({ changed: true })
    .mockResolvedValueOnce({ changed: false })
    .mockResolvedValueOnce({ changed: true })
    .mockResolvedValue({ changed: false })
  const reread = vi
    .spyOn(api, 'rereadProblem')
    .mockResolvedValue({ source: SOURCE, notes: [], split: null })
  const client = renderReading()
  await waitFor(() => expect(reading).toHaveBeenCalledTimes(2))
  expect(reread).toHaveBeenCalledTimes(1)
  // 問題のカードの食い違いなどで確認し直すと, 変わっていればまた読み直す
  await client.invalidateQueries({ queryKey: ['problem-reading', 's1'] })
  await waitFor(() => expect(reread).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(reading).toHaveBeenCalledTimes(4))
  expect(reread).toHaveBeenCalledTimes(2)
})

test('読み方が変わっていなければ, 何も出さず読み直さない', async () => {
  const reading = vi.spyOn(api, 'problemReading').mockResolvedValue({ changed: false })
  const reread = vi.spyOn(api, 'rereadProblem')
  const { container } = render(
    <QueryClientProvider client={new QueryClient()}>
      <ProblemReading source={SOURCE} />
    </QueryClientProvider>,
  )
  await waitFor(() => expect(reading).toHaveBeenCalled())
  expect(reread).not.toHaveBeenCalled()
  expect(container.textContent).toBe('')
})

test('問題から始めていないデータは比べない', () => {
  const reading = vi.spyOn(api, 'problemReading')
  renderReading({ ...SOURCE, problem: null })
  expect(reading).not.toHaveBeenCalled()
})

test('自動の読み直しに失敗したら, 前の読み方のままと伝え, ボタンで読み直せる', async () => {
  vi.spyOn(api, 'problemReading').mockResolvedValue({ changed: true })
  const reread = vi
    .spyOn(api, 'rereadProblem')
    .mockRejectedValueOnce(new ApiError(422, '目的変数 umbrella がデータにありません。'))
    .mockResolvedValue({ source: SOURCE, notes: [], split: null })
  renderReading()
  expect(await screen.findByText('目的変数 umbrella がデータにありません。')).toBeTruthy()
  expect(
    screen.getByText(
      '問題の設定で読み方が変わったので読み直そうとしましたが、できませんでした。このままでは書き出せません。',
    ),
  ).toBeTruthy()
  // 失敗を繰り返さないよう, 自動では 1 度だけ
  expect(reread).toHaveBeenCalledTimes(1)
  fireEvent.click(screen.getByRole('button', { name: '新しい読み方で読み直す' }))
  await waitFor(() => expect(reread).toHaveBeenCalledTimes(2))
})

test('問題のカードは, 読み方の食い違いがあれば「食い違いはありません」を出さず, 読み方を確認し直す', async () => {
  const message =
    '問題の設定でデータの読み方が変わりましたが、このデータはまだ前の読み方で読んでいます。' +
    '新しい読み方で読み直すまで書き出せません。' +
    '読み直せなかったときは、画面の一番上の「新しい読み方で読み直す」を押してください。'
  const checked: ProblemCheck = {
    name: '傘',
    path: '/work/problem/problem.yaml',
    version: 'abc',
    changes: [],
    conflicts: [{ level: 'error', id: 'data.reading', message }],
    choices: [],
  }
  vi.spyOn(api, 'checkProblem').mockResolvedValue(checked)
  const client = new QueryClient()
  const invalidate = vi.spyOn(client, 'invalidateQueries')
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
  expect(await screen.findByText(message)).toBeTruthy()
  expect(screen.queryByText('問題との食い違いはありません。')).toBeNull()
  expect(
    (screen.getByRole('button', { name: '問題の設定に反映する' }) as HTMLButtonElement).disabled,
  ).toBe(true)
  await waitFor(() =>
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['problem-reading', 's1'] }),
  )
})
