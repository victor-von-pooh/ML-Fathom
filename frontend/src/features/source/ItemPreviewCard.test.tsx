import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { AudioPreviewItem, ItemPreview, Recipe } from '../../api/types'
import type { ArrayViewData } from '../../components/array-view-utils'
import { ItemPreviewCard } from './ItemPreviewCard'

afterEach(() => {
  vi.restoreAllMocks()
})

/** 音声の前か後の 1 件 */
function sound(rate: number, channels: number, src: string): AudioPreviewItem {
  return {
    sample_rate: rate,
    channels,
    duration: 1,
    seconds: 1,
    truncated: false,
    waveform: { min: [-0.5, -0.1], max: [0.5, 0.1] },
    src,
  }
}

const RECIPE: Recipe = {
  format_version: 1,
  target: 'label',
  task: 'classification',
  steps: [],
  item_steps: [{ op: 'resample', rate: 8000 }],
  split: { method: 'random', valid: 0.2 },
}

test('音声は選んだ 1 件の前と後を, 再生の部品と波形で並べる', async () => {
  const preview: ItemPreview = {
    fit_rows: 6,
    items: [
      {
        index: 2,
        label: 'dog',
        shape: [1, 8000],
        before: sound(16000, 2, 'data:audio/wav;base64,AAA'),
        after: sound(8000, 1, 'data:audio/wav;base64,BBB'),
      },
      {
        index: 5,
        label: 'cat',
        shape: [1, 8000],
        before: sound(44100, 1, 'data:audio/wav;base64,CCC'),
        after: sound(8000, 1, 'data:audio/wav;base64,DDD'),
      },
    ],
  }
  const call = vi.spyOn(api, 'itemPreview').mockResolvedValue(preview)
  const client = new QueryClient()
  const { container } = render(
    <QueryClientProvider client={client}>
      <ItemPreviewCard sourceId="s1" kind="audio" recipe={RECIPE} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '数件で試す' }))
  expect(await screen.findByRole('img', { name: /#2 の手順の前の波形/ })).toBeInTheDocument()
  expect(call).toHaveBeenCalledWith('s1', RECIPE)
  expect(screen.getByRole('img', { name: /#2 の手順の後の波形/ })).toBeInTheDocument()
  expect(screen.getByText(/16,000 Hz · 2 チャンネル/)).toBeInTheDocument()
  expect(screen.getByText('後 (形 (1, 8000))')).toBeInTheDocument()
  expect(screen.getByText(/先頭の 5 秒まで/)).toBeInTheDocument()
  const sources = () =>
    Array.from(container.querySelectorAll('audio')).map((item) => item.getAttribute('src'))
  expect(sources()).toEqual(['data:audio/wav;base64,AAA', 'data:audio/wav;base64,BBB'])

  // 件を変えると, その件の前と後
  const select = within(container).getByRole('combobox')
  fireEvent.change(select, { target: { value: '1' } })
  expect(sources()).toEqual(['data:audio/wav;base64,CCC', 'data:audio/wav;base64,DDD'])
  expect(screen.getByText(/44,100 Hz · 1 チャンネル/)).toBeInTheDocument()
})

test('学習済みのモデルの特徴の抽出の後は, 鳴らさずに特徴とモデルの名前とリビジョンを出す', async () => {
  const before = sound(8000, 1, 'data:audio/wav;base64,AAA')
  const preview: ItemPreview = {
    fit_rows: 6,
    items: [
      {
        index: 2,
        label: 'dog',
        shape: [80, 3000],
        before,
        after: {
          features: {
            model: 'openai/whisper-tiny',
            revision: 'a'.repeat(40),
            sampling_rate: 16000,
            local: false,
          },
          image: 'data:image/png;base64,MEL',
        },
      },
      {
        index: 5,
        label: 'cat',
        shape: [2, 8000],
        before,
        after: {
          features: { model: './wave', revision: null, sampling_rate: 16000, local: true },
          waveform: {
            sample_rate: 16000,
            channels: 1,
            seconds: 0.5,
            waveform: { min: [-1, -0.2], max: [1, 0.2] },
          },
          valid_seconds: 0.25,
        },
      },
    ],
  }
  vi.spyOn(api, 'itemPreview').mockResolvedValue(preview)
  const client = new QueryClient()
  const { container } = render(
    <QueryClientProvider client={client}>
      <ItemPreviewCard sourceId="s1" kind="audio" recipe={RECIPE} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '数件で試す' }))

  // メルスペクトログラムは画像で, 後は鳴らさない
  const image = await screen.findByRole('img', { name: '#2 の手順の後の特徴' })
  expect(image).toHaveAttribute('src', 'data:image/png;base64,MEL')
  expect(screen.getByText('openai/whisper-tiny')).toBeInTheDocument()
  expect(screen.getByText(/で取り出した特徴です/)).toHaveTextContent(
    `学習済みのモデル openai/whisper-tiny で取り出した特徴です (リビジョン ${'a'.repeat(40)}、標本化の周波数 16,000 Hz)。音ではないので再生しません。`,
  )
  expect(screen.getByText('前の再生と波形は先頭の 5 秒までです。')).toBeInTheDocument()
  const sources = () =>
    Array.from(container.querySelectorAll('audio')).map((item) => item.getAttribute('src'))
  expect(sources()).toEqual(['data:audio/wav;base64,AAA'])

  // 波形のまま受けるモデルは波形と, パディングを除いた長さ
  fireEvent.change(within(container).getByRole('combobox'), { target: { value: '1' } })
  expect(screen.getByRole('img', { name: /#5 の手順の後の波形/ })).toBeInTheDocument()
  expect(screen.getByText(/パディングを除いた長さは 0\.25 秒/)).toBeInTheDocument()
  expect(screen.getByText(/で取り出した特徴です/)).toHaveTextContent(
    '学習済みのモデル ./wave で取り出した特徴です (手元のディレクトリのモデル、標本化の周波数 16,000 Hz)。',
  )
  expect(sources()).toEqual(['data:audio/wav;base64,AAA'])
})

test('試せない理由があれば, 数件で試すを押せず理由を読み上げる', () => {
  const call = vi.spyOn(api, 'itemPreview')
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <p id="reasons">1 件ごとの前処理の手順 1 (resample) の rate は 192000 以下にしてください</p>
      <ItemPreviewCard sourceId="s1" kind="audio" recipe={RECIPE} reasons="reasons" />
    </QueryClientProvider>,
  )
  const button = screen.getByRole('button', { name: '数件で試す' })
  expect(button).toBeDisabled()
  expect(button).toHaveAccessibleDescription(/rate は 192000 以下/)
  fireEvent.click(button)
  expect(call).not.toHaveBeenCalled()
})

/** 2×2 の配列の切り口 (チャンネルは 2 つ) */
function field(low: number, high: number): ArrayViewData {
  return {
    form: 'array',
    shape: [2, 2, 2],
    channels: ['x0', 'x1'],
    view: 'grid',
    slice: null,
    values: [
      [low, high],
      [high, low],
    ],
    min: low,
    max: high,
    reduced: false,
  }
}

test('複素数の配列は, 前処理の前と後の両方で大きさと位相を選べる', async () => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  const wave = (channel: number, high: number): ArrayViewData => ({
    ...(channel % 2 ? field(-Math.PI, Math.PI) : field(0, high)),
    channels: ['x の大きさ', 'x の位相'],
    shape: [1, 2, 2],
    part: channel % 2 ? 'phase' : 'magnitude',
  })
  const call = vi
    .spyOn(api, 'itemPreview')
    .mockImplementation(async (_id, _recipe, _count, view) => ({
      fit_rows: 20,
      items: [
        {
          index: 3,
          label: 'y[3]',
          shape: [1, 2, 2],
          before: wave(view?.channel ?? 0, 30),
          after: wave(view?.channel ?? 0, 2),
        },
      ],
    }))
  const recipe: Recipe = { ...RECIPE, item_steps: [{ op: 'standardize_array' }] }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ItemPreviewCard sourceId="s1" kind="array" recipe={recipe} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '数件で試す' }))
  expect(await screen.findByText('値の範囲 0 から 30')).toBeInTheDocument()
  expect(screen.getByText('値の範囲 0 から 2')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'x の位相' }))
  // 位相の図は, 前も後も -π から π の一周の色で塗る
  expect(
    await screen.findAllByText(
      '位相 (ラジアン)。-π と π は同じ向きです。大きさが 0 に近い所の位相には意味がありません。',
    ),
  ).toHaveLength(2)
  expect(call).toHaveBeenLastCalledWith('s1', recipe, 8, { channel: 1, slice: [] })
  expect(screen.getAllByText('-π')).toHaveLength(2)
})

test('数値の配列は前と後を並べ, チャンネルを選び直すと同じ手順で試し直す', async () => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  const call = vi
    .spyOn(api, 'itemPreview')
    .mockImplementation(async (_id, _recipe, _count, view) => {
      const second = view?.channel === 1
      return {
        fit_rows: 20,
        items: [
          {
            index: 3,
            label: 'y[3]',
            shape: [2, 2, 2],
            before: field(second ? 0.01 : 300, second ? 0.02 : 320),
            after: field(-1, 1),
          },
        ],
      }
    })
  const recipe: Recipe = { ...RECIPE, item_steps: [{ op: 'standardize_array' }] }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ItemPreviewCard sourceId="s1" kind="array" recipe={recipe} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '数件で試す' }))
  expect(await screen.findByRole('group', { name: '前の濃淡' })).toBeInTheDocument()
  expect(screen.getByRole('group', { name: '後の濃淡' })).toBeInTheDocument()
  expect(screen.getByText('値の範囲 300 から 320')).toBeInTheDocument()
  expect(call).toHaveBeenLastCalledWith('s1', recipe, 8, { channel: 0, slice: [] })
  // 前のチャンネルを替えると, 試した手順のまま見せるチャンネルだけを替えて読み直す
  fireEvent.click(screen.getByRole('button', { name: 'x1' }))
  expect(await screen.findByText('値の範囲 0.01 から 0.02')).toBeInTheDocument()
  expect(call).toHaveBeenLastCalledWith('s1', recipe, 8, { channel: 1, slice: [] })
})

test('格子を粗くした立体は, 前の切り口と同じ場所が後の何番目かを伝える', async () => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  const volume = (size: number, place: number): ArrayViewData => ({
    ...field(0, 1),
    channels: ['x0'],
    shape: [1, size, 2, 2],
    slice: [place],
  })
  const call = vi
    .spyOn(api, 'itemPreview')
    .mockImplementation(async (_id, _recipe, _count, view) => {
      const place = view?.slice[0] ?? 0
      return {
        fit_rows: 20,
        items: [
          {
            index: 3,
            label: 'y[3]',
            shape: [1, 4, 2, 2],
            before: volume(8, place),
            after: volume(4, Math.floor(place / 2)),
          },
        ],
      }
    })
  const recipe: Recipe = { ...RECIPE, item_steps: [{ op: 'coarsen_array', cells: [2, 1, 1] }] }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ItemPreviewCard sourceId="s1" kind="array" recipe={recipe} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '数件で試す' }))
  const slider = await screen.findByRole('slider')
  // 番号が同じ間は, 何も足さない
  expect(screen.queryByText(/前と同じ場所です/)).not.toBeInTheDocument()
  fireEvent.change(slider, { target: { value: '7' } })
  expect(await screen.findByText('前と同じ場所です (軸 1 の位置 3 / 3)。')).toBeInTheDocument()
  expect(call).toHaveBeenLastCalledWith('s1', recipe, 8, { channel: 0, slice: [7] })
})

test('形を変えない手順では, 切り口を読み直す間も同じ場所の案内を出さない', async () => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  const volume: ArrayViewData = {
    ...field(0, 1),
    channels: ['x0'],
    shape: [1, 8, 2, 2],
    slice: [0],
  }
  const call = vi
    .spyOn(api, 'itemPreview')
    .mockResolvedValueOnce({
      fit_rows: 20,
      items: [{ index: 3, label: 'y[3]', shape: volume.shape, before: volume, after: volume }],
    })
    // 2 回目の返事は来ないまま
    .mockReturnValueOnce(new Promise(() => {}))
  const recipe: Recipe = { ...RECIPE, item_steps: [{ op: 'standardize_array' }] }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ItemPreviewCard sourceId="s1" kind="array" recipe={recipe} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '数件で試す' }))
  fireEvent.change(await screen.findByRole('slider'), { target: { value: '5' } })
  await waitFor(() =>
    expect(call).toHaveBeenLastCalledWith('s1', recipe, 8, { channel: 0, slice: [5] }),
  )
  expect(screen.getByText('5 / 7')).toBeInTheDocument()
  expect(screen.getByRole('group', { name: '後の濃淡' })).toBeInTheDocument()
  expect(screen.queryByText(/前と同じ場所です/)).not.toBeInTheDocument()
})
