import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, test, vi } from 'vitest'

import { api, ApiError } from '../../api/client'
import type { Profile, Projection, Scatter, Source } from '../../api/types'
import { ProjectionCard, ScatterCard } from './PointsCards'

// 図は描かず, 名前だけを出す (jsdom には canvas と ResizeObserver が無いため)
vi.mock('../../lib/chart', () => ({
  Chart: ({ label }: { label: string }) => <div role="img" aria-label={label} />,
}))

afterEach(() => {
  vi.restoreAllMocks()
})

const SOURCE = {
  id: 's1',
  name: 'churn.csv',
  path: '/data/churn.csv',
  loader: 'csv',
  kind: 'table',
  options: {},
  target: 'churn',
} as unknown as Source

const PROFILE = {
  columns: {
    tenure: { type: 'numeric', dtype: 'float64' },
    calls: { type: 'numeric', dtype: 'float64' },
    plan: { type: 'categorical', dtype: 'object' },
    churn: { type: 'boolean', dtype: 'object' },
  },
} as unknown as Profile

/** 散布図 (行を抜き出し, 欠けた行を除いたもの) */
const SCATTER: Scatter = {
  x: 'tenure',
  y: 'calls',
  points: [
    [1, 2, 'yes'],
    [3, 4, 'no'],
  ],
  color: {
    column: 'churn',
    kind: 'category',
    classes: [
      { value: 'yes', count: 1 },
      { value: 'no', count: 1 },
    ],
  },
  rows: 5000,
  used: 4990,
  missing: 10,
  shown: 2000,
  sampled: true,
}

function wrap(children: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{children}</QueryClientProvider>)
}

test('散布図は選ばれた組と理由を出し, 列を選び替えると選んだ組で描き直す', async () => {
  const scatter = vi.spyOn(api, 'scatter').mockImplementation((_id, pair) =>
    Promise.resolve(
      pair
        ? { suggestion: null, scatter: { ...SCATTER, x: pair.x, y: pair.y, color: null } }
        : {
            suggestion: { x: 'tenure', y: 'calls', color: 'churn', reason: '関係の強い列です。' },
            scatter: SCATTER,
          },
    ),
  )
  wrap(<ScatterCard source={SOURCE} profile={PROFILE} />)

  expect(await screen.findByText('関係の強い列です。')).toBeInTheDocument()
  expect(screen.getByLabelText('横軸')).toHaveValue('tenure')
  expect(screen.getByLabelText('色分け')).toHaveValue('churn')
  expect(screen.getByText('どちらかの値が欠けた 10 行を除いています。')).toBeInTheDocument()
  expect(
    screen.getByText('全 4,990 行のうち 2,000 行を抜き出して描いています。'),
  ).toBeInTheDocument()
  // 軸に選べるのは数の列だけ
  expect(screen.getByLabelText('横軸').querySelectorAll('option')).toHaveLength(2)

  fireEvent.change(screen.getByLabelText('色分け'), { target: { value: '' } })
  await waitFor(() =>
    expect(scatter).toHaveBeenLastCalledWith('s1', { x: 'tenure', y: 'calls', color: '' }),
  )
  await waitFor(() => expect(screen.queryByText('関係の強い列です。')).not.toBeInTheDocument())
})

test('散布図の組を選べないときも, 理由と列を選ぶ欄を出し, 2 つの軸を選ぶと描く', async () => {
  const scatter = vi.spyOn(api, 'scatter').mockImplementation((_id, pair) =>
    Promise.resolve(
      pair
        ? { suggestion: null, scatter: { ...SCATTER, x: pair.x, y: pair.y, color: null } }
        : {
            suggestion: { x: null, y: null, color: null, reason: '組を選べませんでした。' },
            scatter: null,
          },
    ),
  )
  wrap(<ScatterCard source={SOURCE} profile={PROFILE} />)

  expect(await screen.findByText('組を選べませんでした。')).toBeInTheDocument()
  expect(screen.getByLabelText('横軸')).toHaveValue('')
  expect(screen.getByText('横軸と縦軸の列を選ぶと描きます。')).toBeInTheDocument()

  // 片方だけでは求めず, 両方を選ぶと選んだ組で描く
  fireEvent.change(screen.getByLabelText('横軸'), { target: { value: 'tenure' } })
  expect(scatter).toHaveBeenCalledTimes(1)
  fireEvent.change(screen.getByLabelText('縦軸'), { target: { value: 'calls' } })
  await waitFor(() =>
    expect(scatter).toHaveBeenLastCalledWith('s1', { x: 'tenure', y: 'calls', color: '' }),
  )
  expect(await screen.findByRole('img', { name: 'tenure と calls の散布図' })).toBeInTheDocument()
})

test('最初の読み込みが失敗しても, 数の列が 2 つあれば列を選ぶ欄を出す', async () => {
  vi.spyOn(api, 'scatter').mockRejectedValue(new ApiError(500, '分析に失敗しました。'))
  wrap(<ScatterCard source={SOURCE} profile={PROFILE} />)

  expect(await screen.findByText('分析に失敗しました。')).toBeInTheDocument()
  expect(screen.getByLabelText('横軸')).toHaveValue('')
  expect(screen.getByLabelText('縦軸')).toHaveValue('')
})

test('数の列が 2 つ未満で組を選べなければ, 理由だけを出す', async () => {
  vi.spyOn(api, 'scatter').mockResolvedValue({
    suggestion: { x: null, y: null, color: null, reason: '数の列が 2 つ未満です。' },
    scatter: null,
  })
  const few = {
    columns: { tenure: { type: 'numeric', dtype: 'float64' } },
  } as unknown as Profile
  wrap(<ScatterCard source={SOURCE} profile={few} />)

  expect(await screen.findByText('数の列が 2 つ未満です。')).toBeInTheDocument()
  expect(screen.queryByLabelText('横軸')).not.toBeInTheDocument()
})

test('2 次元の図を描けない理由は, 赤いエラーにせず普通の文で出す', async () => {
  vi.spyOn(api, 'projection').mockRejectedValue(
    new ApiError(422, '使える数の列が 2 つ以上要ります。'),
  )
  wrap(<ProjectionCard source={SOURCE} />)

  expect(
    await screen.findByText('使える数の列が 2 つ以上要ります。'),
  ).toBeInTheDocument()
  expect(screen.queryByRole('alert')).not.toBeInTheDocument()
})

test('2 次元の図は分散の割合, 重みの大きい列, 除いた行の文を出す', async () => {
  const projection: Projection = {
    ...SCATTER,
    sampled: false,
    columns: ['tenure', 'calls', 'charges'],
    dropped: [],
    axes: [
      { explained: 0.5, loadings: [{ column: 'tenure', weight: 0.7 }] },
      { explained: 0.3, loadings: [{ column: 'charges', weight: -0.9 }] },
    ],
    notes: ['使う列に欠けた値のある 10 行を除きました。'],
  }
  vi.spyOn(api, 'projection').mockResolvedValue(projection)
  wrap(<ProjectionCard source={SOURCE} />)

  expect(
    await screen.findByText(/2 つの軸で、元のばらつきの\s*80%\s*を表しています/),
  ).toBeInTheDocument()
  expect(screen.getByText('tenure (+0.70)')).toBeInTheDocument()
  expect(screen.getByText(/点の色は目的変数 churn のクラスです/)).toBeInTheDocument()
  expect(screen.getByText('charges (-0.90)')).toBeInTheDocument()
  expect(screen.getByText('使う列に欠けた値のある 10 行を除きました。')).toBeInTheDocument()
})
