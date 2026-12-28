import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { expect, test } from 'vitest'

import type { Profile, Source } from '../../api/types'
import { TargetChoice } from './TargetChoice'

const SOURCE: Source = {
  id: 's1',
  name: 'churn',
  path: '/work/churn.csv',
  loader: 'csv',
  kind: 'table',
  options: {},
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

// 部品が読むところだけを持つ分析の結果
const PROFILE = {
  columns: { age: { type: 'numeric' }, churned: { type: 'categorical' } },
  overview: { roles: {} },
} as unknown as Profile

/** 目的変数を選ぶと, 親が持つデータの目的変数を書き換えて描き直す */
function Harness({ target }: { target: string | null }) {
  const [source, setSource] = useState<Source>({ ...SOURCE, target })
  return (
    <TargetChoice
      source={source}
      profile={PROFILE}
      onTarget={(next) => setSource((prev) => ({ ...prev, target: next }))}
    />
  )
}

function renderChoice(target: string | null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <Harness target={target} />
    </QueryClientProvider>,
  )
}

test('目的変数を決めていなければ欄を開いたままにし, 選んでも欄を消さない', () => {
  renderChoice(null)
  const select = screen.getByRole('combobox', { name: '目的変数' })
  fireEvent.change(select, { target: { value: 'churned' } })
  expect(screen.getByRole('combobox', { name: '目的変数' })).toHaveValue('churned')
  expect(screen.queryByRole('button', { name: '変える' })).not.toBeInTheDocument()
})

test('決めた目的変数は 1 行にたたみ, 開けて閉じるとフォーカスが「変える」に戻る', () => {
  renderChoice('churned')
  expect(screen.queryByRole('combobox', { name: '目的変数' })).not.toBeInTheDocument()
  expect(screen.getByText('自動')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '変える' }))
  expect(screen.getByRole('combobox', { name: '目的変数' })).toHaveFocus()
  fireEvent.click(screen.getByRole('button', { name: '閉じる' }))
  const toggle = screen.getByRole('button', { name: '変える' })
  expect(toggle).toHaveFocus()
  expect(toggle).toHaveAttribute('aria-expanded', 'false')
})

test('目的変数を使わないデータ (クラスタリング) は, 目的変数の欄を出さず読み方だけを出す', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <TargetChoice source={SOURCE} profile={PROFILE} onTarget={() => {}} noTarget />
    </QueryClientProvider>,
  )
  expect(screen.queryByRole('combobox', { name: '目的変数' })).not.toBeInTheDocument()
  expect(screen.getByRole('combobox', { name: '読み方' })).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: '変える' })).not.toBeInTheDocument()
})

test('数値の配列は目的の列を選ばせず, 入力と正解の配列の名前を出す', () => {
  const profile = {
    columns: { path: { type: 'text' }, target: { type: 'text' } },
    overview: { roles: {} },
    items: {
      input: { name: 'x', shape: [1, 8, 8], channels: ['x'], stats: [], channel_axis: 0 },
      target: { name: 'y', shape: [1, 8, 8], channels: ['y'], stats: [], channel_axis: 0 },
    },
  } as unknown as Profile
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <TargetChoice
        source={{ ...SOURCE, kind: 'array', target: 'target' }}
        profile={profile}
        onTarget={() => {}}
      />
    </QueryClientProvider>,
  )
  expect(screen.getByText(/入力の配列/)).toHaveTextContent('入力の配列 x')
  expect(screen.getByText(/正解の配列/)).toHaveTextContent('正解の配列 y')
  expect(screen.queryByRole('combobox')).toBeNull()
  expect(screen.queryByRole('button', { name: '変える' })).toBeNull()
})

test('正解の配列が無い配列のデータは, 選び方を案内する', () => {
  const profile = {
    columns: {},
    overview: { roles: {} },
    items: { input: { name: 'x', shape: [1, 8, 8], channels: ['x'], stats: [], channel_axis: 0 } },
  } as unknown as Profile
  render(
    <QueryClientProvider client={new QueryClient()}>
      <TargetChoice
        source={{ ...SOURCE, kind: 'array', target: null }}
        profile={profile}
        onTarget={() => {}}
      />
    </QueryClientProvider>,
  )
  const note = screen.getByText(/正解の配列は選んでいません/)
  expect(note).toHaveTextContent('「調整する」の読み込みの設定の「正解の配列」で選びます')
  // 復元などでは正解が無くてもよいので, 注意の色にはしない
  expect(note.className).not.toMatch(/warning/)
})

test('目的変数を使わない問題から始めた配列では, 正解の配列を選ばせない', () => {
  const profile = {
    columns: {},
    overview: { roles: {} },
    items: { input: { name: 'x', shape: [1, 8, 8], channels: ['x'], stats: [], channel_axis: 0 } },
  } as unknown as Profile
  render(
    <QueryClientProvider client={new QueryClient()}>
      <TargetChoice
        source={{ ...SOURCE, kind: 'array', target: null }}
        profile={profile}
        onTarget={() => {}}
        noTarget
      />
    </QueryClientProvider>,
  )
  expect(screen.getByText(/入力の配列/)).toHaveTextContent('入力の配列 x')
  expect(screen.queryByText(/正解の配列/)).toBeNull()
})

/** ロボットの実演の分析の結果 (関節 6 つを 16 歩分. カメラ 2 台, 指示の文は 2 種類) */
const ROBOT = {
  episodes: 50,
  cameras: ['camera_top', 'camera_wrist'],
  state: ['j0', 'j1', 'j2', 'j3', 'j4', 'j5'],
  action: { names: ['j0', 'j1', 'j2', 'j3', 'j4', 'j5'], steps: 16 },
  recommended: { materials: [{ name: 'instruction', kind: 'text' }] },
}

test.each([
  [ROBOT, '2 台のカメラ、6 個の状態、指示の文'],
  // カメラを使わず, 指示が 1 種類だけなら, 状態だけが入力
  [{ ...ROBOT, cameras: [], recommended: {} }, '6 個の状態'],
])('ロボットの実演は, 目的変数を選ばせず, 入力と正解の行動を出す', (demonstrations, inputs) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <TargetChoice
        source={{ ...SOURCE, loader: 'lerobot', kind: 'image' }}
        profile={{ ...PROFILE, demonstrations } as unknown as Profile}
        onTarget={() => undefined}
      />
    </QueryClientProvider>,
  )
  expect(screen.queryByRole('combobox')).not.toBeInTheDocument()
  expect(screen.getByText(inputs)).toBeInTheDocument()
  expect(screen.getByText('6 個の行動 (j0、j1、j2 など) を 16 歩分')).toBeInTheDocument()
  expect(screen.getByText('50 本')).toBeInTheDocument()
})
