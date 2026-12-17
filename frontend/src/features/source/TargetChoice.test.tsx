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
