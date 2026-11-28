import { fireEvent, render, screen } from '@testing-library/react'
import { expect, test, vi } from 'vitest'

import { Shell } from '../test/stage'
import { NextStep } from './ui'

test('殻の下で nextStage があれば, 段階の名前のボタンを出して押すと nextStage で呼ぶ', () => {
  const onStageChange = vi.fn()
  render(
    <Shell onStageChange={onStageChange} nextStage="model">
      <NextStep />
    </Shell>,
  )
  fireEvent.click(screen.getByRole('button', { name: 'モデルの作成・選定の段階へ' }))
  expect(onStageChange).toHaveBeenCalledWith('model')
})

test('殻が学習・評価を渡せば, その名前のボタンを出す', () => {
  render(
    <Shell onStageChange={() => {}} nextStage="train">
      <NextStep />
    </Shell>,
  )
  expect(screen.getByRole('button', { name: '学習・評価の段階へ' })).toBeInTheDocument()
})

test('nextStage が null なら, ボタンも文も出さない', () => {
  const { container } = render(
    <Shell onStageChange={() => {}} nextStage={null}>
      <NextStep />
    </Shell>,
  )
  expect(container).toBeEmptyDOMElement()
})

test('nextStage を渡していなければ, ボタンを出さない', () => {
  const { container } = render(
    <Shell onStageChange={() => {}}>
      <NextStep />
    </Shell>,
  )
  expect(container).toBeEmptyDOMElement()
})

test('単独では, ボタンを出さずに次の段階を名前で書いた文だけを出す', () => {
  render(
    <Shell embedded={false}>
      <NextStep />
    </Shell>,
  )
  expect(screen.queryByRole('button')).not.toBeInTheDocument()
  expect(screen.getByText(/モデルの作成・選定の段階/)).toBeInTheDocument()
  expect(screen.getByText(/学習・評価の段階/)).toBeInTheDocument()
})
