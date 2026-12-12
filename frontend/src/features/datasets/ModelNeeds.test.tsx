import { render, screen } from '@testing-library/react'
import { expect, test } from 'vitest'

import { ModelNeeds } from './ModelNeeds'

function model(task: string | null, outputs: number) {
  return {
    inputs: [{ name: 'x', shape: [null, 7], dtype: 'float32' }],
    task,
    target: 'y',
    classes: task === 'classification' ? ['a', 'b', 'c'] : null,
    outputs,
  }
}

// 書き出した後の画面 (ModelHintsView) と同じ言い方で, 出す値の数を説明する
test.each([
  ['classification', '出す値: 3 (クラスの数)'],
  ['regression', '出す値: 2 (予測する列の数。列ごとに値を 1 つ出す)'],
  ['forecasting', '出す値: 2 (予測する列の数。列ごとに値を 1 つ出す)'],
  [null, '出す値: 2 (出す値の数)'],
])('出す値の数の説明はタスクに合わせる (%s)', (task, text) => {
  const outputs = task === 'classification' ? 3 : 2
  render(<ModelNeeds model={model(task, outputs)} />)
  expect(screen.getByText(text)).toBeInTheDocument()
})
