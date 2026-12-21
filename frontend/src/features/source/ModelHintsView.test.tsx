import { render, screen } from '@testing-library/react'
import { expect, test } from 'vitest'

import { ModelHintsView } from './ModelHintsView'

const HINTS = { input_shape: [7], input_dtype: 'float32', outputs: 3 }

test.each([
  ['classification', '最後の全結合の out_features (クラスの数)'],
  ['regression', '最後の全結合の out_features (予測する列の数。列ごとに値を 1 つ出す)'],
  ['forecasting', '最後の全結合の out_features (予測する列の数。列ごとに値を 1 つ出す)'],
  [undefined, '最後の全結合の out_features (出す値の数)'],
])('出力の幅の説明はタスクに合わせる (%s)', (task, note) => {
  render(<ModelHintsView hints={HINTS} task={task} />)
  expect(screen.getByText(note)).toBeInTheDocument()
})

test('回帰と時系列の予測では, 出力の幅をクラスの数と言わない', () => {
  render(<ModelHintsView hints={HINTS} task="forecasting" />)
  expect(screen.queryByText(/クラスの数/)).toBeNull()
})

test('既製のモデルの tokenizer の文は, 入力ごとに形と中身の配列の行を出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [128],
        input_dtype: 'int64',
        outputs: 3,
        inputs: [
          {
            name: 'input_ids',
            shape: [128],
            dtype: 'int64',
            row: 0,
            tokenizer: { model: 'org/bert', revision: null },
          },
          { name: 'attention_mask', shape: [128], dtype: 'int64', row: 1 },
        ],
      }}
      task="classification"
    />,
  )
  expect(screen.getByText('入力 input_ids の形')).toBeInTheDocument()
  expect(screen.getByText('入力 attention_mask の形')).toBeInTheDocument()
  expect(
    screen.getByText(
      'int64 (既製のモデル org/bert の tokenizer で付けたトークンの番号。中身の配列の 0 行目)',
    ),
  ).toBeInTheDocument()
  expect(
    screen.getByText('int64 (パディングの位置は 0、それ以外は 1。中身の配列の 1 行目)'),
  ).toBeInTheDocument()
  expect(screen.queryByText('入力の形')).toBeNull()
})
