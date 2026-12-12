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
