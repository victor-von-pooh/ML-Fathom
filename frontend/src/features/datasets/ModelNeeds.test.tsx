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

test('学習済みのモデルの手順で書き出したデータセットは, モデルの名前とリビジョンを出す', () => {
  render(
    <ModelNeeds
      model={{
        inputs: [
          {
            name: 'input_features',
            shape: [null, 80, 3000],
            dtype: 'float32',
            feature_extractor: { model: 'openai/whisper-tiny', revision: null },
          },
        ],
        task: 'classification',
        target: 'label',
        classes: ['a', 'b'],
        outputs: 2,
      }}
    />,
  )
  expect(screen.getByText(/学習済みのモデル:/)).toHaveTextContent(
    '学習済みのモデル: openai/whisper-tiny (リビジョンの指定なし)',
  )
})

test('学習済みのモデルを使わないデータセットには, モデルの行を出さない', () => {
  render(<ModelNeeds model={model('classification', 3)} />)
  expect(screen.queryByText(/学習済みのモデル/)).toBeNull()
})

test('手元のディレクトリのモデルは, リビジョンの代わりにそう書く', () => {
  render(
    <ModelNeeds
      model={{
        inputs: [
          {
            name: 'input_values',
            shape: [null, 16000],
            dtype: 'float32',
            feature_extractor: { model: '~/models/wave', revision: null },
            local: true,
          },
        ],
        task: 'classification',
        target: 'label',
        classes: ['a', 'b'],
        outputs: 2,
      }}
    />,
  )
  expect(screen.getByText(/学習済みのモデル:/)).toHaveTextContent(
    '学習済みのモデル: ~/models/wave (手元のディレクトリのモデル)',
  )
})

test('数値の配列を出すデータセットは, 正解のチャンネル数と 1 件の正解の形を出す', () => {
  render(
    <ModelNeeds
      model={{
        inputs: [{ name: 'x', shape: [null, 2, 32, 32], dtype: 'float32' }],
        task: 'regression',
        target: 'target',
        classes: null,
        target_kind: 'array',
        target_shape: [2, 32, 32],
        outputs: 2,
      }}
    />,
  )
  expect(screen.getByText(/出す値:/)).toHaveTextContent(
    '出す値: 2 (正解の配列のチャンネル数。1 件の正解は [2, 32, 32])',
  )
})
