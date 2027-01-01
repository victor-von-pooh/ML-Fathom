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

test('学習済みのモデルの tokenizer の文は, 入力ごとに形と中身の配列の行を出す', () => {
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
      'int64 (学習済みのモデル org/bert の tokenizer で付けたトークンの番号。中身の配列の 0 行目)',
    ),
  ).toBeInTheDocument()
  expect(
    screen.getByText('int64 (パディングの位置は 0、それ以外は 1。中身の配列の 1 行目)'),
  ).toBeInTheDocument()
  expect(screen.queryByText('入力の形')).toBeNull()
})

test('学習済みのモデルの特徴の抽出の音声は, 入力が 1 つでも名前とリビジョンを出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [80, 3000],
        input_dtype: 'float32',
        outputs: 2,
        inputs: [
          {
            name: 'input_features',
            shape: [80, 3000],
            dtype: 'float32',
            feature_extractor: { model: 'openai/whisper-tiny', revision: 'b'.repeat(40) },
          },
        ],
      }}
      task="classification"
    />,
  )
  expect(screen.getByText('入力の形')).toBeInTheDocument()
  expect(screen.getByText('学習済みのモデル')).toBeInTheDocument()
  expect(screen.getByText('openai/whisper-tiny')).toBeInTheDocument()
  const note = screen.getByText(/音声から特徴を取り出したモデル/)
  expect(note).toHaveTextContent(`リビジョン ${'b'.repeat(40)}。`)
  expect(note).toHaveTextContent(
    'モデルの作成・選定の段階で、学習済みの重みを読む部品の model_name と revision にこの名前とリビジョンが自動で入り',
  )
  expect(note).not.toHaveTextContent('コミットのハッシュではない')
})

test('学習済みのモデルの画像の前処理で書き出したデータセットは, 画像を前処理したモデルを出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [3, 224, 224],
        input_dtype: 'float32',
        outputs: null,
        inputs: [
          {
            name: 'pixel_values',
            shape: [3, 224, 224],
            dtype: 'float32',
            image_processor: {
              model: 'nlpconnect/vit-gpt2-image-captioning',
              revision: 'c'.repeat(40),
            },
          },
        ],
      }}
      task="none"
    />,
  )
  expect(screen.getByText('nlpconnect/vit-gpt2-image-captioning')).toBeInTheDocument()
  expect(screen.getByText(/画像を前処理したモデル/)).toHaveTextContent(
    `リビジョン ${'c'.repeat(40)}。画像を前処理したモデル。`,
  )
})

test('マスクを書いた音声は入力ごとの行を出し, リビジョンがハッシュでなければ注意を添える', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [16000],
        input_dtype: 'float32',
        outputs: 2,
        inputs: [
          {
            name: 'input_values',
            shape: [16000],
            dtype: 'float32',
            row: 0,
            feature_extractor: { model: 'org/wave', revision: 'main' },
          },
          { name: 'attention_mask', shape: [16000], dtype: 'float32', row: 1 },
        ],
      }}
      task="classification"
    />,
  )
  expect(
    screen.getByText('float32 (学習済みのモデル org/wave で取り出した特徴。中身の配列の 0 行目)'),
  ).toBeInTheDocument()
  expect(screen.getByText(/音声から特徴を取り出したモデル/)).toHaveTextContent(
    'リビジョン main。音声から特徴を取り出したモデル。モデルの作成・選定の段階で、学習済みの重みを読む部品の model_name と revision にこの名前とリビジョンが自動で入り、保存の前に食い違いを確かめる。リビジョンがコミットのハッシュではないので、配布元が更新すると学習と推論で前処理が変わることがある。',
  )
})

test('手元のディレクトリのモデルは, そう書き, 配布元の更新の注意を出さない', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [80, 3000],
        input_dtype: 'float32',
        outputs: 2,
        inputs: [
          {
            name: 'input_features',
            shape: [80, 3000],
            dtype: 'float32',
            feature_extractor: { model: '/models/whisper', revision: null },
            local: true,
          },
        ],
      }}
      task="classification"
    />,
  )
  const note = screen.getByText(/音声から特徴を取り出したモデル/)
  expect(note).toHaveTextContent('手元のディレクトリのモデル。')
  expect(note).toHaveTextContent('model_name にこのディレクトリが自動で入り')
  expect(note).not.toHaveTextContent('リビジョンの指定なし')
  expect(note).not.toHaveTextContent('配布元が更新すると')
})

test('正解の文の手順で書き出したものは, 正解の文の列, tokenizer, 先頭の番号, 長さを出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [80, 3000],
        input_dtype: 'float32',
        outputs: 51865,
        target_text: {
          column: 'transcription',
          model: 'openai/whisper-tiny',
          revision: 'main',
          local: false,
          length: 128,
          prefix: [50258, 50266, 50359, 50363],
          language: 'japanese',
          task: 'transcribe',
          vocabulary: 51865,
        },
      }}
    />,
  )
  expect(screen.getByText('正解の文の列')).toBeInTheDocument()
  expect(screen.getByText('transcription')).toBeInTheDocument()
  expect(screen.getByText('openai/whisper-tiny')).toBeInTheDocument()
  expect(screen.getByText(/配布元が更新すると正解の番号が変わる/)).toBeInTheDocument()
  expect(screen.getByText('[50258, 50266, 50359, 50363]')).toBeInTheDocument()
  expect(screen.getByText(/言語 japanese、課題 transcribe の番号を含む/)).toBeInTheDocument()
  expect(screen.getByText('128')).toBeInTheDocument()
  expect(
    screen.getByText('文を出す層の out_features (正解の tokenizer の語彙の数)'),
  ).toBeInTheDocument()
})

test('区間の正解の手順で書き出したものは, 区間のクラスと刻みの秒と 1 件の正解の形を出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [1, 48000],
        input_dtype: 'float32',
        outputs: 2,
        inputs: [{ name: 'x', shape: [1, 48000], dtype: 'float32' }],
        target_segments: {
          column: 'segments',
          classes: ['music', 'speech'],
          step: 0.02,
          seconds: 3,
          frames: 150,
        },
      }}
      task="none"
    />,
  )
  expect(screen.getByRole('row', { name: /区間のクラス music, speech/ })).toBeInTheDocument()
  expect(
    screen.getByRole('row', { name: /刻みの秒 0.02 3 秒にそろえた音声を 150 個の刻みに分けた。/ }),
  ).toBeInTheDocument()
  expect(screen.getByRole('row', { name: /1 件の正解 \[150, 2\]/ })).toBeInTheDocument()
  expect(
    screen.getByText(
      '刻みごとにクラスの値を出す層の out_features (区間のクラスの数。学習済みの音声のモデルでは num_labels)',
    ),
  ).toBeInTheDocument()
})

test('正解の配列の手順で書き出したものは, 正解の形と入力の標準化の値を出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [2, 32, 32],
        input_dtype: 'float32',
        outputs: 2,
        target_array: {
          column: 'target',
          shape: [2, 32, 32],
          channels: 2,
          input_scale: { center: [300, 0.01], scale: [11.5, 0.003] },
          dtype: 'float32',
          input_dtype: 'float32',
        },
      }}
      task="regression"
    />,
  )
  expect(screen.getByText('[2, 32, 32]')).toBeInTheDocument()
  expect(screen.getByText('平均 300, 0.01、標準偏差 11.5, 0.003')).toBeInTheDocument()
  // 出力の幅は, 列の数でなくチャンネル数と説明する
  expect(
    screen.getByText('配列を出す層の出力のチャンネル数 (正解のチャンネル数)'),
  ).toBeInTheDocument()
  expect(screen.queryByText(/予測する列の数/)).toBeNull()
})

test('複素数の配列で書き出したものは, 入力の型を complex64 と出す', () => {
  render(
    <ModelHintsView
      hints={{
        input_shape: [1, 32],
        input_dtype: 'complex64',
        outputs: 1,
        target_array: {
          column: 'target',
          shape: [1, 32],
          channels: 1,
          input_scale: { center: [0], scale: [3] },
          dtype: 'complex64',
          input_dtype: 'complex64',
        },
      }}
      task="regression"
    />,
  )
  expect(screen.getByText('complex64 (複素数)')).toBeInTheDocument()
  expect(screen.queryByText(/float32/)).toBeNull()
  expect(screen.queryByText(/平均を引いて/)).toBeNull()
})
