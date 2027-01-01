import { useId } from 'react'

import type { ModelHintInput, ModelHints } from '../../api/types'
import { type PretrainedUse, isPinned, pretrainedUse, revisionLabel } from '../../lib/pretrained'
import { STAGE_NAMES } from '../../lib/stage'
import {
  dtypeText,
  targetArrayRows,
  targetAudioRows,
  targetSegmentRows,
  targetTextRows,
} from '../../lib/targetSteps'

/** 学習済みのモデルの使い方ごとの説明 (「学習済みのモデル」の行) */
const PRETRAINED_ROLES: Record<PretrainedUse['role'], string> = {
  tokenizer: '文をトークンの番号にしたモデル。',
  feature_extractor: '音声から特徴を取り出したモデル。',
  image_processor: '画像を前処理したモデル。',
}

/** 入力ごとの説明 (型と, 何の番号か, 中身の配列のどの行か) */
function inputNote(input: ModelHintInput) {
  const parts: string[] = []
  if (input.tokenizer) {
    parts.push(`学習済みのモデル ${input.tokenizer.model} の tokenizer で付けたトークンの番号`)
  } else if (input.feature_extractor) {
    parts.push(`学習済みのモデル ${input.feature_extractor.model} で取り出した特徴`)
  } else if (input.image_processor) {
    parts.push(`学習済みのモデル ${input.image_processor.model} で前処理した画像`)
  } else if (input.name === 'attention_mask') {
    parts.push('パディングの位置は 0、それ以外は 1')
  }
  if (input.row !== undefined) parts.push(`中身の配列の ${input.row} 行目`)
  return parts.length ? `${input.dtype} (${parts.join('。')})` : input.dtype
}

/**
 * 書き出したデータセットに合わせてモデルを組むときの数
 *
 * ML-CreateArchitecture でモデルを組むとき, 入力の形, 語彙の大きさ, 出力の
 * 幅をデータセットに合わせる必要がある (自動ではつながないので, 数を出す)
 */
export function ModelHintsView({
  hints,
  anomaly = false,
  uplift = false,
  price = false,
  demand = false,
  task,
}: {
  hints: ModelHints
  /** dataset.yaml のタスク (出力の幅の説明を, 分類はクラスの数, 回帰と時系列の予測は予測する列の数にする) */
  task?: unknown
  /** 異常の検知のデータセットか (出力の幅は入力を作り直す値の数) */
  anomaly?: boolean
  /** 効果の見積もりのデータセットか (出力の幅は, 処置したときとしないときの予測のそれぞれが出す値の数) */
  uplift?: boolean
  /** 価格の最適化のデータセットか (出力の幅は売れた数の予測の値の数) */
  price?: boolean
  /** 需要の予測と発注のデータセットか (出力の幅は分位点の水準 1 つあたりの値の数) */
  demand?: boolean
}) {
  const id = useId()
  // 入力が 2 つ以上 (学習済みのモデルの tokenizer の文の input_ids と
  // attention_mask, マスクを書いた音声の input_values と attention_mask)
  // なら入力ごとに 1 行
  const inputs = hints.inputs ?? []
  const rows: [string, string, string][] =
    inputs.length > 1
      ? inputs.map((input) => [
          `入力 ${input.name} の形`,
          `[バッチ, ${input.shape.join(', ')}]`,
          inputNote(input),
        ])
      : [
          [
            '入力の形',
            `[バッチ, ${hints.input_shape.join(', ')}]`,
            hints.input_dtype === 'int64' ? 'int64 (語の番号)' : dtypeText(hints.input_dtype),
          ],
        ]
  // 学習済みのモデルの手順で書き出したなら, 使ったモデルの名前とリビジョン
  // (入力が 1 つでも出す. モデルの作成・選定の段階が学習済みの重みを読む部品に
  // 自動で埋めるものを, ここで確かめられるように)
  const pretrained = pretrainedUse(inputs)
  if (pretrained) {
    const { model, revision } = pretrained.source
    const { local } = pretrained
    rows.push([
      '学習済みのモデル',
      model,
      [
        `${revisionLabel(revision, local)}。`,
        PRETRAINED_ROLES[pretrained.role],
        local
          ? `${STAGE_NAMES.model}の段階で、学習済みの重みを読む部品の model_name にこのディレクトリが自動で入り、保存の前に食い違いを確かめる。`
          : `${STAGE_NAMES.model}の段階で、学習済みの重みを読む部品の model_name と revision にこの名前とリビジョンが自動で入り、保存の前に食い違いを確かめる。`,
        local || isPinned(revision)
          ? ''
          : 'リビジョンがコミットのハッシュではないので、配布元が更新すると学習と推論で前処理が変わることがある。',
      ].join(''),
    ])
  }
  if (hints.vocabulary !== undefined) {
    rows.push([
      '語彙の大きさ',
      String(hints.vocabulary),
      '埋め込み層の num_embeddings。0 は埋め草、1 は語彙に無い語。[CLS] などの特殊トークンを足す場合は、その数も足す。',
    ])
  }
  if (hints.target_text) rows.push(...targetTextRows(hints.target_text))
  if (hints.target_segments) rows.push(...targetSegmentRows(hints.target_segments))
  if (hints.target_audio) rows.push(...targetAudioRows(hints.target_audio))
  if (hints.target_array) rows.push(...targetArrayRows(hints.target_array))
  if (hints.outputs !== null) {
    rows.push([
      '出力の幅',
      String(hints.outputs),
      hints.target_text
        ? '文を出す層の out_features (正解の tokenizer の語彙の数)'
        : hints.target_segments
          ? '刻みごとにクラスの値を出す層の out_features (区間のクラスの数。学習済みの音声のモデルでは num_labels)'
          : hints.target_audio
            ? '波形を出す層の出力のチャンネル数 (入力と同じチャンネル数)'
            : hints.target_array
              ? '配列を出す層の出力のチャンネル数 (正解のチャンネル数)'
              : anomaly
                ? '最後の全結合の out_features (オートエンコーダーのモデルが入力を作り直す値の数。学習に使う列の数と同じ)'
                : uplift
                  ? '最後の全結合の out_features (処置したときの予測と、しないときの予測で、それぞれ 1 つの値を出す)'
                  : price
                    ? '最後の全結合の out_features (販売数の予測を 1 つ。値段の列は入力の最後)'
                    : demand
                      ? `分位点の水準 1 つあたりの値の数。最後の全結合の out_features はこれに学ぶ水準の数 (${STAGE_NAMES.problem}の段階で決める) をかけた数`
                      : hints.outputs === 1
                        ? '最後の全結合の out_features (値を 1 つ)'
                        : task === 'classification'
                          ? '最後の全結合の out_features (クラスの数)'
                          : task === 'regression' || task === 'forecasting'
                            ? '最後の全結合の out_features (予測する列の数。列ごとに値を 1 つ出す)'
                            : '最後の全結合の out_features (出す値の数)',
    ])
  }
  return (
    <div className="rounded-lg border border-line p-2">
      <p id={id} className="text-xs font-semibold text-ink-2">
        モデルを組むときの数 ({STAGE_NAMES.model}の段階の部品の引数に)
      </p>
      <table aria-labelledby={id} className="mt-1 w-full text-xs">
        <thead className="sr-only">
          <tr>
            <th scope="col">項目</th>
            <th scope="col">値</th>
            <th scope="col">使う場所</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, value, note]) => (
            <tr key={name} className="border-t border-line first:border-t-0">
              <th
                scope="row"
                className="py-1 pr-2 text-left font-normal whitespace-nowrap text-ink-3"
              >
                {name}
              </th>
              <td className="pr-2 font-mono whitespace-nowrap">{value}</td>
              <td className="text-ink-3 [overflow-wrap:anywhere]">{note}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
