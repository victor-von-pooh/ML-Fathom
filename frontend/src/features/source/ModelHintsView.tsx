import { useId } from 'react'

import type { ModelHints } from '../../api/types'
import { STAGE_NAMES } from '../../lib/stage'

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
  const rows: [string, string, string][] = [
    [
      '入力の形',
      `[バッチ, ${hints.input_shape.join(', ')}]`,
      hints.input_dtype === 'int64' ? 'int64 (語の番号)' : 'float32',
    ],
  ]
  if (hints.vocabulary !== undefined) {
    rows.push([
      '語彙の大きさ',
      String(hints.vocabulary),
      '埋め込み層の num_embeddings。0 は埋め草、1 は語彙に無い語。[CLS] などの特殊トークンを足す場合は、その数も足す。',
    ])
  }
  if (hints.outputs !== null) {
    rows.push([
      '出力の幅',
      String(hints.outputs),
      anomaly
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
              <td className="text-ink-3">{note}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
