import type { AnomalySplitRows, AnomalySummary } from '../../api/types'
import { formatNumber, formatPercent } from '../../lib/format'
import { anomalyRowName, unlabeledName } from '../../lib/names'
import { anomalyTotals, splitLabel } from '../../lib/recipe'

/**
 * 分割ごとの表の列 (ML-EDA の説明の anomaly.rows の鍵. 見出しは ML-EDA の名前の表から引く)
 */
const COLUMNS: (keyof AnomalySplitRows)[] = ['normal', 'presumed', 'anomaly', 'unlabeled']

/**
 * 異常の検知の正解の数と異常の割合と, 分割ごとの行の数 (ML-EDA の説明の anomaly.
 * 前処理の様子, 書き出しの結果, データセットの一覧で同じ形)
 */
export function AnomalyRows({ summary }: { summary: AnomalySummary }) {
  const totals = anomalyTotals(summary)
  return (
    <div className="space-y-1 text-sm">
      <div className="flex flex-wrap gap-x-4">
        <span>正解の付いた行 {formatNumber(totals.labeled)}</span>
        <span>異常の行 {formatNumber(totals.anomaly)}</span>
        <span>正常と見なした行 {formatNumber(totals.presumed)}</span>
        <span>異常の割合 {formatPercent(totals.ratio)}</span>
      </div>
      <p className="text-xs text-ink-3">
        {summary.labeled
          ? `正解の無い行: ${unlabeledName(summary.unlabeled)}。`
          : '正解の列が無いので、全ての行を正常と見なします。'}
        異常の割合は正常の行 (正解が正常の行と、見なしで正常にした行)
        と異常の行を合わせた数に対する異常の行の割合です (正解の列が空のまま unlabeled
        の分割に残した「{anomalyRowName('unlabeled')}」の行は数えません)。学習用 (train)
        は正常の行だけです。行の id の列: <span className="font-mono">{summary.id}</span>
      </p>
      <div className="relative overflow-x-auto">
        <table className="text-xs whitespace-nowrap">
          <caption className="sr-only">
            {`分割ごとの${COLUMNS.map(anomalyRowName).join('、')}の行の数`}
          </caption>
          <thead className="text-ink-3">
            <tr>
              <th scope="col" className="py-1 pr-3 text-left font-normal">
                分割
              </th>
              {COLUMNS.map((key) => (
                <th key={key} scope="col" className="pr-3 text-right font-normal">
                  {anomalyRowName(key)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(summary.rows).map(([split, rows]) => (
              <tr key={split} className="border-t border-line">
                <th scope="row" className="py-1 pr-3 text-left font-mono font-normal">
                  {splitLabel(split)}
                </th>
                {COLUMNS.map((key) => (
                  <td key={key} className="tabular-nums pr-3 text-right font-mono">
                    {formatNumber(rows[key] ?? 0)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
