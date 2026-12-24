import type { AnomalyProfile, Profile, TargetInfo } from '../../api/types'
import { Card, StatTile } from '../../components/common'
import { formatCount, formatNumber, formatPercent } from '../../lib/format'
import { typeName, unlabeledName } from '../../lib/names'
import { isAudioTarget, isSegmentTarget } from '../../lib/targetSteps'
import { Findings } from './Findings'

/** 異常の検知の正解の付いた行, 異常の行の数と割合 (全ての行で数えたもの) */
function AnomalyCounts({ anomaly }: { anomaly: AnomalyProfile }) {
  if (!anomaly.labeled) {
    return (
      <p className="text-sm text-ink-2">
        目的変数 (異常の正解の列) を選んでいないので、全ての {formatNumber(anomaly.rows)}{' '}
        行を正常と見なします。
      </p>
    )
  }
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
        <StatTile label="正解の付いた行" value={formatNumber(anomaly.labeled_rows)} />
        <StatTile label="異常の行" value={formatNumber(anomaly.anomaly)} />
        <StatTile
          label="異常の割合 (0 か 1 の正解の行のうち)"
          value={formatPercent(anomaly.ratio)}
        />
        <StatTile label="正解の無い行" value={formatNumber(anomaly.missing)} />
        <StatTile
          label="正解の無い行も正常と見なした異常の割合"
          value={formatPercent(anomaly.presumed_ratio)}
        />
      </div>
      <p className="text-xs text-ink-3">
        正解の列 <span className="font-mono">{anomaly.column}</span> (異常は 1 か真、正常は 0 か偽)
        を見本ではなく全ての {formatNumber(anomaly.rows)} 行で数えました。正解が正常の行は{' '}
        {formatNumber(anomaly.normal)} 行です。異常の行にだけラベルを付けた表は、
        前処理で正解の無い行を「{unlabeledName('normal')}
        」と、正解の無い行も正常と見なした割合で書き出します。
      </p>
      {!anomaly.valid && (
        <p className="text-sm text-warning-text">
          0 と 1 か真偽値に収まらない値の行が {formatNumber(anomaly.invalid)} 行あります (例:{' '}
          {anomaly.invalid_examples.join('、')})。
        </p>
      )}
    </div>
  )
}

/** 目的変数のクラスの割合で, 1 つずつ出すクラスの数 (残りはまとめて出す) */
const SHOWN_CLASSES = 10

/**
 * 分類の目的変数のクラスごとの行の数と割合 (多い順). 当たりのクラスが少ないかを,
 * 気付きより先に見られるように
 */
function TargetClasses({
  target,
  sampled,
}: {
  target: TargetInfo & { classes: NonNullable<TargetInfo['classes']> }
  sampled: boolean
}) {
  const total = target.classes.reduce((sum, item) => sum + item.count, 0)
  const shown = target.classes.slice(0, SHOWN_CLASSES)
  const rest = target.classes.slice(SHOWN_CLASSES)
  const restCount = rest.reduce((sum, item) => sum + item.count, 0)
  return (
    <div className="space-y-2">
      <ul aria-label="クラスごとの行の数" className="space-y-1.5">
        {shown.map((item) => {
          const share = total > 0 ? item.count / total : 0
          return (
            <li
              key={item.value}
              className="grid grid-cols-[minmax(0,8rem)_minmax(0,1fr)_auto] items-center gap-3"
            >
              <span className="truncate font-mono text-sm" title={item.value}>
                {item.value}
              </span>
              <span className="h-2 overflow-hidden rounded-full bg-surface-2" aria-hidden>
                <span
                  className="block h-full rounded-full bg-accent"
                  style={{ width: `${share * 100}%` }}
                />
              </span>
              <span className="text-sm tabular-nums">
                {formatPercent(share)}{' '}
                <span className="text-ink-3">({formatNumber(item.count)} 行)</span>
              </span>
            </li>
          )
        })}
      </ul>
      {rest.length > 0 && (
        <p className="text-xs text-ink-3">
          {`ほかに ${rest.length} クラス (合わせて ${formatNumber(restCount)} 行、${formatPercent(total > 0 ? restCount / total : 0)})。`}
        </p>
      )}
      <p className="text-xs text-ink-3">
        {`目的変数 ${target.column} の空でない ${formatNumber(total)} 行を${sampled ? '、見本の行で' : ''}数えました。`}
      </p>
    </div>
  )
}

/** 概要と気付き */
export function OverviewTab({
  profile,
  onColumn,
  findingsAbove = false,
}: {
  profile: Profile
  onColumn: (column: string) => void
  /** 気付きをタブの上 (「詳しく見る」の頭) に出しているか (出していれば, ここには出さない) */
  findingsAbove?: boolean
}) {
  const overview = profile.overview
  // 型ごとの列の数
  const types: Record<string, number> = {}
  for (const info of Object.values(profile.columns)) {
    types[info.type] = (types[info.type] ?? 0) + 1
  }
  const warnings = profile.findings.filter((item) => item.severity === 'warning').length
  return (
    <div className="space-y-4">
      {overview.sampled && (
        <p className="text-xs text-ink-3">
          行が多いので、無作為に選んだ {formatCount(overview.sample_rows)} 行で分析しています。
        </p>
      )}
      {/* 区間の列は音声ごとの区間の JSON で, 正解の音声の列は音声の場所なので, 分析が分類と推定しても
          値はクラスではなく出さない */}
      {profile.target?.task === 'classification' &&
        profile.target.classes &&
        profile.target.classes.length > 0 &&
        !isSegmentTarget(profile.summary.segments_column, profile.target.column) &&
        !isAudioTarget(profile.summary.target_audio_columns, profile.target.column) && (
          <Card title="目的変数のクラスの割合">
            <TargetClasses
              target={{ ...profile.target, classes: profile.target.classes }}
              sampled={!!overview.sampled}
            />
          </Card>
        )}
      {profile.anomaly && (
        <Card title="異常の正解の数">
          <AnomalyCounts anomaly={profile.anomaly} />
        </Card>
      )}
      {findingsAbove ? (
        <p className="text-sm text-ink-2">気付きは、タブの上の「気付き」に出しています。</p>
      ) : (
        <Card
          name="気付き"
          title={`気付き (注意 ${warnings} 件、参考 ${profile.findings.length - warnings} 件)`}
        >
          <Findings findings={profile.findings} onColumn={onColumn} />
        </Card>
      )}
      <Card title="列の型">
        <div className="flex flex-wrap gap-2">
          {Object.entries(types).map(([type, count]) => (
            <span key={type} className="rounded-full bg-surface-2 px-2.5 py-1 text-sm">
              {typeName(type)} <span className="tabular-nums text-ink-3">{count}</span>
            </span>
          ))}
        </div>
        {Object.keys(overview.roles).length > 0 && (
          <p className="mt-3 text-xs text-ink-3">
            役割:{' '}
            {Object.entries(overview.roles)
              .map(([role, column]) => `${role} = ${column}`)
              .join('、')}
          </p>
        )}
      </Card>
    </div>
  )
}
