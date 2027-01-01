import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ClipboardList, FolderOutput, Shapes } from 'lucide-react'
import { useId } from 'react'
import { Link } from 'react-router'

import { ApiError, useApi } from '../../api/client'
import type { GroupProblem, Profile } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { PlaceDetails } from '../../components/PlaceDetails'
import { useExportVariant } from '../../lib/exportVariant'
import { formatNumber, projectRelative } from '../../lib/format'
import { answerColumns, answerK, answersKey, MAX_GROUPS, MIN_GROUPS } from '../../lib/groups'
import { evaluationColumnName } from '../../lib/names'
import { nextStepText, STAGE_NAMES, useStage } from '../../lib/stage'
import { Stat } from './ColumnsTab'
import { Measures } from './GroupsTab'

/**
 * ① の「問題」のカード. レシピが無い理由と問題の答えを出し, 答えの列とグループの数で
 * グループを作って指標を見る. 列やグループの数を変えて試すのは「グループ分け」のタブ
 */
function GroupProblemCard({
  sourceId,
  problem,
  profile,
  fetching,
  onGroupsTab,
}: {
  sourceId: string
  problem: GroupProblem
  profile: Profile
  fetching: boolean
  onGroupsTab?: () => void
}) {
  const api = useApi()
  const answers = problem.group
  const reasonId = useId()
  // 答えの列のうち表にある列 (タブの欄を埋めるのと同じ決まり)
  const columns = answers ? answerColumns(answers, Object.keys(profile.columns)) : []
  const k = answers ? answerK(answers) : 3
  const grouping = useMutation({
    // 安定性は答えの算出方法で数え, 乱数の種はタブの既定と同じ 0
    mutationFn: () =>
      api.groups(sourceId, { columns, k, seed: 0, stability: answers?.stability ?? 'seed' }),
  })
  const reason =
    columns.length === 0
      ? '問題にグループを作る列の答えが無いか、答えた列が表にありません。「グループ分け」のタブで列を選び、問題の設定に反映してください。'
      : !Number.isInteger(k) || k < MIN_GROUPS || k > MAX_GROUPS
        ? `グループの数は ${MIN_GROUPS} から ${MAX_GROUPS} の整数にしてください。「グループ分け」のタブで選び、問題の設定に反映してください。`
        : null
  // 問題の設定を読み直す間の止め (古い答えでグループを作らないため)
  const blocked = reason ?? (fetching ? '問題を読み込み直しています。' : null)
  const summary = grouping.data
  return (
    <Card
      title={
        <span className="flex items-center gap-1.5">
          <ClipboardList className="size-4 text-accent" aria-hidden />
          問題{problem.name ? `: ${problem.name}` : ''}
        </span>
      }
      name="問題"
      tone="highlight"
    >
      <div className="space-y-3 text-sm">
        <p className="text-ink-2">
          {'クラスタリングの問題から始めたデータにはレシピがありません。'}
          {
            'ここでは問題の答えでグループを作って確認し、「学習のプロジェクトへ書き出す」で表をそのまま書き出します。'
          }
        </p>
        {answers && (
          <div>
            <Stat
              label="グループを作る列"
              value={answers.columns.length > 0 ? answers.columns.join('、') : '未回答'}
            />
            <Stat label="行を見分ける列" value={answers.id ?? '-'} />
            <Stat
              label={evaluationColumnName('group_stability', 'k')}
              value={answers.k === null ? '未回答' : String(answers.k)}
            />
            <Stat label="安定性の算出方法" value={answers.stability_label ?? '未回答'} />
          </div>
        )}
        <div>
          <Button
            icon={Shapes}
            disabled={grouping.isPending || blocked !== null}
            aria-describedby={blocked ? reasonId : undefined}
            onClick={() => grouping.mutate()}
          >
            {grouping.isPending ? 'グループを作っています…' : 'グループを作る'}
          </Button>
          {blocked && (
            <p id={reasonId} className="mt-2 text-xs text-warning-text">
              {blocked}
            </p>
          )}
        </div>
        {grouping.error && <ErrorBox error={grouping.error} />}
        {summary && <Measures summary={summary} />}
        <p>
          <Link
            to="?tab=groups"
            replace
            onClick={onGroupsTab}
            className="text-accent-text underline"
          >
            グループ分けのタブへ移る
          </Link>
          <span className="ml-1 text-xs text-ink-3">
            (グループごとの表と気付きを見られます。列やグループの数を変えて試し、問題の設定に反映できます)
          </span>
        </p>
        <PlaceDetails path={problem.path} label="問題の設定の場所" />
      </div>
    </Card>
  )
}

/**
 * 表を前処理せず, ファイル 1 つのまま, 問題の設定に記録した学習のプロジェクトのテンプレートが読む場所へ
 * コピーする. 前に置いたファイルは確認してから置き換え, ファイルでないものは置き換えない
 */
export function GroupProjectExport({
  sourceId,
  problem,
  fetching,
}: {
  sourceId: string
  problem: GroupProblem
  fetching: boolean
}) {
  const api = useApi()
  const queryClient = useQueryClient()
  const stage = useStage()
  const { onStageChange, nextStage, onProgressChange } = stage
  // 進捗の次にすることがこの書き出しで, その行き先にいれば緑 (ML-Studio のバーがボタンを出さないため)
  const mainVariant = useExportVariant(sourceId)
  const exporter = useMutation({
    mutationFn: (overwrite: boolean) => api.exportGroupProject(sourceId, overwrite),
    onSuccess: () => onProgressChange(),
    onSettled: (_, error) => {
      // 書き出した後と, 他で書き出し先が変わった (409) ときは様子を読み直す
      if (!error || (error instanceof ApiError && error.status === 409)) {
        void queryClient.invalidateQueries({ queryKey: ['group_problem', sourceId] })
      }
    },
  })
  const place = problem.project
  if (!place) return null
  const run = () => {
    const replace = place.state === 'file'
    if (
      replace &&
      !window.confirm(`${place.dataset} には前に置いた表があります。上書きしますか。`)
    ) {
      return
    }
    exporter.mutate(replace)
  }
  const done = exporter.data
  // 書き出した直後の読み直しの間は, 読み直す前の古さを出さない
  const showStale = Boolean(place.stale_summary) && !(exporter.isSuccess && fetching)
  const staleId = `group-stale-${sourceId}`
  return (
    // 開いた画面のまま行き先が ?tab=export に替わったときに focus を移す先 (SourcePage)
    <div id="group-export-pane" tabIndex={-1} className="rounded-xl focus:outline-none">
      <Card title="学習のプロジェクトへ書き出す">
        <p className="text-sm text-ink-2">
          {'表をそのままコピーします。'}
          {
            '前処理はせず、ファイル 1 つのまま、学習のプロジェクトのテンプレートが読む場所 (config の data.dataset) に置きます。'
          }
        </p>
        <p className="mt-1 text-sm text-ink-2">
          {
            'テンプレートは問題の読み方で表を読み、答えたグループを作る列と行を見分ける列だけを使って、学習用と検証用に分けます。'
          }
        </p>
        {place.dataset && (
          <>
            <p className="mt-2 text-xs">
              書き出し先: {projectRelative(place.dataset, place.project)}
            </p>
            <PlaceDetails path={place.dataset} />
          </>
        )}
        {place.state === 'file' && (
          <p className="text-xs text-ink-3">
            前に置いたファイルがあります。書き出すと、確認してから上書きします。
          </p>
        )}
        {place.reason && <p className="mt-1 text-xs text-warning-text">{place.reason}</p>}
        {showStale && (
          <p id={staleId} className="mt-1 text-xs text-warning-text">
            {place.stale_summary}
          </p>
        )}
        {place.ready && (
          <Button
            variant={mainVariant}
            icon={FolderOutput}
            className="mt-3"
            // 書き出し先の様子を読み直す間は押せない (古い様子で置き換えを決めないように)
            disabled={exporter.isPending || fetching}
            aria-describedby={showStale ? staleId : undefined}
            onClick={run}
          >
            {exporter.isPending ? '書き出し中…' : '学習のプロジェクトへ書き出す'}
          </Button>
        )}
        {exporter.error && <ErrorBox error={exporter.error} />}
        {/* 読み上げに知らせるため, 枠は常に置いて中身だけ変える (空の間は見た目だけ隠し, 読み上げの木に残す) */}
        <p role="status" className="mt-3 text-sm text-good-text empty:sr-only">
          {done && (
            <>
              {done.copied
                ? '学習のプロジェクトへ書き出しました: '
                : '書き出し先は登録した表そのものなので、コピーせずにそのまま使います: '}
              {projectRelative(done.path, place.project)}
              {` (${formatNumber(done.rows)} 行。テンプレートがグループを作る列 ${done.columns.join('、')}${
                done.id ? `、行を見分ける列 ${done.id}` : ''
              })`}
            </>
          )}
        </p>
        {done && (
          <>
            <PlaceDetails path={done.path} />
            <p className="mt-2 text-xs text-ink-3">{nextStepText(stage)}</p>
            {onStageChange && nextStage && (
              <div className="mt-2">
                <Button onClick={() => onStageChange(nextStage)}>
                  {STAGE_NAMES[nextStage]}の段階へ
                </Button>
              </div>
            )}
          </>
        )}
      </Card>
    </div>
  )
}

/**
 * クラスタリングの問題から始めたデータの ① 決める欄. 答えでグループを作って確認し,
 * 学習のプロジェクトへ表を書き出す (② と ③ を開かずに段階を済みにできるように)
 */
export function GroupDecide({
  sourceId,
  problem,
  profile,
  fetching,
  onGroupsTab,
}: {
  sourceId: string
  /** 始めた問題の答えと書き出し先 (役割がクラスタリングのもの) */
  problem: GroupProblem
  profile: Profile
  /** 問題の設定を読み直しているか */
  fetching: boolean
  /** 「グループ分けのタブへ移る」を押したとき (③ を開く) */
  onGroupsTab?: () => void
}) {
  return (
    <>
      <GroupProblemCard
        // 答えが変わったときの作り直し (前の答えで作ったグループの指標を消すため)
        key={answersKey(problem.group)}
        sourceId={sourceId}
        problem={problem}
        profile={profile}
        fetching={fetching}
        onGroupsTab={onGroupsTab}
      />
      <GroupProjectExport sourceId={sourceId} problem={problem} fetching={fetching} />
    </>
  )
}
