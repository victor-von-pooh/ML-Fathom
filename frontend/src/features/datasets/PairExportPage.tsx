import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Upload } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { Link, useSearchParams } from 'react-router'

import { ApiError, useApi } from '../../api/client'
import type {
  PairExportBase,
  ExportNotice,
  PairExportResult,
  PairSettings,
  PairSteps,
  ProblemPairs,
  ProblemPairsResult,
} from '../../api/types'
import { FolderField } from '../../components/FolderField'
import { describedBy, tabPanelProps } from '../../components/common-utils'
import { nextStepText, STAGE_NAMES, useStage } from '../../lib/stage'
import {
  Button,
  Card,
  ErrorBox,
  PageHeader,
  Spinner,
  Tabs,
  type TabItem,
} from '../../components/common'
import { itemStepsBody, itemStepsDrafts, stepText, type EntryDrafts } from '../../lib/entrySteps'
import { formatNumber, projectRelative } from '../../lib/format'
import { PlaceDetails } from '../../components/PlaceDetails'
import { entryName, originName, splitMethodName, unlabeledName } from '../../lib/names'
import {
  classesText,
  groupsText,
  itemsSnippet,
  numberText,
  ORIGIN_TYPES,
  originNote,
  parseClasses,
  parseGroups,
  parseSettings,
  settingsText,
} from '../../lib/pairs'
import {
  discardPairDraft,
  readPairDraft,
  writePairDraft,
  type PairDraft,
  type PairForm,
} from '../../lib/pairDrafts'
import { splitLabel } from '../../lib/recipe'
import { EntryStepsField } from './EntryStepsField'
import { ModelNeeds } from './ModelNeeds'
import { useShortPath } from '../../lib/useShortPath'

type FormId = PairForm

const TABS: TabItem<FormId>[] = [
  { id: 'image_masks', label: '画像と領域' },
  { id: 'capture_clouds', label: '撮影と点群' },
]

/** 点群の単位 (ML-EDA の cloud_units) */
const CLOUD_UNITS: Record<string, string> = {
  meter: 'メートル',
  centimeter: 'センチメートル',
  millimeter: 'ミリメートル',
}

/** 2 つの書き出しに共通の欄の値 */
interface CommonFields {
  name: string
  overwrite: boolean
  method: '' | 'random' | 'group' | 'none'
  /** 正解の無い件を除くか, unlabeled の分割に書くか (ML-EDA の split.unlabeled) */
  unlabeled: 'drop' | 'keep'
  /** 外を指すリンクの先も写すか (ML-EDA の follow_links. 問題の設定には反映さない) */
  followLinks: boolean
  valid: string
  test: string
  seed: string
  groups: string
  originType: string
  originName: string
  originSettings: string
}

const INITIAL: CommonFields = {
  name: '',
  overwrite: false,
  method: '',
  unlabeled: 'drop',
  followLinks: false,
  valid: '0.2',
  test: '0',
  seed: '0',
  groups: '',
  originType: 'unknown',
  originName: '',
  originSettings: '',
}

/**
 * 問題の設定から始めた場合の, 書き出しの設定の下書きと書き出し先.
 * 名前の代わりにプロジェクトの書き出し先へ書き出し, 設定を問題の設定に反映する
 */
interface Linked {
  pairs: ProblemPairs
  /** 書き出すときに送り返す中身の目印 (反映するたびに変わる) */
  version: string
  /** 書き出し先の様子を読み直している間 (古い読みの古さの文を出さない) */
  fetching: boolean
  onWritten: (result: ProblemPairsResult) => void
}

/** 書き出しの設定の下書きから, 共通の欄の値を作る (名前は使わない) */
function linkedFields(settings: PairSettings): CommonFields {
  const split = settings.split
  return {
    ...INITIAL,
    method: split.method ?? '',
    unlabeled: split.unlabeled === 'keep' ? 'keep' : 'drop',
    valid: numberText(split.valid, INITIAL.valid),
    test: numberText(split.test, INITIAL.test),
    seed: numberText(split.seed, INITIAL.seed),
    groups: groupsText(settings.groups),
    originType: settings.origin.type ?? INITIAL.originType,
    originName: settings.origin.name ?? '',
    originSettings: settingsText(settings.origin.settings),
  }
}

/** 共通の欄の要求と書き出しごとの値を, 問題の設定に反映する設定にする */
function linkedSettings(
  name: PairSettings['function'],
  body: PairExportBase,
  inputs: string,
  targets: string,
  options: PairSettings['options'],
): PairSettings {
  return {
    function: name,
    inputs,
    targets,
    split: body.split,
    groups: body.groups ?? null,
    origin: body.origin,
    options,
  }
}

/** 割合の欄を数にする (0 以上 1 未満. エラーは null) */
function ratio(text: string): number | null {
  const value = Number(text)
  return text.trim() !== '' && Number.isFinite(value) && value >= 0 && value < 1 ? value : null
}

/**
 * 共通の欄を書き出しの要求にする. エラーがあれば理由の並び
 */
function commonBody(
  fields: CommonFields,
  named = true,
): { body: PairExportBase | null; errors: string[] } {
  const errors: string[] = []
  // 問題の設定から始めた場合は名前の代わりにプロジェクトの書き出し先
  if (named && !fields.name.trim()) errors.push('データセットの名前を入れてください')
  // 分けない場合は割合の欄を使わない (止めた欄のエラーで書き出せなくならないように)
  const none = fields.method === 'none'
  const valid = none ? 0 : ratio(fields.valid)
  const test = none ? 0 : ratio(fields.test)
  const seed = Number(fields.seed)
  if (valid === null) errors.push('検証用の割合は 0 以上 1 未満にしてください')
  if (test === null) errors.push('テスト用の割合は 0 以上 1 未満にしてください')
  if (valid !== null && test !== null && valid + test >= 1) {
    errors.push('検証用とテスト用の割合の和は 1 未満にしてください')
  }
  if (fields.seed.trim() === '' || !Number.isInteger(seed) || seed < 0) {
    errors.push('乱数の種は 0 以上の整数にしてください')
  }
  const groups = parseGroups(fields.groups)
  if (groups.error) errors.push(groups.error)
  const settings = parseSettings(fields.originSettings)
  if (settings.error) errors.push(settings.error)
  if (fields.method === 'group' && !groups.value) {
    errors.push('グループごとの分割にはグループが必要です')
  }
  if (errors.length > 0) return { body: null, errors }
  const body: PairExportBase = {
    name: fields.name.trim(),
    overwrite: fields.overwrite,
    split: {
      ...(fields.method ? { method: fields.method } : {}),
      // 除く (drop) は既定と同じなので渡さない
      ...(fields.unlabeled === 'keep' ? { unlabeled: 'keep' as const } : {}),
      valid: valid!,
      test: test!,
      seed,
    },
    groups: groups.value ?? undefined,
    origin: {
      type: fields.originType,
      name: fields.originName.trim() || null,
      settings: settings.value ?? {},
    },
    // コピーしない (false) は既定と同じなので渡さない
    ...(fields.followLinks ? { follow_links: true } : {}),
  }
  return { body, errors }
}

/** ラベルと入力の 1 行 */
function Row({ id, label, children }: { id: string; label: string; children: ReactNode }) {
  return (
    <>
      <label htmlFor={id} className="text-ink-3">
        {label}
      </label>
      {children}
    </>
  )
}

const inputClass = 'h-8 rounded border border-line bg-surface px-2 font-mono'
const areaClass = 'min-h-16 rounded border border-line bg-surface px-2 py-1 font-mono text-xs'

/** 外を指すリンクの先も写すかの欄 (入力と正解のディレクトリの欄の下) */
function LinksField({
  prefix,
  fields,
  setFields,
}: {
  prefix: string
  fields: CommonFields
  setFields: (fields: CommonFields) => void
}) {
  return (
    <>
      <span className="hidden sm:block" />
      <label className="flex items-center gap-1 text-xs">
        <input
          type="checkbox"
          checked={fields.followLinks}
          aria-describedby={`${prefix}-links-note`}
          onChange={(event) => setFields({ ...fields, followLinks: event.target.checked })}
        />
        外を指すリンクの先もコピーする
      </label>
      <p id={`${prefix}-links-note`} className="sm:col-start-2 text-xs text-ink-3">
        {fields.followLinks
          ? 'フォルダの外を指すリンクの先 (共有の保存先など) もデータセットの中にコピーします。書き出し先は変わりません。'
          : 'フォルダの外を指すリンクの先はコピーせず、数と例を書き出しの注意に書きます。'}
      </p>
    </>
  )
}

/** 書き出しの注意に外を指すリンクで除いた件があるか (ML-EDA の注意の目印の種類で見分ける) */
function skippedLinks(notices: ExportNotice[]): boolean {
  return notices.some((notice) => notice.code === 'outside_links' && notice.count > 0)
}

/** 分割, グループ, 正解の出どころの欄 */
function CommonCard({
  prefix,
  fields,
  setFields,
  groupHint,
  unlabeledHint,
}: {
  prefix: string
  fields: CommonFields
  setFields: (fields: CommonFields) => void
  groupHint: string
  /** 正解の無い件の例 (領域の無い画像, 点群の無い撮影) */
  unlabeledHint: string
}) {
  const set = <K extends keyof CommonFields>(key: K, value: CommonFields[K]) =>
    setFields({ ...fields, [key]: value })
  const note = originNote({ type: fields.originType, name: fields.originName.trim() || null })
  return (
    <>
      <Card title="分割とグループ">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[9rem_minmax(0,1fr)] sm:items-center sm:gap-2">
          <Row id={`${prefix}-method`} label="分割">
            <select
              id={`${prefix}-method`}
              value={fields.method}
              onChange={(event) => set('method', event.target.value as CommonFields['method'])}
              className="h-8 w-full rounded border border-line bg-surface px-2"
            >
              <option value="">{`自動 (グループがあれば${splitMethodName('group')}、無ければ${splitMethodName('random')})`}</option>
              <option value="random">{splitMethodName('random')}</option>
              <option value="group">{splitMethodName('group')}</option>
              <option value="none">{`${splitMethodName('none')} (全て学習用)`}</option>
            </select>
          </Row>
          <Row id={`${prefix}-unlabeled`} label="正解の無い件">
            <select
              id={`${prefix}-unlabeled`}
              value={fields.unlabeled}
              aria-describedby={`${prefix}-unlabeled-note`}
              onChange={(event) =>
                set('unlabeled', event.target.value as CommonFields['unlabeled'])
              }
              className="h-8 w-full rounded border border-line bg-surface px-2"
            >
              <option value="drop">{`${unlabeledName('drop')} (数と例を書き出しの注意に書く)`}</option>
              <option value="keep">{unlabeledName('keep')}</option>
            </select>
          </Row>
          <p id={`${prefix}-unlabeled-note`} className="sm:col-start-2 text-xs text-ink-3">
            正解の無い件は{unlabeledHint}です。
            {fields.unlabeled === 'keep'
              ? '除かずに unlabeled という名前の分割に書きます (正解の項目は空)。半教師ありの学習や推論の確認に使えます。正解の付いた件の分割と中身は除く場合と同じで、分割の割合とグループの確認にも入りません。'
              : '書き出さず、数と例を書き出しの注意に書きます。'}
          </p>
          <Row id={`${prefix}-valid`} label="検証用の割合">
            <input
              id={`${prefix}-valid`}
              value={fields.valid}
              inputMode="decimal"
              disabled={fields.method === 'none'}
              onChange={(event) => set('valid', event.target.value)}
              className={inputClass}
            />
          </Row>
          <Row id={`${prefix}-test`} label="テスト用の割合">
            <input
              id={`${prefix}-test`}
              value={fields.test}
              inputMode="decimal"
              disabled={fields.method === 'none'}
              onChange={(event) => set('test', event.target.value)}
              className={inputClass}
            />
          </Row>
          <Row id={`${prefix}-seed`} label="乱数の種">
            <input
              id={`${prefix}-seed`}
              value={fields.seed}
              inputMode="numeric"
              onChange={(event) => set('seed', event.target.value)}
              className={inputClass}
            />
          </Row>
          <Row id={`${prefix}-groups`} label="グループ (任意)">
            <textarea
              id={`${prefix}-groups`}
              value={fields.groups}
              placeholder={groupHint}
              onChange={(event) => set('groups', event.target.value)}
              className={areaClass}
            />
          </Row>
        </div>
        <p className="mt-2 text-xs text-ink-3">
          1 行に「件の id,グループ」の形で書きます。
          同じ物や現場の件が学習用と検証用に分かれると性能を実際より高く見積もるので、
          グループごとに分けます。
        </p>
      </Card>
      <Card title="正解の出どころ">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[9rem_minmax(0,1fr)] sm:items-center sm:gap-2">
          <Row id={`${prefix}-origin-type`} label="種類">
            <select
              id={`${prefix}-origin-type`}
              value={fields.originType}
              onChange={(event) => set('originType', event.target.value)}
              className="h-8 w-full rounded border border-line bg-surface px-2"
            >
              {ORIGIN_TYPES.map((value) => (
                <option key={value} value={value}>
                  {originName(value)} ({value})
                </option>
              ))}
            </select>
          </Row>
          <Row id={`${prefix}-origin-name`} label="作った処理の名前">
            <input
              id={`${prefix}-origin-name`}
              value={fields.originName}
              onChange={(event) => set('originName', event.target.value)}
              className={inputClass}
            />
          </Row>
          <Row id={`${prefix}-origin-settings`} label="設定 (YAML)">
            <textarea
              id={`${prefix}-origin-settings`}
              value={fields.originSettings}
              placeholder="threshold: 0.5"
              onChange={(event) => set('originSettings', event.target.value)}
              className={areaClass}
            />
          </Row>
        </div>
        {note && <p className="mt-2 text-xs text-warning-text">{note}</p>}
      </Card>
    </>
  )
}

/**
 * 書き出しの種類ごとの, 項目 (item_steps のキー) とデータセットの説明の項目の種類 (中身の手順の欄に
 * 出す順). 項目の呼び名は ML-EDA の ENTRY_KIND_NAMES を /api/names で受け取る
 */
const ENTRY_KINDS: Record<keyof PairSteps, Record<string, string>> = {
  image_masks: { image: 'image' },
  capture_clouds: { capture: 'capture', cloud: 'point_cloud' },
}

/** 書き出しの種類ごとの, 項目の呼び名 */
function entryLabels(form: keyof PairSteps): Record<string, string> {
  return Object.fromEntries(
    Object.entries(ENTRY_KINDS[form]).map(([entry, kind]) => [entry, entryName(kind)]),
  )
}

/**
 * 組み立て中の手順の初め. 問題の設定から始めた場合は反映した手順 (下書きの
 * options.item_steps), 手で始めた場合はブラウザに残した手順, 無ければ項目ごとに空
 */
function initialDrafts(
  form: keyof PairSteps,
  draft: PairSettings | undefined,
  saved?: Partial<PairDraft> | null,
): EntryDrafts {
  const drafts = itemStepsDrafts(draft?.options.item_steps, Object.keys(ENTRY_KINDS[form]))
  // 残した手順は, 今の項目の分だけ戻す
  for (const entry of Object.keys(drafts)) {
    const steps = saved?.steps?.[entry]
    if (steps) drafts[entry] = steps
  }
  return drafts
}

const METHODS: CommonFields['method'][] = ['', 'random', 'group', 'none']

/** 手で始めた場合の共通の欄の初め (ブラウザに残した下書きがあれば戻す) */
function savedFields(saved: Partial<PairDraft> | null): CommonFields {
  if (!saved) return INITIAL
  const method = METHODS.find((item) => item === saved.method) ?? INITIAL.method
  return {
    ...INITIAL,
    method,
    unlabeled: saved.unlabeled === 'keep' ? 'keep' : 'drop',
    valid: saved.valid ?? INITIAL.valid,
    test: saved.test ?? INITIAL.test,
    seed: saved.seed ?? INITIAL.seed,
    groups: saved.groups ?? INITIAL.groups,
    // 知らない種類は戻さない (選べない値を欄に入れないため)
    originType:
      saved.originType !== undefined && ORIGIN_TYPES.includes(saved.originType)
        ? saved.originType
        : INITIAL.originType,
    originName: saved.originName ?? INITIAL.originName,
    originSettings: saved.originSettings ?? INITIAL.originSettings,
  }
}

/** 欄の値から下書きを作る (名前, 上書きの目印, 外を指すリンクの目印は入れない) */
function pairDraft(
  inputs: string,
  targets: string,
  fields: CommonFields,
  steps: EntryDrafts,
  extra: { suffix?: string; classes?: string } = {},
): PairDraft {
  return {
    inputs,
    targets,
    suffix: extra.suffix ?? '',
    classes: extra.classes ?? '',
    method: fields.method,
    unlabeled: fields.unlabeled,
    valid: fields.valid,
    test: fields.test,
    seed: fields.seed,
    groups: fields.groups,
    originType: fields.originType,
    originName: fields.originName,
    originSettings: fields.originSettings,
    steps,
  }
}

/**
 * 手で始めた書き出しの欄を, 変えるたびにブラウザに残す (ML-Studio の要求 R10).
 * 全ての欄が初めの値なら消す. 問題から始めた場合は残さない (開くたびに問題の値で埋めるため)
 */
function usePairDraft(form: FormId, enabled: boolean, draft: PairDraft): string {
  const text = JSON.stringify(draft)
  useEffect(() => {
    if (!enabled) return
    const blank = JSON.stringify(pairDraft('', '', INITIAL, initialDrafts(form, undefined)))
    writePairDraft(form, text === blank ? null : (JSON.parse(text) as PairDraft))
  }, [form, enabled, text])
  // 書き出しに送る欄の目印 (書き出し終えたときに, 送った後で欄を変えたかを見るため)
  return text
}

/** 選べる中身の手順 (ML-EDA の登録簿を項目の種類で絞ったもの) を読む */
function usePairSteps(): PairSteps | undefined {
  const api = useApi()
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  return info.data?.pair_steps
}

/** 項目ごとの中身の手順の欄 */
function StepsCard({
  form,
  pairSteps,
  drafts,
  setDrafts,
}: {
  form: keyof PairSteps
  pairSteps: PairSteps | undefined
  drafts: EntryDrafts
  setDrafts: (drafts: EntryDrafts) => void
}) {
  return (
    <Card title="1 件ごとの前処理 (任意)">
      <p className="mb-2 text-xs text-ink-3">
        1 件ずつのファイルにかける手順です (足した順にかけます)。足すとバージョン 3 で書き出し、
        かけた手順をデータセットに残します (推論で新しい 1 件に同じ手順をかけるため)。
        {form === 'image_masks' &&
          '領域には、「画像のリサイズ」と同じ大きさの「マスクのリサイズ」(最も近い画素) を書き出すときに自動でかけます。'}
      </p>
      {pairSteps ? (
        <div className="space-y-3">
          {Object.entries(entryLabels(form)).map(([entry, label]) => (
            <div key={entry}>
              <p className="mb-1 text-sm">
                {label} <span className="font-mono text-xs text-ink-3">({entry})</span>
              </p>
              <EntryStepsField
                id={`${form}-steps-${entry}`}
                label={label}
                infos={pairSteps[form][entry] ?? []}
                drafts={drafts[entry] ?? []}
                onChange={(next) => setDrafts({ ...drafts, [entry]: next })}
              />
            </div>
          ))}
        </div>
      ) : (
        <Spinner />
      )}
    </Card>
  )
}

/** 名前, 置き換え, 書き出す押しボタンと結果 */
function ExportCard({
  prefix,
  fields,
  setFields,
  errors,
  onExport,
  mutation,
  linked,
}: {
  prefix: string
  fields: CommonFields
  setFields: (fields: CommonFields) => void
  errors: string[]
  onExport: () => void
  mutation: {
    isPending: boolean
    isSuccess: boolean
    error: Error | null
    data: PairExportResult | ProblemPairsResult | undefined
  }
  linked?: Linked
}) {
  const short = useShortPath()
  const stage = useStage()
  const { onStageChange, nextStage } = stage
  const result = mutation.data
  const written = result && 'changes' in result ? result : null
  const project = linked?.pairs.project
  // 書き出した直後の読み直しの間は, 読み直す前の古さを出さない
  const showStale = Boolean(project?.stale_summary) && !(mutation.isSuccess && linked?.fetching)
  const replace = linked ? '前に書き出したデータセットを上書きする' : '同じ名前があれば上書きする'
  const label = linked ? '学習のプロジェクトへ書き出す' : 'ファイルの組を書き出す'
  const info = result?.info as
    | {
        splits?: Record<string, { items?: number } | undefined>
        target?: { entries?: string[] }
        entries?: Record<string, unknown>
        normalization?: unknown
        format_version?: number
      }
    | undefined
  // 中身の手順をかけた項目 (バージョン 3)
  const applied = Object.entries(info?.entries ?? {}).flatMap(([entry, spec]) => {
    const steps = (spec as { steps?: { op: string }[] | null }).steps
    return steps && steps.length > 0 ? [`${entry}: ${steps.map(stepText).join(' → ')}`] : []
  })
  const splits = info?.splits ?? {}
  return (
    <Card title="書き出し">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[9rem_minmax(0,1fr)] sm:items-center sm:gap-2">
        {linked ? (
          <>
            <span className="text-ink-3">書き出し先</span>
            <div className="min-w-0 text-xs">
              {project?.dataset ? (
                <>
                  <p>{projectRelative(project.dataset, project.project)}</p>
                  <PlaceDetails path={project.dataset} />
                </>
              ) : (
                '-'
              )}
            </div>
            {project?.state === 'dataset' && (
              <>
                <span className="hidden sm:block" />
                <span className="text-xs text-ink-2">前に書き出したデータセットがあります。</span>
              </>
            )}
            {showStale && (
              <>
                <span className="hidden sm:block" />
                <span id={`${prefix}-stale`} className="text-xs text-warning-text">
                  {project?.stale_summary}
                </span>
              </>
            )}
          </>
        ) : (
          <Row id={`${prefix}-name`} label="データセットの名前">
            <input
              id={`${prefix}-name`}
              value={fields.name}
              onChange={(event) => setFields({ ...fields, name: event.target.value })}
              className={inputClass}
            />
          </Row>
        )}
        <span className="hidden sm:block" />
        <label className="flex items-center gap-1 text-xs">
          <input
            type="checkbox"
            checked={fields.overwrite}
            onChange={(event) => setFields({ ...fields, overwrite: event.target.checked })}
          />
          {replace}
        </label>
      </div>
      {errors.length > 0 && (
        <ul id={`${prefix}-reasons`} className="mt-3 list-disc pl-5 text-xs text-critical-text">
          {errors.map((error) => (
            <li key={error}>{error}</li>
          ))}
        </ul>
      )}
      <Button
        variant="primary"
        icon={Upload}
        className="mt-3"
        disabled={mutation.isPending || errors.length > 0}
        aria-describedby={describedBy(
          errors.length > 0 && `${prefix}-reasons`,
          showStale && `${prefix}-stale`,
        )}
        onClick={onExport}
      >
        {mutation.isPending ? '書き出し中…' : label}
      </Button>
      {mutation.error && (
        <ErrorBox error={mutation.error}>
          {mutation.error instanceof ApiError &&
            mutation.error.status === 409 &&
            !fields.overwrite && (
              <p className="mt-1 text-xs">
                上書きする場合は「{replace}」にチェックを入れてください。
              </p>
            )}
        </ErrorBox>
      )}
      {/* 書き出しの結果と注意は, 常にある枠に入れて読み上げる */}
      <div role="status" aria-live="polite" className="mt-3 space-y-2 text-sm">
        {result && (
          <>
            <p className="text-good-text">
              書き出しました:{' '}
              {linked ? (
                projectRelative(result.path, project?.project)
              ) : (
                <span title={result.path} className="break-all">
                  {short(result.path)}
                </span>
              )}
            </p>
            {linked && <PlaceDetails path={result.path} />}
            {written && (
              <>
                <p className="text-good-text">問題の設定に反映しました。</p>
                <ul className="list-disc pl-5 text-xs">
                  {written.changes.map((change) => (
                    <li key={change}>{change}</li>
                  ))}
                </ul>
                {written.conflicts.length > 0 && (
                  <ul className="list-disc pl-5 text-xs text-warning-text">
                    {written.conflicts.map((item) => (
                      <li key={item.message}>{item.message}</li>
                    ))}
                  </ul>
                )}
              </>
            )}
            <p>バージョン: {info?.format_version ?? '-'}</p>
            {applied.length > 0 && (
              <ul className="list-disc pl-5 text-xs">
                {applied.map((line) => (
                  <li key={line} className="font-mono">
                    {line}
                  </li>
                ))}
              </ul>
            )}
            <p>
              分割:{' '}
              {Object.entries(splits)
                .map(
                  ([split, value]) =>
                    `${splitLabel(split)} ${formatNumber(value?.items ?? null)} 件`,
                )
                .join('、')}
            </p>
            {result.model !== undefined && (
              <div>
                <p className="text-xs text-ink-3">モデルに必要なもの:</p>
                <ModelNeeds model={result.model} error={result.model_error} />
              </div>
            )}
            {result.notes.length > 0 ? (
              <>
                <p className="text-xs text-ink-3">書き出しの注意:</p>
                <ul className="list-disc pl-5 text-warning-text">
                  {result.notes.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
                {!fields.followLinks && skippedLinks(result.notices ?? []) && (
                  <p className="text-xs text-ink-3">
                    外を指すリンクの先もコピーするなら、
                    「外を指すリンクの先もコピーする」にチェックを入れて書き出し直してください。
                  </p>
                )}
              </>
            ) : (
              <p className="text-xs text-ink-3">書き出しの注意はありません。</p>
            )}
          </>
        )}
      </div>
      {result && (
        <div className="mt-2 space-y-2 text-sm">
          <p className="text-xs text-ink-3">学習のスクリプトでの使い方:</p>
          <pre className="relative overflow-auto rounded bg-surface-2 p-2 text-xs">
            {itemsSnippet(
              result.path,
              splits,
              Object.keys(info?.entries ?? {}),
              Boolean(info?.normalization),
              applied.length > 0,
            )}
          </pre>
          <Link to="/datasets" className="text-xs text-accent-text underline">
            データセットの一覧へ
          </Link>
          {written && (
            <>
              <p className="mt-2 text-xs text-ink-3">{nextStepText(stage)}</p>
              {onStageChange && nextStage && (
                <div className="mt-2">
                  <Button variant="primary" onClick={() => onStageChange(nextStage)}>
                    {STAGE_NAMES[nextStage]}の段階へ
                  </Button>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </Card>
  )
}

/** 問題の設定から始めた場合に, 書き出せない理由 (プロジェクトの記録が無いなど) を足す */
function linkedErrors(errors: string[], linked: Linked | undefined): string[] {
  const project = linked?.pairs.project
  if (project && !project.ready) errors.push(project.reason ?? '書き出し先がありません')
  return errors
}

/** 画像と領域の対の書き出し */
function ImageMasksForm({ linked }: { linked?: Linked }) {
  const api = useApi()
  const client = useQueryClient()
  const draft = linked?.pairs.export
  // 手で始めた場合は, ブラウザに残した下書きで欄を戻す
  const [saved] = useState(() => (linked ? null : readPairDraft('image_masks')))
  const [images, setImages] = useState(draft?.inputs ?? saved?.inputs ?? '')
  const [masks, setMasks] = useState(draft?.targets ?? saved?.targets ?? '')
  const [classes, setClasses] = useState(
    draft ? classesText(draft.options.classes) : (saved?.classes ?? ''),
  )
  const [suffix, setSuffix] = useState(draft?.options.mask_suffix ?? saved?.suffix ?? '')
  const [fields, setFields] = useState<CommonFields>(() =>
    draft ? linkedFields(draft) : savedFields(saved),
  )
  const pairSteps = usePairSteps()
  const [steps, setSteps] = useState<EntryDrafts>(() => initialDrafts('image_masks', draft, saved))
  const sent = usePairDraft(
    'image_masks',
    !linked,
    pairDraft(images, masks, fields, steps, { suffix, classes }),
  )
  const built = itemStepsBody(steps, pairSteps?.image_masks ?? {}, entryLabels('image_masks'))
  const common = commonBody(fields, !linked)
  const named = parseClasses(classes)
  const errors = linkedErrors(
    [...common.errors, ...(named.error ? [named.error] : []), ...built.errors],
    linked,
  )
  if (!images.trim() || !masks.trim()) errors.push('画像と領域のフォルダを選んでください')
  const exporter = useMutation({
    // 引数は送った時の欄の下書き (書き出し終えたときに, 欄を変えていなければ捨てる)
    mutationFn: (_sent: string): Promise<PairExportResult | ProblemPairsResult> => {
      if (linked) {
        const options = {
          ...(named.value ? { classes: named.value } : {}),
          ...(suffix ? { mask_suffix: suffix } : {}),
          ...(built.value ? { item_steps: built.value } : {}),
        }
        return api.exportProblemPairs({
          path: linked.pairs.path,
          version: linked.version,
          overwrite: fields.overwrite,
          follow_links: fields.followLinks,
          export: linkedSettings(
            'export_image_masks',
            common.body!,
            images.trim(),
            masks.trim(),
            options,
          ),
        })
      }
      return api.exportImageMasks({
        ...common.body!,
        images: images.trim(),
        masks: masks.trim(),
        classes: named.value ?? undefined,
        mask_suffix: suffix,
        item_steps: built.value,
      })
    },
    onSuccess: (result, written) => {
      if ('changes' in result) linked?.onWritten(result)
      // 書き出し終えた欄の下書きは捨てる (次に開いたときは空の欄から). 書き出しの
      // 途中で欄を変えていれば, 変えた値を残す
      else discardPairDraft('image_masks', written)
      return client.invalidateQueries({ queryKey: ['datasets'] })
    },
  })
  // 欄を変えたら前の結果とエラーを消す (古い場所や使い方を出したままにしない)
  const { reset } = exporter
  const inputs = JSON.stringify([images, masks, classes, suffix, fields, steps])
  useEffect(() => reset(), [inputs, reset])
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
      <div className="space-y-4">
        <Card title="画像と領域">
          <div className="grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[9rem_minmax(0,1fr)] sm:items-center sm:gap-2">
            <FolderField
              label="画像のフォルダ"
              value={images}
              onChange={setImages}
              placeholder="~/data/images"
            />
            <FolderField
              label="領域のフォルダ"
              value={masks}
              onChange={setMasks}
              placeholder="~/data/masks"
            />
            <LinksField prefix="masks" fields={fields} setFields={setFields} />
            <Row id="mask-suffix" label="領域の名前の終わり">
              <input
                id="mask-suffix"
                value={suffix}
                placeholder="_mask (a.png と a_mask.png を組にする場合)"
                onChange={(event) => setSuffix(event.target.value)}
                className={inputClass}
              />
            </Row>
            <Row id="mask-classes" label="値の名前 (任意)">
              <textarea
                id="mask-classes"
                value={classes}
                placeholder={'0: background\n1: object'}
                onChange={(event) => setClasses(event.target.value)}
                className={areaClass}
              />
            </Row>
          </div>
          <p className="mt-2 text-xs text-ink-3">
            画像と領域はファイルの名前 (拡張子を除く) で組にします (それぞれ 2 階層まで)。領域は 1
            チャンネルの整数の画像です。EXIF の向きの付いた画像は向きを直して保存してから渡します。
          </p>
        </Card>
        <StepsCard form="image_masks" pairSteps={pairSteps} drafts={steps} setDrafts={setSteps} />
        <CommonCard
          prefix="masks"
          fields={fields}
          setFields={setFields}
          groupHint={'sample_000,site_a\nsample_001,site_b'}
          unlabeledHint="領域の無い画像"
        />
      </div>
      <div>
        <ExportCard
          prefix="masks"
          fields={fields}
          setFields={setFields}
          errors={errors}
          onExport={() => exporter.mutate(sent)}
          mutation={exporter}
          linked={linked}
        />
      </div>
    </div>
  )
}

/** 多視点の撮影と正解の点群の対の書き出し */
function CaptureCloudsForm({ linked }: { linked?: Linked }) {
  const api = useApi()
  const client = useQueryClient()
  const draft = linked?.pairs.export
  // 手で始めた場合は, ブラウザに残した下書きで欄を戻す (点群の単位は選ぶだけなので残さない)
  const [saved] = useState(() => (linked ? null : readPairDraft('capture_clouds')))
  const [captures, setCaptures] = useState(draft?.inputs ?? saved?.inputs ?? '')
  const [clouds, setClouds] = useState(draft?.targets ?? saved?.targets ?? '')
  const [units, setUnits] = useState(draft?.options.cloud_units ?? 'meter')
  const [fields, setFields] = useState<CommonFields>(() =>
    draft ? linkedFields(draft) : savedFields(saved),
  )
  const pairSteps = usePairSteps()
  const [steps, setSteps] = useState<EntryDrafts>(() =>
    initialDrafts('capture_clouds', draft, saved),
  )
  const sent = usePairDraft('capture_clouds', !linked, pairDraft(captures, clouds, fields, steps))
  const built = itemStepsBody(steps, pairSteps?.capture_clouds ?? {}, entryLabels('capture_clouds'))
  const common = commonBody(fields, !linked)
  const errors = linkedErrors([...common.errors, ...built.errors], linked)
  if (!captures.trim() || !clouds.trim()) errors.push('撮影と点群のフォルダを選んでください')
  const exporter = useMutation({
    // 引数は送った時の欄の下書き (書き出し終えたときに, 欄を変えていなければ捨てる)
    mutationFn: (_sent: string): Promise<PairExportResult | ProblemPairsResult> => {
      if (linked) {
        return api.exportProblemPairs({
          path: linked.pairs.path,
          version: linked.version,
          overwrite: fields.overwrite,
          follow_links: fields.followLinks,
          export: linkedSettings(
            'export_capture_clouds',
            common.body!,
            captures.trim(),
            clouds.trim(),
            { cloud_units: units, ...(built.value ? { item_steps: built.value } : {}) },
          ),
        })
      }
      return api.exportCaptureClouds({
        ...common.body!,
        captures: captures.trim(),
        clouds: clouds.trim(),
        cloud_units: units,
        item_steps: built.value,
      })
    },
    onSuccess: (result, written) => {
      if ('changes' in result) linked?.onWritten(result)
      // 書き出し終えた欄の下書きは捨てる (途中で欄を変えていれば残す)
      else discardPairDraft('capture_clouds', written)
      return client.invalidateQueries({ queryKey: ['datasets'] })
    },
  })
  // 欄を変えたら前の結果とエラーを消す
  const { reset } = exporter
  const inputs = JSON.stringify([captures, clouds, units, fields, steps])
  useEffect(() => reset(), [inputs, reset])
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
      <div className="space-y-4">
        <Card title="撮影と点群">
          <div className="grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 text-sm sm:grid-cols-[9rem_minmax(0,1fr)] sm:items-center sm:gap-2">
            <FolderField
              label="撮影のフォルダ"
              value={captures}
              onChange={setCaptures}
              placeholder="~/data/captures"
            />
            <FolderField
              label="点群のフォルダ"
              value={clouds}
              onChange={setClouds}
              placeholder="~/data/clouds"
            />
            <LinksField prefix="clouds" fields={fields} setFields={setFields} />
            <Row id="cloud-units" label="点群の単位">
              <select
                id="cloud-units"
                value={units}
                onChange={(event) => setUnits(event.target.value)}
                className="h-8 w-full rounded border border-line bg-surface px-2"
              >
                {Object.entries(CLOUD_UNITS).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label} ({value})
                  </option>
                ))}
              </select>
            </Row>
          </div>
          <p className="mt-2 text-xs text-ink-3">
            撮影 (transforms.json が入ったフォルダか、それを並べたフォルダ) と、
            点群のフォルダの直下の「撮影の名前.拡張子」を組にします。撮影の姿勢と点群に同じ平行移動
            (姿勢から求めた物の中心を原点に) をかけ、実寸 (メートル) を残します。
          </p>
        </Card>
        <StepsCard
          form="capture_clouds"
          pairSteps={pairSteps}
          drafts={steps}
          setDrafts={setSteps}
        />
        <CommonCard
          prefix="clouds"
          fields={fields}
          setFields={setFields}
          groupHint={'scan_001,object_a\nscan_002,object_a'}
          unlabeledHint="点群の無い撮影"
        />
      </div>
      <div>
        <ExportCard
          prefix="clouds"
          fields={fields}
          setFields={setFields}
          errors={errors}
          onExport={() => exporter.mutate(sent)}
          mutation={exporter}
          linked={linked}
        />
      </div>
    </div>
  )
}

/**
 * 問題の設定から始めた書き出し. 問題の設定を読み直し, 正解の種類の欄だけを下書きで埋めて出す
 */
function ProblemPairsView({ path }: { path: string }) {
  const short = useShortPath()
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  const pairs = useQuery({
    queryKey: ['problem-pairs', path],
    queryFn: () => api.problemPairs(path),
    // 欄は開いたときの下書きで埋めるので, 書き出しの後だけ読み直す
    refetchOnWindowFocus: false,
  })
  const [version, setVersion] = useState<string | null>(null)
  if (pairs.isPending) return <Spinner />
  if (pairs.error) return <ErrorBox live={false} error={pairs.error} />
  const data = pairs.data
  const linked: Linked = {
    pairs: data,
    version: version ?? data.version,
    fetching: pairs.isFetching,
    onWritten: (result) => {
      setVersion(result.version)
      void client.invalidateQueries({ queryKey: ['problem-pairs', path] })
      // 書き出した場所と答えは後ろの段階の前提の物なので, ML-Studio に進みを読み直してもらう
      onProgressChange()
    },
  }
  return (
    <>
      <Card name="問題" title={`問題: ${data.name ?? ''}`} className="mb-4">
        <p className="truncate font-mono text-xs text-ink-3" title={data.path}>
          {short(data.path)}
        </p>
        <p className="mt-2 text-sm text-ink-2">
          問題の答えで欄を埋めました。書き出すと、学習のプロジェクトの書き出し先に書き出し、
          欄の値を問題の設定に反映します。
        </p>
        {data.notes.length > 0 && (
          <ul className="mt-2 list-disc pl-5 text-xs text-warning-text">
            {data.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        )}
      </Card>
      {data.form === 'image_masks' ? (
        <ImageMasksForm linked={linked} />
      ) : (
        <CaptureCloudsForm linked={linked} />
      )}
    </>
  )
}

/** パンくず (段階の頭の画面と, データセットの一覧) */
function DatasetsCrumb() {
  return (
    <>
      <Link to="/">{STAGE_NAMES.data}</Link> / <Link to="/datasets">データセット</Link>
    </>
  )
}

/** 入力と正解がファイルの組のデータセット (バージョン 2. 中身の手順を足すとバージョン 3) を書き出す画面 */
export function PairExportPage() {
  const [params, setParams] = useSearchParams()
  const form: FormId = params.get('form') === 'capture_clouds' ? 'capture_clouds' : 'image_masks'
  const problem = params.get('problem')
  if (problem) {
    return (
      <>
        <PageHeader
          title="ファイルの組を書き出す"
          subtitle="問題から始めた書き出しです。問題の答えで埋め、書き出した設定を問題の設定に反映します。"
          breadcrumb={<DatasetsCrumb />}
        />
        <ProblemPairsView key={problem} path={problem} />
      </>
    )
  }
  return (
    <>
      <PageHeader
        title="ファイルの組を書き出す"
        subtitle="正解が列でなくファイルのデータを、学習のプロジェクトで読める形 (dataset.yaml のバージョン 2。1 件ごとの前処理を足すとバージョン 3) に書き出します。"
        breadcrumb={<DatasetsCrumb />}
      />
      <div className="mb-4">
        <Tabs
          items={TABS}
          value={form}
          onChange={(id) => setParams({ form: id }, { replace: true })}
          idBase="pairs"
          label="書き出す組"
        />
      </div>
      {/* 両方の欄を残し, 選んでいない方を隠す (切り替えても入れた値と結果を残す) */}
      <div {...tabPanelProps('pairs', form)}>
        <div hidden={form !== 'image_masks'}>
          <ImageMasksForm />
        </div>
        <div hidden={form !== 'capture_clouds'}>
          <CaptureCloudsForm />
        </div>
      </div>
    </>
  )
}
