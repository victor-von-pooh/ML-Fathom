import type { ReactNode } from 'react'

import type { BesideColumn, ColumnUse, ItemStepInfo, Recipe } from '../../api/types'
import { describedBy } from '../../components/common-utils'
import {
  canLog,
  isDate,
  isDropped,
  missingChoices,
  missingOf,
  scaleOf,
  tableColumns,
  tableMaterial,
  textMaterial,
  columnUse,
  withColumn,
  withColumnChoice,
  withMaterialName,
  type MissingChoice,
  type ScaleChoice,
} from '../../lib/beside'
import { formatNumber } from '../../lib/format'
import { withMaterialStep } from '../../lib/materials'
import { kindName } from '../../lib/names'
import { MaterialSteps } from './MaterialSteps'

/** 列の使い方の名前 */
const USES: Record<ColumnUse, string> = { number: '数', category: '種類', text: '文' }

/** 欠けた値の扱いの名前 */
const MISSING: Record<MissingChoice, string> = {
  median: '中央値で埋める',
  mean: '平均で埋める',
  most_frequent: '最も多い値で埋める',
  drop: 'その件を除く',
}

/** 値のそろえ方の名前 */
const SCALES: Record<ScaleChoice, string> = {
  standardize: '標準化 (平均 0、標準偏差 1 にする)',
  log: '対数にしてから標準化 (一部だけ大きな値がある列に)',
  minmax: '0 から 1 の間にそろえる',
  none: 'そのまま',
}

const FIELD = 'h-8 w-full min-w-0 rounded border border-line bg-surface px-2 text-xs'

/** 名前の横に出す, 値の様子 (種類の数か範囲と, 欠けた件の数) */
function summaryOf(column: BesideColumn): string {
  const { info } = column
  const [use] = column.uses
  const range =
    typeof info.min === 'number' && typeof info.max === 'number'
      ? `数 (${formatNumber(info.min)} 〜 ${formatNumber(info.max)})`
      : `数 (${formatNumber(info.unique)} 種類)`
  const shape = isDate(column)
    ? '日時'
    : use === 'number'
      ? range
      : use === 'text'
        ? '文字'
        : `${formatNumber(info.unique)} 種類`
  return info.missing > 0 ? `${shape}、欠けた値 ${formatNumber(info.missing)} 件` : shape
}

/** ラベルと, 右に置く欄 */
function Field({ id, label, children }: { id: string; label: string; children: ReactNode }) {
  return (
    <>
      <label htmlFor={id} className="pt-1.5 text-xs text-ink-2">
        {label}
      </label>
      <div className="min-w-0">{children}</div>
    </>
  )
}

/** 学習のコードに届く名前の欄. 使えない名前の理由は, 前処理を試した結果の文 (issue) で伝える */
function NameField({
  id,
  label,
  name,
  about,
  issue,
  locked,
  onChange,
}: {
  id: string
  /** 読み上げる名前 (同じ見出しの欄が列ごとに並ぶため) */
  label: string
  name: string
  about?: string
  /** 今のレシピを試したときのエラーがある欄の id */
  issue?: string
  /** 式で組み立てる問題で, 名前が決まっているか */
  locked: boolean
  onChange: (name: string) => void
}) {
  return (
    <Field id={id} label="材料の名前">
      <input
        id={id}
        value={name}
        readOnly={locked}
        spellCheck={false}
        aria-label={label}
        aria-describedby={describedBy(`${id}-about`, issue)}
        onChange={(event) => onChange(event.target.value)}
        className={`${FIELD} font-mono read-only:text-ink-3`}
      />
      <p id={`${id}-about`} className="mt-0.5 text-[11px] text-ink-3">
        {about}
        {locked
          ? '式で使う名前なので、変えられません。'
          : '学習のコードと、モデルの入力の名前になります。英字で始まる英数字と _ で付けます。'}
      </p>
    </Field>
  )
}

/** 足した列の使い方, 欠けた値, 値のそろえ方の欄 */
function ColumnFields({
  id,
  column,
  use,
  recipe,
  plain,
  onUse,
  onChange,
}: {
  /** 欄の id の頭 */
  id: string
  column: BesideColumn
  /** 今の使い方 */
  use: ColumnUse
  recipe: Recipe
  /** 式で組み立てる問題か (値の単位を変える手順を選ばせない) */
  plain: boolean
  onUse: (use: ColumnUse) => void
  onChange: (recipe: Recipe) => void
}) {
  const { name, info } = column
  const missing = missingOf(recipe, name)
  const choices = missingChoices(column, use)
  const scale = scaleOf(recipe, name)
  // 手順の一覧で直接選んだ, ここに無い埋め方 (決めた値で埋めるなど)
  const other = missing !== null && !choices.includes(missing)
  return (
    <>
      {column.uses.length > 1 && !plain && (
        <Field id={`${id}-use`} label="使い方">
          <select
            id={`${id}-use`}
            aria-label={`${name} の使い方`}
            value={use}
            onChange={(event) => onUse(event.target.value as ColumnUse)}
            className={FIELD}
          >
            {column.uses.map((item) => (
              <option key={item} value={item}>
                {USES[item]}
              </option>
            ))}
          </select>
        </Field>
      )}
      {info.missing > 0 && (
        <Field id={`${id}-missing`} label="欠けた値">
          <select
            id={`${id}-missing`}
            aria-label={`${name} の欠けた値`}
            value={other ? 'other' : (missing ?? '')}
            onChange={(event) =>
              onChange(
                withColumnChoice(
                  recipe,
                  column,
                  { missing: (event.target.value || null) as MissingChoice | null },
                  plain,
                ),
              )
            }
            className={FIELD}
          >
            {(use === 'text' || missing === null) && (
              <option value="" disabled={use !== 'text'}>
                {use === 'text' ? '空の文として書き出す' : '選んでください'}
              </option>
            )}
            {other && (
              <option value="other" disabled>
                前処理の手順で決めた方法
              </option>
            )}
            {choices.map((item) => (
              <option key={item} value={item}>
                {MISSING[item]}
              </option>
            ))}
          </select>
          {!plain && (missing === 'median' || missing === 'mean') && (
            <p className="mt-0.5 text-[11px] text-ink-3">
              値が欠けていたかを表す列も、一緒に入力に足します。
            </p>
          )}
        </Field>
      )}
      {use === 'number' && !isDate(column) && !plain && (
        <Field id={`${id}-scale`} label="値のそろえ方">
          <select
            id={`${id}-scale`}
            aria-label={`${name} の値のそろえ方`}
            value={scale}
            onChange={(event) =>
              onChange(
                withColumnChoice(recipe, column, { scale: event.target.value as ScaleChoice }),
              )
            }
            className={FIELD}
          >
            {(Object.keys(SCALES) as ScaleChoice[])
              .filter((item) => item !== 'log' || scale === 'log' || canLog(column))
              .map((item) => (
                <option key={item} value={item}>
                  {SCALES[item]}
                </option>
              ))}
          </select>
        </Field>
      )}
    </>
  )
}

/**
 * 画像や音声と一緒に置いた表 (metadata.csv) の列を, 書き出す材料に足したり外したりする欄
 *
 * 足した状態はレシピだけに持つ (前処理の手順の一覧で直しても, ここの表示がずれないように)
 */
export function BesideColumns({
  kind,
  recipe,
  columns,
  draft,
  plain,
  infos,
  issue,
  onChange,
}: {
  /** データの種類 */
  kind: string
  recipe: Recipe
  /** 表の列の分析 */
  columns: BesideColumn[]
  /** 初めのレシピ (問題から始めていなければ null) */
  draft: Recipe | null
  /** 式で組み立てる問題か */
  plain: boolean
  /** 1 件ごとの前処理の一覧 (引数の名前と説明を引く) */
  infos: ItemStepInfo[]
  /** 今のレシピを試したときのエラーの文 */
  issue: string | null
  onChange: (recipe: Recipe) => void
}) {
  const table = tableMaterial(recipe)
  const answers = [recipe.target, ...(recipe.targets ?? [])]
  const used = columns.some((column) => columnUse(recipe, column.name) !== null)
  const issueId = used && issue ? 'beside-issue' : undefined
  return (
    <section aria-label="表の列">
      <h3 className="text-xs font-semibold text-ink-2">表の列</h3>
      <p className="mt-1 mb-2 text-xs text-ink-3">
        {plain
          ? `${kindName(kind)}と一緒に置いた表の列のうち、式で使うものです。`
          : `${kindName(kind)}と一緒に置いた表の列です。足した列は、${kindName(kind)}と一緒に学習の入力になります。予測するときにも手に入る列だけを足してください。`}
      </p>
      <ul className="space-y-2">
        {columns.map((column, index) => {
          const { name } = column
          const use = columnUse(recipe, name)
          const reason =
            column.reason ??
            (answers.includes(name) ? '正解の列なので、材料には足せません。' : null)
          const text = textMaterial(recipe, name)
          // 列の名前には空白が入ることがあり, id に使えない
          const id = `beside-${index}`
          // 外せなくならないように, 後から足せなくなった列も, 足してある間は外せる
          const locked = reason !== null && use === null
          const notes = [
            ...(reason === null ? column.notes.map((note) => note.message) : []),
            ...(reason === null && !plain && isDropped(draft, name)
              ? [
                  `${name} は、問題の設定で使うと決めていない列です。予測するときに分かる値かを確かめてから足してください。`,
                ]
              : []),
          ]
          return (
            <li key={name} className="rounded-lg border border-line px-3 py-2 text-sm">
              <label className="flex flex-wrap items-center gap-x-2">
                <input
                  type="checkbox"
                  checked={use !== null}
                  disabled={locked}
                  aria-describedby={reason || notes.length > 0 ? `${id}-notes` : undefined}
                  onChange={(event) =>
                    onChange(
                      withColumn(
                        recipe,
                        columns,
                        name,
                        event.target.checked ? column.uses[0]! : null,
                        draft,
                        plain,
                      ),
                    )
                  }
                />
                <span className="font-mono [overflow-wrap:anywhere]">{name}</span>
                {!locked && <span className="text-xs text-ink-3">{summaryOf(column)}</span>}
              </label>
              {(reason || notes.length > 0) && (
                <div id={`${id}-notes`} className="mt-1 space-y-1 pl-6 text-xs">
                  {reason && <p className="text-ink-3">{reason}</p>}
                  {notes.map((note) => (
                    <p key={note} className="text-warning-text">
                      {note}
                    </p>
                  ))}
                </div>
              )}
              {use && (
                <div className="mt-2 grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 pl-6 empty:hidden sm:grid-cols-[7rem_minmax(0,1fr)] sm:gap-y-2">
                  <ColumnFields
                    id={id}
                    column={column}
                    use={use}
                    recipe={recipe}
                    plain={plain}
                    onUse={(next) =>
                      onChange(withColumn(recipe, columns, name, next, draft, plain))
                    }
                    onChange={onChange}
                  />
                  {text && (
                    <NameField
                      id={`${id}-name`}
                      label={`${name} の材料の名前`}
                      name={text.name}
                      issue={issueId}
                      locked={plain}
                      onChange={(next) => onChange(withMaterialName(recipe, name, next))}
                    />
                  )}
                </div>
              )}
              {text?.item_steps?.length ? (
                <MaterialSteps
                  item={text}
                  shared={false}
                  infos={infos}
                  onChange={(index, step) => onChange(withMaterialStep(recipe, name, index, step))}
                />
              ) : null}
            </li>
          )
        })}
      </ul>
      {table && (
        <div className="mt-3 grid grid-cols-[minmax(0,1fr)] gap-x-2 gap-y-1 sm:grid-cols-[7rem_minmax(0,1fr)]">
          <NameField
            id="beside-table-name"
            label="数と種類の列をまとめた材料の名前"
            name={table.name}
            about={`${tableColumns(recipe).join('、')} は、まとめて 1 つの材料になります。`}
            issue={issueId}
            locked={plain}
            onChange={(next) => onChange(withMaterialName(recipe, null, next))}
          />
        </div>
      )}
      <p id="beside-issue" role="status" className="mt-2 text-xs text-critical-text empty:hidden">
        {issueId ? issue : ''}
      </p>
    </section>
  )
}
