import type { ReactNode } from 'react'

import type { ItemStepInfo, Material, Profile, Recipe } from '../../api/types'
import { Card } from '../../components/common'
import {
  canShrink,
  fittedNotes,
  isOptional,
  shrinksByMean,
  withAligned,
  withMaterial,
  withMaterialStep,
} from '../../lib/materials'
import { kindName } from '../../lib/names'
import { MEAN, RESIZE_STEP, stepChoice } from '../../lib/stepChoices'
import { paramName, stepName } from '../../lib/stepNames'
import { MaterialSteps } from './MaterialSteps'
import { ChoiceSelect } from './StepParamInput'

/** 画像の縮め方の引数 */
const SHRINK = 'method'

// 件と相手の大きさをそろえる 1 件ごとの前処理 (ML-EDA の ALIGNED_STEPS と同じ)
const ALIGNED: Record<string, string[]> = {
  image: ['resize'],
  audio: ['resample', 'mix_channels', 'fix_length'],
}

/** 件と同じ大きさにそろえるときの, 元の数で使う画像の縮め方を選ぶ欄 */
function ShrinkField({
  item,
  mean,
  onChange,
}: {
  /** 書き出す入力データの 1 つ */
  item: Material
  /** 測れた画素の平均で縮めるか */
  mean: boolean
  onChange: (mean: boolean) => void
}) {
  const id = `material-${item.column}-shrink`
  const choice = stepChoice(RESIZE_STEP, SHRINK)!
  return (
    <div className="mt-2 grid grid-cols-[minmax(0,1fr)] gap-2 pl-6 sm:grid-cols-[9rem_minmax(0,1fr)]">
      <label htmlFor={id} title={SHRINK} className="pt-1 text-xs text-ink-2">
        {paramName(SHRINK, RESIZE_STEP)}
      </label>
      <div>
        <ChoiceSelect
          id={id}
          choice={choice}
          value={mean ? MEAN : undefined}
          label={`${item.name} の${paramName(SHRINK, RESIZE_STEP)}`}
          describedBy={`${id}-about`}
          onChange={(value) => onChange(value === MEAN)}
        />
        <p id={`${id}-about`} className="mt-0.5 text-[11px] text-ink-3">
          {choice.about}
        </p>
      </div>
    </div>
  )
}

/**
 * 画像か音声の 1 件ごとに組にしたもの (きれいな画像, 元の音, 数値の配列など) を, 書き出す入力データに
 * 足したり外したりする欄. 一緒に置いた表の列の欄 (BesideColumns) は children で受け取る
 */
export function MaterialsCard({
  kind,
  profile,
  recipe,
  choices,
  infos,
  columnCount = 0,
  children,
  onChange,
}: {
  /** データの種類 */
  kind: string
  profile: Profile
  recipe: Recipe
  /** 足せるもの (partnerChoices) */
  choices: Material[]
  /** 1 件ごとの前処理の一覧 (引数の名前と説明を引く) */
  infos: ItemStepInfo[]
  /** 足した表の列の数 */
  columnCount?: number
  children?: ReactNode
  onChange: (recipe: Recipe) => void
}) {
  const chosen = (item: Material) =>
    (recipe.materials ?? []).find((material) => material.column === item.column)
  const count = choices.filter(chosen).length + columnCount
  const aligned = (ALIGNED[kind] ?? []).map((op) => `「${stepName(op)}」`).join('')
  return (
    <Card name="書き出す入力データ" title={`書き出す入力データ (${count})`}>
      {choices.length > 0 && (
        <p className="mb-2 text-xs text-ink-3">
          {`${kindName(kind)}の 1 件ごとに組にしたものです。選んだものは、${kindName(kind)}と一緒に書き出し、学習のコードにこの名前で届きます。学習の式では、入力としても正解としても使えます。`}
        </p>
      )}
      <ul className="space-y-2 not-last:mb-4 empty:hidden">
        {choices.map((item) => {
          const current = chosen(item)
          const mean = current !== undefined && shrinksByMean(recipe, current)
          const together = mean || (current?.align ?? false)
          return (
            <li key={item.column} className="rounded-lg border border-line px-3 py-2 text-sm">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={current !== undefined}
                  onChange={(event) =>
                    onChange(withMaterial(recipe, profile, item, event.target.checked))
                  }
                />
                <span className="font-mono">{item.name}</span>
                <span className="text-xs text-ink-3">{kindName(item.kind)}</span>
              </label>
              {!current && isOptional(profile, item) && (
                <p className="mt-1 pl-6 text-xs text-ink-3">
                  選ぶまで書き出しません。理由は、分析の気付きにあります。
                </p>
              )}
              {current && item.kind === kind && aligned && (
                <label className="mt-1 flex items-start gap-2 pl-6 text-xs text-ink-2">
                  <input
                    type="checkbox"
                    className="mt-0.5"
                    checked={together}
                    onChange={(event) =>
                      onChange(withAligned(recipe, item.column!, event.target.checked))
                    }
                  />
                  <span>
                    {`1 件ごとの前処理の${aligned}を、${item.name} にも同じ値でかける。`}
                    {kind === 'image' &&
                      '小さな画像から大きな画像を作る課題のように、大きさを変えたくないときは外します。'}
                  </span>
                </label>
              )}
              {current && together && canShrink(recipe, current) && (
                <ShrinkField
                  item={current}
                  mean={mean}
                  onChange={(next) => onChange(withAligned(recipe, item.column!, true, next))}
                />
              )}
              {current &&
                fittedNotes(kind, profile, item, current).map((note) => (
                  <p key={note} className="mt-1 pl-6 text-xs text-ink-2">
                    {note}
                  </p>
                ))}
              {current?.item_steps?.length ? (
                <MaterialSteps
                  item={current}
                  shared={mean}
                  infos={infos}
                  onChange={(index, step) =>
                    onChange(withMaterialStep(recipe, item.column!, index, step))
                  }
                />
              ) : null}
            </li>
          )
        })}
      </ul>
      {children}
    </Card>
  )
}
