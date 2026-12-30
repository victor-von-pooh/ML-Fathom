import type { ItemStepInfo, Material, Profile, Recipe, RecipeStep } from '../../api/types'
import { Card } from '../../components/common'
import {
  canShrink,
  fittedNotes,
  shrinksByMean,
  withAligned,
  withMaterial,
  withMaterialStep,
} from '../../lib/materials'
import { kindName } from '../../lib/names'
import { MEAN, RESIZE_STEP, paramAbout, stepChoice } from '../../lib/stepChoices'
import { paramName, stepName } from '../../lib/stepNames'
import { ChoiceSelect, StepParamInput } from './StepParamInput'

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
  /** 書き出す材料の 1 つ */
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

/** 材料だけにかける手順と, その引数の欄 (件とそろえる大きさは, 件の手順のほうで変える) */
function MaterialSteps({
  item,
  shared,
  infos,
  onChange,
}: {
  /** 書き出す材料の 1 つ */
  item: Material
  /** 件と同じ大きさに縮める手順を持つか (上の欄で選ぶので, ここには出さない) */
  shared: boolean
  infos: ItemStepInfo[]
  onChange: (index: number, step: RecipeStep) => void
}) {
  return (
    <ol className="mt-2 space-y-2 pl-6" aria-label={`${item.name} だけにかける 1 件ごとの前処理`}>
      {(item.item_steps ?? []).map((step, index) => {
        if (shared && step.op === RESIZE_STEP) return null
        const before = item.item_steps!.slice(0, index)
        const info = infos.find((one) => one.op === step.op && one.kind === item.kind)
        return (
          <li key={`${index}-${step.op}`} className="rounded border border-line p-2">
            <p className="text-xs">
              <span className="font-semibold" title={step.op}>
                {stepName(step.op)}
              </span>
              <span className="ml-2 text-ink-3">{info?.description}</span>
            </p>
            <div className="mt-1 grid grid-cols-[minmax(0,1fr)] gap-2 sm:grid-cols-[9rem_minmax(0,1fr)]">
              {Object.entries(info?.params ?? {}).map(([name, description]) => {
                const id = `material-${item.column}-${index}-${name}`
                return (
                  <div key={name} className="contents">
                    <label htmlFor={id} title={name} className="pt-1 text-xs text-ink-2">
                      {paramName(name, step.op)}
                    </label>
                    <div>
                      <StepParamInput
                        id={id}
                        step={step}
                        name={name}
                        before={before}
                        label={`${item.name} の${paramName(name, step.op)}`}
                        describedBy={`${id}-about`}
                        onChange={(next) => onChange(index, next)}
                      />
                      <p id={`${id}-about`} className="mt-0.5 text-[11px] text-ink-3">
                        {paramAbout(step.op, name, description, before)}
                      </p>
                    </div>
                  </div>
                )
              })}
            </div>
          </li>
        )
      })}
    </ol>
  )
}

/**
 * 画像か音声の 1 件ごとに組にしたもの (きれいな画像, 元の音, 数値の配列など) を, 書き出す材料に
 * 足したり外したりする欄
 */
export function MaterialsCard({
  kind,
  profile,
  recipe,
  choices,
  infos,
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
  onChange: (recipe: Recipe) => void
}) {
  const chosen = (item: Material) =>
    (recipe.materials ?? []).find((material) => material.column === item.column)
  const count = choices.filter(chosen).length
  const aligned = (ALIGNED[kind] ?? []).map((op) => `「${stepName(op)}」`).join('')
  return (
    <Card name="書き出す材料" title={`書き出す材料 (${count})`}>
      <p className="mb-2 text-xs text-ink-3">
        {`${kindName(kind)}の 1 件ごとに組にしたものです。選んだものは、${kindName(kind)}と一緒に書き出し、学習のコードにこの名前で届きます。学習の式では、入力としても正解としても使えます。`}
      </p>
      <ul className="space-y-2">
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
    </Card>
  )
}
