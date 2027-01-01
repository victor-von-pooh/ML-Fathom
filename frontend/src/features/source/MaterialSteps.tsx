import type { ItemStepInfo, Material, RecipeStep } from '../../api/types'
import { RESIZE_STEP, paramAbout } from '../../lib/stepChoices'
import { paramName, stepName } from '../../lib/stepNames'
import { StepParamInput } from './StepParamInput'

/** 入力データだけにかける手順と, その引数の欄 (件とそろえる大きさは, 件の手順のほうで変える) */
export function MaterialSteps({
  item,
  shared,
  infos,
  onChange,
}: {
  /** 書き出す入力データの 1 つ */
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
