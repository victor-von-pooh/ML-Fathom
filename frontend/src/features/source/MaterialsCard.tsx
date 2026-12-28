import type { Material, Profile, Recipe } from '../../api/types'
import { Card } from '../../components/common'
import { withAligned, withMaterial } from '../../lib/materials'
import { kindName } from '../../lib/names'
import { stepName } from '../../lib/stepNames'

// 件と相手の大きさをそろえる 1 件ごとの前処理 (ML-EDA の ALIGNED_STEPS と同じ)
const ALIGNED: Record<string, string[]> = {
  image: ['resize'],
  audio: ['resample', 'mix_channels', 'fix_length'],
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
  onChange,
}: {
  /** データの種類 */
  kind: string
  profile: Profile
  recipe: Recipe
  /** 足せるもの (partnerChoices) */
  choices: Material[]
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
                    checked={current.align ?? false}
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
            </li>
          )
        })}
      </ul>
    </Card>
  )
}
