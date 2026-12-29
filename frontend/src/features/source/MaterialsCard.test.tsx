// 書き出す材料の欄: 材料だけにかける手順の引数を見て変えられることと, 手順の無い材料の見た目
import { fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { expect, test } from 'vitest'

import type { ItemStepInfo, Material, Profile, Recipe } from '../../api/types'
import { MaterialsCard } from './MaterialsCard'

const RAW: ItemStepInfo = {
  op: 'raw_values',
  kind: 'image',
  params: { scale: '元の数に掛ける数', missing: '測れなかった所の印に使っている元の数' },
  description: '元の数で使う',
  fits: false,
  limits: {},
}

const DEPTH: Material = {
  name: 'depth',
  kind: 'image',
  column: 'depth',
  align: true,
  item_steps: [{ op: 'raw_values', scale: 0.001, missing: 65535 }],
}
const SHARP: Material = {
  name: 'sharp',
  kind: 'image',
  column: 'sharp',
  align: true,
  item_steps: [],
}
const POSE: Material = { name: 'pose', kind: 'array', column: 'pose' }

const PROFILE = {
  items: { kind: 'image', recommended: { materials: [DEPTH, SHARP, POSE], steps: [] } },
  findings: [],
} as unknown as Profile

/** 欄を描いて, 今のレシピを読む関数を返す */
function renderCard(materials: Material[]): () => Recipe {
  let latest: Recipe = {
    format_version: 1,
    target: null,
    task: 'none',
    steps: [],
    split: { method: 'random' },
    materials,
  }
  function Holder() {
    const [recipe, setRecipe] = useState(latest)
    latest = recipe
    return (
      <MaterialsCard
        kind="image"
        profile={PROFILE}
        recipe={recipe}
        choices={[DEPTH, SHARP, POSE]}
        infos={[RAW]}
        onChange={setRecipe}
      />
    )
  }
  render(<Holder />)
  return () => latest
}

test('材料だけにかける手順の引数を欄に出し, 変えるか空にすると, その材料の手順だけが変わる', () => {
  const recipe = renderCard([DEPTH, SHARP, POSE])
  const list = screen.getByRole('list', { name: 'depth だけにかける 1 件ごとの前処理' })
  expect(within(list).getByText('元の数のまま使う')).toBeInTheDocument()
  const missing = within(list).getByRole('textbox', { name: 'depth の測れなかった所の印' })
  expect(missing).toHaveValue('65535')
  expect(missing).toHaveAccessibleDescription('測れなかった所の印に使っている元の数')
  const scale = within(list).getByRole('textbox', { name: 'depth の掛ける数' })
  expect(scale).toHaveValue('0.001')

  fireEvent.change(scale, { target: { value: '0.0005' } })
  fireEvent.blur(scale)
  fireEvent.change(missing, { target: { value: '' } })
  fireEvent.blur(missing)
  expect(recipe().materials).toEqual([
    { ...DEPTH, item_steps: [{ op: 'raw_values', scale: 0.0005 }] },
    SHARP,
    POSE,
  ])
  // 空にした後も欄は残り, 書き直せる
  const emptied = screen.getByRole('textbox', { name: 'depth の測れなかった所の印' })
  fireEvent.change(emptied, { target: { value: '65535' } })
  fireEvent.blur(emptied)
  expect(recipe().materials?.[0]?.item_steps).toEqual([
    { op: 'raw_values', scale: 0.0005, missing: 65535 },
  ])
})

test('手順の無い材料と, 書き出さない材料には, 手順の欄を出さない', () => {
  renderCard([SHARP, POSE])
  expect(screen.queryByRole('textbox')).toBeNull()
  expect(screen.queryByRole('list', { name: /だけにかける/ })).toBeNull()

  // 書き出す材料に足すと, 分析の下書きの値が入る
  fireEvent.click(screen.getByRole('checkbox', { name: /^depth/ }))
  expect(screen.getByRole('textbox', { name: 'depth の測れなかった所の印' })).toHaveValue('65535')
})

test('一覧に無い手順の材料では, 手順の名前だけを出す', () => {
  renderCard([{ ...DEPTH, item_steps: [{ op: 'later_step', amount: 3 }] }])
  const list = screen.getByRole('list', { name: 'depth だけにかける 1 件ごとの前処理' })
  expect(within(list).getByText('later_step')).toBeInTheDocument()
  expect(within(list).queryByRole('textbox')).toBeNull()
})
