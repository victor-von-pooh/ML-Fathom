// 書き出す入力データの欄: 入力データだけにかける手順の引数を見て変えられることと, 手順の無い入力データの見た目,
// 測れなかった所のある深度の埋め方と縮め方
import { fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { expect, test } from 'vitest'

import type { ItemStepInfo, Material, Profile, Recipe, RecipeStep } from '../../api/types'
import { MaterialsCard } from './MaterialsCard'

const RAW: ItemStepInfo = {
  op: 'raw_values',
  kind: 'image',
  params: {
    scale: '元の数に掛ける数',
    missing: '測れなかった所の印に使っている元の数',
    fill: 'zero か near',
  },
  description: '元の数で使う',
  fits: false,
  limits: {},
}

const LENGTH: ItemStepInfo = {
  op: 'fix_length',
  kind: 'audio',
  params: { seconds: 'そろえる長さ (秒)' },
  description: '決まった長さに切るか、0 (無音) で埋める',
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
function renderCard(
  materials: Material[],
  items: RecipeStep[] = [],
  profile: Profile = PROFILE,
  choices: Material[] = [DEPTH, SHARP, POSE],
): () => Recipe {
  let latest: Recipe = {
    format_version: 1,
    target: null,
    task: 'none',
    steps: [],
    split: { method: 'random' },
    materials,
    item_steps: items,
  }
  function Holder() {
    const [recipe, setRecipe] = useState(latest)
    latest = recipe
    return (
      <MaterialsCard
        kind="image"
        profile={profile}
        recipe={recipe}
        choices={choices}
        infos={[RAW, LENGTH]}
        onChange={setRecipe}
      />
    )
  }
  render(<Holder />)
  return () => latest
}

test('入力データだけにかける手順の引数を欄に出し, 変えるか空にすると, その入力データの手順だけが変わる', () => {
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

test('手順の無い入力データと, 書き出さない入力データには, 手順の欄を出さない', () => {
  renderCard([SHARP, POSE])
  expect(screen.queryByRole('textbox')).toBeNull()
  expect(screen.queryByRole('list', { name: /だけにかける/ })).toBeNull()

  // 書き出す入力データに足すと, 分析の下書きの値が入る
  fireEvent.click(screen.getByRole('checkbox', { name: /^depth/ }))
  expect(screen.getByRole('textbox', { name: 'depth の測れなかった所の印' })).toHaveValue('65535')
})

test('一覧に無い手順の入力データでは, 手順の名前だけを出す', () => {
  renderCard([{ ...DEPTH, item_steps: [{ op: 'later_step', amount: 3 }] }])
  const list = screen.getByRole('list', { name: 'depth だけにかける 1 件ごとの前処理' })
  expect(within(list).getByText('later_step')).toBeInTheDocument()
  expect(within(list).queryByRole('textbox')).toBeNull()
})

test('測れなかった所の扱いは名前から選び, 既定に戻すと手順から消える', () => {
  const recipe = renderCard([DEPTH])
  const fill = screen.getByRole('combobox', { name: 'depth の測れなかった所の扱い' })
  expect(fill).toHaveValue('zero')
  expect(
    within(fill)
      .getAllByRole('option')
      .map((item) => item.textContent),
  ).toEqual(['0 のまま (既定)', '周りの測れた値で埋める'])
  // 正解や 3D の点には使わない方がよいことを, 選ぶ欄の説明に書く
  expect(fill).toHaveAccessibleDescription(
    /深度を正解にするときと、深度から 3D の点を求めるときは、既定のままにしてください。/,
  )
  const steps = () => recipe().materials?.[0]?.item_steps
  fireEvent.change(fill, { target: { value: 'near' } })
  expect(steps()).toEqual([{ ...DEPTH.item_steps![0], fill: 'near' }])
  fireEvent.change(fill, { target: { value: 'zero' } })
  expect(steps()).toEqual(DEPTH.item_steps)
})

test('写真と同じ大きさに平均で縮めると選べ, 選び直すか, そろえるのをやめると消える', () => {
  const size = { op: 'resize', width: 32, height: 24 }
  const recipe = renderCard([DEPTH, SHARP], [size])
  // 元の数で使わない相手では選べない
  expect(screen.queryByRole('combobox', { name: 'sharp の元の数の縮め方' })).toBeNull()
  const shrink = () => screen.getByRole('combobox', { name: 'depth の元の数の縮め方' })
  expect(shrink()).toHaveValue('nearest')
  fireEvent.change(shrink(), { target: { value: 'mean' } })
  expect(recipe().materials).toEqual([
    { ...DEPTH, align: false, item_steps: [...DEPTH.item_steps!, { ...size, method: 'mean' }] },
    SHARP,
  ])
  // 写真と同じ大きさのままなので, そろえる印は付いたまま. 大きさの欄は写真の手順だけに出す
  expect(shrink()).toHaveValue('mean')
  const together = screen.getByRole('checkbox', { name: /depth にも同じ値でかける/ })
  expect(together).toBeChecked()
  const list = screen.getByRole('list', { name: 'depth だけにかける 1 件ごとの前処理' })
  expect(within(list).getAllByRole('listitem')).toHaveLength(1)
  fireEvent.change(shrink(), { target: { value: 'nearest' } })
  expect(recipe().materials).toEqual([DEPTH, SHARP])

  fireEvent.change(shrink(), { target: { value: 'mean' } })
  fireEvent.click(together)
  expect(recipe().materials).toEqual([{ ...DEPTH, align: false }, SHARP])
  expect(screen.queryByRole('combobox', { name: 'depth の元の数の縮め方' })).toBeNull()
})

test('写真の大きさをそろえる手順が無ければ, 縮め方は出さない', () => {
  renderCard([DEPTH])
  expect(screen.queryByRole('combobox', { name: 'depth の元の数の縮め方' })).toBeNull()
})

test('写真と組にした音の長さをそろえる手順では, 切る件の数を欄に出し, 秒数を変えると出さない', () => {
  const sound: Material = {
    name: 'sound',
    kind: 'audio',
    column: 'sound',
    item_steps: [{ op: 'fix_length', seconds: 1.5 }],
  }
  const profile = {
    ...PROFILE,
    findings: [
      { severity: 'warning', code: 'paired_shapes', message: '長い 4 件は…', columns: ['sound'] },
      { severity: 'warning', code: 'paired_missing', message: '相手が無い…', columns: ['sound'] },
      { severity: 'warning', code: 'paired_shapes', message: '別の相手…', columns: ['sharp'] },
    ],
  } as unknown as Profile
  const recipe = renderCard([sound, SHARP], [], profile, [sound, SHARP])
  expect(screen.getByText('長い 4 件は…')).toBeInTheDocument()
  expect(screen.queryByText('相手が無い…')).not.toBeInTheDocument()
  // 写真と同じ種類の相手は, 写真の手順でそろえるので出さない
  expect(screen.queryByText('別の相手…')).not.toBeInTheDocument()

  // 数は下書きの秒数のときのもの
  fireEvent.change(screen.getByLabelText('sound の長さの秒数'), { target: { value: '3' } })
  fireEvent.blur(screen.getByLabelText('sound の長さの秒数'))
  expect(recipe().materials![0]!.item_steps).toEqual([{ op: 'fix_length', seconds: 3 }])
  expect(screen.queryByText('長い 4 件は…')).not.toBeInTheDocument()
})

test('初めの入力データに入っていないものは, 選ぶまで書き出さないことと, 理由のある所を伝える', () => {
  const heat: Material = { name: 'heat', kind: 'array', column: 'heat', align: true }
  const profile = {
    ...PROFILE,
    items: { ...PROFILE.items, optional: { materials: [heat] } },
  } as Profile
  const recipe = renderCard([], [], profile, [POSE, heat])
  expect(screen.getAllByText(/選ぶまで書き出しません/)).toHaveLength(1)
  fireEvent.click(screen.getByRole('checkbox', { name: /heat/ }))
  expect(recipe().materials).toEqual([heat])
  expect(screen.queryByText(/選ぶまで書き出しません/)).not.toBeInTheDocument()
})
