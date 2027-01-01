import { expect, test } from 'vitest'

import type { Profile, Recipe } from '../api/types'
import {
  followSize,
  hasPartner,
  isOptional,
  keepsValues,
  partnerChoices,
  plainPair,
  pointValues,
  seenPartners,
  withAligned,
  withMaterial,
} from './materials'

const SHARP = { name: 'sharp', kind: 'image', column: 'sharp', align: true, item_steps: [] }
const DEPTH = { name: 'depth', kind: 'array', column: 'depth' }
const SOUND = { name: 'sound', kind: 'audio', column: 'sound', item_steps: [] }
const FILTER = { op: 'filter_rows', column: 'sharp', compare: 'notna' }

const PROFILE = {
  items: { kind: 'image', recommended: { materials: [DEPTH, SHARP], steps: [FILTER] } },
  findings: [],
} as unknown as Profile

const RECIPE: Recipe = {
  format_version: 1,
  target: null,
  task: 'none',
  steps: [{ op: 'drop_duplicates' }],
  split: { method: 'random' },
}

test('組にしたものは画像と音声だけで選べ, 見本に出すのは画像と音声の相手だけ', () => {
  expect(partnerChoices('image', PROFILE)).toEqual([DEPTH, SHARP])
  expect(seenPartners('image', PROFILE)).toEqual([SHARP])
  // 件と種類の違う相手も出す
  expect(seenPartners('audio', PROFILE)).toEqual([SHARP])
  // 数値の配列の下書きは, 入力データを持っていても選ばせない (レシピに初めから入るため)
  expect(partnerChoices('array', PROFILE)).toEqual([])
})

test('写真と組にした点群も, 見本に並べ, 正解にできる相手として扱う', () => {
  const scan = { name: 'scan', kind: 'pointcloud', column: 'scan', item_steps: [] }
  const profile = {
    items: { kind: 'image', recommended: { materials: [DEPTH, scan] } },
    findings: [],
  } as unknown as Profile
  expect(seenPartners('image', profile)).toEqual([scan])
  const recipe: Recipe = { ...RECIPE, materials: [scan] }
  expect(hasPartner(recipe, 'image', profile)).toBe(true)
  expect(plainPair(recipe, 'image', profile)).toBe(true)
  expect(pointValues('image', profile)).toEqual([])
})

test('点群の点ごとの値は入力データに選べ, 正解にもできる. 点の数が違えば, そろえる手順を求める', () => {
  const pressure = { name: 'pressure', kind: 'array', column: 'pressure', align: true }
  const camera = { name: 'camera', kind: 'array', column: 'camera' }
  const cloudOf = (codes: string[]) =>
    ({
      items: { kind: 'pointcloud', recommended: { materials: [pressure, camera] } },
      findings: codes.map((code) => ({ code, columns: [] })),
    }) as unknown as Profile
  const even = cloudOf([])
  expect(partnerChoices('pointcloud', even)).toEqual([pressure, camera])
  expect(pointValues('pointcloud', even)).toEqual([pressure])
  expect(seenPartners('pointcloud', even)).toEqual([])
  const recipe: Recipe = { ...RECIPE, materials: [pressure] }
  expect(hasPartner(recipe, 'pointcloud', even)).toBe(true)
  expect(plainPair(recipe, 'pointcloud', even)).toBe(true)
  expect(plainPair(recipe, 'pointcloud', cloudOf(['mixed_points']))).toBe(false)
  expect(plainPair({ ...recipe, target: 'label' }, 'pointcloud', even)).toBe(false)
  // 点ごとの値でない配列だけなら, 今までどおり目的変数と手順を求める
  const other: Recipe = { ...RECIPE, materials: [camera] }
  expect(hasPartner(other, 'pointcloud', even)).toBe(false)
  expect(plainPair(other, 'pointcloud', even)).toBe(false)
})

test('初めの入力データに入っていない値も選べ, 選ぶと, 値の無い件を除く手順も足す', () => {
  const pressure = { name: 'pressure', kind: 'array', column: 'pressure', align: true }
  const heat = { ...pressure, name: 'heat', column: 'heat' }
  const filter = { op: 'filter_rows', column: 'heat', compare: 'notna' }
  const profile = {
    items: {
      kind: 'pointcloud',
      recommended: { materials: [pressure] },
      optional: { materials: [heat], steps: [filter] },
    },
    findings: [],
  } as unknown as Profile
  expect(partnerChoices('pointcloud', profile)).toEqual([pressure, heat])
  expect(pointValues('pointcloud', profile)).toEqual([pressure, heat])
  expect([pressure, heat].map((item) => isOptional(profile, item))).toEqual([false, true])
  const added = withMaterial(RECIPE, profile, heat, true)
  expect(added.materials).toEqual([heat])
  expect(added.steps[0]).toEqual(filter)
  expect(withMaterial(added, profile, heat, false)).toEqual(RECIPE)
})

test('入力データに足すと, 相手の無い件を除く手順も足し, 外すと元のレシピに戻る', () => {
  const added = withMaterial(RECIPE, PROFILE, SHARP, true)
  expect(added.materials).toEqual([SHARP])
  expect(added.steps).toEqual([FILTER, { op: 'drop_duplicates' }])
  // 2 度足しても重ならない
  expect(withMaterial(added, PROFILE, SHARP, true)).toEqual(added)
  const both = withMaterial(added, PROFILE, DEPTH, true)
  expect(both.materials).toEqual([SHARP, DEPTH])
  expect(withMaterial(both, PROFILE, DEPTH, false)).toEqual(added)
  expect(withMaterial(added, PROFILE, SHARP, false)).toEqual(RECIPE)
  expect(withAligned(both, 'sharp', false).materials).toEqual([{ ...SHARP, align: false }, DEPTH])
})

test('ロボットの実演の 2 台目からのカメラは, 画像でも組の相手として扱わない', () => {
  const recipe: Recipe = {
    ...RECIPE,
    materials: [{ name: 'camera_wrist', kind: 'image', column: 'camera_wrist' }],
  }
  const robot = { items: { kind: 'image' }, demonstrations: {}, findings: [] } as unknown as Profile
  expect(hasPartner(recipe, 'image', robot)).toBe(false)
  expect(plainPair(recipe, 'image', robot)).toBe(false)
  expect(partnerChoices('image', robot)).toEqual([])
  // 同じ入力データでも, 実演でなければ組の相手
  expect(hasPartner(recipe, 'image', PROFILE)).toBe(true)
  expect(plainPair(recipe, 'image', PROFILE)).toBe(true)
})

test('写真と音の組は組として扱い, 目的変数があるときだけ写真を正規化してよい', () => {
  const mixed: Recipe = { ...RECIPE, materials: [SOUND] }
  expect(hasPartner(mixed, 'image', PROFILE)).toBe(true)
  expect(keepsValues(mixed, 'image', PROFILE)).toBe(true)
  expect(plainPair(mixed, 'image', PROFILE)).toBe(true)
  // 目的変数があれば, 写真も音も入力
  const labelled = { ...mixed, target: 'label' }
  expect(hasPartner(labelled, 'image', PROFILE)).toBe(true)
  expect(keepsValues(labelled, 'image', PROFILE)).toBe(false)
  expect(plainPair(labelled, 'image', PROFILE)).toBe(false)
  // 画像どうしの組は, 目的変数があっても値をそのままにする
  expect(keepsValues({ ...labelled, materials: [SOUND, SHARP] }, 'image', PROFILE)).toBe(true)
  // 数値の配列の相手だけなら, これまで通り写真の手順を勧める
  expect(hasPartner({ ...RECIPE, materials: [DEPTH] }, 'image', PROFILE)).toBe(false)
})

test('種類の違う相手がそろっていなくても, その入力データの手順でそろえてあれば, 件の手順を求めない', () => {
  const uneven = (columns: string[]) =>
    ({ ...PROFILE, findings: [{ code: 'paired_shapes', columns }] }) as unknown as Profile
  const fixed = { ...SOUND, item_steps: [{ op: 'fix_length', seconds: 1 }] }
  const mixed: Recipe = { ...RECIPE, materials: [fixed] }
  expect(plainPair(mixed, 'image', uneven(['sound']))).toBe(true)
  // 手順を持たない相手と, ほかの相手がそろっていないときは求める
  expect(plainPair({ ...mixed, materials: [SOUND] }, 'image', uneven(['sound']))).toBe(false)
  expect(plainPair(mixed, 'image', uneven(['sharp']))).toBe(false)
  expect(plainPair(mixed, 'image', uneven([]))).toBe(false)
  // 同じ種類の相手は, 件の手順でそろえる (色を直す手順が付いていても, 大きさはそろわない)
  const colored = { ...SHARP, item_steps: [{ op: 'rgb' }] }
  expect(plainPair({ ...RECIPE, materials: [colored] }, 'image', uneven(['sharp']))).toBe(false)
})

test('平均で縮める入力データの大きさは, 件の大きさを変えると一緒に変わり, 別の大きさのものは変えない', () => {
  const raw = { op: 'raw_values', scale: 0.001 }
  const far = { ...SHARP, name: 'far', column: 'far', align: true, item_steps: [raw] }
  const size = { op: 'resize', width: 32, height: 24 }
  const own = { ...size, width: 64, method: 'mean' }
  const near = { ...far, name: 'near', column: 'near', align: false, item_steps: [raw, own] }
  const base: Recipe = { ...RECIPE, item_steps: [size], materials: [far, near, SHARP] }
  const chosen = withAligned(base, 'far', true, true)
  const wide = { ...size, width: 48 }
  const changed = followSize(chosen, { ...chosen, item_steps: [wide, { op: 'normalize' }] })
  expect(changed.materials).toEqual([
    { ...far, align: false, item_steps: [raw, { ...wide, method: 'mean' }] },
    near,
    SHARP,
  ])
  // 大きさをそろえる手順を消すと, 入力データも縮めない. 書き直せば, 写真と同じ値で縮める
  expect(followSize(changed, { ...changed, item_steps: [] }).materials).toEqual([far, near, SHARP])
  // 平均で縮める入力データが無ければ, 渡したレシピのまま
  const plain = { ...base, item_steps: [wide] }
  expect(followSize(base, plain)).toBe(plain)
})
