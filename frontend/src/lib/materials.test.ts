import { expect, test } from 'vitest'

import type { Profile, Recipe } from '../api/types'
import {
  hasPartner,
  partnerChoices,
  plainPair,
  seenPartners,
  withAligned,
  withMaterial,
} from './materials'

const SHARP = { name: 'sharp', kind: 'image', column: 'sharp', align: true, item_steps: [] }
const DEPTH = { name: 'depth', kind: 'array', column: 'depth' }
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

test('組にしたものは画像と音声だけで選べ, 見本に出すのは同じ種類の相手だけ', () => {
  expect(partnerChoices('image', PROFILE)).toEqual([DEPTH, SHARP])
  expect(seenPartners('image', PROFILE)).toEqual([SHARP])
  // 数値の配列の下書きは, 材料を持っていても選ばせない (レシピに初めから入るため)
  expect(partnerChoices('array', PROFILE)).toEqual([])
})

test('材料に足すと, 相手の無い件を除く手順も足し, 外すと元のレシピに戻る', () => {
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
  // 同じ材料でも, 実演でなければ組の相手
  expect(hasPartner(recipe, 'image', PROFILE)).toBe(true)
  expect(plainPair(recipe, 'image', PROFILE)).toBe(true)
})
