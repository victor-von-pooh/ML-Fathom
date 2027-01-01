// 前に書き出した学習のコードが, 今の入力データに合わないときの案内
import { expect, test } from 'vitest'

import type { Recipe } from '../api/types'
import type { StageValue } from './stage'
import { codeAdvice } from './writtenCode'

const PLAIN: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [],
  split: { method: 'random' },
}
const ADDED: Recipe = {
  ...PLAIN,
  materials: [{ name: 'pitch', kind: 'table', columns: ['声の高さ'] }],
}

type Stage = Pick<StageValue, 'onStageChange' | 'part'>
const ALONE = {} as Stage
const STUDIO = { onStageChange: () => undefined } as unknown as Stage

test('書き出したコードと今の入力データの有る無しが同じか, 比べられなければ, 案内を出さない', () => {
  expect(codeAdvice({ written: false, reflected: false }, PLAIN, ALONE)).toBeNull()
  expect(codeAdvice({ written: true, reflected: true }, ADDED, ALONE)).toBeNull()
  // 反映していなくても, 書き出してあるコードが入力データを読むなら, 書き出し直さなくてよい
  expect(codeAdvice({ written: true, reflected: false }, ADDED, ALONE)).toBeNull()
  expect(codeAdvice(undefined, ADDED, ALONE)).toBeNull()
  expect(codeAdvice({ written: false, reflected: false }, { ...PLAIN, materials: [] }, ALONE)).toBe(
    null,
  )
})

test('反映する前は, 先に反映することを案内する', () => {
  const advice = codeAdvice({ written: false, reflected: false }, ADDED, STUDIO)
  expect(advice?.reflect).toBe(true)
  expect(advice?.text).toContain('入力データを足す前のもの')
  expect(advice?.text).toContain('「問題の設定に反映する」を押してから')

  const removed = codeAdvice({ written: true, reflected: true }, PLAIN, STUDIO)
  expect(removed?.reflect).toBe(true)
  expect(removed?.text).toContain('入力データを外す前のもの')
})

test('反映した後は, このまま学習すると起きることと, 書き出し直す場所と操作を案内する', () => {
  const code = { written: false, reflected: true }
  const studio = codeAdvice(code, ADDED, STUDIO)
  expect(studio?.reflect).toBe(false)
  expect(studio?.text).toContain('足した入力データは使われません')
  // 入力データが変わった後の ML-Pathfinder の画面にあるのは, このボタンだけ
  expect(studio?.text).toContain('「書き出し直す」を押し')
  expect(studio?.text).not.toContain('ML-Pathfinder')

  // ML-Fathom だけで開いたときは, 段階へ移るボタンが無いので, 開くアプリの名前を書く
  const alone = codeAdvice(code, ADDED, ALONE)
  expect(alone?.text).toContain('ML-Pathfinder')
  expect(alone?.text).toContain('「学習のプロジェクトを書き出す」')

  // 段に分けた問題では, 段の欄から書き出す
  const part = codeAdvice(code, ADDED, { ...STUDIO, part: '1 段目' })
  expect(part?.text).toContain('この段の学習のプロジェクト')
  for (const advice of [studio, alone, part]) {
    expect(advice?.text).toContain('「上書きする」に印を付けて')
  }

  const removed = codeAdvice({ written: true, reflected: false }, PLAIN, STUDIO)
  expect(removed?.reflect).toBe(false)
  expect(removed?.text).toContain('データセットと合いません')
  expect(removed?.text).toContain('「書き出し直す」を押し')
})
