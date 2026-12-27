import { expect, test } from 'vitest'

import { JMA_SHAPE } from '../test/shapeSample'
import { movedWritten, reshapedOptions } from './reshape'

test('表に整える設定と header を差し替え, 他の設定は残す', () => {
  expect(
    reshapedOptions(
      { header: 0, sep: ';', header_row: 1, derive: [{ name: 'x' }] },
      { header_row: 2, data_start: 4, columns: [0], names: ['a'] },
      JMA_SHAPE,
    ),
  ).toEqual({ sep: ';', header_row: 2, data_start: 4, columns: [0], names: ['a'] })
})

test('時刻の列が新しい名前に無ければ, 読み方を自動に戻す', () => {
  const chosen = { columns: [0, 1], names: ['date', 'rain'] }
  expect(
    reshapedOptions(
      { kind: 'timeseries', time_column: '年月日', names: ['年月日'] },
      chosen,
      JMA_SHAPE,
    ),
  ).toEqual(chosen)
  // 名前が残るか, 作る列の名前なら残す
  expect(
    reshapedOptions(
      { kind: 'text', text_column: 'wet' },
      {
        ...chosen,
        derive: [{ name: 'wet', column: 'rain', compare: '>=', value: '1' }],
      },
      JMA_SHAPE,
    ),
  ).toMatchObject({ kind: 'text', text_column: 'wet' })
})

/** 先頭の行が列の名前の, 4 列の表 */
const PLAIN = {
  ...JMA_SHAPE,
  rows: [
    ['code', 'x', 'x', 'label'],
    ['001', '1', '2', '01'],
  ],
}

test('文字のまま読む列は, 列の位置で新しい名前に付け替える', () => {
  const current = { header_row: 0, columns: [0, 3], names: ['code', 'label'] }
  const move = (written: unknown, chosen: Record<string, unknown>, given = {}) =>
    movedWritten({ ...current, ...given, as_written: written }, chosen, PLAIN)
  const renamed = { columns: [0, 1, 3], names: ['番号', 'x', '答え'] }
  expect(move(['code', 'label'], renamed).kept).toEqual(['番号', '答え'])
  // 名前を入れ替えても, 同じ列を指す
  expect(move(['code'], { columns: [0, 3], names: ['label', 'code'] }).kept).toEqual(['label'])
  // 欄に書いた文字は, カンマで区切った名前
  expect(move('code, label', renamed).kept).toEqual(['番号', '答え'])
  expect(move('code', renamed).kept).toEqual(['番号'])
  // 使わなくした列は外し, 名前を返す
  expect(move(['code', 'label'], { columns: [3], names: ['答え'] })).toEqual({
    kept: ['答え'],
    dropped: ['code'],
  })
  // 作る列の名前は残す. 使わなくした列と同じ名前の作る列は, 別の列
  const made = { ...renamed, columns: [3], names: ['答え'], derive: [{ name: 'wet' }] }
  expect(move(['wet'], made).kept).toEqual(['wet'])
  expect(move(['code'], { ...made, derive: [{ name: 'code' }] }).dropped).toEqual(['code'])
})

test('表に整える設定の無い読み方からも, 文字のまま読む列を付け替える', () => {
  const chosen = { columns: [0, 2, 3], names: ['番号', '2 つ目', '答え'] }
  const move = (current: Record<string, unknown>) => movedWritten(current, chosen, PLAIN).kept
  // 同じ名前の列には, 読み込みと同じ番号が付いている
  expect(move({ as_written: ['code', 'x.1'] })).toEqual(['番号', '2 つ目'])
  expect(move({ header: 'infer', as_written: ['code'] })).toEqual(['番号'])
  // 列の名前の行が無い読み方では, 列の番号が名前
  expect(move({ header: null, as_written: ['0', '3'] })).toEqual(['番号', '答え'])
})

test('文字のまま読む列が残らなければ, 設定ごと外す', () => {
  const chosen = { columns: [1], names: ['x'] }
  expect(reshapedOptions({ as_written: ['code'] }, chosen, PLAIN)).toEqual(chosen)
  expect(reshapedOptions({}, chosen, PLAIN)).toEqual(chosen)
  expect(reshapedOptions({ as_written: ['x'] }, chosen, PLAIN)).toEqual({
    ...chosen,
    as_written: ['x'],
  })
})
