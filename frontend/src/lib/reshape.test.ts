import { expect, test } from 'vitest'

import { reshapedOptions } from './reshape'

test('表に整える設定と header を差し替え, 他の設定は残す', () => {
  expect(
    reshapedOptions(
      { header: 0, sep: ';', header_row: 1, derive: [{ name: 'x' }] },
      { header_row: 2, data_start: 4, columns: [0], names: ['a'] },
    ),
  ).toEqual({ sep: ';', header_row: 2, data_start: 4, columns: [0], names: ['a'] })
})

test('時刻の列が新しい名前に無ければ, 読み方を自動に戻す', () => {
  const chosen = { columns: [0, 1], names: ['date', 'rain'] }
  expect(
    reshapedOptions({ kind: 'timeseries', time_column: '年月日', names: ['年月日'] }, chosen),
  ).toEqual(chosen)
  // 名前が残るか, 作る列の名前なら残す
  expect(
    reshapedOptions(
      { kind: 'text', text_column: 'wet' },
      {
        ...chosen,
        derive: [{ name: 'wet', column: 'rain', compare: '>=', value: '1' }],
      },
    ),
  ).toMatchObject({ kind: 'text', text_column: 'wet' })
})
