import { expect, test } from 'vitest'

import { parseSegments, segmentsCell, segmentsSummary } from './segments'

test('区間の列の JSON の文字を区間の並びに読み, 読めなければ null', () => {
  expect(parseSegments('[{"start": 0.5, "end": 1.2, "label": "speech"}]')).toEqual([
    { start: 0.5, end: 1.2, label: 'speech' },
  ])
  expect(parseSegments('[]')).toEqual([])
  expect(parseSegments('speech')).toBeNull()
  expect(parseSegments('{"start": 0.5}')).toBeNull()
  expect(parseSegments('[{"start": "0.5", "end": 1.2, "label": "speech"}]')).toBeNull()
  expect(parseSegments(null)).toBeNull()
})

test('区間の並びを区間の数と先頭の 3 つに要約する', () => {
  expect(segmentsSummary([])).toBe('区間なし')
  const one = { start: 0.1, end: 0.8, label: 'speech' }
  expect(segmentsSummary([one])).toBe('1 区間: speech 0.1–0.8 秒')
  expect(segmentsSummary([one, one, one, one, one])).toBe(
    '5 区間: speech 0.1–0.8 秒、speech 0.1–0.8 秒、speech 0.1–0.8 秒 ほか 2 区間',
  )
})

test('分析の結果が区間の列とした列の値だけを読める形にし, 全ての区間を title に並べる', () => {
  const value =
    '[{"start": 0.1, "end": 0.8, "label": "speech"}, {"start": 0.5, "end": 1.2, "label": "music"}]'
  expect(segmentsCell('segments', 'segments', value)).toEqual({
    text: '2 区間: speech 0.1–0.8 秒、music 0.5–1.2 秒',
    title: 'speech 0.1–0.8 秒\nmusic 0.5–1.2 秒',
  })
  expect(segmentsCell('segments', 'segments', '[]')).toEqual({
    text: '区間なし',
    title: '区間なし',
  })
  // 区間の表の無いデータと他の列, 区間の並びでない値はそのまま
  expect(segmentsCell(null, 'segments', value)).toBeNull()
  expect(segmentsCell('segments', 'label', value)).toBeNull()
  expect(segmentsCell('segments', 'segments', 'speech')).toBeNull()
})
