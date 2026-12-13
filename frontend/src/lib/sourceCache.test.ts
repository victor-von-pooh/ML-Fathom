import { QueryClient } from '@tanstack/react-query'
import { expect, test } from 'vitest'

import type { Source } from '../api/types'
import { putSource } from './sourceCache'

const SOURCE: Source = {
  id: 's1',
  name: 'jma',
  path: '/data/jma.csv',
  loader: 'csv',
  kind: 'table',
  options: {},
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

test('変えたデータだけを一覧の中で差し替え, 一覧が無ければ作らない', () => {
  const client = new QueryClient()
  putSource(client, SOURCE)
  expect(client.getQueryData(['sources'])).toBeUndefined()
  const other = { ...SOURCE, id: 's2' }
  client.setQueryData(['sources'], [SOURCE, other])
  const updated = { ...SOURCE, options: { sep: ';' } }
  putSource(client, updated)
  expect(client.getQueryData(['sources'])).toEqual([updated, other])
})
