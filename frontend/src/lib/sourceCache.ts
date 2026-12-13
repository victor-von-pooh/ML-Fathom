import type { QueryClient } from '@tanstack/react-query'

import type { Source } from '../api/types'

/**
 * 変えたデータを, データの一覧の query (`['sources']`) にすぐ入れる.
 * 一覧を読み直す前に開き直しても, 前の設定で開かないようにするため
 */
export function putSource(queryClient: QueryClient, source: Source) {
  queryClient.setQueryData<Source[]>(['sources'], (old) =>
    old?.map((item) => (item.id === source.id ? source : item)),
  )
}
