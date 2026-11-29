import { useQuery } from '@tanstack/react-query'

import { useApi } from '../../api/client'
import type { Recipe, UpliftRequest } from '../../api/types'

/**
 * 介入の記録の要約を求める (結果の列と処置の列を選ぶまでは求めない). 要約の画面と,
 * 学習できる形にする手順を作る押しボタン (処置の後に決まる列の気付きを使う) で同じ結果を共有する
 */
export function useUpliftSummary(sourceId: string, recipe: Recipe | null, enabled: boolean) {
  const api = useApi()
  const body: UpliftRequest | null =
    recipe?.target && recipe.treatment
      ? {
          treatment: recipe.treatment,
          outcome: recipe.target,
          ...(recipe.outcome ? { outcome_kind: recipe.outcome } : {}),
          ...(recipe.id ? { id: recipe.id } : {}),
        }
      : null
  return useQuery({
    queryKey: ['uplift', sourceId, JSON.stringify(body)],
    queryFn: () => api.uplift(sourceId, body!),
    enabled: enabled && body !== null,
    retry: false,
  })
}
