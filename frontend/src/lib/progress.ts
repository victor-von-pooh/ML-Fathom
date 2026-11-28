import type { QueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

/**
 * 段階の物が変わったときの知らせ. 部品の進みの読みを古くしてから (単独でも), 殻に知らせる
 */
export function useProgressChange(
  queryClient: QueryClient,
  onProgressChange: (() => void) | undefined,
): () => void {
  return useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['progress'] })
    onProgressChange?.()
  }, [queryClient, onProgressChange])
}
