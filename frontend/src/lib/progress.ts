import type { QueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

/** 書き出し先の様子を持つ query の鍵 (前処理とランキングの表, 群分け, ファイルの組) */
const PLACE_KEYS = ['project', 'group_problem', 'problem-pairs']

/**
 * 段階の物が変わったときの知らせ. 部品の進みの読みと, 書き出しの欄の古さ (書き出し先の様子)
 * の読みを古くしてから (単独でも), ML-Studio の画面に知らせる
 */
export function useProgressChange(
  queryClient: QueryClient,
  onProgressChange: (() => void) | undefined,
): () => void {
  return useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['progress'] })
    for (const key of PLACE_KEYS) void queryClient.invalidateQueries({ queryKey: [key] })
    onProgressChange?.()
  }, [queryClient, onProgressChange])
}
