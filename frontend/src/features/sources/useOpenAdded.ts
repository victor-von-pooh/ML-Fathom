import { useQueryClient } from '@tanstack/react-query'
import { useNavigate } from 'react-router'

import type { ProblemStarted, Source } from '../../api/types'

/**
 * 登録したデータの画面 (開くタブがあればそのタブ) へ移る関数を返す
 *
 * データの一覧を読み直してから移る (移った先は一覧から開くデータを探すので, 古い一覧のまま
 * 移ると「データを開けません」が一瞬出るため). 読み直しに失敗しても, 足したデータを一覧に
 * 入れて移る. 返す Promise は移るまで解けないので, mutation の onSuccess から返すと
 * 移るまで isPending のままになり, 登録のボタンを二度押しできない
 */
export function useOpenAdded(onBeforeOpen?: () => void) {
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  return async (source: Source, tab?: ProblemStarted['tab']) => {
    // 失敗しても投げない (throwOnError を付けない invalidateQueries は失敗を握る)
    await queryClient.invalidateQueries({ queryKey: ['sources'] })
    queryClient.setQueryData<Source[]>(['sources'], (old) =>
      old && !old.some((item) => item.id === source.id) ? [...old, source] : old,
    )
    onBeforeOpen?.()
    void navigate(`/sources/${source.id}${tab ? `?tab=${tab}` : ''}`)
  }
}
