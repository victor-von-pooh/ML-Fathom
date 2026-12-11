import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useLayoutEffect, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router'

import type { ProblemStarted, Source } from '../../api/types'

/**
 * 登録したデータの画面 (開くタブがあればそのタブ) へ移る関数を返す
 *
 * データの一覧を読み直してから移る (移った先は一覧から開くデータを探すので, 古い一覧のまま
 * 移ると「データを開けません」が一瞬出るため). 読み直しに失敗しても, 足したデータを一覧の
 * 頭に入れて移る (一覧は新しい順). 返す Promise は移るまで解けないので, mutation の
 * onSuccess から返すと移るまで isPending のままになり, 登録のボタンを二度押しできない.
 * 待つ間に画面を離れたら (部品が外れたか, パスが変わったら) 移らない (ユーザーが選んだ
 * 行き先から戻さないため)
 */
export function useOpenAdded(onBeforeOpen?: () => void) {
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  // 今のパスの目印 (待った後に, 押したときと同じかを比べる)
  const { key } = useLocation()
  const current = useRef(key)
  useLayoutEffect(() => {
    current.current = key
  }, [key])
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])
  return async (source: Source, tab?: ProblemStarted['tab'] | 'recipe' | 'export') => {
    const pressed = current.current
    // 失敗しても投げない (throwOnError を付けない invalidateQueries は失敗を握る)
    await queryClient.invalidateQueries({ queryKey: ['sources'] })
    queryClient.setQueryData<Source[]>(['sources'], (old) =>
      old && !old.some((item) => item.id === source.id) ? [source, ...old] : old,
    )
    if (!mounted.current || current.current !== pressed) return
    onBeforeOpen?.()
    void navigate(`/sources/${source.id}${tab ? `?tab=${tab}` : ''}`)
  }
}
