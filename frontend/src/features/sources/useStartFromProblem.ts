import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from 'react-router'

import { useApi } from '../../api/client'
import type { ProblemList, ProblemStarted, Source } from '../../api/types'
import { problemIdOf, useStage } from '../../lib/stage'

/**
 * 問題の設定から始める (「問題の設定から始める」のダイアログと, ML-Studio で選んだ問題の設定の欄で同じ流れ)
 *
 * データを登録したら onAdded に渡し, ファイルの組の役割は onLeave を呼んでから
 * 書き出しの画面へ問題の設定を付けて移る. 保存場所の問題の設定から始めたら, ML-Studio に識別子を知らせる
 */
export function useStartFromProblem({
  onAdded,
  onLeave,
}: {
  /**
   * 登録したデータと, 開くタブ (クラスタリングの問題の設定から始めた群分けなど). 返す Promise が
   * 解けるまで mutation を isPending のままにする (移る前の二度押しを防ぐため)
   */
  onAdded: (source: Source, tab?: ProblemStarted['tab'] | 'recipe' | 'export') => Promise<void>
  /** 書き出しの画面へ移る前に呼ぶ (ダイアログを閉じるなど) */
  onLeave?: () => void
}) {
  const api = useApi()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { project, onProjectChange, onProgressChange } = useStage()
  return useMutation({
    mutationFn: (path: string) => api.startFromProblem(path),
    onSuccess: (result) => {
      // 保存場所にある問題の設定だけを (場所で比べて) 知らせ, ML-Studio での選択と同じなら知らせない
      // (行き来し続けないため)
      const id = problemIdOf(result.problem)
      const stored = queryClient.getQueryData<ProblemList>(['problems'])
      const known = stored?.problems.some((item) => item.path === result.problem) ?? false
      if (id !== null && known && id !== project) onProjectChange(id)
      // 始めたデータは段階の次にすることの行き先なので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      // 開くタブが無ければ recipe (② 調整する欄. 進捗の次にすることが指す行き先). ランキングの
      // 反応の表は, 同じ役目の書き出しのタブ. 書き出しのタブの無い反応の表の画面は概要と気付きを開く
      if (result.source) {
        const own = result.source.kind === 'reactions' ? 'export' : 'recipe'
        return onAdded(result.source, result.tab ?? own)
      }
      const search = new URLSearchParams({ form: result.form ?? '', problem: result.problem })
      onLeave?.()
      void navigate(`/datasets/export?${search.toString()}`)
    },
  })
}
