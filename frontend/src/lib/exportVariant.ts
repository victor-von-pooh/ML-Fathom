import { useQuery } from '@tanstack/react-query'

import { useApi } from '../api/client'
import { useMainVariant, useStage } from './stage'

/** 進捗の次にすることが学習のプロジェクトへの書き出しのときの文 (backend の progress_next と同じ) */
export const EXPORT_LABEL = '学習のプロジェクトへ書き出す'

/**
 * 「学習のプロジェクトへ書き出す」のボタンの見た目.
 * ML-Studio で問題を選んでいる間は, 次にすることのバーが緑のボタンを持つので, 普段はほかの操作の見た目.
 * ただし, 進捗の次にすることがこのデータの書き出しのときは, バーはボタンを出さずに「この画面で、」の文だけを出す.
 * そのときは画面に緑のボタンが無くなるので, 書き出すボタンを緑にする
 *
 * @param sourceId - 書き出すデータの識別子
 */
export function useExportVariant(sourceId: string): 'primary' | 'secondary' {
  const api = useApi()
  const { embedded, project } = useStage()
  const mainVariant = useMainVariant()
  // ML-Studio の段階の並びと同じ進捗 (データの画面と一覧で同じ鍵を使い, 段階の物が変わると読み直す)
  const progress = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.progress(project!),
    enabled: embedded && project !== null,
    retry: false,
  })
  const next = progress.data?.next
  const here = next?.label === EXPORT_LABEL && (next.path ?? '').startsWith(`/sources/${sourceId}?`)
  return here ? 'primary' : mainVariant
}
