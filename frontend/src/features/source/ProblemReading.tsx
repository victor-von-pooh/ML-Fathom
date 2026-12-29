import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'

import { useApi } from '../../api/client'
import type { Source } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { readDraft, writeDraft } from '../../lib/drafts'
import { withSplit } from '../../lib/recipe'
import { useStage } from '../../lib/stage'

// 読み直す前の文と, 自動の読み直しに失敗した後の文 (改行で文の間に空白が入らないよう,
// 1 つの文字列にする)
const CHANGED_TEXT = '問題の設定で読み方が変わりました。このままでは書き出せません。'
const FAILED_TEXT =
  '問題の設定で読み方が変わったので読み直そうとしましたが、できませんでした。' +
  'このままでは書き出せません。'

/**
 * 問題の設定でデータの読み方が変わったら, 新しい読み方で読み直す.
 * 開いたときに 1 度だけ自動で読み直し, できなければ理由とボタンを出す.
 * 保存したレシピと編集中の手順はそのまま残す (録音を区間に分けるかが変わったときは, 分割だけを替える)
 */
export function ProblemReading({ source }: { source: Source }) {
  const api = useApi()
  const queryClient = useQueryClient()
  const { onProgressChange } = useStage()
  const linked = typeof source.problem === 'string' && source.problem !== ''
  const reading = useQuery({
    queryKey: ['problem-reading', source.id],
    queryFn: () => api.problemReading(source.id),
    enabled: linked,
    retry: false,
  })
  const reread = useMutation({
    mutationFn: () => api.rereadProblem(source.id),
    onSuccess: async ({ split }) => {
      // 編集中のレシピでも, 使う人が選んでいない分割は, 保存したレシピと同じものに替える
      const draft = readDraft(source.id)
      if (split && draft) writeDraft(source.id, withSplit(draft, split.before, split.after))
      // このデータの分析, 表, 前と後, 問題との比べ, 書き出し先の様子を全て読み直す
      // (編集中の手順は残す). 開いた直後は, 読み直しと同時に最初の取得が走っている.
      // 最初の取得の最中は invalidateQueries が取り直さずにその結果を待つので, 読み直す
      // 前の答え (「書き出せません」など) が残る. 先に取り消してから読み直す
      const predicate = (query: { queryKey: readonly unknown[] }) =>
        query.queryKey[0] === 'sources' || query.queryKey[1] === source.id
      await queryClient.cancelQueries({ predicate })
      void queryClient.invalidateQueries({ predicate })
      // 書き出しの可否と前処理の後の列が変わるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
    },
  })
  const changed = reading.data?.changed === true
  // 自動で読み直すのは, 開いている間にデータごとに 1 度だけ (失敗を繰り返さないため)
  const tried = useRef<string | null>(null)
  const { mutate } = reread
  useEffect(() => {
    if (!changed || tried.current === source.id) return
    tried.current = source.id
    mutate()
  }, [changed, source.id, mutate])
  // 読み直して変わっていない状態に戻ったら, 次に読み方が変わったときにまた自動で読み直す
  const settled = reread.isSuccess && reading.data?.changed === false
  useEffect(() => {
    if (settled) tried.current = null
  }, [settled])

  if (reread.isPending) {
    return (
      <p role="status" className="mb-4 text-sm text-ink-2">
        問題の設定で読み方が変わったので、データを読み直しています…
      </p>
    )
  }
  if (changed) {
    return (
      <div role="status" className="mb-4 flex flex-col items-start gap-2 text-sm">
        <p className="text-warning-text">{reread.isError ? FAILED_TEXT : CHANGED_TEXT}</p>
        {reread.error && <ErrorBox error={reread.error} />}
        <Button onClick={() => reread.mutate()}>新しい読み方で読み直す</Button>
      </div>
    )
  }
  if (reread.isSuccess) {
    return (
      <p role="status" className="mb-4 text-sm text-good-text">
        {`問題の設定で変えた読み方で、データを読み直しました。前処理の手順はそのまま残しています。${reread.data.split?.note ?? ''}`}
      </p>
    )
  }
  return null
}
