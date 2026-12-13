import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Eraser } from 'lucide-react'

import { useApi } from '../../api/client'
import type { Source } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { clearDraft } from '../../lib/drafts'
import { strayHeader } from '../../lib/reshape'
import { putSource } from '../../lib/sourceCache'
import { useStage } from '../../lib/stage'

/**
 * 表に整える設定と一緒に残っている header を知らせて消す (手で書いた問題の設定など).
 * 「読み込みの設定」は header の欄を出さないので, ここで確かめて直せるようにする
 */
export function ClearHeader({ source }: { source: Source }) {
  const api = useApi()
  const queryClient = useQueryClient()
  // 読み方は前処理の後の列を変えうるので, ML-Studio に進みを読み直してもらう
  const { onProgressChange } = useStage()
  const save = useMutation({
    mutationFn: () => {
      const options = { ...source.options }
      delete options.header
      return api.updateSource(source.id, { options })
    },
    onSuccess: async (updated) => {
      // 一覧を読み直す前に開き直しても, 新しい設定で開くようにする
      putSource(queryClient, updated)
      // 編集中の手順は, 他の読み方の変更と同じく消す. 保存したレシピは残す
      clearDraft(source.id)
      const predicate = (query: { queryKey: readonly unknown[] }) =>
        query.queryKey[0] === 'sources' || query.queryKey[1] === source.id
      await queryClient.cancelQueries({ predicate })
      void queryClient.invalidateQueries({ predicate })
      onProgressChange()
    },
  })

  if (source.loader !== 'csv') return null
  const stray = strayHeader(source.options)
  if (save.isSuccess && !stray)
    return (
      <p role="status" className="text-xs text-good-text">
        {/* 改行で文の間に空白が入らないよう, 1 つの文字列にする */}
        {'見出しの行の指定を消して、データを読み直しました。' +
          '保存した前処理の手順はそのまま残しています。書き出したことがあれば、書き出し直してください。'}
      </p>
    )
  if (!stray) return null
  const shown = `header: ${stray.value === null ? 'null' : String(stray.value)}`
  return (
    <>
      <p className="text-xs text-ink-3">
        {`読み込みの設定に見出しの行の指定 (${shown}) が残っています。` +
          (stray.blocks
            ? '「読み方を決める」で決めた読み方とは一緒に使えないため、このままでは読めません。'
            : '「読み方を決める」で決めた読み方では使わない設定です。')}
      </p>
      {/* 問題から始めたデータは問題の設定の読み方が正なので, 消す場所を伝えるだけにする
          (ここで消しても問題の設定には残り, 書き出し直しを求められるだけのため) */}
      {source.problem ? (
        <p className="text-xs text-ink-3">
          問題の設定の段階の「読み方を変える」で読み方を決め直すと消えます。
        </p>
      ) : (
        <>
          <Button icon={Eraser} disabled={save.isPending} onClick={() => save.mutate()}>
            見出しの行の指定を消す
          </Button>
          {save.error && <ErrorBox error={save.error} />}
        </>
      )}
    </>
  )
}
