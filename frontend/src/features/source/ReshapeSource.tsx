import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Table2 } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Shape, Source } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { clearDraft } from '../../lib/drafts'
import { optionName } from '../../lib/names'
import { movedWritten, reshapedOptions } from '../../lib/reshape'
import { putSource } from '../../lib/sourceCache'
import { isShaped } from '../../lib/shape'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { ShapeDialog } from '../sources/ShapeDialog'

/**
 * 登録した CSV の読み方 (列の名前の行, 使う列, 列の名前, 作る列) を「読み方を決める」で変える.
 * 問題から始めたデータは問題の設定の読み方が正なので, 変える場所を伝えるだけにする
 */
export function ReshapeSource({ source }: { source: Source }) {
  const api = useApi()
  const queryClient = useQueryClient()
  // 読み方は前処理の後の列を変えるので, ML-Studio に進みを読み直してもらう
  const { onProgressChange } = useStage()
  // 開いている読み方の案 (閉じていれば null)
  const [shape, setShape] = useState<Shape | null>(null)
  // 開く: 登録した場所の案を取る (案が無いファイルは理由を出して開かない)
  const open = useMutation({
    mutationFn: async () => {
      // 読み込みの設定で選んだ区切り文字と文字コードで分ける (推定と違う値を選んだときに,
      // 案の列の位置が読むときとずれないため)
      const given = Object.fromEntries(
        ['sep', 'encoding'].flatMap((key) => {
          const value = source.options[key]
          return typeof value === 'string' && value !== '' ? [[key, value]] : []
        }),
      )
      const result = await api.shape(source.path, given)
      if (!result.shape)
        throw new Error('このファイルは表の形の行が見つからないため、読み方を決められません。')
      return result.shape
    },
    onMutate: () => save.reset(),
    onSuccess: (next) => setShape(next),
  })
  const save = useMutation({
    mutationFn: async ({ options, from }: { options: Record<string, unknown>; from: Shape }) => ({
      updated: await api.updateSource(source.id, {
        options: reshapedOptions(source.options, options, from),
      }),
      dropped: movedWritten(source.options, options, from).dropped,
    }),
    onSuccess: async ({ updated }) => {
      setShape(null)
      // 一覧を読み直す前に開き直しても, 新しい読み方で開くようにする
      putSource(queryClient, updated)
      // 編集中の手順は, 他の読み方の変更と同じく消す (列が変わって手順が合わなくなるため).
      // 保存したレシピは残す
      clearDraft(source.id)
      // このデータの分析, 表, 前と後, 書き出し先の様子を全て新しい読み方で読み直す
      const predicate = (query: { queryKey: readonly unknown[] }) =>
        query.queryKey[0] === 'sources' || query.queryKey[1] === source.id
      await queryClient.cancelQueries({ predicate })
      void queryClient.invalidateQueries({ predicate })
      onProgressChange()
    },
  })

  if (source.loader !== 'csv') return null
  if (source.problem)
    return (
      <p className="text-xs text-ink-3">
        読み方は、{STAGE_NAMES.problem}の段階の「読み方を変える」で変えます。
      </p>
    )
  return (
    <>
      <Button icon={Table2} disabled={open.isPending} onClick={() => open.mutate()}>
        読み方を変える
      </Button>
      {open.error && <ErrorBox error={open.error} />}
      {save.isSuccess && (
        <p role="status" className="text-xs text-good-text">
          {/* 改行で文の間に空白が入らないよう, 1 つの文字列にする */}
          {'新しい読み方でデータを読み直し、分析をやり直しました。' +
            '保存した前処理の手順はそのまま残しています。書き出したことがあれば、書き出し直してください。' +
            (save.data.dropped.length > 0
              ? `新しい読み方に無い列（${save.data.dropped.join('、')}）は、「${optionName('as_written')}」から外しました。`
              : '')}
        </p>
      )}
      {shape && (
        <ShapeDialog
          fileName={source.path.split(/[\\/]/).at(-1) ?? source.path}
          shape={shape}
          // 表に整える設定で読んでいないデータは, 案で開く
          current={isShaped(source.options) ? source.options : null}
          fromPart={null}
          changing
          reason={null}
          busy={save.isPending}
          error={save.error}
          onClose={() => {
            setShape(null)
            save.reset()
          }}
          onSubmit={(options) => save.mutate({ options, from: shape })}
        />
      )}
    </>
  )
}
