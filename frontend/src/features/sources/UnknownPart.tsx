import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router'

import { useApi } from '../../api/client'
import type { Source } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { useStage } from '../../lib/stage'

/** ボタンの文 (一覧の欄とデータの画面で同じ) */
const SET_LABEL = 'この段のデータにする'

/** 段の分からないデータに, 選んだ段を記録する (記録したら一覧と進みを読み直す) */
function useSetPart(part: string) {
  const api = useApi()
  const queryClient = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: (id: string) => api.setSourcePart(id, part),
    onSuccess: () => {
      // 段の進みは選んだ段のデータで決まるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      return queryClient.invalidateQueries({ queryKey: ['sources'] })
    },
  })
}

/**
 * データの一覧の上の「段の分からないデータ」の欄. 選んだ問題から段を選ぶ前に始めたデータを並べ,
 * 選んだ段のデータにできるようにする
 */
export function UnknownPartCard({ sources, part }: { sources: Source[]; part: string }) {
  const setPart = useSetPart(part)
  return (
    <Card title="段の分からないデータ" className="mb-4">
      <p className="text-[15px] text-ink-2">
        段を選ぶ前に始めたデータです。「{part}」の段のものなら、この段のデータにしてください。
      </p>
      <ul className="mt-3 divide-y divide-line">
        {sources.map((source) => (
          <li key={source.id} className="flex flex-wrap items-center gap-3 py-2">
            <Link
              to={`/sources/${source.id}`}
              className="min-w-0 flex-1 truncate font-semibold text-accent-text hover:underline"
            >
              {source.name}
            </Link>
            <Button
              disabled={setPart.isPending}
              aria-label={`${source.name} を「${part}」の段のデータにする`}
              onClick={() => setPart.mutate(source.id)}
            >
              {SET_LABEL}
            </Button>
          </li>
        ))}
      </ul>
      {setPart.error && (
        <div className="mt-3">
          <ErrorBox error={setPart.error} />
        </div>
      )}
    </Card>
  )
}

/** データの画面の上部の, 開いたデータの段が分からないときの文とボタン */
export function UnknownPartBanner({ source, part }: { source: Source; part: string }) {
  const setPart = useSetPart(part)
  return (
    <div role="status" className="mb-4 text-[15px] text-ink-2">
      <div className="flex flex-wrap items-center gap-3">
        <p>
          このデータはどの段のものか分かりません。「{part}」の段のものなら、段を決めてください。
        </p>
        <Button disabled={setPart.isPending} onClick={() => setPart.mutate(source.id)}>
          {SET_LABEL}
        </Button>
      </div>
      {setPart.error && (
        <div className="mt-2">
          <ErrorBox error={setPart.error} />
        </div>
      )}
    </div>
  )
}
