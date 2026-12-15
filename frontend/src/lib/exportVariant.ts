import { useQuery } from '@tanstack/react-query'
import { useLocation } from 'react-router'

import { useApi } from '../api/client'
import { useMainVariant, useStage } from './stage'

/** 進捗の次にすることが学習のプロジェクトへの書き出しのときの文 (backend の progress_next と同じ) */
export const EXPORT_LABEL = '学習のプロジェクトへ書き出す'

/**
 * ML-Studio が同じ画面かを比べるときに見ない検索の引数 (ML-Studio の `IGNORED_PARAMS` と同じ.
 * 選んだ問題, 段, 開いている節)
 */
const IGNORED_PARAMS = ['project', 'part', 'section']

/** 検索の文字列を, 見ない引数を除いて並べ替えた形 (書き順の違いを同じに扱うため) */
function searchKey(search: string): string {
  const params = new URLSearchParams(search)
  for (const name of IGNORED_PARAMS) params.delete(name)
  params.sort()
  return params.toString()
}

/**
 * 今の場所が進捗の行き先と同じか. ML-Studio の次にすることのバーの `isSamePlace` と同じ比べ方で,
 * 経路 (末尾の `/` は見ない) と, 見ない引数を除いた検索の引数 (組の順は見ない) が同じなら同じ
 *
 * @param pathname - 今の経路 (段階の頭から)
 * @param search - 今の検索の文字列
 * @param path - 進捗の行き先 (段階の頭から)
 */
export function isSamePlace(pathname: string, search: string, path: string): boolean {
  const there = new URL(path, 'http://stage.invalid')
  const trim = (value: string) => value.replace(/\/+$/, '')
  return trim(pathname) === trim(there.pathname) && searchKey(search) === searchKey(there.search)
}

/**
 * 「学習のプロジェクトへ書き出す」のボタンの見た目.
 * ML-Studio で問題を選んでいる間は, 次にすることのバーが緑のボタンを持つので, 普段はほかの操作の見た目.
 * ただし, 進捗の次にすることがこのデータの書き出しで, 今その行き先の画面にいるときは, バーはボタンを出さずに
 * 「この画面で、」の文だけを出す. そのときは画面に緑のボタンが無くなるので, 書き出すボタンを緑にする.
 * 行き先と違うタブにいるときはバーが緑のボタンを出すので, 緑にしない (緑を 2 つ並べないため)
 *
 * @param sourceId - 書き出すデータの識別子
 */
export function useExportVariant(sourceId: string): 'primary' | 'secondary' {
  const api = useApi()
  const { embedded, project } = useStage()
  const mainVariant = useMainVariant()
  const { pathname, search } = useLocation()
  // ML-Studio の段階の並びと同じ進捗 (データの画面と一覧で同じ鍵を使い, 段階の物が変わると読み直す)
  const progress = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.progress(project!),
    enabled: embedded && project !== null,
    retry: false,
  })
  const next = progress.data?.next
  const here =
    next?.label === EXPORT_LABEL &&
    (next.path ?? '').startsWith(`/sources/${sourceId}?`) &&
    isSamePlace(pathname, search, next.path ?? '')
  return here ? 'primary' : mainVariant
}
