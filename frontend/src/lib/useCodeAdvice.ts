import { keepPreviousData, useQuery } from '@tanstack/react-query'

import { useApi } from '../api/client'
import type { ProjectPlace, Recipe } from '../api/types'
import { useStage } from './stage'
import { codeAdvice, type CodeAdvice } from './writtenCode'

/**
 * 編集中のレシピと, 問題の設定の食い違いの確認
 *
 * @param sourceId - データの id
 * @param recipe - 編集中のレシピ (打つたびに試さないよう, 少し待ったもの)
 * @param enabled - 確かめるか. 役割の読み直しと同時に確かめないよう, 画面に戻ったときは確かめ直さず,
 *   読み直しが済んで止めを外したときに確かめ直す (古くなった結果は外すと読み直す)
 * @param staleTime - 同じレシピの前の結果を, 確かめ直さずに使う時間
 */
export function useProblemCheck(
  sourceId: string,
  recipe: Recipe | null,
  enabled: boolean,
  staleTime = 0,
) {
  const api = useApi()
  return useQuery({
    queryKey: ['problem-check', sourceId, JSON.stringify(recipe)],
    queryFn: () => api.checkProblem(sourceId, recipe!),
    enabled: recipe !== null && enabled,
    // 編集のたびにカードが消えないように, 確かめ直す間は前の結果を出す
    placeholderData: keepPreviousData,
    retry: false,
    staleTime,
    refetchOnWindowFocus: false,
  })
}

/**
 * 前に書き出した学習のコードが, 今の入力データに合わないときの案内 (合っていれば null). 問題の設定のカード
 * と, 書き出す欄で同じ案内にする
 *
 * コードを書き出せないレシピでは, 食い違いの欄に理由が出るので, 書き出し直すようには案内しない. その
 * レシピかが分かるまでも出さない
 *
 * @param sourceId - データの id
 * @param code - 書き出したコードと, 反映したレシピが入力データを使うか
 * @param latest - 今のレシピ
 * @param checked - 食い違いを確かめるレシピ (今のレシピから, 少し待ったもの)
 * @param paused - 問題の設定を読み直している間か
 */
export function useCodeAdvice(
  sourceId: string,
  code: ProjectPlace['code'],
  latest: Recipe | null,
  checked: Recipe | null,
  paused: boolean,
): CodeAdvice | null {
  const stage = useStage()
  const advice = latest && codeAdvice(code, latest, stage)
  // 問題の設定のカードが確かめた結果があれば, それを使う
  const check = useProblemCheck(sourceId, checked, !paused && advice !== null, Infinity)
  if (check.isPending || check.data?.conflicts.some((item) => item.id === 'data.code')) return null
  return advice
}
