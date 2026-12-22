import type { PretrainedSource } from '../api/types'

/** 既製のモデルの手順で書き出したデータセットの, 使ったモデルとその使い方 */
export interface PretrainedUse {
  source: PretrainedSource
  /** tokenizer (文をトークンの番号にした) か feature_extractor (音声から特徴を取り出した) */
  role: 'tokenizer' | 'feature_extractor'
}

/** 入力の並びから, 既製のモデルの名前と版を探す (model_inputs が最初の入力に返す. 無ければ null) */
export function pretrainedUse(
  inputs: { tokenizer?: PretrainedSource; feature_extractor?: PretrainedSource }[] | undefined,
): PretrainedUse | null {
  for (const input of inputs ?? []) {
    if (input.tokenizer) return { source: input.tokenizer, role: 'tokenizer' }
    if (input.feature_extractor) {
      return { source: input.feature_extractor, role: 'feature_extractor' }
    }
  }
  return null
}

/** 版がコミットのハッシュ (40 桁の 16 進数) に固定されているか */
export function isPinned(revision: string | null): boolean {
  return revision !== null && /^[0-9a-f]{40}$/.test(revision)
}

/** 版の書き方 (「バージョン main」. 指定が無ければ「バージョンの指定なし」) */
export function revisionLabel(revision: string | null): string {
  return revision === null ? 'バージョンの指定なし' : `バージョン ${revision}`
}
