import type { PretrainedSource } from '../api/types'

/** 学習済みのモデルの手順で書き出したデータセットの, 使ったモデルとその使い方 */
export interface PretrainedUse {
  source: PretrainedSource
  /**
   * tokenizer (文をトークンの番号にした), feature_extractor (音声から特徴を取り出した),
   * image_processor (画像を前処理した) のどれか
   */
  role: 'tokenizer' | 'feature_extractor' | 'image_processor'
  /** 手元のディレクトリのモデルか (リビジョンを持たない) */
  local: boolean
}

/** 入力の並びから, 学習済みのモデルの名前とリビジョンを探す (model_inputs が最初の入力に返す. 無ければ null) */
export function pretrainedUse(
  inputs:
    | {
        tokenizer?: PretrainedSource
        feature_extractor?: PretrainedSource
        image_processor?: PretrainedSource
        local?: boolean
      }[]
    | undefined,
): PretrainedUse | null {
  for (const input of inputs ?? []) {
    const local = input.local === true
    if (input.tokenizer) return { source: input.tokenizer, role: 'tokenizer', local }
    if (input.feature_extractor) {
      return { source: input.feature_extractor, role: 'feature_extractor', local }
    }
    if (input.image_processor) {
      return { source: input.image_processor, role: 'image_processor', local }
    }
  }
  return null
}

/** リビジョンがコミットのハッシュ (40 桁の 16 進数) に固定されているか */
export function isPinned(revision: string | null): boolean {
  return revision !== null && /^[0-9a-f]{40}$/.test(revision)
}

/**
 * リビジョンの書き方. 手元のディレクトリのモデルは「手元のディレクトリのモデル」,
 * 指定が無ければ「リビジョンの指定なし」, 他は「リビジョン main」
 */
export function revisionLabel(revision: string | null, local = false): string {
  if (local) return '手元のディレクトリのモデル'
  return revision === null ? 'リビジョンの指定なし' : `リビジョン ${revision}`
}
