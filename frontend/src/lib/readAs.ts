import type { Source } from '../api/types'

// 表の読み込み (読み方を選べるもの)
export const TABLE_LOADERS = new Set(['csv', 'json', 'parquet', 'excel'])

/** 今の読み込みの設定から, 読み方の選択肢の値を作る */
export function currentValue(options: Record<string, unknown>): string {
  if (typeof options.text_column === 'string') return `text:${options.text_column}`
  if (typeof options.time_column === 'string') return `time:${options.time_column}`
  if (options.kind === 'table') return 'table'
  return 'auto'
}

/**
 * 今の読み方を, 選択肢と同じ言い方の短い文字にする. 読み方を選べない読み込みでは null
 */
export function readAsLabel(source: Source): string | null {
  if (!TABLE_LOADERS.has(source.loader)) return null
  const value = currentValue(source.options)
  const [mode, column] = value.split(/:(.*)/s)
  if (mode === 'text') return `文 (文の列: ${column})`
  if (mode === 'time') return `時系列 (時刻: ${column})`
  if (mode === 'table') return '表 (時系列にしない)'
  return '自動'
}
