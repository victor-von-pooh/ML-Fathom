import type { DataCheck } from '../api/types'
import { formatBytes } from './format'

/** 選んだ場所の確認の 1 文 (error は読めない理由, warning は使わないものとメモリ, info は時間の目安) */
export interface PickedMessage {
  tone: 'error' | 'warning' | 'info'
  text: string
}

// 時間の目安を出す下限の秒 (これより短く終わる見込みなら出さない)
const SHOW_SECONDS = 15
// メモリの目安を出す下限のバイト (これより少なければ出さない)
const SHOW_MEMORY = 1024 ** 3

/** 秒の目安の幅を, 「1〜5 分ほど」のような言い方にする */
export function durationText([low, high]: [number, number]): string {
  if (high < 60) return '1 分ほど'
  const from = Math.max(1, Math.round(low / 60))
  const to = Math.max(from + 1, Math.ceil(high / 60))
  return `${from}〜${to} 分ほど`
}

/**
 * 登録する前の確認を, 画面に出す文にする. 読めなければ理由と直し方だけを出す. 読めれば, 使わないもの,
 * 時間とメモリの目安 (大きいときだけ) を出す
 */
export function checkMessages(check: DataCheck): PickedMessage[] {
  if (!check.readable) return [{ tone: 'error', text: check.reason ?? 'このデータは読めません。' }]
  const messages: PickedMessage[] = check.notes.map((text) => ({ tone: 'warning', text }))
  if (check.memory && check.memory[1] >= SHOW_MEMORY)
    messages.push({
      tone: 'warning',
      text: `読むのに PC のメモリを ${formatBytes(check.memory[0])}〜${formatBytes(check.memory[1])} ほど使います。ほかのアプリを閉じてから登録してください。`,
    })
  if (check.seconds && check.seconds[1] >= SHOW_SECONDS) {
    const count = `${check.files.toLocaleString()} 個${check.truncated ? '以上' : ''}`
    const size =
      check.files > 1
        ? `このフォルダにはファイルが ${count}あり`
        : `このデータは ${formatBytes(check.bytes)} あり`
    messages.push({
      tone: 'info',
      text: `${size}、登録するのに ${durationText(check.seconds)}かかります。全体を読むためです。`,
    })
  }
  return messages
}
