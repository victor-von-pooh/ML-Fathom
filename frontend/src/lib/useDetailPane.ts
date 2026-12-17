import { useEffect, useRef, useState } from 'react'

/**
 * ① のボタンから ③ 詳しく見る欄の中の要素へ移る仕組み (R32). ③ が閉じていれば, `count` を
 * `Fold` の key と `defaultOpen` に使って開いた形で作り直し, 描画した後に移る (`Fold` は開いたかを
 * 中だけで持つため). 別のデータに移ったら数を捨て, ③ はたたんだ形に戻る
 *
 * @param id - 開いているデータの識別子
 * @returns ③ を包む要素の ref, ③ を開き直した数, 要素の id を受けてそこへ移る関数
 */
export function useDetailPane(id: string) {
  const [opens, setOpens] = useState({ id, count: 0 })
  if (opens.id !== id) setOpens({ id, count: 0 })
  const count = opens.id === id ? opens.count : 0
  const ref = useRef<HTMLDivElement>(null)
  // ③ を開いた後に動かす (指した要素へ移る)
  const afterOpen = useRef<(() => void) | null>(null)
  useEffect(() => {
    afterOpen.current?.()
    afterOpen.current = null
  }, [opens])
  const goDetail = (target: string) => {
    const go = () => {
      const pane = document.getElementById(target)
      pane?.scrollIntoView({ block: 'start' })
      pane?.focus({ preventScroll: true })
    }
    // ref の中で最初の aria-expanded のボタンが Fold の見出しのボタン (DOM の順序に頼る)
    const shown =
      ref.current?.querySelector('button[aria-expanded]')?.getAttribute('aria-expanded') === 'true'
    if (shown) go()
    else {
      afterOpen.current = go
      setOpens((now) => ({ id, count: (now.id === id ? now.count : 0) + 1 }))
    }
  }
  return { ref, count, goDetail }
}
