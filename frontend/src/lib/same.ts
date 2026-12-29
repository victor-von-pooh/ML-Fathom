/** 辞書の項目を名前の順に並べて, 中身を文字にする (無い値は null と同じにする) */
function ordered(value: unknown): string {
  return JSON.stringify(value ?? null, (_, inner: unknown) =>
    typeof inner === 'object' && inner !== null && !Array.isArray(inner)
      ? Object.fromEntries(Object.entries(inner).sort(([a], [b]) => (a < b ? -1 : 1)))
      : inner,
  )
}

/** 2 つの値の中身が同じか (辞書の項目の並び順の違いは見ない. 配列の並び順は見る) */
export function sameContent(left: unknown, right: unknown): boolean {
  return ordered(left) === ordered(right)
}
