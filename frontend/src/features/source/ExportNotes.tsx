/**
 * 書き出した結果の下に並べる注意 (手順で失ったもの, 除いた行や画像など). 書き出す前の注意は
 * たたんだ「詳しく見る」の中なので, 次の段階へ進む前にここで読めるようにする. 無ければ何も
 * 出さない
 */
export function ExportNotes({ notes = [] }: { notes?: string[] }) {
  if (notes.length === 0) return null
  return (
    <div>
      <p className="text-xs text-ink-3">書き出しの注意:</p>
      <ul className="list-disc pl-5 text-warning-text">
        {notes.map((note) => (
          <li key={note}>{note}</li>
        ))}
      </ul>
    </div>
  )
}
