import type { Recipe, TrainPart, WrittenSplit } from '../../api/types'
import { groupedPart, sidesText } from '../../lib/givenSplit'

const SELECT = 'h-8 w-full min-w-0 rounded border border-line bg-surface px-2 font-mono'

/** 列に書いた分け方で分けるときの, 分け方の列と, 検証用が無いときに学習用から取る取り方の欄 */
export function GivenSplitFields({
  split,
  written,
  columns,
  formula,
  onColumn,
  onChange,
}: {
  split: Recipe['split']
  /** 分け方を書いた列の候補 */
  written: WrittenSplit[]
  /** 今のデータの列 */
  columns: string[]
  /** 式で組み立てる問題か (検証用が無ければ, 学習のコードが学習用から取る) */
  formula: boolean
  /** 分け方の列を選び直す (列を削除する手順も替わる) */
  onColumn: (item: WrittenSplit) => void
  onChange: (split: Recipe['split']) => void
}) {
  // 今の部品が候補に挙げない列 (読み方を変えたなど) も, 選んだままと分かるように出す
  const names = [
    ...new Set([...written.map((item) => item.column), ...(split.column ? [split.column] : [])]),
  ]
  const chosen = written.find((item) => item.column === split.column)
  // 書いてある分け方に検証用が無いときだけ, 学習用から取る
  const draft = chosen?.split.from_train
  const part: TrainPart = split.from_train ?? { valid: 0 }
  const ratio = part.valid ?? 0.2
  const note =
    ratio > 0
      ? '書いてある分け方に検証用が無いので、学習用からこの割合を取ります。テスト用の行はそのままです。'
      : formula
        ? '0 なら、学習のコードが学習用から検証用を取ります。'
        : '検証用が無いと、学習の途中で最も良いモデルを選べません。0 より大きくすると、学習用から取ります。'
  const setPart = (next: TrainPart) => onChange({ ...split, from_train: next })
  return (
    <>
      <label htmlFor="split-given" className="text-ink-3">
        分け方の列
      </label>
      <div className="min-w-0">
        <select
          id="split-given"
          aria-describedby="split-given-counts"
          value={split.column ?? ''}
          onChange={(event) => {
            const item = written.find(({ column }) => column === event.target.value)
            if (item) onColumn(item)
          }}
          className={SELECT}
        >
          {!split.column && <option value="">選ぶ…</option>}
          {names.map((column) => (
            <option key={column}>{column}</option>
          ))}
        </select>
        <p id="split-given-counts" className="mt-1 text-xs text-ink-3">
          {chosen && sidesText(chosen)}
        </p>
      </div>
      {draft && (
        <>
          <label htmlFor="split-part" className="text-ink-3">
            検証用の割合
          </label>
          <div className="min-w-0">
            <input
              id="split-part"
              aria-describedby="split-part-note"
              type="number"
              step="0.05"
              min="0"
              max="0.9"
              value={ratio}
              onChange={(event) =>
                setPart({
                  ...(split.from_train ?? draft),
                  valid: event.target.value === '' ? 0 : Number(event.target.value),
                })
              }
              className="h-8 w-24 rounded border border-line bg-surface px-2"
            />
            <p id="split-part-note" className="mt-1 text-xs text-ink-3">
              {note}
            </p>
          </div>
          {ratio > 0 && (
            <>
              <label htmlFor="split-part-group" className="text-ink-3">
                グループの列
                <span className="block text-xs"> (任意。同じ値の行を同じ側に入れる)</span>
              </label>
              <select
                id="split-part-group"
                value={part.column ?? ''}
                onChange={(event) => setPart(groupedPart(part, event.target.value, draft))}
                className={SELECT}
              >
                <option value="">-</option>
                {columns
                  .filter((column) => column !== split.column)
                  .map((column) => (
                    <option key={column}>{column}</option>
                  ))}
                {part.column && !columns.includes(part.column) && (
                  <option value={part.column}>{part.column}</option>
                )}
              </select>
            </>
          )}
        </>
      )}
    </>
  )
}
