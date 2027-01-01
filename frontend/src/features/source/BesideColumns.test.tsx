// 表の列の欄: 列を足して外す操作, 選べない理由と知らせ, 欠けた値と値のそろえ方, 入力データの名前
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { expect, test } from 'vitest'

import type { BesideColumn, ColumnInfo, Recipe } from '../../api/types'
import { tableColumns } from '../../lib/beside'
import type { Edited } from '../../lib/besideEdit'
import { BesideColumns } from './BesideColumns'

/** 列の分析 */
function column(name: string, info: Partial<ColumnInfo> = {}, rest: Partial<BesideColumn> = {}) {
  return {
    name,
    info: {
      type: 'numeric',
      dtype: 'float64',
      missing: 0,
      unique: 60,
      min: 119,
      max: 398,
      ...info,
    } as ColumnInfo,
    uses: ['number'],
    cast: { op: 'cast', columns: [name], to: 'float' },
    text_steps: [],
    findings: [],
    notes: [],
    reason: null,
    ...rest,
  } as BesideColumn
}

const PITCH = column('声の高さ')
const ANSWER = column(
  '話し方',
  { type: 'categorical', unique: 2, min: undefined, max: undefined },
  { uses: [], cast: null, reason: '正解の列なので、入力データには足せません。' },
)
const LEAK = column(
  '別名の答え',
  { unique: 2, min: 0, max: 1 },
  {
    uses: ['number', 'category'],
    notes: [{ code: 'target_leak', message: '正解の 話し方 とほとんど同じ情報です。' }],
  },
)
const SHAKE = column('揺れ', { missing: 12, min: -1, max: 1 })
const NOTE = column(
  '感想',
  { type: 'text', unique: 80, min: undefined, max: undefined, missing: 1 },
  { uses: ['text'], cast: null, text_steps: [{ op: 'vocabulary', length: 8 }] },
)
const DAY = column(
  '録音日',
  { type: 'datetime', missing: 1, min: undefined, max: undefined },
  { cast: { op: 'cast', columns: ['録音日'], to: 'datetime', format: 'ISO8601' } },
)

const RECIPE: Recipe = {
  format_version: 1,
  target: '話し方',
  task: 'classification',
  steps: [{ op: 'standardize', columns: 'auto' }],
  split: { method: 'random' },
}

/** 欄を描いて, 今のレシピを読む関数を返す */
function renderColumns({
  columns = [PITCH, ANSWER, LEAK, SHAKE, NOTE, DAY],
  lost = [],
  start = RECIPE,
  draft = null,
  plain = false,
  issue = null,
}: {
  columns?: BesideColumn[]
  lost?: string[]
  start?: Recipe
  draft?: Recipe | null
  plain?: boolean
  issue?: string | null
} = {}): () => Recipe {
  let latest = start
  function Holder() {
    const [{ recipe, marks }, setEdited] = useState<Edited>({ recipe: start, marks: {} })
    latest = recipe
    return (
      <BesideColumns
        kind="audio"
        recipe={recipe}
        columns={columns}
        lost={lost.filter((name) => tableColumns(recipe).includes(name))}
        marks={marks}
        draft={draft}
        plain={plain}
        infos={[]}
        issue={issue}
        onChange={(next, changed) => setEdited({ recipe: next, marks: changed ?? marks })}
      />
    )
  }
  render(<Holder />)
  return () => latest
}

/** 列を足す印 */
const box = (name: string) => screen.getByRole('checkbox', { name: new RegExp(`^${name}`) })
/** 選ぶ欄に並ぶ文 */
const optionsOf = (select: HTMLElement) =>
  within(select)
    .getAllByRole('option')
    .map((item) => item.textContent)

test('数の列に印を付けると, 標準化の手順と入力データが入り, 外すと元のレシピに戻る', () => {
  const recipe = renderColumns()
  expect(screen.queryByRole('textbox')).toBeNull()
  fireEvent.click(box('声の高さ'))
  expect(recipe().steps).toEqual([
    ...RECIPE.steps,
    { op: 'cast', columns: ['声の高さ'], to: 'float' },
    { op: 'standardize', columns: ['声の高さ'] },
  ])
  expect(recipe().materials).toEqual([{ name: 'columns', kind: 'table', columns: ['声の高さ'] }])
  expect(screen.getByRole('combobox', { name: '声の高さ の値のそろえ方' })).toHaveValue(
    'standardize',
  )
  // 欠けた値の無い列には, その扱いを聞かない
  expect(screen.queryByRole('combobox', { name: '声の高さ の欠けた値' })).toBeNull()

  fireEvent.click(box('声の高さ'))
  expect(recipe()).toEqual(RECIPE)
})

test('正解の列は選べず, 理由を読める. 漏れの疑いのある列は, 知らせを読んだうえで選べる', () => {
  const recipe = renderColumns()
  expect(box('話し方')).toBeDisabled()
  expect(box('話し方')).toHaveAccessibleDescription('正解の列なので、入力データには足せません。')
  expect(box('別名の答え')).toBeEnabled()
  expect(box('別名の答え')).toHaveAccessibleDescription('正解の 話し方 とほとんど同じ情報です。')
  fireEvent.click(box('別名の答え'))
  expect(recipe().materials?.[0]?.columns).toEqual(['別名の答え'])
})

test('分析の後に正解に選んだ列も, 正解の列の並びも選べない', () => {
  renderColumns({ start: { ...RECIPE, target: '声の高さ', targets: ['声の高さ', '揺れ'] } })
  expect(box('声の高さ')).toBeDisabled()
  expect(box('揺れ')).toBeDisabled()
})

test('足した後に選べなくなった列は, 外せる', () => {
  const recipe = renderColumns({
    start: { ...RECIPE, materials: [{ name: 'columns', kind: 'table', columns: ['話し方'] }] },
  })
  expect(box('話し方')).toBeEnabled()
  fireEvent.click(box('話し方'))
  expect(recipe().materials).toBeUndefined()
  expect(box('話し方')).toBeDisabled()
})

test('欠けた値の扱いと値のそろえ方を選べて, 0 より小さい値のある列に対数は出さない', () => {
  const recipe = renderColumns()
  fireEvent.click(box('揺れ'))
  const missing = screen.getByRole('combobox', { name: '揺れ の欠けた値' })
  expect(missing).toHaveValue('median')
  expect(optionsOf(missing)).toEqual(['中央値で埋める', '平均で埋める', 'その件を除く'])
  expect(screen.getByText(/値が欠けていたかを表す列も/)).toBeInTheDocument()
  fireEvent.change(missing, { target: { value: 'drop' } })
  expect(recipe().steps).toContainEqual({ op: 'drop_missing', columns: ['揺れ'] })
  expect(screen.queryByText(/値が欠けていたかを表す列も/)).toBeNull()

  const scale = screen.getByRole('combobox', { name: '揺れ の値のそろえ方' })
  expect(optionsOf(scale).some((text) => text?.startsWith('対数'))).toBe(false)
  fireEvent.change(scale, { target: { value: 'minmax' } })
  expect(recipe().steps).toContainEqual({ op: 'minmax', columns: ['揺れ'] })
  expect(missing).toHaveValue('drop')
})

test('数としても種類としても使える列は, 使い方を選び直せる', () => {
  const recipe = renderColumns()
  fireEvent.click(box('別名の答え'))
  const use = screen.getByRole('combobox', { name: '別名の答え の使い方' })
  expect(optionsOf(use)).toEqual(['数', '種類'])
  fireEvent.change(use, { target: { value: 'category' } })
  expect(recipe().steps).toEqual([...RECIPE.steps, { op: 'one_hot', columns: ['別名の答え'] }])
  // 種類の列に, 値のそろえ方は無い
  expect(screen.queryByRole('combobox', { name: '別名の答え の値のそろえ方' })).toBeNull()
})

test('文の列は, 番号の並びにする手順と, 自分の名前を持つ入力データになる', () => {
  const recipe = renderColumns()
  fireEvent.click(box('感想'))
  expect(recipe().steps).toEqual(RECIPE.steps)
  expect(recipe().materials).toEqual([
    { name: 'text', kind: 'text', column: '感想', item_steps: NOTE.text_steps },
  ])
  expect(
    screen.getByRole('list', { name: 'text だけにかける 1 件ごとの前処理' }),
  ).toBeInTheDocument()
  // 欠けた文は, 選ばなければ空の文のまま
  const missing = screen.getByRole('combobox', { name: '感想 の欠けた値' })
  expect(optionsOf(missing)).toEqual(['空の文として書き出す', 'その件を除く'])
  fireEvent.change(missing, { target: { value: 'drop' } })
  expect(recipe().steps).toContainEqual({ op: 'drop_missing', columns: ['感想'] })
  fireEvent.change(missing, { target: { value: '' } })
  expect(recipe().steps).toEqual(RECIPE.steps)

  fireEvent.change(screen.getByRole('textbox', { name: '感想 の入力データの名前' }), {
    target: { value: 'comment' },
  })
  expect(recipe().materials?.[0]).toMatchObject({ name: 'comment', column: '感想' })
})

test('日時の列に, 値のそろえ方は聞かない', () => {
  renderColumns()
  fireEvent.click(box('録音日'))
  expect(optionsOf(screen.getByRole('combobox', { name: '録音日 の欠けた値' }))).toEqual([
    'その件を除く',
  ])
  expect(screen.queryByRole('combobox', { name: '録音日 の値のそろえ方' })).toBeNull()
})

test('入力データの名前を直せて, 使えない名前の理由が, その欄の説明として読める', () => {
  const issue = '入力データの名前「高さ」は使えません。'
  const recipe = renderColumns({ issue })
  // 足した列が無ければ, ほかの手順のエラーをここに出さない
  expect(screen.queryByText(issue)).toBeNull()
  fireEvent.click(box('声の高さ'))
  const name = screen.getByRole('textbox', { name: '数と種類の列をまとめた入力データの名前' })
  fireEvent.change(name, { target: { value: '高さ' } })
  expect(recipe().materials?.[0]?.name).toBe('高さ')
  expect(name).toHaveAccessibleDescription(expect.stringContaining(issue))
  expect(name).toHaveAccessibleDescription(expect.stringContaining('英字で始まる'))
})

test('問題の設定で使うと決めていない列には, 予測するときに分かる値かを尋ねる', () => {
  const draft: Recipe = {
    ...RECIPE,
    steps: [{ op: 'drop_columns', columns: ['声の高さ'] }, ...RECIPE.steps],
  }
  const recipe = renderColumns({ start: draft, draft })
  expect(box('声の高さ')).toHaveAccessibleDescription(/問題の設定で使うと決めていない列/)
  fireEvent.click(box('声の高さ'))
  expect(recipe().steps.some((step) => step.op === 'drop_columns')).toBe(false)
  fireEvent.click(box('声の高さ'))
  expect(recipe()).toEqual(draft)
})

test('式で組み立てる問題では, 名前と, 値の単位を変える手順を選ばせない', () => {
  const draft: Recipe = {
    ...RECIPE,
    target: null,
    steps: [{ op: 'cast', columns: ['声の高さ'], to: 'float' }],
    materials: [{ name: 'columns', kind: 'table', columns: ['声の高さ'] }],
  }
  renderColumns({ columns: [PITCH], start: draft, draft, plain: true })
  expect(box('声の高さ')).toBeChecked()
  expect(screen.queryByRole('combobox')).toBeNull()
  const name = screen.getByRole('textbox', { name: '数と種類の列をまとめた入力データの名前' })
  expect(name).toHaveAttribute('readonly')
  expect(name).toHaveAccessibleDescription(/式で使う名前なので、変えられません/)
})

test('分割で同じ値の件をまとめている列は, 学習に使うと外れやすくなることを知らせ, 選べる', () => {
  const split = { method: 'group', column: '声の高さ' }
  const recipe = renderColumns({ start: { ...RECIPE, split } })
  expect(box('声の高さ')).toHaveAccessibleDescription(/学習に無い値では外れやすくなります/)
  expect(box('揺れ')).not.toHaveAccessibleDescription(/外れやすくなります/)
  fireEvent.click(box('声の高さ'))
  expect(recipe().materials?.[0]?.columns).toEqual(['声の高さ'])
  cleanup()

  // 列に印が残っていても, まとめて分けない分割では知らせない
  renderColumns({ start: { ...RECIPE, split: { ...split, method: 'random' } } })
  expect(box('声の高さ')).not.toHaveAccessibleDescription(/外れやすくなります/)
})

test('入力データに足した後に表から無くなった列も, 理由を読んで外せる', () => {
  const start: Recipe = {
    ...RECIPE,
    steps: [...RECIPE.steps, { op: 'standardize', columns: ['消えた列'] }],
    materials: [{ name: 'columns', kind: 'table', columns: ['消えた列'] }],
  }
  const recipe = renderColumns({ columns: [], lost: ['消えた列'], start })
  expect(box('消えた列')).toBeChecked()
  expect(box('消えた列')).toHaveAccessibleDescription(
    '表に見つからない列です。印を外してください。',
  )
  fireEvent.click(box('消えた列'))
  expect(recipe()).toEqual(RECIPE)
  expect(screen.queryByRole('checkbox')).toBeNull()
})

test('手で作った手順で種類にしている数の列は, 種類として足したことが分かり, 数に選び直せる', () => {
  const encode = { op: 'label_encode', columns: ['声の高さ'] }
  const start: Recipe = { ...RECIPE, steps: [...RECIPE.steps, encode] }
  const recipe = renderColumns({ start })
  fireEvent.click(box('声の高さ'))
  const use = screen.getByRole('combobox', { name: '声の高さ の使い方' })
  expect(use).toHaveValue('category')
  expect(screen.getByText(/声の高さ を種類として扱う手順があります/)).toBeInTheDocument()
  fireEvent.change(use, { target: { value: 'number' } })
  expect(recipe().steps.some((step) => step.op === 'label_encode')).toBe(false)
  expect(screen.queryByText(/種類として扱う手順があります/)).toBeNull()
  fireEvent.click(box('声の高さ'))
  expect(recipe()).toEqual(start)
})
