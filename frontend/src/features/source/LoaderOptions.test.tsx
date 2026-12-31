import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { api } from '../../api/client'
import type { LoaderInfo, Source } from '../../api/types'
import { LoaderOptions } from './LoaderOptions'

afterEach(() => {
  vi.restoreAllMocks()
})

const SOURCE: Source = {
  id: 's1',
  name: 'pictures',
  path: '/data/pictures',
  loader: 'image_folder',
  kind: 'image',
  options: {},
  target: null,
  created_at: '2026-01-01T00:00:00',
  exists: true,
}

const LOADER: LoaderInfo = {
  name: 'image_folder',
  kind: 'image',
  extensions: ['.png'],
  options: { digest: '中身の hash を求めるか', follow_links: '外を指すリンクの先も読むか' },
  description: '画像',
}

function renderOptions(source: Source, loader = LOADER) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <LoaderOptions source={source} loader={loader} />
    </QueryClientProvider>,
  )
}

test('follow_links を選んで真偽の値で読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions(SOURCE)
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByLabelText('外を指すリンクの先も読む')
  expect(field.tagName).toBe('SELECT')
  expect(field).toHaveValue('')
  expect(field).toHaveAccessibleDescription('外を指すリンクの先も読むか')
  fireEvent.change(field, { target: { value: 'true' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { follow_links: true } }),
  )
})

test('計算の時刻を並べた配列を時刻ごとに分けるかを, 文字で書かずに選べる', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions(
    { ...SOURCE, loader: 'array_folder', kind: 'array' },
    { ...LOADER, name: 'array_folder', kind: 'array', options: { split_frames: '時刻で分けるか' } },
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByRole('combobox')
  expect(field).toHaveAccessibleDescription('時刻で分けるか')
  fireEvent.change(field, { target: { value: 'true' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { split_frames: true } }),
  )
})

test('文字で保存した真偽の設定も選んだ形で出し, 既定に戻すと外す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions({ ...SOURCE, options: { follow_links: ' Yes ', digest: false } })
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('外を指すリンクの先も読む')).toHaveValue('true')
  expect(screen.getByLabelText('中身のハッシュを求める')).toHaveValue('false')
  fireEvent.change(screen.getByLabelText('外を指すリンクの先も読む'), { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() => expect(update).toHaveBeenCalledWith('s1', { options: { digest: false } }))
})

test.each([
  [true, 'true'],
  [false, 'false'],
  [' ON ', 'true'],
  ['Off', 'false'],
  ['', 'false'],
  [1, 'true'],
  [0, 'false'],
  [null, 'false'],
])('保存した %j を ML-EDA と同じく %s と出す', (value, shown) => {
  renderOptions({ ...SOURCE, options: { follow_links: value } })
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('外を指すリンクの先も読む')).toHaveValue(shown)
})

test('知らない文字は書いてある文字のまま選択肢に出し, 変えなければ送らない', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  renderOptions({ ...SOURCE, options: { follow_links: 'maybe' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByLabelText('外を指すリンクの先も読む')
  expect(field).toHaveValue('maybe')
  expect(screen.getByRole('option', { name: 'maybe' })).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('中身のハッシュを求める'), { target: { value: 'false' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', {
      options: { follow_links: 'maybe', digest: false },
    }),
  )
})

test('読み方を決めた CSV は, 表に整える設定を出さずにそのまま残して読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const shaped = {
    header_row: 3,
    data_start: 6,
    columns: [0, 4],
    names: ['date', 'rain'],
    headers: ['年月日', '降水量の合計(mm)'],
    derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }],
  }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...SOURCE, loader: 'csv', kind: 'table', options: shaped }}
        loader={{
          name: 'csv',
          kind: 'table',
          extensions: ['.csv'],
          options: {
            sep: '区切り文字',
            header: 'ヘッダーの行',
            header_row: '列の名前の行',
            columns: '使う列',
            derive: '作る列',
          },
          description: '表',
        }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.queryByLabelText('header_row')).not.toBeInTheDocument()
  expect(screen.queryByLabelText('derive')).not.toBeInTheDocument()
  // 表に整える設定と一緒に使えない header も出さない
  expect(screen.queryByLabelText('header')).not.toBeInTheDocument()
  expect(screen.getByText(/「読み方を決める」で決めたまま読みます/)).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('区切り文字'), { target: { value: ';' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { ...shaped, sep: ';' } }),
  )
})

test('npy の columns は, 表に整える設定と同じ名前でも欄に出す', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...SOURCE, loader: 'npy', kind: 'table', options: { columns: ['a', 'b'] } }}
        loader={{
          name: 'npy',
          kind: 'table',
          extensions: ['.npy'],
          options: { columns: '列の名前' },
          description: '配列',
        }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('列の名前')).toHaveValue('["a","b"]')
  expect(screen.queryByText(/「読み方を決める」で決めたまま読みます/)).not.toBeInTheDocument()
})

test('作る列だけの CSV は, ML-EDA が使う header の欄を出す', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{
          ...SOURCE,
          loader: 'csv',
          kind: 'table',
          options: {
            header: 0,
            derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }],
          },
        }}
        loader={{
          name: 'csv',
          kind: 'table',
          extensions: ['.csv'],
          options: { header: 'ヘッダーの行', derive: '作る列' },
          description: '表',
        }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByTitle('header')).toBeInTheDocument()
  expect(screen.queryByTitle('derive')).not.toBeInTheDocument()
})

const ARRAY_SOURCE: Source = {
  ...SOURCE,
  name: 'many.npz',
  loader: 'array_file',
  kind: 'array',
  target: 'target',
  options: {},
}

const ARRAY_LOADER: LoaderInfo = {
  name: 'array_file',
  kind: 'array',
  extensions: ['.npz'],
  options: {
    input: '入力にする配列の名前',
    target: '正解にする配列の名前',
    input_axis: '入力のチャンネルの軸',
    target_axis: '正解のチャンネルの軸',
  },
  description: '数値の配列',
}

test('数値の配列は, 入力と正解の配列とチャンネルの軸を選んで読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(ARRAY_SOURCE)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={ARRAY_SOURCE}
        loader={ARRAY_LOADER}
        arrays={['before', 'after', 'other']}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const input = screen.getByLabelText('入力の配列')
  expect(input.tagName).toBe('SELECT')
  expect(Array.from(input.querySelectorAll('option')).map((item) => item.textContent)).toEqual([
    '既定',
    'before',
    'after',
    'other',
  ])
  fireEvent.change(input, { target: { value: 'before' } })
  fireEvent.change(screen.getByLabelText('正解の配列'), { target: { value: 'other' } })
  fireEvent.change(screen.getByLabelText('正解のチャンネルの軸'), { target: { value: 'last' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', {
      options: { input: 'before', target: 'other', target_axis: 'last' },
    }),
  )
})

test('選べる配列が無いときと, 選択肢に無い保存した値は, そのまま扱う', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...ARRAY_SOURCE, options: { input: 'gone', input_axis: 'middle' } }}
        loader={ARRAY_LOADER}
        arrays={['before']}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  // 保存した値は選んだまま見せる (読み込みが理由を返す)
  expect(screen.getByLabelText('入力の配列')).toHaveValue('gone')
  expect(screen.getByLabelText('入力のチャンネルの軸')).toHaveValue('middle')
})

test('ロボットの実演では, 歩数かカメラを変えるとレシピが初めに戻ることを出す', () => {
  const loader = { ...LOADER, name: 'lerobot', options: { chunk: '歩数', cameras: 'カメラ' } }
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions source={{ ...SOURCE, loader: 'lerobot' }} loader={loader} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(
    screen.getByText(/「まとめて出す行動の歩数」か「使うカメラ」を変えると/),
  ).toBeInTheDocument()
})

test('フォルダの分け方を組にして読み直す', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={SOURCE}
        loader={{ ...LOADER, options: { folders: 'フォルダの分け方の説明' } }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByRole('combobox')
  expect(screen.getByText(/保存したレシピは初めのレシピに戻ります/)).toBeInTheDocument()
  expect(Array.from(field.querySelectorAll('option')).map((item) => item.textContent)).toEqual([
    '既定',
    'クラス',
    '組',
    '組 (フォルダごとに種類が違う)',
    '組 (ファイル名ごとに種類が違う)',
  ])
  fireEvent.change(field, { target: { value: 'pair' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() => expect(update).toHaveBeenCalledWith('s1', { options: { folders: 'pair' } }))
})

test('種類の違うファイルも足す分け方は, 部品の説明に値があるときだけ選べる', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={SOURCE}
        loader={{ ...LOADER, options: { folders: 'pair_all は、種類の違う相手も全て足す' } }}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  const field = screen.getByRole('combobox')
  expect(Array.from(field.querySelectorAll('option')).at(-1)).toHaveTextContent(
    '組 (種類の違うファイルも全て)',
  )
  fireEvent.change(field, { target: { value: 'pair_all' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { folders: 'pair_all' } }),
  )
})

/** 組として読んだ配列のフォルダの設定を開く */
function openKinds(options: Record<string, unknown>, kinds = true) {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...SOURCE, loader: 'array_folder', kind: 'array', options }}
        loader={{
          ...LOADER,
          name: 'array_folder',
          kind: 'array',
          options: { folders: '分け方', input: '入力', target: '正解' },
        }}
        arrays={['force', 'heat', 'moved']}
        kinds={kinds}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  return update
}

test('組として読んだ配列は, 入力と正解を種類の名前から選んで読み直す', async () => {
  const update = openKinds({ folders: 'pair' })
  const input = screen.getByLabelText('入力の配列')
  expect(Array.from(input.querySelectorAll('option')).map((item) => item.textContent)).toEqual([
    '既定',
    'force',
    'heat',
    'moved',
  ])
  expect(
    screen.getByText(/「フォルダの分け方」「入力の配列」「正解の配列」を変えると/),
  ).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('正解の配列'), { target: { value: 'moved' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { folders: 'pair', target: 'moved' } }),
  )
})

test('組の分け方を変えると, 選んであった種類を外し, 戻すと選び直した形に戻る', async () => {
  const update = openKinds({ folders: 'pair', input: 'force', target: 'moved' })
  const folders = screen.getByLabelText('フォルダの分け方')
  const target = screen.getByLabelText('正解の配列')
  fireEvent.change(folders, { target: { value: 'pair_file' } })
  expect(target).toHaveValue('')
  expect(Array.from(target.querySelectorAll('option')).map((item) => item.textContent)).toEqual([
    '既定',
  ])
  expect(screen.getByText(/入力と正解の配列は、読み込み直した後に選びます。/)).toBeInTheDocument()
  fireEvent.change(folders, { target: { value: 'pair' } })
  expect(target).toHaveValue('moved')
  fireEvent.change(folders, { target: { value: 'pair_file' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { folders: 'pair_file' } }),
  )
})

test('数値の配列のフォルダでは, まとめた配列として読み直せる', async () => {
  const update = openKinds({}, false)
  const folders = screen.getByLabelText('フォルダの分け方')
  expect(Array.from(folders.querySelectorAll('option')).map((item) => item.textContent)).toEqual([
    '既定',
    'クラス',
    '組',
    '組 (フォルダごとに種類が違う)',
    '組 (ファイル名ごとに種類が違う)',
    'まとめた配列',
  ])
  fireEvent.change(folders, { target: { value: 'stacked' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { folders: 'stacked' } }),
  )
})

test.each([
  ['length_fill', ['その件の平均 (mean)', '0 (zero)', '端の値 (edge)'], 'zero'],
  ['length_cut', ['先頭 (start)', '真ん中 (center)'], 'center'],
])(
  '長さの違う配列のそろえ方 %s を, 文字で書かずに選べる',
  async (key: string, names: string[], value: string) => {
    const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
    renderOptions(
      { ...SOURCE, loader: 'array_folder', kind: 'array' },
      { ...LOADER, name: 'array_folder', kind: 'array', options: { [key]: '説明' } },
    )
    fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
    const field = screen.getByRole('combobox')
    expect(Array.from(field.querySelectorAll('option')).map((item) => item.textContent)).toEqual([
      '既定',
      ...names,
    ])
    fireEvent.change(field, { target: { value } })
    fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
    await waitFor(() => expect(update).toHaveBeenCalledWith('s1', { options: { [key]: value } }))
  },
)

test('組として読んでいない配列のフォルダでは, 正解の配列は表の列の名前を書く', () => {
  openKinds({}, false)
  expect(screen.getByLabelText('正解の配列').tagName).toBe('INPUT')
  expect(screen.getByText(/データの件数と列が変わるので/)).toBeInTheDocument()
})

test('録音を分ける長さを入れて読み直す. 推論で使う重ねる長さは出さない', async () => {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue(SOURCE)
  const loader = {
    ...LOADER,
    options: { split_seconds: '分ける長さの説明', split_overlap: '重ねる長さの説明' },
  }
  const show = (source: Source) => (
    <QueryClientProvider client={new QueryClient()}>
      <LoaderOptions source={source} loader={loader} />
    </QueryClientProvider>
  )
  const { unmount } = render(show(SOURCE))
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(
    screen.getByText(/保存したレシピの分割が 1 件ずつなら、録音ごとに変わります/),
  ).toBeInTheDocument()
  expect(screen.queryByLabelText('録音の区間を重ねる長さ (秒)')).toBeNull()
  fireEvent.change(screen.getByLabelText('録音を分ける長さ (秒)'), { target: { value: '2' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { split_seconds: '2' } }),
  )
  unmount()

  // 設定に書いてあれば, 外せるように出す
  render(show({ ...SOURCE, options: { split_overlap: 0.5 } }))
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  expect(screen.getByLabelText('録音の区間を重ねる長さ (秒)')).toHaveValue('0.5')
})

/** 1 つの .npz の設定を開く */
function openPacked(
  options: Record<string, unknown>,
  kinds: boolean,
  arrays = ['force', 'heat', 'moved'],
) {
  const update = vi.spyOn(api, 'updateSource').mockResolvedValue({
    ...SOURCE,
    loader: 'array_file',
    kind: 'array',
  })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  client.setQueryData(['recipe', 's1'], { task: 'regression' })
  render(
    <QueryClientProvider client={client}>
      <LoaderOptions
        source={{ ...SOURCE, loader: 'array_file', kind: 'array', options }}
        loader={{
          ...LOADER,
          name: 'array_file',
          kind: 'array',
          options: { input: '入力', target: '正解', extra_arrays: '残りも読むか' },
        }}
        arrays={arrays}
        kinds={kinds}
      />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: '読み込みの設定' }))
  return { update, client }
}

test('1 つの .npz の残りの配列も読むかを真偽で選び, 読み直すと前のレシピを出さない', async () => {
  const { update, client } = openPacked({ input: 'force' }, false)
  const field = screen.getByLabelText('残りの配列も読む')
  expect(field.tagName).toBe('SELECT')
  expect(screen.getByText(/「残りの配列も読む」を true にすると/)).toHaveTextContent(
    '保存したレシピは初めのレシピに戻ります。',
  )
  fireEvent.change(field, { target: { value: 'true' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  // 文字の "true" ではなく真偽で送る
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', { options: { input: 'force', extra_arrays: true } }),
  )
  await waitFor(() => expect(client.getQueryData(['recipe', 's1'])).toBeUndefined())
})

test('残りの配列も読んだ .npz では, 入力と正解を選び直すとレシピが戻ることも伝える', async () => {
  const { update } = openPacked({ extra_arrays: true, input: 'force', target: 'moved' }, true)
  expect(screen.getByLabelText('残りの配列も読む')).toHaveValue('true')
  expect(
    screen.getByText(/「残りの配列も読む」「入力の配列」「正解の配列」を変えると/),
  ).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('正解の配列'), { target: { value: 'heat' } })
  fireEvent.click(screen.getByRole('button', { name: '読み込み直す' }))
  await waitFor(() =>
    expect(update).toHaveBeenCalledWith('s1', {
      options: { extra_arrays: true, input: 'force', target: 'heat' },
    }),
  )
})

test('配列が 1 つだけのファイルでは, 残りの配列とレシピの説明を出さない', () => {
  openPacked({}, false, ['force'])
  expect(screen.getByLabelText('残りの配列も読む')).toBeInTheDocument()
  expect(screen.queryByText(/初めのレシピに戻ります/)).toBeNull()
})
