import { readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'

import { expect, test, type Page } from '@playwright/test'

// e2e/serve.sh が作った表と, 数値の配列 (入力 x と正解 y が 2 チャンネルの 8×8 の場)
const TABLE = path.resolve(import.meta.dirname, '.work', 'people.csv')
const FIELDS = path.resolve(import.meta.dirname, '.work', 'fields', 'fields.npz')
// e2e/serve.sh が作った, ロボットの実演の記録 (LeRobot の形のフォルダ)
const ROBOT = path.resolve(import.meta.dirname, '.work', 'robot')

test.describe.configure({ mode: 'serial' })

/** 幅 390 でも, ページと main が横にはみ出さない (欄の右端が隠れない) */
async function expectFitsNarrow(page: Page) {
  await page.setViewportSize({ width: 390, height: 844 })
  type Box = { scrollWidth: number; clientWidth: number }
  const width = (node: Box) => ({ scroll: node.scrollWidth, client: node.clientWidth })
  for (const area of [page.locator('html'), page.locator('main')]) {
    await expect
      .poll(async () => {
        const { scroll, client } = await area.evaluate(width)
        return scroll - client
      })
      .toBeLessThanOrEqual(0)
  }
}

/** 幅 390 で横にはみ出さないことを確かめてから, 元の幅に戻す (同じテストで続けて操作するため) */
async function expectFitsNarrowHere(page: Page) {
  await expectFitsNarrow(page)
  await page.setViewportSize({ width: 1600, height: 900 })
}

/**
 * たたんだ欄 (共通の部品 Fold) を, 見出しの行のボタンで開く. 開いていればそのままにする.
 * ボタンの名前は「調整する、既定のまま」. Chrome は見出しと要約の間に空白を挟んで読むので, 頭だけで合わせる
 */
async function openFold(page: Page, title: RegExp) {
  const toggle = page.getByRole('button', { name: title })
  await expect(toggle).toBeVisible({ timeout: 20_000 })
  if ((await toggle.getAttribute('aria-expanded')) === 'false') await toggle.click()
  await expect(toggle).toHaveAttribute('aria-expanded', 'true')
}

/** データの画面の ② 調整する欄と ③ 詳しく見る欄を開く (前処理の手順と前と後を見るため) */
async function openRecipe(page: Page) {
  await openFold(page, /^調整する/)
  await openFold(page, /^詳しく見る/)
}

/**
 * データの画面のタブ. 分析のタブは ③ 詳しく見る欄の中にあるので, 欄があれば開いてから返す
 * (欄の無い画面ではそのまま返す). 欄のある画面から別の画面へ移った直後には使わない
 * (移る前の欄を数えてしまうため)
 */
async function tab(page: Page, name: string | RegExp) {
  const found = page.getByRole('tab', { name })
  const fold = page.getByRole('button', { name: /^詳しく見る/ })
  await expect(fold.or(found).first()).toBeVisible({ timeout: 20_000 })
  if ((await fold.count()) > 0) await openFold(page, /^詳しく見る/)
  return found
}

/** データの画面の補足の欄に, 種類と読み込みが出る (データの画面を開いた目印) */
async function expectKind(page: Page, kind: string, loader: string) {
  await openFold(page, /^詳しく見る/)
  const aside = page.getByRole('region', { name: 'このデータ', exact: true })
  await expect(aside.getByText(kind, { exact: true })).toBeVisible({ timeout: 20_000 })
  await expect(aside.getByText(loader, { exact: true })).toBeVisible()
}

/**
 * 「学習のプロジェクトへ書き出す」を押し, 確認のダイアログ (決めてほしいことが残るか, 前の
 * データセットがあるときだけ出る) が出たら書き出すと答える
 */
async function exportToProject(page: Page) {
  await page.getByRole('button', { name: '学習のプロジェクトへ書き出す' }).click()
  const confirm = page
    .getByRole('dialog', { name: '学習のプロジェクトへ書き出す' })
    .getByRole('button', { name: /^(上書きして書き出す|このまま書き出す)$/ })
  const done = page.getByText(/学習のプロジェクトへ書き出しました/)
  await expect(confirm.or(done).first()).toBeVisible({ timeout: 20_000 })
  if (await confirm.isVisible()) await confirm.click()
}

/** 一覧の閉じた「ほかの始め方」を開いて「問題から始める」を押す */
async function openProblemDialog(page: Page) {
  const others = page.locator('details', { hasText: 'ほかの始め方' })
  if (!(await others.evaluate((node) => (node as HTMLDetailsElement).open))) {
    await others.locator('summary').click()
  }
  await others.getByRole('button', { name: '問題から始める', exact: true }).click()
}

// ML-Studio の共通の部品: 見出し, ダイアログの閉じ方と focus, 知らないパスと開けないデータ
test('画面の頭の見出しは段階の名前で, ダイアログは Esc と外で閉じ, 知らないパスは一覧へ戻せる', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('データの分析')

  const add = page.getByRole('button', { name: 'データを登録' }).first()
  await add.click()
  const dialog = page.getByRole('dialog', { name: 'データを登録' })
  await expect(dialog).toBeVisible()
  // 開いたときはパスの欄に focus がある
  await expect(dialog.getByLabel('フォルダのパス')).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
  await expect(add).toBeFocused()
  await add.click()
  await expect(dialog).toBeVisible()
  await page.mouse.click(5, 5)
  await expect(dialog).toHaveCount(0)

  await page.goto('/nowhere')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('データの分析')
  await expect(page.getByRole('heading', { name: 'ページが見つかりません' })).toBeVisible()
  await page.getByRole('link', { name: 'データの一覧へ戻る' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('データの分析')

  await page.goto('/sources/nope')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^データを開けません$/)
  await expect(page.getByText('データ nope が見つかりません')).toBeVisible()
})

test('フォルダをたどって表を登録し, 気付きと列を見る', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  // 前の回の登録が残っていても 1 つに絞れるよう, フォルダの中身の中で探す
  await page
    .getByRole('list', { name: 'フォルダの中身' })
    .getByRole('button', { name: /people\.csv/ })
    .click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('csv')
  await page.getByRole('button', { name: '登録', exact: true }).click()

  // 概要に気付き (ID らしい列, 欠損の多い列) が出る
  await expect(page.getByRole('heading', { name: 'people.csv', exact: true })).toBeVisible()
  // 気付きと分析のタブは ③ 詳しく見る欄の中にある. 要点の「気付きを開く」で ③ を開き, 気付きの欄へ移る
  await page.getByRole('button', { name: '気付きを開く' }).click({ timeout: 20_000 })
  await expect(page.locator('#findings-pane')).toBeFocused()
  await expect(page.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
    'aria-expanded',
    'true',
  )
  // 種類のコード (id_like, high_missing) は出さず, 文で出す
  await expect(page.getByText(/id は全ての値が異なり、ID らしい列です/).first()).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByText(/age は .* が欠損しています/).first()).toBeVisible()
  await expect(page.getByText('id_like')).toHaveCount(0)

  // 注意のある気付きは, 要点のすぐ下 (タブより上) に出る
  const summary = page.getByRole('region', { name: '要点' })
  const findings = page.getByRole('region', { name: '気付き' })
  await expect(findings).toBeVisible()
  const summaryBox = await summary.boundingBox()
  const findingsBox = await findings.boundingBox()
  const tabsBox = await page.getByRole('tablist', { name: '分析' }).boundingBox()
  expect(findingsBox!.y).toBeGreaterThanOrEqual(summaryBox!.y + summaryBox!.height)
  expect(findingsBox!.y + findingsBox!.height).toBeLessThanOrEqual(tabsBox!.y)
  await expect(page.getByText('気付きは、タブの上の「気付き」に出しています。')).toBeVisible()
  // タブの中に一覧が無い間は, 概要のタブに件数を出さない
  await expect(await tab(page, '概要と気付き')).toHaveText('概要と気付き')

  // 気付きの列の名前を押すと, 列の詳細に移る
  await page.getByRole('button', { name: 'age', exact: true }).first().click()
  await expect(await tab(page, /列/)).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByText('中央値')).toBeVisible()
  // 列の一覧, 選んだ列, 登録したデータの要点は, 幅 390 でも画面に収まる
  await expectFitsNarrowHere(page)
  // データの一覧 (種類ごとの件数) も, 幅 390 で画面に収まる
  await page.goto('/')
  await expect(
    page.getByRole('complementary', { name: '登録したデータの要点' }).getByText('全体'),
  ).toBeVisible()
  await expectFitsNarrowHere(page)
})

test('気象庁の形の CSV を読み方を決めて登録し, 後から読み方を変えて作る列を足す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page
    .getByRole('list', { name: 'フォルダの中身' })
    .getByRole('button', { name: /jma\.csv/ })
    .click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  // そのままでは表として読めないので, 案の入った「読み方を決める」が開く
  const first = page.getByRole('dialog', { name: '読み方を決める: jma.csv' })
  await expect(first.getByText(/そのままでは表として読めません/)).toBeVisible({ timeout: 20_000 })
  await first.getByRole('button', { name: 'この読み方で読む' }).click()
  await expectKind(page, '時系列', 'CSV')

  // 「読み方を変える」で今の読み方を開き, 列の名前を変えて作る列を足す
  await openFold(page, /^調整する/)
  await page.getByRole('button', { name: '読み方を変える' }).click()
  const dialog = page.getByRole('dialog', { name: '読み方を決める: jma.csv' })
  await expect(dialog.getByText(/今の読み方です。/)).toBeVisible()
  await dialog.getByRole('textbox', { name: '2 列目（降水量の合計(mm)）の名前' }).fill('rain')
  await dialog.getByRole('button', { name: '作る列を足す' }).click()
  const rule = dialog.getByRole('group', { name: '1 番目の作る列' })
  await rule.getByLabel('作る列の名前').fill('umbrella')
  await rule.getByLabel('元の列').selectOption({ label: 'rain' })
  await rule.getByLabel('比べる値').fill('1')
  await dialog.getByRole('button', { name: 'この読み方で読む' }).click()

  // 読み直したことと, 書き出し直すことが分かる. 分析は新しい読み方でやり直す
  await expect(dialog).toHaveCount(0)
  await expect(page.getByText(/新しい読み方でデータを読み直し、分析をやり直しました/)).toBeVisible()
  await (await tab(page, /^列/)).click()
  await expect(page.getByRole('button', { name: /umbrella/ }).first()).toBeVisible({
    timeout: 20_000,
  })
})

test('読み方を決めた CSV に残った見出しの行の指定を知らせ, 消して読み直す', async ({ page }) => {
  // 手で書いた設定のように, 表に整える設定と header を両方持つデータを登録する
  const created = await page.request.post('/api/sources', {
    data: {
      path: path.join(path.dirname(TABLE), 'jma.csv'),
      name: 'jma-header',
      loader: 'csv',
      options: {
        encoding: 'shift_jis',
        header_row: 2,
        data_start: 4,
        columns: [0, 1],
        names: ['date', 'rain'],
        header: 'infer',
      },
    },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  await page.goto(`/sources/${id}`)
  await openRecipe(page)
  await expect(page.getByText(/見出しの行の指定 \(header: infer\) が残っています。/)).toBeVisible({
    timeout: 20_000,
  })
  await page.getByRole('button', { name: '見出しの行の指定を消す' }).click()
  await expect(page.getByText(/見出しの行の指定を消して、データを読み直しました/)).toBeVisible()
  await expect(page.getByRole('button', { name: '見出しの行の指定を消す' })).toHaveCount(0)
  const listed = (await (await page.request.get('/api/sources')).json()) as {
    id: string
    options: Record<string, unknown>
  }[]
  const options = listed.find((item) => item.id === id)?.options
  expect(options).not.toHaveProperty('header')
  expect(options).toMatchObject({ header_row: 2, encoding: 'shift_jis' })
})

test('注意の気付きが無いデータでは気付きを概要のタブに出し, 幅 390 では要点の数字を 2 列に並べる', async ({
  page,
}) => {
  // 欠損, ID らしい列, 定数の列, 重複した行の無い表
  const clean = path.join(path.dirname(TABLE), 'clean.csv')
  const rows = Array.from(
    { length: 60 },
    (_, i) => `${(i % 7) * 1.5},${'pqr'[i % 3]},${(i * 13) % 11}`,
  )
  writeFileSync(clean, ['x,kind,z', ...rows].join('\n') + '\n')
  const created = await page.request.post('/api/sources', {
    data: { path: clean, name: 'clean' },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto(`/sources/${id}`)
  await openRecipe(page)

  // 気付きは要点の下に出さず, 概要のタブの中に件数付きで出す
  const panel = page.getByRole('tabpanel')
  await expect(panel.getByRole('region', { name: '気付き' })).toBeVisible({ timeout: 20_000 })
  await expect(page.getByRole('region', { name: '気付き' })).toHaveCount(1)
  await expect(page.getByText('気付きは、タブの上の「気付き」に出しています。')).toHaveCount(0)
  await expect(await tab(page, /概要と気付き/)).not.toHaveText('概要と気付き')

  // 要点の数字の枠 (行, 列, 欠損したセル, 重複した行, 気付き) は 2 列の格子に並ぶ
  const tiles = page.getByRole('region', { name: '要点' }).locator('dl > div')
  await expect(tiles).toHaveCount(5)
  const lefts = new Set<number>()
  for (const tile of await tiles.all()) {
    lefts.add(Math.round((await tile.boundingBox())!.x))
  }
  expect(lefts.size).toBe(2)
})

test('列の名前も値も長くても, 幅 390 で概要と列のタブが横にはみ出さない', async ({ page }) => {
  // 区切りの無い長い列の名前と, 長いクラス名 (狭い幅で列が中身より狭くなるかを確かめる)
  const long = path.join(path.dirname(TABLE), 'long_names.csv')
  const name = 'measurement_of_the_customer_satisfaction_survey_score'
  const label = 'class_with_a_very_long_name_that_does_not_break_anywhere'
  const rows = Array.from({ length: 40 }, (_, i) => `${i * 1.5},${label}_${i % 3}`)
  writeFileSync(long, [`${name},target`, ...rows].join('\n') + '\n')
  const created = await page.request.post('/api/sources', {
    data: { path: long, name: 'long_names' },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  const patched = await page.request.patch(`/api/sources/${id}`, { data: { target: 'target' } })
  expect(patched.ok()).toBe(true)
  await page.goto(`/sources/${id}`)
  await openRecipe(page)
  await (await tab(page, '概要と気付き')).click()
  await expect(page.getByRole('region', { name: '目的変数のクラスの割合' })).toBeVisible({
    timeout: 20_000,
  })
  await expectFitsNarrowHere(page)
  await (await tab(page, /列/)).click()
  await expect(page.getByText('中央値')).toBeVisible()
  await expectFitsNarrowHere(page)
})

test('目的変数を選び, 手順を作って書き出す', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: 'people.csv' }).first().click()
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('bought')
  await (await tab(page, '関係')).click()
  await expect(page.getByText(/目的変数 bought \(分類\)/)).toBeVisible({ timeout: 20_000 })

  // 列の型から手順を作ると, 学習の前に直すことの注意が無くなる
  await openRecipe(page)
  await page.getByRole('button', { name: '列の型から手順を作る (下書き)' }).click()
  await expect(page.getByText('学習に使う列')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/数値ではありません/)).toHaveCount(0)

  // 書き出すとデータセットの一覧に並ぶ (決めてほしいことが無いので, 確認のダイアログは出ない)
  await expect(page.getByText(/決めてほしいことが \d+ 件残っています/)).toHaveCount(0)
  await page.getByLabel('データセットの名前').fill('people')
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 20_000 })
  await page.getByRole('link', { name: 'データセット' }).click()
  await expect(page.getByText('people', { exact: true })).toBeVisible()
})

test('単独の起動では, 調整する欄と詳しく見る欄を開いてもページ全体がはみ出してスクロールしない', async ({
  page,
}) => {
  // 他のテストに頼らないように, 別の名前で登録して目的変数を決める
  const created = await page.request.post('/api/sources', {
    data: { path: TABLE, name: 'people-folded' },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  const patched = await page.request.patch(`/api/sources/${id}`, { data: { target: 'bought' } })
  expect(patched.ok()).toBe(true)
  await page.goto(`/sources/${id}`)
  await openRecipe(page)
  // 決めた目的変数と読み方は 1 行にたたみ, 「変える」で欄を開く
  await expect(page.getByText('目的変数 bought', { exact: true })).toBeVisible({ timeout: 20_000 })
  await expect(page.getByRole('combobox', { name: '目的変数' })).toHaveCount(0)
  const change = page.getByRole('button', { name: '変える', exact: true })
  await expect(change).toHaveAttribute('aria-expanded', 'false')
  await change.click()
  await expect(page.getByRole('combobox', { name: '目的変数' })).toBeFocused()
  // 閉じると 1 行に戻り, フォーカスは「変える」に戻る
  const close = page.getByRole('button', { name: '閉じる', exact: true })
  await expect(close).toHaveAttribute('aria-expanded', 'true')
  await close.click()
  await expect(change).toBeFocused()
  await expect(change).toHaveAttribute('aria-expanded', 'false')
  await change.click()
  // 単独でも成り立つよう, 目的の列をここで選ぶ
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('bought')
  await openRecipe(page)
  await page.getByRole('button', { name: '列の型から手順を作る (下書き)' }).click()
  await expect(page.getByText('学習に使う列')).toBeVisible({ timeout: 20_000 })

  // 肯定: 本文 (main) は自分の中で長くスクロールする. この確認は
  // playwright.config のウィンドウ (1600x900) の高さに頼る. 直しは main に効くので全てのタブに効く
  const main = page.locator('main#main')
  await expect
    .poll(() => main.evaluate((el) => el.scrollHeight - el.clientHeight))
    .toBeGreaterThan(0)
  // 見えない欄の名前 (sr-only) が本文の外にはみ出し, ページ全体を伸ばさない
  await expect
    .poll(() =>
      page.evaluate(
        () => document.documentElement.scrollHeight - document.documentElement.clientHeight,
      ),
    )
    .toBeLessThanOrEqual(0)
})

test('無作為の分割でもグループの列を選ぶと, 分割をまたぐ重なりを注意する', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /visits\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'visits.csv', exact: true })).toBeVisible()

  // 無作為の分割に, 同じ会員が複数の行にいる列をグループの列として選ぶ
  await openRecipe(page)
  const split = page.getByRole('combobox', { name: '分割', exact: true })
  await split.selectOption('random')
  const group = page.getByRole('combobox', { name: /グループの列 \(任意/ })
  await expect(group).toHaveValue('')
  await group.selectOption('member_id')
  await expect(page.getByText(/member_id の同じ値が .* 複数の分割にまたがります/)).toBeVisible({
    timeout: 20_000,
  })

  // 空を選ぶと列の指定が消え, 気付きも消える
  const cleared = page.waitForResponse(
    (response) =>
      response.url().includes('/preview') &&
      !(response.request().postData() ?? '').includes('"column"'),
  )
  await group.selectOption('')
  await cleared
  await expect(page.getByText('学習に使う列')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/複数の分割にまたがります/)).toHaveCount(0)

  // 分けないにすると欄が隠れ, 列の指定も消える
  await group.selectOption('member_id')
  await expect(page.getByText(/複数の分割にまたがります/)).toBeVisible({ timeout: 20_000 })
  await split.selectOption('none')
  await expect(page.getByRole('combobox', { name: /グループの列/ })).toHaveCount(0)
  await split.selectOption('random')
  await expect(page.getByRole('combobox', { name: /グループの列 \(任意/ })).toHaveValue('')

  // group の分割では同じ欄が分割に使う列になる
  await split.selectOption('group')
  await expect(page.getByRole('combobox', { name: 'グループの列', exact: true })).toBeVisible()
})

test('グループと時刻の組とグループの層化で分け, 使えないタスクと目的の値ではエラーを出す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /orders\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'orders.csv', exact: true })).toBeVisible()
  // 日付の列を時刻にして時系列として読む
  await page
    .getByRole('combobox', { name: '読み方' })
    .selectOption({ label: '時系列 (時刻: date)' })
  await openRecipe(page)
  const split = page.getByRole('combobox', { name: '分割', exact: true })
  await expect(split).toBeVisible({ timeout: 20_000 })

  // グループと時刻の組: グループの列は要る欄 (任意でない). 選ぶと後から現れた客を検証用に分ける
  await split.selectOption('group_time')
  const group = page.getByRole('combobox', { name: 'グループの列', exact: true })
  await expect(group).toBeVisible()
  // 列を選んだ後のプレビューの応答を待ってから確かめる (前の分割の気付きが消えるのと競らないように)
  // (要求の本文を JSON として読み, 分割の方法とグループの列そのもので比べる)
  const grouped = page.waitForResponse((response) => {
    if (!response.url().includes('/preview')) return false
    let body: { recipe?: { split?: { method?: string; column?: string } } } | null = null
    try {
      body = response.request().postDataJSON() as typeof body
    } catch {
      return false
    }
    const split = body?.recipe?.split
    return split?.method === 'group_time' && split.column === 'customer'
  })
  await group.selectOption('customer')
  await grouped
  await expect(page.getByText(/分割: train \d+ 行、valid \d+ 行/)).toBeVisible({ timeout: 20_000 })
  // 時刻の順に分けるので, 時刻の順を勧めない
  await expect(page.getByText('時系列の分割が時刻の順ではありません')).toHaveCount(0, {
    timeout: 20_000,
  })

  // グループの層化: 目的変数が無ければ ML-EDA のエラーが出る
  await split.selectOption('stratified_group')
  await expect(page.getByText(/目的変数が必要です/)).toBeVisible({ timeout: 20_000 })

  // 分類なら分けられる
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('returned')
  await page.getByRole('combobox', { name: 'タスク' }).selectOption('classification')
  await expect(page.getByText(/分割: train \d+ 行、valid \d+ 行/)).toBeVisible({ timeout: 20_000 })

  // 回帰にすると, 選択肢は選べなくなり, 残った指定にはエラーを出す
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('amount')
  await page.getByRole('combobox', { name: 'タスク' }).selectOption('regression')
  // 欄の下のエラーは分割の欄から結ばれ, 欄は正しくない値になる
  const splitError = page.locator('#split-error-group')
  await expect(splitError).toHaveText(/回帰と時系列の予測では使えません/)
  await expect(split).toHaveAttribute('aria-invalid', 'true')
  await expect(split).toHaveAccessibleDescription(/回帰と時系列の予測では使えません/)
  await expect(page.getByText(/stratified_group/).first()).toBeVisible({ timeout: 20_000 })
  // 欄とエラーメッセージは左のカードの中に収まる (長い選択肢でもはみ出さない)
  const card = page.getByRole('region', { name: '目的と分割' })
  const cardBox = (await card.boundingBox())!
  for (const target of [split, page.getByRole('combobox', { name: 'グループの列', exact: true })]) {
    const box = (await target.boundingBox())!
    expect(box.x + box.width).toBeLessThanOrEqual(cardBox.x + cardBox.width)
  }
  const alertBox = (await splitError.boundingBox())!
  expect(alertBox.x + alertBox.width).toBeLessThanOrEqual(cardBox.x + cardBox.width)
  await split.selectOption('group')
  await expect(split.locator('option[value="stratified_group"]')).toBeDisabled()

  // タスクを決めないと選べるが, 目的の値がほぼ全て違えば ML-EDA のエラーが出る
  await page.getByRole('combobox', { name: 'タスク' }).selectOption('none')
  await expect(split.locator('option[value="stratified_group"]')).toBeEnabled()
  await split.selectOption('stratified_group')
  await expect(page.getByText(/値がほぼ全て違う/)).toBeVisible({ timeout: 20_000 })
})

test('正解の無い行を unlabeled の分割に残し, 保存して読み直す', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /sensors\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'sensors.csv', exact: true })).toBeVisible()

  // 目的の列が無ければ欄を出さない
  await openRecipe(page)
  const unlabeled = page.getByRole('combobox', { name: '正解の無い行' })
  await expect(page.getByRole('combobox', { name: 'タスク' })).toBeVisible({ timeout: 20_000 })
  await expect(unlabeled).toHaveCount(0)

  // 目的の列を選ぶと, 欠けた行の数と使いどころを添えて出る (既定は落とす)
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('status')
  await expect(unlabeled).toHaveValue('drop')
  await expect(unlabeled).toBeEnabled()
  await expect(page.getByText(/目的変数の無い行: 40 行/)).toBeVisible()
  await expect(page.getByText(/分割: train 48 行、valid 12 行$/)).toBeVisible({
    timeout: 20_000,
  })

  // 残すと, 正解の付いた分割は同じまま unlabeled の分割が足される
  await unlabeled.selectOption('keep')
  await expect(page.getByText(/unlabeled \(正解なし\) 40 行/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/train 48 行、valid 12 行/)).toBeVisible()
  // レシピの YAML は閉じた「YAML を見る」の中にある
  await page.getByText('YAML を見る', { exact: true }).click()
  await expect(page.getByText(/unlabeled: keep/)).toBeVisible()

  // 保存して読み込み直しても残すのまま
  // (保存すると編集中のレシピを消すので, 読み直した値は保存したレシピのもの)
  await page.getByRole('button', { name: 'レシピを保存' }).click()
  await expect(page.getByText('保存しました')).toBeVisible()
  await page.reload()
  await openRecipe(page)
  await expect(unlabeled).toHaveValue('keep', { timeout: 20_000 })
  await expect(page.getByText(/保存していない変更があります/)).toHaveCount(0)

  // 要点の目的変数の欄で目的の列を外して戻しても, 残すには戻らない
  // (外したときに編集中のレシピから消し, 保存するまで編集中の目印が出る)
  const target = page.getByRole('combobox', { name: '目的変数' })
  await (await tab(page, '概要と気付き')).click()
  await page.getByRole('button', { name: '変える', exact: true }).click()
  await target.selectOption('')
  await expect(target).toHaveValue('')
  await target.selectOption('status')
  await expect(target).toHaveValue('status')
  await openRecipe(page)
  await expect(unlabeled).toHaveValue('drop', { timeout: 20_000 })
  await expect(page.getByText(/unlabeled: keep/)).toHaveCount(0)
  await expect(page.getByText(/保存していない変更があります/)).toBeVisible()
  await expect(page.getByText(/unlabeled \(正解なし\)/)).toHaveCount(0, { timeout: 20_000 })

  // 目的の列を外すと「正解の無い行」の欄が消える. 戻して, 落とすのまま保存すると項目ごと消える
  await target.selectOption('')
  await expect(unlabeled).toHaveCount(0)
  await target.selectOption('status')
  await expect(unlabeled).toHaveValue('drop')
  await page.getByRole('button', { name: 'レシピを保存' }).click()
  await expect(page.getByText('保存しました')).toBeVisible()
  await page.reload()
  await openRecipe(page)
  await expect(unlabeled).toHaveValue('drop', { timeout: 20_000 })
  await expect(page.getByText(/unlabeled:/)).toHaveCount(0)
})

test('目的変数の欠損が無いデータでは, 正解の無い行を残す欄を選べない', async ({ page }) => {
  // 他のテストに頼らないように, 別の名前で登録して目的の列を決める
  const created = await page.request.post('/api/sources', {
    data: { path: TABLE, name: 'people-labeled' },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  const patched = await page.request.patch(`/api/sources/${id}`, { data: { target: 'bought' } })
  expect(patched.ok()).toBe(true)
  await page.goto(`/sources/${id}?tab=recipe`)
  await openRecipe(page)
  await expect(page.getByRole('combobox', { name: '正解の無い行' })).toBeDisabled({
    timeout: 20_000,
  })
})

test('分類の目的変数を選ぶと, 概要の気付きより先にクラスの割合が出る', async ({ page }) => {
  const created = await page.request.post('/api/sources', {
    data: { path: TABLE, name: 'people-classes' },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  const patched = await page.request.patch(`/api/sources/${id}`, { data: { target: 'bought' } })
  expect(patched.ok()).toBe(true)
  await page.goto(`/sources/${id}`)
  await openRecipe(page)
  await (await tab(page, '概要と気付き')).click()
  const card = page.getByRole('region', { name: '目的変数のクラスの割合' })
  await expect(card).toBeVisible({ timeout: 20_000 })
  await expect(card.getByRole('listitem')).toHaveCount(2)
  await expect(card).toContainText('yes')
  await expect(card).toContainText('no')
  await expect(card).toContainText('目的変数 bought の空でない')
  // 概要のタブの頭に出る (注意のある気付きは要点のすぐ下に移るので, タブの中は短い案内だけ)
  const panel = page.getByRole('tabpanel')
  const top = async (locator: typeof card) => (await locator.boundingBox())?.y ?? 0
  await expect(panel.getByRole('region', { name: '気付き' })).toHaveCount(0)
  expect(await top(card)).toBeLessThan(
    await top(panel.getByText('気付きは、タブの上の「気付き」に出しています。')),
  )
  // クラスの割合の行は, 幅 390 でも画面に収まる
  await expectFitsNarrowHere(page)
})

test('問題から始め, 分からない列を使うと選んで反映する', async ({ page }) => {
  // 問題の設定のディレクトリを選ぶと, 決めた状態で始まる
  await page.goto('/')
  await openProblemDialog(page)
  await page
    .getByLabel('フォルダのパス')
    .fill(path.resolve(import.meta.dirname, '.work', 'problem'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '総菜を作る量', exact: true })).toBeVisible()
  await openRecipe(page)
  const card = page.getByText(/^問題: 総菜を作る量/)
  await expect(card).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()

  // 客数を落とす手順を消すと, どう扱うかを選ぶまで反映できない
  await page.getByRole('button', { name: '手順 1 を消す' }).click()
  await expect(page.getByText(/customers は予測の時点で分からない列/)).toBeVisible()
  const write = page.getByRole('button', { name: '問題の設定に反映する' })
  await expect(write).toBeDisabled()
  await page.getByRole('button', { name: 'レシピで削除する' }).click()
  await write.click()
  await expect(page.getByText(/反映しました/)).toBeVisible()
  await expect(page.getByText('customers をレシピで削除した')).toBeVisible()
})

test('保存した問題を一覧から開き, 学習のプロジェクトへ書き出して一覧で確かめる', async ({
  page,
}) => {
  // ブラウザの確認は既定で受け入れる (学習のプロジェクトへの書き出しの確認は画面のダイアログで答える)
  page.on('dialog', (dialog) => void dialog.accept())
  const exported = () =>
    page.waitForResponse(
      (response) =>
        response.url().endsWith('/export_project') && response.request().method() === 'POST',
    )

  // ML-Pathfinder の保存場所の問題の設定を一覧から選んで始める
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /総菜の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '総菜の問題', exact: true })).toBeVisible()

  // 記録した書き出し先へ書き出すと, モデルを組むときの数が出る
  await openRecipe(page)
  const button = page.getByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await expect(button).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('書き出し先: data/dataset', { exact: true })).toBeVisible()
  // 店と品の文字の列が学習に使う列に残る間は書き出せず, その場の道で学習できる形にして保存する
  await expect(button).toBeDisabled({ timeout: 20_000 })
  await expect(
    page.getByText(/数値でない列 \(store、item\) が残っているので書き出せません/),
  ).toBeVisible()
  await page.getByRole('button', { name: '学習できる形にする手順を作る' }).click()
  await expect(page.getByText('保存しました')).toBeVisible({ timeout: 20_000 })
  await expect(button).toBeEnabled({ timeout: 20_000 })
  const first = exported()
  await exportToProject(page)
  expect((await first).ok()).toBe(true)
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByText('今書き出したものがあります', { exact: false })).toBeVisible()

  // 2 回目は上書きしてよいかを 1 回のダイアログで確かめる (やめると送らない)
  const requests: string[] = []
  page.on('request', (request) => {
    if (request.url().endsWith('/export_project')) requests.push(request.url())
  })
  await button.click()
  const confirm = page.getByRole('dialog', { name: '学習のプロジェクトへ書き出す' })
  await expect(confirm.getByText('前に書き出したデータセットを上書きします')).toBeVisible()
  await confirm.getByRole('button', { name: 'やめる' }).click()
  await expect(confirm).toHaveCount(0)
  expect(requests).toHaveLength(0)
  const second = exported()
  await button.click()
  await confirm.getByRole('button', { name: '上書きして書き出す' }).click()
  expect((await second).ok()).toBe(true)

  // データセットの一覧にプロジェクトのものとして並び, モデルに要るものが出る
  await page.getByRole('link', { name: 'データセット' }).click()
  const card = page.locator('section').filter({ hasText: 'データ 総菜の問題 から' })
  await expect(card.getByText('学習のプロジェクト', { exact: true }).first()).toBeVisible()
  await expect(card.getByText(/\[バッチ, \d+\] float32/)).toBeVisible()
  await expect(card.getByText(/1 \(予測する列の数。列ごとに値を 1 つ出す\)/)).toBeVisible()
})

test('同じ問題からもう一度始めると, 一覧で新しい登録が上に来て古い方に印が付く', async ({
  page,
}) => {
  // 1 回目は API で「総菜の問題」から始め, 学習のプロジェクトへ書き出す (画面の手順は前のテスト
  // で確かめているので省く. 店と品の文字の列は落として書き出せる形にする)
  const problem = path.resolve(import.meta.dirname, '.work', 'pathfinder', 'problems', 'sozai')
  const started = await page.request.post('/api/problems/start', { data: { path: problem } })
  expect(started.status()).toBe(201)
  const firstId = ((await started.json()) as { source: { id: string } }).source.id
  const recipe = (await (await page.request.get(`/api/sources/${firstId}/recipe`)).json()) as {
    steps: unknown[]
  }
  recipe.steps = [...recipe.steps, { op: 'drop_columns', columns: ['store', 'item'] }]
  const exported = await page.request.post(`/api/sources/${firstId}/export_project`, {
    data: { recipe, overwrite: true, undecided: [] },
  })
  expect(exported.ok(), await exported.text()).toBe(true)

  // 2 回目は画面の「この問題から始める」で始める
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /総菜の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '総菜の問題', exact: true })).toBeVisible()
  const secondId = new URL(page.url()).pathname.split('/').at(-1) ?? ''
  expect(secondId).not.toBe(firstId)

  // 一覧では新しい登録が上に来て, 古い登録には書き出し済みと「前に始めた登録」が付く
  await page.goto('/')
  const list = page.getByRole('region', { name: '登録したデータ' })
  const rowOf = (id: string) =>
    list.getByRole('listitem').filter({ has: page.locator(`a[href$="/sources/${id}"]`) })
  const sozai = list
    .getByRole('listitem')
    .filter({ has: page.getByRole('link', { name: '総菜の問題', exact: true }) })
  await expect(sozai.first().locator(`a[href$="/sources/${secondId}"]`)).toBeVisible()
  await expect(rowOf(secondId).getByText('前に始めた登録')).toHaveCount(0)
  await expect(rowOf(secondId).getByText('書き出し済み')).toHaveCount(0)
  await expect(rowOf(secondId).getByText(/^登録 \d/)).toBeVisible()
  await expect(rowOf(firstId).getByText('前に始めた登録')).toBeVisible()
  await expect(rowOf(firstId).getByText('書き出し済み')).toBeVisible()
})

test('多視点の撮影を登録し, カメラの配置と各枚の深度を見る', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page
    .getByLabel('フォルダのパス')
    .fill(path.resolve(import.meta.dirname, '.work', 'captures'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('capture')
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expectKind(page, '多視点の撮影', '多視点の撮影のフォルダ')

  // 中身を見る: 一周 6 枚なので隙間は 60 度
  await (await tab(page, '中身を見る')).click()
  await page.getByRole('list', { name: '撮影' }).getByRole('button').first().click()
  await expect(page.getByRole('img', { name: /カメラ 6 台の配置.*隙間 60 度/ })).toBeVisible()
  await page.getByRole('radio', { name: '深度' }).check()
  await expect(page.getByRole('img', { name: '0 枚目の深度' })).toBeVisible()
  // 撮影の一覧と 1 枚ずつの表示は, 幅 390 でも画面に収まる
  await expectFitsNarrowHere(page)

  // データの画面では前処理と書き出しをせず, 点群と組にする書き出しへ案内する
  await openRecipe(page)
  await expect(page.getByText(/ここでは前処理と書き出しをしません/)).toBeVisible()
  await page.getByRole('link', { name: 'ファイルの組を書き出す' }).click()
  // 行き先の「ファイルの組を書き出す」の画面には, たたむ欄が無い. tab() を使うと, 移る前の
  // 画面の「詳しく見る」を開こうとして, 移った後に見失う. そのため, 見出しを待ってからタブを探す
  await expect(
    page.getByRole('heading', { level: 1, name: 'ファイルの組を書き出す' }),
  ).toBeVisible()
  await expect(page.getByRole('tab', { name: '撮影と点群' })).toHaveAttribute(
    'aria-selected',
    'true',
  )
})

test('フォルダに分けた画像の組は, 組として読み直すと, 相手を並べて見て, 一緒に書き出せる', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page
    .getByLabel('フォルダのパス')
    .fill(path.resolve(import.meta.dirname, '.work', 'restore'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()

  // 初めはフォルダの名前をクラスとして読み, そのことを伝えて, 組かクラスかを聞く
  await expect(
    page.getByText(/フォルダの名前「.+」「.+」を、画像のクラスとして読みました/),
  ).toBeVisible({
    timeout: 20_000,
  })
  await page.getByRole('button', { name: '組として読み直す' }).click()
  await expect(page.getByText(/^組の相手/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByRole('button', { name: '組として読み直す' })).toHaveCount(0)

  // 見本には, 1 件ごとに粗くした絵と元の絵が並ぶ
  await (await tab(page, '中身を見る')).click()
  const partner = page.getByAltText('clean: clean/000.png')
  await expect(partner).toBeVisible()
  // 絵は枠が出た後に届くので, 読み終わって幅が決まるまで待つ
  await expect
    .poll(() => partner.evaluate((image: HTMLImageElement) => image.naturalWidth))
    .toBeGreaterThan(0)
  await expectFitsNarrowHere(page)

  // 手順も目的変数も足さずに, 2 つの画像を同じ形で書き出す
  await page.getByLabel('データセットの名前').fill('restore-pairs')
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(page.getByText(/^書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('入力 clean の形')).toBeVisible()
  await expect(page.getByText('[バッチ, 3, 24, 24]')).toHaveCount(2)
})

test('深度の画像の組では, 測れなかった所の印と単位, 埋め方と縮め方を, 書き出す入力データの欄で変えられる', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.resolve(import.meta.dirname, '.work', 'rooms'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  // 撮影 1 回をまとめて読むのではなく, 写真 1 枚を 1 件として読む
  await page.getByLabel('読み込み', { exact: true }).selectOption('image_folder')
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByText(/^組の相手/)).toBeVisible({ timeout: 20_000 })

  // 分析が決めた印の数と, メートルにする倍率が, 欄に入っている
  await openRecipe(page)
  const missing = page.getByRole('textbox', { name: 'depth の測れなかった所の印' })
  await expect(missing).toHaveValue('65535')
  const scale = page.getByRole('textbox', { name: 'depth の掛ける数' })
  await expect(scale).toHaveValue('0.001')
  await scale.fill('0.0005')

  // 測れなかった所を埋め, 写真と同じ大きさに, 測れた画素の平均で縮める. 写真の側では平均を選べない
  const items = page.getByRole('region', { name: '1 件ごとの前処理', exact: true })
  await items.getByRole('combobox', { name: '追加する 1 件ごとの前処理' }).selectOption('resize')
  await items.getByRole('button', { name: '足す', exact: true }).click()
  await items.getByLabel('幅', { exact: true }).fill('8')
  await items.getByLabel('高さ', { exact: true }).fill('8')
  const photo = items.getByRole('combobox', { name: '元の数の縮め方' })
  await expect(photo.getByRole('option', { name: '測れた画素だけを平均する' })).toBeDisabled()
  await page.getByRole('combobox', { name: 'depth の測れなかった所の扱い' }).selectOption('near')
  await page.getByRole('combobox', { name: 'depth の元の数の縮め方' }).selectOption('mean')
  await expectFitsNarrowHere(page)

  // 使えない値では, どの手順の何を直すかを伝えて書き出さない
  await missing.fill('なし')
  await page.getByLabel('データセットの名前').fill('rooms-depth')
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(
    page.getByText('「元の数のまま使う」の「測れなかった所の印」は、数 (65535 など)').first(),
  ).toBeVisible({ timeout: 20_000 })
  await missing.fill('')
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(page.getByText(/^書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('入力 depth の形')).toBeVisible()
  const recipe = readFileSync(
    path.resolve(import.meta.dirname, '.work', 'home', 'datasets', 'rooms-depth', 'recipe.yaml'),
    'utf-8',
  )
  expect(recipe).toContain('scale: 0.0005')
  expect(recipe).not.toContain('missing')
  expect(recipe).toContain('fill: near')
  expect(recipe.match(/method: mean/g)).toHaveLength(1)
})

test('音声を登録し, 種類の名前と, 1 件ずつの再生と波形を見る', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.resolve(import.meta.dirname, '.work', 'sounds'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('audio_folder')
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expectKind(page, '音声', '音声のフォルダ')

  // 中身を見る: 長い録音は先頭の 30 秒だけを再生と波形にする
  await (await tab(page, '中身を見る')).click()
  const list = page.getByRole('list', { name: '音声' })
  await list.getByRole('button', { name: /high\.wav/ }).click()
  await expect(page.getByRole('img', { name: /番目の音声の波形/ })).toBeVisible()
  await expect(page.getByText(/再生と波形は先頭の 30\.0 秒だけ/)).toBeVisible()
  // 音声の一覧と波形は, 幅 390 でも画面に収まる
  await expectFitsNarrowHere(page)
  const player = page.locator('audio')
  const source = await player.getAttribute('src')
  const played = await page.request.get(source!)
  expect(played.headers()['content-type']).toBe('audio/wav')
  // 8000 Hz, 1 チャンネル, 16 bit の 30 秒と, WAVE の頭の 44 バイト
  expect((await played.body()).length).toBe(8000 * 2 * 30 + 44)
})

test('音声で 1 件ごとの前処理を分析から作り, 数件で試して前と後の再生と波形を見る', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.resolve(import.meta.dirname, '.work', 'sounds'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expectKind(page, '音声', '音声のフォルダ')

  // 分析 (8000 Hz, 1 チャンネル, 長さの中央値 18 秒) から, 周波数, チャンネル, 長さの順の手順を作る
  await openRecipe(page)
  await page.getByRole('button', { name: '学習用の配列にする手順を作る' }).click()
  const steps = page.getByRole('region', { name: '1 件ごとの前処理', exact: true })
  await expect(steps.getByRole('heading', { level: 2 })).toHaveText('1 件ごとの前処理 (3)')
  // 手順は日本語の名前で出し, 関数名は title に置く
  const names = steps.locator('ol > li button > span[title]')
  await expect(names).toHaveText(['リサンプリング', 'チャンネル数の統一', '長さの統一'])
  await expect(names.first()).toHaveAttribute('title', /^resample: /)
  await expect(steps.getByLabel('標本化の周波数', { exact: true })).toHaveValue('8000')
  await expect(steps.getByLabel('チャンネルの数', { exact: true })).toHaveValue('1')
  await expect(steps.getByLabel('長さの秒数', { exact: true })).toHaveValue('18')

  // 数件で試すと, 選んだ 1 件の前と後の再生と波形が出る
  const preview = page.getByRole('region', { name: '1 件ごとの前処理の前と後' })
  await preview.getByRole('button', { name: '数件で試す' }).click()
  await expect(preview.getByText(/学習用の .+ 件で当てはめた/)).toBeVisible({ timeout: 20_000 })
  const sounds: Record<string, Buffer> = {}
  for (const side of ['前', '後']) {
    await expect(
      preview.getByRole('img', { name: new RegExp(`の手順の${side}の波形`) }),
    ).toBeVisible()
    const src = await preview.getByLabel(new RegExp(`の手順の${side}の再生`)).getAttribute('src')
    expect(src).toMatch(/^data:audio\/wav;base64,/)
    const sound = Buffer.from(src!.split(',')[1]!, 'base64')
    expect(sound.subarray(0, 4).toString('ascii')).toBe('RIFF')
    sounds[side] = sound
  }
  // 後は 18 秒にそろえた形で, 再生は先頭の 5 秒 (8000 Hz, 1 チャンネル, 16 bit と頭の 44 バイト)
  await expect(preview.getByText('後 (形 (1, 144000))')).toBeVisible()
  expect(sounds['後']!.length).toBe(8000 * 2 * 5 + 44)
  await expect(preview.getByText(/長さ 18\.0 秒 \(再生と波形は先頭の 5\.00 秒だけ\)/)).toBeVisible()
})

test('外を指すリンクの件は理由を出して読まず, 読み込みの設定 follow_links で読む', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.resolve(import.meta.dirname, '.work', 'linked'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expectKind(page, '音声', '音声のフォルダ')

  // 既定では一覧に理由が出て, 1 件の中身も理由付きで読まない
  await (await tab(page, '中身を見る')).click()
  const list = page.getByRole('list', { name: '音声' })
  const outside = list.getByRole('button', { name: /outside\.wav/ })
  await expect(outside).toContainText('外を指すリンク')
  await outside.click()
  await expect(page.getByRole('alert')).toContainText('外を指すリンクの先も読む')

  // follow_links を true にして読み直すと, 一覧も中身も読む
  await openFold(page, /^調整する/)
  await page.getByRole('button', { name: '読み込みの設定', exact: true }).click()
  await page.getByLabel('外を指すリンクの先も読む').selectOption('true')
  // 読み込みの設定は, 幅 390 では見出しを欄の上に置き, 画面に収まる
  await expectFitsNarrowHere(page)
  await page.getByRole('button', { name: '読み込み直す' }).click()
  await (await tab(page, '中身を見る')).click()
  await expect(outside).toContainText('8,000 Hz', { timeout: 20_000 })
  await outside.click()
  await expect(page.getByRole('img', { name: /番目の音声の波形/ })).toBeVisible()
})

test('1 件ごとの前処理の引数が上限を超えると, 理由を出して試すと書き出すを止める', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.resolve(import.meta.dirname, '.work', 'sounds'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expectKind(page, '音声', '音声のフォルダ')

  // 周波数を上限 (192000 Hz) より大きくすると, 理由が出て試すと書き出すを押せない
  await openRecipe(page)
  await page.getByRole('button', { name: '学習用の配列にする手順を作る' }).click()
  const steps = page.getByRole('region', { name: '1 件ごとの前処理', exact: true })
  const rate = steps.getByLabel('標本化の周波数', { exact: true })
  await rate.fill('200000')
  await rate.blur()
  const reason =
    '1 件ごとの前処理の手順 1 (リサンプリング) の標本化の周波数は 192000 以下にしてください。'
  await expect(steps.getByText(reason)).toBeVisible()
  const trial = page.getByRole('button', { name: '数件で試す' })
  const exporter = page.getByRole('button', { name: '学習用に書き出す' })
  await expect(trial).toBeDisabled()
  await expect(exporter).toBeDisabled()
  await expect(exporter).toHaveAccessibleDescription(reason)

  // 上限ちょうどに戻すと, 理由が消えて押せる
  await rate.fill('192000')
  await rate.blur()
  await expect(steps.getByText(reason)).toHaveCount(0)
  await expect(trial).toBeEnabled()
  await expect(exporter).toBeEnabled()
})

// e2e/serve.sh が ML-EDA の合成の見本で作ったファイルの組
const PAIRS = path.resolve(import.meta.dirname, '.work', 'pairs')
const SHAPES = path.resolve(import.meta.dirname, '.work', 'shapes')

test('正解の無い件は既定で除き, unlabeled の分割に書くこともできる', async ({ page }) => {
  await page.goto('/datasets')
  await page.getByRole('link', { name: 'ファイルの組を書き出す' }).click()
  const form = page.locator('#pairs-panel > div:not([hidden])')
  const partial = path.join(path.dirname(TABLE), 'partial')
  await form.getByLabel('画像のフォルダ', { exact: true }).fill(path.join(partial, 'images'))
  await form.getByLabel('領域のフォルダ', { exact: true }).fill(path.join(partial, 'masks'))
  await form.getByLabel('同じ名前があれば上書きする').check()
  const button = page.getByRole('button', { name: 'ファイルの組を書き出す' })

  // 既定は除く. 何が正解の無い件で, どうなるかを添える
  const unlabeled = form.getByRole('combobox', { name: '正解の無い件' })
  await expect(unlabeled).toHaveValue('drop')
  await expect(unlabeled).toHaveAccessibleDescription(/領域の無い画像です。書き出さず/)
  await form.getByLabel('データセットの名前').fill('partial_drop')
  await button.click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/lonely/)).toBeVisible()
  await expect(page.getByText(/unlabeled \(正解なし\)/)).toHaveCount(0)

  // unlabeled の分割に書くと, 分割に「正解なし」が足される
  await unlabeled.selectOption('keep')
  await expect(unlabeled).toHaveAccessibleDescription(/unlabeled という名前の分割に書きます/)
  await form.getByLabel('データセットの名前').fill('partial_keep')
  await button.click()
  await expect(page.getByText(/unlabeled \(正解なし\) 1 件/)).toBeVisible({ timeout: 20_000 })
  // 学習のスクリプトでの使い方に, 正解の無い件の分割の読み方が足される
  await expect(page.getByText(/unlabeled = dataset\.split\("unlabeled"\)/)).toBeVisible()
  // 書き出しの画面は, 幅 390 でも欄が画面に収まる
  await expectFitsNarrow(page)
})

test('画像と領域の組をバージョン 2 で書き出し, 注意と使い方を見て一覧で確かめる', async ({
  page,
}) => {
  await page.goto('/datasets')
  await page.getByRole('link', { name: 'ファイルの組を書き出す' }).click()
  await expect(await tab(page, '画像と領域')).toHaveAttribute('aria-selected', 'true')
  // 2 つの組の欄のうち, 見えている方
  const form = page.locator('#pairs-panel > div:not([hidden])')

  // 画像のディレクトリは「選ぶ」でたどり, 領域のディレクトリは書く
  await page.getByRole('button', { name: '画像のフォルダを選ぶ' }).click()
  const dialog = page.getByRole('dialog', { name: '画像のフォルダ' })
  await expect(dialog.getByRole('button', { name: 'このフォルダを選ぶ' })).toBeVisible()
  await dialog.getByRole('button', { name: 'ホーム' }).click()
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await form.getByLabel('画像のフォルダ', { exact: true }).fill(PAIRS)
  await page.getByRole('button', { name: '画像のフォルダを選ぶ' }).click()
  await dialog.getByRole('button', { name: 'images', exact: true }).click()
  await dialog.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await expect(form.getByLabel('画像のフォルダ', { exact: true })).toHaveValue(
    path.join(PAIRS, 'images'),
  )
  await form.getByLabel('領域のフォルダ', { exact: true }).fill(path.join(PAIRS, 'masks'))
  await form.getByLabel('値の名前 (任意)').fill('0: background\n1: circle\n2: square')

  // 出どころを今ある処理にすると, その処理を超えられないと添える
  await page.getByRole('combobox', { name: '種類' }).selectOption('process')
  await form.getByLabel('作った処理の名前').fill('threshold')
  await form.getByLabel('設定 (YAML)').fill('level: 0.5')
  await expect(page.getByText(/処理 threshold を超えられません/)).toBeVisible()

  // 形の誤った設定は書き出す前に止める
  const button = page.getByRole('button', { name: 'ファイルの組を書き出す' })
  await form.getByLabel('設定 (YAML)').fill('- a')
  await expect(button).toBeDisabled()
  await form.getByLabel('設定 (YAML)').fill('level: 0.5')
  await form.getByLabel('データセットの名前').fill('shapes')
  // CI の再試行でも書けるように置き換えの目印を付ける
  await form.getByLabel('同じ名前があれば上書きする').check()
  await button.click()

  // 組にならなかった領域の注意と, load_items の使い方
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/orphan/)).toBeVisible()
  await expect(page.getByText(/dataset = load_items\(/)).toBeVisible()
  // モデルに要るもの (入力の形と型, 背景を含む領域のクラスの数)
  const status = page.getByRole('status')
  await expect(status.getByText(/^\[バッチ, 3, \d+, \d+\] float32$/)).toBeVisible()
  await expect(
    status.getByText('出す値: 3 (背景を含む領域のクラスの数: background、circle、square)'),
  ).toBeVisible()

  // 一覧にバージョン 2 として並ぶ
  await page.getByRole('link', { name: 'データセットの一覧へ' }).click()
  const card = page.locator('section', { has: page.getByText('shapes', { exact: true }) })
  await expect(card.getByText('バージョン 2 · ファイルの組')).toBeVisible()
  await expect(card.getByText(/予測する · 領域 \(mask\)/)).toBeVisible()
  await expect(card.getByText(/今ある処理の出力 \(process\)/)).toBeVisible()
  await expect(card.getByText(/全て 8 件/)).toBeVisible()
  await expect(
    card.getByText('出す値: 3 (背景を含む領域のクラスの数: background、circle、square)'),
  ).toBeVisible()
})

// e2e/serve.sh が大きさの混ざった画像と領域を作った場所
const MIXED = path.resolve(import.meta.dirname, '.work', 'mixed')

test('大きさの混ざった画像を 1 件ごとの前処理でそろえてバージョン 3 で書き出し, 一覧で手順を見る', async ({
  page,
}) => {
  await page.goto('/datasets/export')
  const form = page.locator('#pairs-panel > div:not([hidden])')
  await form.getByLabel('画像のフォルダ', { exact: true }).fill(path.join(MIXED, 'images'))
  await form.getByLabel('領域のフォルダ', { exact: true }).fill(path.join(MIXED, 'masks'))
  await form.getByLabel('データセットの名前').fill('resized')
  await form.getByLabel('同じ名前があれば上書きする').check()

  // 画像に選べる手順は resize, grayscale, rgb だけ (日本語の名前で出る) で, 領域の欄は無い
  const adding = form.getByLabel('画像に追加する 1 件ごとの前処理')
  await expect(adding.locator('option')).toHaveText([
    '足す手順を選ぶ…',
    /^画像のリサイズ — /,
    /^グレースケール化 — /,
    /^RGB への変換 — /,
  ])
  await expect(form.getByLabel('領域に追加する 1 件ごとの前処理')).toHaveCount(0)

  // resize を足すと, 大きさを入れるまで書き出せない
  await adding.selectOption('resize')
  await form.getByRole('button', { name: '画像に手順を足す' }).click()
  const button = page.getByRole('button', { name: 'ファイルの組を書き出す' })
  await expect(button).toBeDisabled()
  await expect(form.getByText('画像の手順 1 (画像のリサイズ) の幅を入れてください')).toBeVisible()
  await form.getByLabel('画像の手順 1 の幅').fill('20')
  await form.getByLabel('画像の手順 1 の高さ').fill('16')
  // 1 件ごとの前処理の引数の欄と書き出しの欄は, 幅 390 では見出しを欄の上に置き, 画面に収まる
  await expectFitsNarrowHere(page)
  await button.click()

  // バージョン 3 で書き出し, 領域には同じ大きさの resize_mask がかかる
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('バージョン: 3')).toBeVisible()
  await expect(page.getByText('image: 画像のリサイズ (幅 20, 高さ 16)')).toBeVisible()
  await expect(page.getByText('mask: マスクのリサイズ (幅 20, 高さ 16)')).toBeVisible()
  await expect(page.getByText(/transform_entry\(dataset, 項目の名前, 中身\)/)).toBeVisible()

  // 一覧にバージョン 3 として並び, 項目ごとの手順が出る
  await page.getByRole('link', { name: 'データセットの一覧へ' }).click()
  const card = page.locator('section', { has: page.getByText('resized', { exact: true }) })
  await expect(card.getByText('バージョン 3 · ファイルの組')).toBeVisible()
  await expect(card.getByText('画像のリサイズ (幅 20, 高さ 16)', { exact: true })).toBeVisible()
  await expect(card.getByText('マスクのリサイズ (幅 20, 高さ 16)', { exact: true })).toBeVisible()
  await expect(card.getByText(/全て 6 件/)).toBeVisible()
  // モデルの入力は手順の後の大きさ (チャンネル, 高さ, 幅)
  await expect(card.getByText('[バッチ, 3, 16, 20] float32')).toBeVisible()
})

test('撮影と点群の組を 1 件ごとの前処理でそろえ, グループで分けて書き出し, 一覧で確かめる', async ({
  page,
}) => {
  await page.goto('/datasets/export?form=capture_clouds')
  const form = page.locator('#pairs-panel > div:not([hidden])')
  await form.getByLabel('撮影のフォルダ', { exact: true }).fill(path.join(SHAPES, 'captures'))
  await form.getByLabel('点群のフォルダ', { exact: true }).fill(path.join(SHAPES, 'clouds'))
  await page.getByRole('combobox', { name: '点群の単位' }).selectOption('meter')
  await form
    .getByLabel('グループ (任意)')
    .fill('sphere_a,sphere\nsphere_b,sphere\nbox_a,box\nbox_b,box')
  await form.getByLabel('検証用の割合').fill('0.5')
  await page.getByRole('combobox', { name: '種類' }).selectOption('synthetic')
  // 撮影の大きさと点群の点の数を中身の手順でそろえる (上限を超えると書き出せない)
  await form.getByLabel('多視点の撮影に追加する 1 件ごとの前処理').selectOption('resize')
  await form.getByRole('button', { name: '多視点の撮影に手順を足す' }).click()
  await form.getByLabel('多視点の撮影の手順 1 の幅').fill('4097')
  await form.getByLabel('多視点の撮影の手順 1 の高さ').fill('24')
  await expect(
    form.getByText('多視点の撮影の手順 1 (画像のリサイズ) の幅は 4096 以下にしてください'),
  ).toBeVisible()
  await form.getByLabel('多視点の撮影の手順 1 の幅').fill('32')
  await form.getByLabel('点群に追加する 1 件ごとの前処理').selectOption('sample_points')
  await form.getByRole('button', { name: '点群に手順を足す' }).click()
  await form.getByLabel('点群の手順 1 の点の数').fill('50')
  await form.getByLabel('データセットの名前').fill('objects')
  await form.getByLabel('同じ名前があれば上書きする').check()
  await page.getByRole('button', { name: 'ファイルの組を書き出す' }).click()

  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/train 2 件、valid 2 件/)).toBeVisible()
  // モデルの入力は既定の 512 点, 出す点の数は sample_points の後の 50 点
  await expect(page.getByRole('status').getByText('[バッチ, 512, 3] float32')).toBeVisible()
  await expect(page.getByRole('status').getByText(/出す値: 50 \(出す点の数/)).toBeVisible()
  await expect(
    page.getByText(/normalize_capture で同じ正規化をかけて read_capture で読み/),
  ).toBeVisible()

  // 欄を変えると前の結果を消し, 同じ名前は置き換えの目印が無ければ止まる
  await form.getByLabel('同じ名前があれば上書きする').uncheck()
  await expect(page.getByText(/書き出しました/)).toHaveCount(0)
  await page.getByRole('button', { name: 'ファイルの組を書き出す' }).click()
  await expect(page.getByText(/objects は既にあります/)).toBeVisible()

  await page
    .getByRole('navigation', { name: '移動' })
    .getByRole('link', { name: 'データセット', exact: true })
    .click()
  const card = page.locator('section', { has: page.getByText('objects', { exact: true }) })
  await expect(card.getByText(/予測する · 点群 \(point_cloud\)/)).toBeVisible()
  await expect(card.getByText('view_center', { exact: false })).toBeVisible()
  await expect(card.getByText(/作った正確な正解 \(synthetic\)/)).toBeVisible()
  await expect(card.getByText('バージョン 3 · ファイルの組')).toBeVisible()
  await expect(card.getByText('画像のリサイズ (幅 32, 高さ 24)', { exact: true })).toBeVisible()
  await expect(card.getByText('点の数の統一 (点の数 50)', { exact: true })).toBeVisible()
  await expect(card.getByText('[バッチ, 512, 3] float32')).toBeVisible()
  await expect(card.getByText(/出す値: 50 \(出す点の数/)).toBeVisible()
  // 深度から点に戻す決まり (合成の見本は z と +0.5)
  await expect(
    card.getByText(/深度 z \(カメラの前の軸に沿った距離\) · 画素の中心 \+0\.5/),
  ).toBeVisible()
})

test('点群のフォルダを登録し, 幅 390 でも点群の一覧と 3D の表示が画面に収まる', async ({
  page,
}) => {
  const created = await page.request.post('/api/sources', {
    data: { path: path.join(SHAPES, 'clouds'), name: 'shapes-clouds' },
  })
  expect(created.ok()).toBe(true)
  const { id } = (await created.json()) as { id: string }
  await page.goto(`/sources/${id}`)
  await openRecipe(page)
  await (await tab(page, '中身を見る')).click()
  await page.getByRole('list', { name: '点群' }).getByRole('button').first().click()
  await expect(page.getByText('左の一覧から選ぶと、3D で表示します。')).toHaveCount(0)
  await expectFitsNarrowHere(page)
})

test('領域の問題から始め, 下書きのまま学習のプロジェクトへ書き出して反映する', async ({ page }) => {
  // 一覧から選ぶと, データを登録せずにファイルの組の書き出しへ移る
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /領域の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByText('問題: 領域の問題')).toBeVisible()
  await expect(page.getByRole('tab', { name: '撮影と点群' })).toHaveCount(0)

  // 欄は問題の設定の下書き (入れたディレクトリ, 分割, 正解の出どころ) で埋まる
  await expect(page.getByLabel('画像のフォルダ', { exact: true })).toHaveValue(
    path.join(PAIRS, 'images'),
  )
  await expect(page.getByLabel('領域のフォルダ', { exact: true })).toHaveValue(
    path.join(PAIRS, 'masks'),
  )
  await expect(page.getByLabel('検証用の割合')).toHaveValue('0.15')
  await expect(page.getByLabel('作った処理の名前')).toHaveValue('塗り分け')
  await expect(page.getByText('outputs/dataset', { exact: true })).toBeVisible()

  // 中身の手順も選べ, 書き出しにかけて問題の設定に反映する (手順が無ければ空)
  await expect(page.getByText('手順なし (ファイルをそのままコピーする)')).toBeVisible()
  await page.getByLabel('画像に追加する 1 件ごとの前処理').selectOption('grayscale')
  await page.getByRole('button', { name: '画像に手順を足す' }).click()

  // 書き出すとプロジェクトに入り, 問題の設定に反映される
  await page.getByLabel('前に書き出したデータセットを上書きする').check()
  await page.getByRole('button', { name: '学習のプロジェクトへ書き出す' }).click()
  await expect(page.getByText(/書き出しました: outputs\/dataset$/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('問題の設定に反映しました。')).toBeVisible()
  await expect(page.getByText(/orphan/)).toBeVisible()
  await expect(page.getByText('image: グレースケール化')).toBeVisible()

  // 開き直すと反映した設定で, データセットの一覧にプロジェクトとして並ぶ
  const problem = path.resolve(
    import.meta.dirname,
    '.work',
    'pathfinder',
    'problems',
    'masks',
    'problem.yaml',
  )
  const reopened = await page.request.get(`/api/problems/pairs?path=${encodeURIComponent(problem)}`)
  const draft = (await reopened.json()) as {
    export: { inputs: string; options: { item_steps?: unknown } }
    notes: string[]
  }
  expect(draft.export.inputs).toBe(path.join(PAIRS, 'images'))
  expect(draft.export.options.item_steps).toEqual({ image: [{ op: 'grayscale' }] })
  expect(draft.notes).toEqual([])

  // 画面を開き直すと, 中身の手順の欄も反映した手順で埋まる
  await page.reload()
  await expect(
    page
      .getByRole('list', { name: '画像の 1 件ごとの前処理' })
      .getByText('グレースケール化', { exact: true }),
  ).toBeVisible()
  await page
    .getByRole('navigation', { name: '移動' })
    .getByRole('link', { name: 'データセット', exact: true })
    .click()
  const card = page
    .locator('section')
    .filter({ hasText: '問題 領域の問題 から学習のプロジェクトへ書き出したもの' })
  await expect(card.getByText('バージョン 3 · ファイルの組')).toBeVisible()
  await expect(card.getByText('学習のプロジェクト', { exact: true }).first()).toBeVisible()
})

test('表として読んだデータで時刻の分割を選ぶと, 日時に見える列を時刻の列に入れて分けられる', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /sozai\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'sozai.csv' }).first()).toBeVisible()
  const readAs = page.getByRole('combobox', { name: '読み方' })
  await readAs.selectOption('table')
  await expect(readAs).toHaveValue('table', { timeout: 20_000 })

  // 時刻の順を選ぶと, 時刻の列の欄に日時に見える列 (date) が入り, 読み方を変えずに分けられる
  await openRecipe(page)
  const split = page.getByRole('combobox', { name: '分割', exact: true })
  await split.selectOption('time')
  const time = page.getByRole('combobox', { name: '時刻の列', exact: true })
  await expect(time).toHaveValue('date', { timeout: 20_000 })
  await expect(page.getByText(/分割: train \d+ 行、valid \d+ 行/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/日時の列が必要です/)).toHaveCount(0)

  // 空にすると選ぶよう出し, 他の分割では欄を出さない
  await time.selectOption('')
  await expect(page.getByText(/時刻の列を選んでください/)).toBeVisible()
  await split.selectOption('random')
  await expect(time).toHaveCount(0)
})

test('記録した軌跡を登録し, 分布と行動の偏りと守りとエピソードを見て, 分析を書き出す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page
    .getByLabel('フォルダのパス')
    .fill(path.resolve(import.meta.dirname, '.work', 'trajectories'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /guarded\.csv/ }).click()
  // 軌跡の表は普通の表としても読めるが, 軌跡の読み込みが先に出る
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('trajectory')
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'guarded.csv', exact: true })).toBeVisible()

  // ① の要点に数が出て, ③ はたたんで始まる
  const gist = page.getByRole('region', { name: '要点', exact: true })
  await expect(gist.getByText('エピソード', { exact: true })).toBeVisible({ timeout: 20_000 })
  await expect(page.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
    'aria-expanded',
    'false',
  )
  await expect(page.getByRole('button', { name: '分析を書き出す' })).toBeVisible()

  // 概要: 数, 長さと報酬の和の分布, 終わり方, 説明
  await (await tab(page, '概要')).click()
  await expect(
    page.getByRole('region', { name: 'このデータ', exact: true }).getByText('記録した軌跡'),
  ).toBeVisible()
  await expect(page.getByRole('img', { name: 'エピソードの長さのヒストグラム' })).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByRole('img', { name: '報酬の和のヒストグラム' })).toBeVisible()
  await expect(page.getByRole('img', { name: '終わり方ごとのエピソードの数' })).toBeVisible()
  // ヒストグラムの統計と図は, 幅 390 でも画面に収まる
  await expectFitsNarrowHere(page)
  await expect(page.getByText('安全上の制約付きの評価')).toBeVisible()
  // 表の分析の目的の列と, 前処理を組む「調整する」の欄は出さない
  await expect(page.getByLabel('目的変数', { exact: true })).toHaveCount(0)
  await expect(page.getByRole('button', { name: /^調整する/ })).toHaveCount(0)

  // 観測と行動: 守りで停止の行は行動の欠けに数え, Discrete の行動は値ごとの数を描く
  await (await tab(page, '観測と行動')).click()
  const actions = page.getByRole('table', { name: '行動の要素ごとの統計' })
  await expect(
    actions
      .getByRole('row', { name: /action/ })
      .getByRole('cell')
      .nth(1),
  ).toHaveText('2')
  await expect(page.getByRole('img', { name: 'action の値ごとの数' })).toBeVisible()

  // 守り: 結果と理由ごとの数
  await (await tab(page, '安全上の制約')).click()
  await expect(page.getByRole('img', { name: '安全上の制約の結果ごとの行の数' })).toBeVisible()
  await expect(page.getByRole('cell', { name: '観測の要素 0 が範囲の外 (3)' })).toBeVisible()

  // エピソードごとの一覧
  await (await tab(page, /エピソード/)).click()
  const episodes = page.getByRole('table', { name: /エピソードごと/ })
  await expect(episodes.getByRole('row')).toHaveCount(3)
  await expect(episodes.getByText('安全上の制約で停止')).toHaveCount(2)

  // 分析を書き出すと, 要約の JSON を保存する
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: '分析を書き出す' }).click(),
  ])
  expect(download.suggestedFilename()).toBe('guarded.analysis.json')
  const saved = await download.path()
  const { readFile } = await import('node:fs/promises')
  const written = JSON.parse(await readFile(saved, 'utf-8')) as Record<string, unknown>
  expect(written.episodes).toBe(2)
  expect(written.ends).toMatchObject({ stop: 2 })
})

test('Box の行動の軌跡では要素ごとの統計を出し, 安全上の制約のタブを出さない', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page
    .getByLabel('フォルダのパス')
    .fill(path.resolve(import.meta.dirname, '.work', 'trajectories'))
  await page.getByRole('button', { name: '移動' }).click()
  // 説明の JSON を選んでも, その表を軌跡として読む
  await page.getByRole('button', { name: /box\.json/ }).click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('trajectory')
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'box.json', exact: true })).toBeVisible()
  await (await tab(page, '観測と行動')).click()
  const actions = page.getByRole('table', { name: '行動の要素ごとの統計' })
  await expect(actions.getByRole('row', { name: /action_0/ })).toContainText('number')
  await expect(page.getByRole('img', { name: /の値ごとの数/ })).toHaveCount(0)
  await expect(page.getByRole('tab', { name: '安全上の制約' })).toHaveCount(0)
})

test('行動を選んだ確率のある軌跡で, 確率の列の欠けと範囲の外の数を見る', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page
    .getByLabel('フォルダのパス')
    .fill(path.resolve(import.meta.dirname, '.work', 'trajectories'))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /prob\.csv/ }).click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('trajectory')
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'prob.csv', exact: true })).toBeVisible()

  // 確率の列: 守りで停止の 2 行は欠け, 範囲の外は無い
  await (await tab(page, '観測と行動')).click()
  const card = page.getByRole('region', { name: '行動を選んだ確率', exact: true })
  await expect(card.getByText('欠損', { exact: true }).locator('..')).toContainText('2')
  await expect(card.getByText(/^範囲の外/).locator('..')).toContainText('0')
})

test('作るものが表の問題から始め, 反映して学習のプロジェクトへ書き出す', async ({ page }) => {
  // ブラウザの確認は既定で受け入れる (学習のプロジェクトへの書き出しの確認は画面のダイアログで答える)
  page.on('dialog', (dialog) => void dialog.accept())

  // 一覧から始めると, 目的の列の無いレシピで始まり, 始めたときの通知が出る
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /合成の表の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '合成の表の問題', exact: true })).toBeVisible()
  await openRecipe(page)
  const notes = page.getByRole('region', { name: '始めたときの通知' })
  await expect(notes.getByText(/「列の削除」の手順で消し/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()

  // 始めたままのレシピは反映する差が無いので, 反映のボタンを出さずに骨組みの読む場所 (outputs/dataset) へ書き出す
  await expect(page.getByRole('button', { name: '問題の設定に反映する' })).toHaveCount(0)
  const button = page.getByRole('button', { name: '学習のプロジェクトへ書き出す' })
  await expect(page.getByText('書き出し先: outputs/dataset', { exact: true })).toBeVisible()
  // 文字の列 (city) は骨組みが種類の列として扱うので, 残したまま書き出せる
  await expect(button).toBeEnabled({ timeout: 20_000 })
  await expect(page.getByText(/数値でない列 .* が残っているので書き出せません/)).toHaveCount(0)
  await exportToProject(page)
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toBeVisible({
    timeout: 20_000,
  })
  // 保存先の長いパスは折り返し, 幅 390 でも書き出しの欄が画面に収まる
  await expectFitsNarrow(page)
})

test('ランキングの問題から始め, 反応の表の偏りを見て学習のプロジェクトへ写す', async ({ page }) => {
  // 骨組みが入れたデータを写しているので, 置き換えの確認を受け入れる
  page.on('dialog', (dialog) => void dialog.accept())

  // 一覧から始めると, レシピを持たない反応の表の分析の画面が開く
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /推薦の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '推薦の問題', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: /^調整する/ })).toHaveCount(0)

  // ① に要点と書き出しが出て, ③ はたたんで始まる (書き出しはタブを開かずに済む)
  const gist = page.getByRole('region', { name: '要点', exact: true })
  await expect(gist.getByText('反応', { exact: true })).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('書き出し先: data/reactions.csv', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
    'aria-expanded',
    'false',
  )
  // 「気付きを開く」で ③ の頭の気付きへ移る. 概要に読んだ列, 日時の時刻の範囲が出る
  await gist.getByRole('button', { name: '気付きを開く' }).click()
  await (await tab(page, '概要')).click()
  const dropped = page.getByText('ユーザー、アイテムか時刻の欠損した 2 行を除きました。')
  await expect(dropped).toBeVisible({ timeout: 20_000 })
  await expect(
    page.getByText(/反応の強さ \(qty\) が 0 以下か数でない \d+ 行を除きました/),
  ).toBeVisible()
  const time = page.getByRole('region', { name: '時刻の範囲' })
  await expect(time.getByText('日時')).toBeVisible()
  await expect(time.getByText(/^2025-01-01 \d\d:00:00$/)).toBeVisible()

  // 偏りに人気の偏りと多い品物が出る
  await (await tab(page, '偏り')).click()
  const popular = page.getByRole('table', { name: '反応の多いアイテム' })
  await expect(popular.getByRole('row')).toHaveCount(11)
  await expect(page.getByRole('img', { name: 'ユーザーごとの反応数の分布' })).toBeVisible()
  // 反応の数の分布の統計と図は, 幅 390 でも画面に収まる
  await expectFitsNarrowHere(page)

  // 骨組みの読む場所 (data/reactions.csv) へ, ① からファイル 1 つのまま写す
  await page.getByRole('button', { name: '学習のプロジェクトへ書き出す' }).click()
  await expect(page.getByRole('status')).toContainText('学習のプロジェクトへ書き出しました', {
    timeout: 20_000,
  })
  // 保存先の長いパスは折り返し, 幅 390 でも書き出しの欄が画面に収まる
  await expectFitsNarrow(page)
})

test('正解の無い表で群を作る列と群の数を選び, 群の要約を見てクラスタリングの表を分析用に書き出す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /segments\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'segments.csv', exact: true })).toBeVisible()

  // 群分けのタブで, 初めは数と種類の列を選び, 会員の番号は外している
  await (await tab(page, 'グループ分け')).click({ timeout: 20_000 })
  const fields = page.getByRole('group', { name: 'グループを作る列' })
  await expect(fields.getByRole('checkbox', { name: /spend/ })).toBeChecked()
  await expect(fields.getByRole('checkbox', { name: /region/ })).toBeChecked()
  await expect(fields.getByRole('checkbox', { name: /member/ })).not.toBeChecked()
  await page.getByLabel('グループの数', { exact: true }).fill('3')
  await page.getByRole('button', { name: 'グループを作る' }).click()

  // 3 つの群が 40 行ずつで, 種を変えても同じ群になる
  const table = page.getByRole('table', { name: 'グループごとの行の数、割合、安定性と列の特徴' })
  await expect(table.getByRole('row')).toHaveCount(5, { timeout: 20_000 })
  await expect(table.getByRole('row').last()).toContainText('全体')
  await expect(table.getByText('40', { exact: true })).toHaveCount(3)
  await expect(
    page.getByText('調整ランド指数 (ARI) の平均', { exact: true }).locator('..'),
  ).toContainText('1')

  // 幅 390 でも, 指標の名前は省かれずに全部読める (折り返す)
  await page.setViewportSize({ width: 390, height: 844 })
  for (const name of ['調整ランド指数 (ARI) の平均', 'シルエット係数']) {
    const label = page.getByText(name, { exact: true })
    await expect
      .poll(() => label.evaluate((node) => node.scrollWidth - node.clientWidth))
      .toBeLessThanOrEqual(0)
  }
  await expectFitsNarrowHere(page)

  // 会員の番号で行を見分けて書き出し, 一覧に群分けの表として並ぶ
  await page.getByLabel('行を見分ける列').selectOption('member')
  await page
    .getByRole('tabpanel', { name: 'グループ分け' })
    .getByLabel('データセットの名前')
    .fill('segments_groups')
  await page.getByRole('button', { name: 'クラスタリングの表を分析用に書き出す' }).click()
  await expect(
    page.getByRole('tabpanel', { name: 'グループ分け' }).getByRole('status'),
  ).toContainText('書き出しました', { timeout: 20_000 })
  await page.getByRole('link', { name: 'データセット' }).click()
  const card = page.locator('section', { has: page.getByText('segments_groups', { exact: true }) })
  await expect(card.getByText('バージョン 2 · クラスタリングの表')).toBeVisible()
  await expect(card.getByText('クラスタリング · 正解なし')).toBeVisible()
  // 学習に使わないので, モデルの入力は無く理由を出す
  await expect(card.getByText(/^- \(クラスタリングの表は学習に使わないので/)).toBeVisible()
})

test('クラスタリングの問題から始め, ① だけで答えの列でグループを作って学習のプロジェクトへコピーする', async ({
  page,
}) => {
  // テンプレートが入れたデータをコピーしているので, 置き換えの確認を受け入れる
  page.on('dialog', (dialog) => void dialog.accept())

  // 一覧から始めると, ② と ③ を開かずに ① の「問題」のカードと書き出しを出す
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /客の群の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '客の群の問題', exact: true })).toBeVisible()
  // ③ のタブにも「問題」のカードがあるので, 先に並ぶ ① のものを選ぶ
  const card = page.getByRole('region', { name: '問題', exact: true }).first()
  await expect(card.getByText(/クラスタリングの問題から始めたデータには/)).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
    'aria-expanded',
    'false',
  )
  await expect(page.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
    'aria-expanded',
    'false',
  )
  // クラスタリングは目的変数を使わないので, 要点に目的変数の欄を出さない
  await expect(page.getByRole('combobox', { name: '読み方' })).toBeVisible()
  await expect(page.getByRole('combobox', { name: '目的変数' })).toHaveCount(0)
  // 答え (グループを作る列, グループの数, 安定性の算出方法) をカードに出す
  // (算出方法の言葉は ML-Quest が返すので写さず, 値が出ていることで確かめる)
  await expect(card.getByText('spend、visits', { exact: true })).toBeVisible()
  const stability = card.getByText('安定性の算出方法', { exact: true })
  await expect(stability.locator('xpath=following-sibling::span[1]')).not.toHaveText('未回答')

  // 答えの列でグループを作ると, 行の 8 割を引き直して数える. はっきりしたグループなので,
  // 引き直しても同じグループになる
  await card.getByRole('button', { name: 'グループを作る' }).click()
  await expect(card.getByText(/全ての行から 80% の行を引き直し/)).toBeVisible({ timeout: 20_000 })
  const ari = card
    .getByText('調整ランド指数 (ARI) の平均', { exact: true })
    .locator('..')
    .locator('div')
    .nth(1)
  await expect(ari).toHaveText('1')

  // テンプレートの読む場所 (data/segments.csv) へ, ファイル 1 つのままコピーする
  const exportCard = page.getByRole('region', { name: '学習のプロジェクトへ書き出す' })
  await expect(exportCard.getByText('書き出し先: data/segments.csv', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: '学習のプロジェクトへ書き出す' })).toHaveCount(1)
  await exportCard.getByRole('button', { name: '学習のプロジェクトへ書き出す' }).click()
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toContainText(
    '120 行。テンプレートがグループを作る列 spend、visits、行を見分ける列 member',
    { timeout: 20_000 },
  )

  // 「グループ分けのタブへ移る」で ③ を開き, 答えで埋めた欄とグループの要約の表を見る
  await card.getByRole('link', { name: 'グループ分けのタブへ移る' }).click()
  await expect(page.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
    'aria-expanded',
    'true',
  )
  await expect(page.getByRole('tab', { name: 'グループ分け' })).toHaveAttribute(
    'aria-selected',
    'true',
  )
  const panel = page.getByRole('tabpanel', { name: 'グループ分け' })
  const fields = panel.getByRole('group', { name: 'グループを作る列' })
  await expect(fields.getByRole('checkbox', { name: /spend/ })).toBeChecked({ timeout: 20_000 })
  await expect(fields.getByRole('checkbox', { name: /visits/ })).toBeChecked()
  await expect(fields.getByRole('checkbox', { name: /region/ })).not.toBeChecked()
  await expect(panel.getByLabel('グループの数', { exact: true })).toHaveValue('3')
  await expect(panel.getByText(/ここの調整ランド指数もテンプレートと同じく/)).toBeVisible()
  // タブには書き出しのボタンを置かず, ① の欄を案内する
  await expect(panel.getByText(/上の「学習のプロジェクトへ書き出す」の欄で/)).toBeVisible()
  await panel.getByRole('button', { name: 'グループを作る' }).click()
  const table = panel.getByRole('table', { name: 'グループごとの行の数、割合、安定性と列の特徴' })
  await expect(table.getByText('40', { exact: true })).toHaveCount(3, { timeout: 20_000 })

  // 答えと違う列を選ぶと知らせ, 戻すと消える
  await fields.getByRole('checkbox', { name: /region/ }).check()
  await expect(page.getByText(/問題の答えと違います/)).toBeVisible()
  await fields.getByRole('checkbox', { name: /region/ }).uncheck()
  await expect(page.getByText(/問題の答えと違います/)).toHaveCount(0)

  // 「調整する」の欄は, レシピの確認をせず, 保存と書き出しを置く
  await openFold(page, /^調整する/)
  await expect(page.getByRole('region', { name: '保存と書き出し' })).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByText(/レシピがありません \(表をファイル/)).toHaveCount(0)

  // グループの数を答えと違う値にすると, 変わる点を確認してから問題の設定に反映できる.
  // 反映すると答えが欄と同じになり, 通知が消える. ① の答えも読み直す
  await panel.getByLabel('グループの数', { exact: true }).fill('4')
  await expect(page.getByText(/問題の答えと違います/)).toBeVisible()
  const changes = page.getByRole('region', { name: '反映すると変わる点' })
  // (変わる点の文は ML-Quest が返すので写さず, 反映する値と, 点が出ていることで確かめる)
  await expect(changes.getByRole('listitem').filter({ hasText: /\b4\b/ }).first()).toBeVisible({
    timeout: 20_000,
  })
  await page.getByRole('button', { name: '問題の設定に反映する' }).click()
  await expect(page.getByText('問題の設定に反映しました。')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/問題の答えと違います/)).toHaveCount(0)
  await expect(page.getByRole('button', { name: '問題の設定に反映する' })).toHaveCount(0)
  await expect(panel.getByLabel('グループの数', { exact: true })).toHaveValue('4')
  await expect(
    card.getByText('グループの数', { exact: true }).locator('xpath=following-sibling::span[1]'),
  ).toHaveText('4', { timeout: 20_000 })

  // ML-Studio の次にすることのバーと同じく, 開いた画面のまま行き先を ?tab=export に替えると,
  // ① の書き出しの欄へ移る. ③ で選んでいたグループ分けのタブはそのまま
  await page.evaluate(() => {
    const url = new URL(window.location.href)
    url.searchParams.set('tab', 'export')
    window.history.pushState(null, '', url)
    window.dispatchEvent(new PopStateEvent('popstate'))
  })
  await expect(page.locator('#group-export-pane')).toBeFocused()
  await expect(exportCard).toBeInViewport()
  await expect(page.getByRole('tab', { name: 'グループ分け' })).toHaveAttribute(
    'aria-selected',
    'true',
  )
})

test('値段を変えた売れ行きの記録で値段と原価と商品を選び, 要約を見て価格の最適化を書き出す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /sales\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'sales.csv', exact: true })).toBeVisible()
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('units')

  // タスクを価格の最適化にし, 値段, 原価, 商品の id, 行の id の列を選ぶ
  await openRecipe(page)
  await page.getByLabel('タスク').selectOption('price', { timeout: 20_000 })
  await page.getByLabel('分割', { exact: true }).selectOption('stratified')
  await page.getByLabel('値段の列').selectOption('price')
  await page.getByLabel('原価の列').selectOption('unit_cost')
  await page.getByLabel('商品の id の列').selectOption('product_id')
  await page.getByLabel('行の id の列').selectOption('record_id')

  // 要約に弾力性の目安と, 試した値段が 1 つの商品が出る
  await expect(page.getByText(/弾力性の目安 -/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText('試した値段が 1 つの商品 1')).toBeVisible()
  await expect(page.getByRole('table', { name: /商品ごとの試した値段/ })).toContainText('p9')

  // 種類の列を数にし, 値段の列も標準化する. 値段の列は他の手順の候補に出ない
  await page.getByLabel('足す手順').selectOption('one_hot')
  await page.getByRole('button', { name: '足す', exact: true }).click()
  await page.getByRole('checkbox', { name: 'auto (型から選ぶ)' }).uncheck()
  const candidates = page.locator('#step-0-columns option')
  await expect(candidates.filter({ hasText: /^category$/ })).toHaveCount(1)
  await expect(candidates.filter({ hasText: /^price$/ })).toHaveCount(0)
  await page.locator('#step-0-columns').selectOption('category')
  await page.getByLabel('足す手順').selectOption('standardize')
  await page.getByRole('button', { name: '足す', exact: true }).click()

  // 学習用のデータに分割ごとの値段の範囲が出て, 書き出すと一覧に並ぶ
  const splits = page.getByRole('table', {
    name: '分割ごとの行と商品の数、元の値段の範囲と種類の数、販売数と原価の平均',
  })
  await expect(splits).toContainText('valid', { timeout: 20_000 })
  await page.getByLabel('データセットの名前').fill('sales_price')
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/dataset\.price_inputs/)).toBeVisible()
  await page.getByRole('link', { name: 'データセット' }).click()
  const card = page.locator('section', { has: page.getByText('sales_price', { exact: true }) })
  await expect(card.getByText(/1 \(販売数の予測/)).toBeVisible()
  await expect(card.getByText(/値段の列:/)).toContainText('standardize')
  // データセットの一覧は, 幅 390 でもカードが画面に収まる
  await expectFitsNarrow(page)
})

test('日ごとの販売数の記録で商品と日付と在庫の数を選び, 要約を見て需要の予測と発注を書き出す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(TABLE))
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: /daily\.csv/ }).click()
  await page.getByRole('button', { name: '登録', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'daily.csv', exact: true })).toBeVisible()
  await page.getByRole('combobox', { name: '目的変数' }).selectOption('units')

  // タスクを需要の予測と発注にし, 分割を時刻の順に, 商品の id, 日付, 在庫の数の列を選ぶ
  await openRecipe(page)
  await page.getByLabel('タスク').selectOption('demand', { timeout: 20_000 })
  await page.getByLabel('分割', { exact: true }).selectOption('time')
  await page.getByLabel('商品の id の列').selectOption('product_id')
  await page.getByLabel('日付の列').selectOption('date')
  await page.getByLabel('在庫の数の列').selectOption('stock')

  // 要約に記録の短い商品, 抜けの日, 在庫が 0 の日と曜日ごとの売れた数が出る
  await expect(page.getByText('記録の短い商品 1')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/欠損日のある商品 1 \(欠損日は計 3 日\)/)).toBeVisible()
  await expect(page.getByRole('table', { name: /商品ごとの記録/ })).toContainText('p4')
  await expect(page.getByRole('table', { name: /曜日ごとの販売数/ })).toContainText('土')

  // 過去の売れた数と曜日の手順を足し, 種類の列を数にして標準化する. 商品の id と在庫の数の列は
  // 符号化の候補に出ない
  await page.getByRole('button', { name: '過去の販売数と曜日の手順を足す' }).click()
  await page.getByLabel('足す手順').selectOption('one_hot')
  await page.getByRole('button', { name: '足す', exact: true }).click()
  await page.getByRole('checkbox', { name: 'auto (型から選ぶ)' }).last().uncheck()
  const candidates = page.locator('#step-2-columns option')
  await expect(candidates.filter({ hasText: /^category$/ })).toHaveCount(1)
  await expect(candidates.filter({ hasText: /^product_id$/ })).toHaveCount(0)
  await expect(candidates.filter({ hasText: /^stock$/ })).toHaveCount(0)
  await page.locator('#step-2-columns').selectOption('category')
  await page.getByLabel('足す手順').selectOption('standardize')
  await page.getByRole('button', { name: '足す', exact: true }).click()

  // 学習用のデータに分割ごとの発注を決める日の範囲が出て, 書き出すと一覧に並ぶ
  const splits = page.getByRole('table', { name: /分割ごとの行と商品の数、発注を決める日/ })
  await expect(splits).toContainText('valid', { timeout: 20_000 })
  await page.getByLabel('データセットの名前').fill('daily_demand')
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/dataset\.previous/)).toBeVisible()
  await page.getByRole('link', { name: 'データセット' }).click()
  const card = page.locator('section', { has: page.getByText('daily_demand', { exact: true }) })
  await expect(card.getByText(/1 \(予測期間の需要の/)).toBeVisible()
  await expect(card.getByText(/在庫の数の列:/)).toContainText('stock')
})

test('需要の予測と発注の問題から始め, 反映して学習のプロジェクトへ書き出す', async ({ page }) => {
  // ブラウザの確認は既定で受け入れる (学習のプロジェクトへの書き出しの確認は画面のダイアログで答える)
  page.on('dialog', (dialog) => void dialog.accept())

  // 一覧から始めると, 答えた列と先の期間の日数を入れたレシピで始まる
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /発注の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '発注の問題', exact: true })).toBeVisible()
  await openRecipe(page)
  const notes = page.getByRole('region', { name: '始めたときの通知' })
  await expect(notes.getByText(/「ワンホットエンコード」の手順で数の列/)).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByLabel('タスク')).toHaveValue('demand')
  await expect(page.getByLabel('商品の id の列')).toHaveValue('product_id')
  await expect(page.getByLabel('日付の列')).toHaveValue('date')
  await expect(page.getByLabel('在庫の数の列')).toHaveValue('stock')
  await expect(page.getByLabel('分割', { exact: true })).toHaveValue('time')
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()

  // 種類の列を数にする手順を足し, 反映してから骨組みの読む場所 (outputs/dataset) へ書き出す
  await page.getByLabel('足す手順').selectOption('one_hot')
  await page.getByRole('button', { name: '足す', exact: true }).click()
  await page.getByRole('checkbox', { name: 'auto (型から選ぶ)' }).last().uncheck()
  await page.locator('#step-3-columns').selectOption('category')
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()
  await page.getByRole('button', { name: '問題の設定に反映する' }).click()
  await expect(page.getByText(/反映しました/)).toBeVisible()
  const splits = page.getByRole('table', { name: /分割ごとの行と商品の数、発注を決める日/ })
  await expect(splits).toContainText('valid', { timeout: 20_000 })
  await expect(page.getByText('書き出し先: outputs/dataset', { exact: true })).toBeVisible()
  await exportToProject(page)
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toBeVisible({
    timeout: 20_000,
  })
  // 結果にも発注を決める日と期間の合計の説明が出る
  await expect(page.getByText(/正解の列 demand はその日から 7 日/).last()).toBeVisible()
})

test('時間の区間の問題から始めると, 問題の設定から来たレシピの下書きがそのまま入る', async ({
  page,
}) => {
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /話す区間の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '話す区間の問題', exact: true })).toBeVisible()
  await openRecipe(page)
  // そろえる秒を音声の長さに合わせて変えるよう, 始めたときの通知に出る. 手順と引数は画面の名前で呼ぶ
  const notes = page.getByRole('region', { name: '始めたときの通知' })
  await expect(
    notes.getByText(/手順「学習済みのモデルの特徴の抽出」の「長さの秒数」を変えてください/),
  ).toBeVisible({ timeout: 20_000 })
  // 1 件ごとの前処理は下書きのまま (最後が 10 秒にそろえる学習済みのモデルの特徴の抽出)
  const steps = page.getByRole('region', { name: '1 件ごとの前処理', exact: true })
  await expect(steps.getByRole('heading', { level: 2 })).toHaveText('1 件ごとの前処理 (3)')
  await expect(steps.locator('ol > li button > span[title]').last()).toHaveAttribute(
    'title',
    /^pretrained_feature_extractor: /,
  )
  // 区間の正解の手順も下書きのまま入り, 10 秒を既定の 0.02 秒で刻んだ数が出る
  const target = page.getByRole('region', { name: '区間の正解の手順' })
  await expect(
    target.getByText(
      '1 件ごとの前処理で音声を 10 秒にそろえるので、1 件の正解は 500 個の刻みになります。',
    ),
  ).toBeVisible()
  // 問題のカードは食い違いが無く, 書き出すものを出す
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()
  const card = page.getByRole('region', { name: '区間の正解', exact: true })
  await expect(
    card.getByText(
      /書き出すと、音声を 10 秒にそろえ、区間の列 segments を 0\.02 秒の刻みごとのクラスにします。1 件の正解は 500 個の刻みです。/,
    ),
  ).toBeVisible()
})

test('雑音を除く問題から始めると, 正解の音声の手順と音声の正解が出て, 学習のプロジェクトへ書き出せる', async ({
  page,
}) => {
  // ブラウザの確認は既定で受け入れる (学習のプロジェクトへの書き出しの確認は画面のダイアログで答える)
  page.on('dialog', (dialog) => void dialog.accept())

  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /雑音を除く問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '雑音を除く問題', exact: true })).toBeVisible()
  await openRecipe(page)
  // 正解の音声ごとに分けることが, 始めたときの通知に出る
  const notes = page.getByRole('region', { name: '始めたときの通知' })
  await expect(notes.getByText(/正解の音声ごとに分けます/)).toBeVisible({ timeout: 20_000 })
  // 1 件ごとの前処理は下書きのまま (最後が 4 秒にそろえる長さの統一)
  const steps = page.getByRole('region', { name: '1 件ごとの前処理', exact: true })
  await expect(steps.getByRole('heading', { level: 2 })).toHaveText('1 件ごとの前処理 (3)')
  await expect(steps.locator('ol > li button > span[title]').last()).toHaveAttribute(
    'title',
    /^fix_length: /,
  )
  // 正解の音声の手順も下書きのまま入り, 正解の音声をそろえる値が出る
  const target = page.getByRole('region', { name: '正解の音声の手順' })
  await expect(
    target.getByText('入力と同じく、正解の音声を 16,000 Hz、1 チャンネル、4 秒にそろえます。'),
  ).toBeVisible()
  // 問題のカードは食い違いが無く, 正解の音声の列と数を出す
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()
  const card = page.getByRole('region', { name: '音声の正解', exact: true })
  await expect(
    card.getByText(
      '正解の音声の列は clean です。この列が指す 12 件の音声を正解として読み、入力の件にしていません。',
    ),
  ).toBeVisible()

  // 入力の件から外した正解の音声の数が, ML-EDA の文のまま気付きに出る
  await expect(
    page
      .getByRole('region', { name: '気付き' })
      .getByText(/列 clean が指す 12 件の音声は、正解の音声として読み、入力の件にしていません/),
  ).toBeVisible()

  // 骨組みの読む場所 (outputs/dataset) へ書き出すと, 結果に正解の音声の形が出る
  await expect(page.getByText('書き出し先: outputs/dataset', { exact: true })).toBeVisible()
  await exportToProject(page)
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByText('[1, 64000]').first()).toBeVisible()
})

test('音声と一緒に置いた表の列を入力データに足して反映すると, 書き出す入力が増え, 学習のコードを書き出し直すよう伝える', async ({
  page,
}) => {
  page.on('dialog', (dialog) => void dialog.accept())

  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /声の調子の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '声の調子の問題', exact: true })).toBeVisible()
  await openRecipe(page)
  await page.getByRole('button', { name: '学習用の配列にする手順を作る' }).first().click()

  // 正解の列は選べず, 数の列は標準化を選んだ状態で足す
  const card = page.getByRole('region', { name: '書き出す入力データ' })
  await expect(card.getByRole('checkbox', { name: /^話し方/ })).toBeDisabled({ timeout: 20_000 })
  await expect(
    card.getByText(/^別名の答え は、正解の 話し方 とほとんど同じ情報です。/),
  ).toBeVisible()
  await card.getByRole('checkbox', { name: /^声の高さ/ }).check()
  await expect(card.getByRole('combobox', { name: '声の高さ の値のそろえ方' })).toHaveValue(
    'standardize',
  )
  await card.getByRole('checkbox', { name: /^揺れ/ }).check()
  await expect(card.getByRole('combobox', { name: '揺れ の欠けた値' })).toHaveValue('median')
  await card.getByRole('checkbox', { name: /^感想/ }).check()
  await expectFitsNarrowHere(page)

  // 使えない名前は, ML-EDA の理由が欄の下に出る. 直すと消える
  const name = card.getByRole('textbox', { name: '数と種類の列をまとめた入力データの名前' })
  await name.fill('高さ')
  await expect(card.getByRole('status')).toContainText('高さ')
  await name.fill('pitch')
  await expect(card.getByRole('status')).toHaveCount(0)

  // 反映すると, 前に書き出した学習のコードが古いことと, 書き出し直す場所を伝える
  const problem = page.getByRole('region', { name: '問題', exact: true })
  await expect(problem.getByText(/「問題の設定に反映する」を押してから/)).toBeVisible()
  await problem.getByRole('button', { name: '問題の設定に反映する' }).click()
  await expect(problem.getByText(/足した入力データは使われません。.*ML-Pathfinder/)).toBeVisible()

  // 書き出したデータの入力に, 足した入力データが 1 つずつ増える (数の入力データは, 2 つの列と, 欠けていた印の列)
  await exportToProject(page)
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toBeVisible({
    timeout: 30_000,
  })
  const written = page.getByRole('region', { name: '学習のプロジェクトへ書き出す' })
  await expect(written.getByRole('row', { name: /^入力 pitch の形 \[バッチ, 3\]/ })).toBeVisible()
  await expect(written.getByRole('row', { name: /^入力 text の形/ })).toBeVisible()
  await expect(written.getByText(/足した入力データは使われません/)).toBeVisible()
})

test('手で作った絞り込みの列を入力データに足しても件の数は変わらず, 開き直してから外すと元の手順に戻る', async ({
  page,
}) => {
  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /声の調子の問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '声の調子の問題', exact: true })).toBeVisible()

  // 「段階」を数にして, 1 の件を除く手順を保存しておく
  const place = `/api/sources/${new URL(page.url()).pathname.split('/').at(-1)}/recipe`
  const recipe = await (await page.request.get(place)).json()
  recipe.steps = [
    { op: 'cast', columns: ['段階'], to: 'float' },
    { op: 'filter_rows', column: '段階', compare: '!=', value: 1 },
    ...recipe.steps,
  ]
  const saved = await page.request.put(place, { data: { recipe } })
  expect(saved.ok(), await saved.text()).toBe(true)
  await page.reload()
  await openRecipe(page)
  const rows = page.getByText(/^行 \d+ → \d+$/)
  await expect(rows).toBeVisible({ timeout: 20_000 })
  const left = (await rows.innerText()).split(' → ')[1]!
  expect(Number(left)).toBeLessThan(40)
  const same = new RegExp(`→ ${left}$`)

  const card = page.getByRole('region', { name: '書き出す入力データ' })
  const all = page.getByRole('region', { name: '前処理の前と後' })
  const steps = recipe.steps.length
  await card.getByRole('checkbox', { name: /^段階/ }).check({ timeout: 20_000 })
  const dirty = page.getByText(/^保存していない変更があります/)
  await expect(dirty).toBeVisible()
  await expect(all.getByText(`全ての手順の後 (${steps + 1} 手順)`)).toBeVisible()
  await expect(all.getByText('前処理を試しています')).toHaveCount(0)
  await expect(rows).toHaveText(same)

  await page.reload()
  await openRecipe(page)
  await card.getByRole('checkbox', { name: /^段階/ }).uncheck({ timeout: 20_000 })
  await expect(dirty).toHaveCount(0)
  await expect(rows).toHaveText(same)
})

test('数値の配列を登録すると, 入力と正解の配列を並べて見て, 標準化の前と後を見て, 学習用に書き出せる', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(path.dirname(FIELDS))
  await page.getByRole('button', { name: '移動' }).click()
  await page
    .getByRole('list', { name: 'フォルダの中身' })
    .getByRole('button', { name: /fields\.npz/ })
    .click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('array_file')
  await page.getByRole('button', { name: '登録', exact: true }).click()

  // 入力と正解の配列の名前が出る (目的の列は選ばない)
  await expect(page.getByRole('heading', { name: 'fields.npz', exact: true })).toBeVisible()
  await expect(page.getByText(/入力の配列 x/)).toBeVisible({ timeout: 20_000 })
  await expect(page.getByText(/正解の配列 y/)).toBeVisible()
  await expect(page.getByRole('combobox', { name: '目的変数' })).toHaveCount(0)
  // 同じ計算から取った件があるかを聞かれ, 列 run でグループごとに分ける
  await page.getByRole('button', { name: 'run でグループごとに分ける' }).click()
  await expect(page.getByText('同じ計算や同じ対象から取った件はありますか')).toHaveCount(0)

  // 件数と形と, チャンネルごとの値の範囲 (単位の違う 2 つのチャンネル) が表に出る
  await (await tab(page, /中身を見る/)).click()
  await expect(page.getByText('2×8×8', { exact: true }).first()).toBeVisible()
  const stats = page.getByRole('table', { name: /チャンネルごとの値/ })
  await expect(stats.getByRole('row', { name: /入力 x1/ })).toBeVisible()
  await expect(stats.getByRole('row', { name: /正解 y1/ })).toBeVisible()
  // 先頭の件の入力と正解が初めから並び, チャンネルを替えられる
  await expect(page.getByRole('group', { name: '入力 (x)の濃淡' })).toBeVisible()
  await expect(page.getByRole('group', { name: '正解 (y)の濃淡' })).toBeVisible()
  await page.getByRole('button', { name: 'x1' }).click()
  await expect(page.getByRole('button', { name: 'x1' })).toHaveAttribute('aria-pressed', 'true')
  // 矢印キーで位置を動かすと, その位置の値を読める
  const plot = page.getByRole('group', { name: '入力 (x)の濃淡' })
  await plot.focus()
  await page.keyboard.press('ArrowRight')
  await expect(page.getByRole('status').filter({ hasText: /縦 0、横 1:/ })).toBeVisible()

  // 1 件ごとの前処理 (チャンネルごとの標準化) の前と後を見る
  await openRecipe(page)
  await page.getByRole('button', { name: '数件で試す' }).click()
  await expect(page.getByRole('group', { name: '前の濃淡' })).toBeVisible({ timeout: 20_000 })
  await expect(page.getByRole('group', { name: '後の濃淡' })).toBeVisible()

  // 書き出すと, 正解の形と入力の標準化の値が出る
  await page.getByRole('button', { name: '学習用に書き出す' }).click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText('[2, 8, 8]', { exact: true })).toBeVisible()
})

test('ロボットの実演のフォルダを登録すると, 何も選ばずに書き出せ, 行動の歩数を変えても書き出せる', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'データを登録' }).first().click()
  await page.getByLabel('フォルダのパス').fill(ROBOT)
  await page.getByRole('button', { name: '移動' }).click()
  await page.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await expect(page.getByLabel('読み込み', { exact: true })).toHaveValue('lerobot')
  await page.getByRole('button', { name: '登録', exact: true }).click()

  // 入力と正解が決まった形で始まり, 決めてほしいことは残らない
  await expect(page.getByText('2 台のカメラ、2 個の状態、指示の文')).toBeVisible({
    timeout: 20_000,
  })
  await expect(page.getByText('2 個の行動 (dx、dy) を 1 歩分').first()).toBeVisible()
  const save = page.getByRole('button', { name: '学習用に書き出す' })
  await expect(save).toBeVisible()
  await expect(page.getByText(/決めてほしいこと \(/)).toHaveCount(0)
  await expect(page.getByRole('combobox', { name: '目的変数' })).toHaveCount(0)
  await page.getByLabel('データセットの名前').fill('robot-1')
  await save.click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 30_000 })

  // 書き出してレシピを保存した後でも, まとめる歩数を変えると新しい行動の列で書き出せる
  await openFold(page, /^調整する/)
  await page.getByRole('button', { name: '読み込みの設定', exact: true }).click()
  await page.getByLabel('まとめて出す行動の歩数').fill('8')
  await page.getByRole('button', { name: '読み込み直す' }).click()
  await expect(page.getByText('2 個の行動 (dx、dy) を 8 歩分').first()).toBeVisible({
    timeout: 20_000,
  })
  await page.getByLabel('データセットの名前').fill('robot-8')
  await save.click()
  await expect(page.getByText(/書き出しました/)).toBeVisible({ timeout: 30_000 })
  await expectFitsNarrowHere(page)

  // 一覧に, 全ての入力の形と, 2 個の行動の 8 歩分 (16 列) が出る
  await page.goto('/datasets')
  const card = page.locator('section', { has: page.getByText('robot-8', { exact: true }) })
  await expect(card.getByText(/action_0_dx など 16 列/)).toBeVisible()
  await expect(card.getByText(/^入力 camera_wrist/)).toBeVisible()
})

test('正解が数値の配列の問題から始めると, 下書きのレシピがそのまま入り, 学習のプロジェクトへ書き出せる', async ({
  page,
}) => {
  page.on('dialog', (dialog) => void dialog.accept())

  await page.goto('/')
  await openProblemDialog(page)
  const stored = page.getByRole('list', { name: '保存した問題' })
  await stored.getByRole('button', { name: /場を近似する問題/ }).click()
  await page.getByRole('button', { name: 'この問題から始める' }).click()
  await expect(page.getByRole('heading', { name: '場を近似する問題', exact: true })).toBeVisible()
  await openRecipe(page)
  // 入力の標準化が 1 件ごとの前処理に, 配列の正解が問題のカードに出る. 食い違いは無い
  const steps = page.getByRole('region', { name: '1 件ごとの前処理', exact: true })
  await expect(steps.getByRole('heading', { level: 2 })).toHaveText('1 件ごとの前処理 (1)', {
    timeout: 20_000,
  })
  await expect(page.getByText('問題との食い違いはありません。')).toBeVisible()
  const card = page.getByRole('region', { name: '配列の正解', exact: true })
  await expect(card.getByText(/正解の配列を指す列は target です/)).toBeVisible()

  // 骨組みの読む場所 (outputs/dataset) へ書き出すと, 結果に正解の配列の形が出る
  await expect(page.getByText('書き出し先: outputs/dataset', { exact: true })).toBeVisible()
  await exportToProject(page)
  await expect(page.getByText(/学習のプロジェクトへ書き出しました/)).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByText('[2, 8, 8]', { exact: true }).first()).toBeVisible()
})
