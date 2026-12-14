/// <reference lib="dom" />
/// <reference lib="dom.iterable" />
// README の画面の例を撮る (CI には入れない).
// 先に別の端末で `pnpm build && bash e2e/serve.sh` を起動し,
// `node e2e/shots.mts` で docs/images/ に 1600x900 の PNG を書く. 操作ガイドの図の一部
// (docs/images/guide/ の add.jpg と datasets.jpg) は 1600x1000 の JPEG で書く.
// 手元の場所は写さないように, 作業用の置き場を ~/data と ~/.ml-fathom に置き換える
import { homedir } from 'node:os'
import path from 'node:path'

import { chromium, type Page } from '@playwright/test'

const port = Number(process.env.E2E_PORT ?? 8793)
const base = `http://127.0.0.1:${port}`
const work = path.resolve(import.meta.dirname, '.work')
const out = path.resolve(import.meta.dirname, '..', '..', 'docs', 'images')

const browser = await chromium.launch({ channel: process.env.CI ? undefined : 'chrome' })
const context = await browser.newContext({
  viewport: { width: 1600, height: 900 },
  extraHTTPHeaders: { 'x-fathom-token': 'e2e-token' },
})
const page = await context.newPage()

/** 画面の文と欄の中の作業用の置き場を, 利用者の置き場らしい名前にして撮る */
async function shot(target: Page, name: string, file = `${name}.png`) {
  await target.waitForTimeout(1500)
  await target.evaluate(
    ([root, home]) => {
      // 画面はホームの下の場所を ~ から書くので, ~ から書いた置き場も置き換える
      const short = root.startsWith(`${home}/`) ? `~${root.slice(home.length)}` : root
      const swap = (text: string) =>
        text
          .replaceAll(`${root}/home`, '~/.ml-fathom')
          .replaceAll(root, '~/data')
          .replaceAll(`${short}/home`, '~/.ml-fathom')
          .replaceAll(short, '~/data')
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (node.nodeValue?.includes(root) || node.nodeValue?.includes(short))
          node.nodeValue = swap(node.nodeValue)
      }
      for (const field of document.querySelectorAll('input, textarea')) {
        const input = field as HTMLInputElement
        input.value = swap(input.value)
        input.placeholder = swap(input.placeholder)
      }
    },
    [work, homedir()],
  )
  await target.screenshot({
    path: path.join(out, file),
    ...(file.endsWith('.jpg') ? { type: 'jpeg' as const, quality: 90 } : {}),
  })
  console.log(name)
}

/**
 * データの画面を, 分析のタブ (③ 詳しく見る欄の中) を開いた形で開き, タブの並びを画面の上に寄せる.
 * URL の ?tab= が分析のタブを指すと, ③ を開いてそのタブを選んで始まる
 */
async function openTab(id: string, tab: string, label: string) {
  await page.goto(`${base}/sources/${id}?tab=${tab}`)
  const selected = page.getByRole('tab', { name: label, selected: true })
  await selected.waitFor({ timeout: 20_000 })
  await page.getByRole('tablist', { name: '分析' }).evaluate((el) => el.scrollIntoView())
}

/** ③ 詳しく見る欄の頭 (注意の気付き) を画面の上に寄せる */
async function showFindings() {
  const findings = page.getByRole('region', { name: '気付き', exact: true }).first()
  await findings.waitFor({ timeout: 20_000 })
  await findings.evaluate((el) => el.scrollIntoView())
}

/** たたんだ欄 (② 調整する, ③ 詳しく見る) を開く. 開いていればそのままにする */
async function openFold(title: RegExp) {
  const toggle = page.getByRole('button', { name: title })
  await toggle.waitFor({ timeout: 20_000 })
  if ((await toggle.getAttribute('aria-expanded')) === 'false') await toggle.click()
}

/** 名前の登録したデータを返す (無ければ場所から登録する) */
async function source(name: string, place?: string): Promise<string> {
  const listed = (await (await page.request.get(`${base}/api/sources`)).json()) as {
    id: string
    name: string
  }[]
  const found = listed.find((entry) => entry.name === name)
  if (found) return found.id
  const created = await page.request.post(`${base}/api/sources`, {
    data: { path: place, name },
  })
  return ((await created.json()) as { id: string }).id
}

// 見本のデータ (表, 時系列, 画像, 文, 点群) を入れる
await page.request.post(`${base}/api/samples`)

// 1. 概要と気付き, 2. 関係 (顧客の解約の表)
const customers = await source('顧客の解約 (表)')
await openTab(customers, 'overview', '概要と気付き')
await showFindings()
await shot(page, 'overview')
await openTab(customers, 'relations', '関係')
await page.locator('canvas').first().waitFor()
await shot(page, 'relations')

// 3. 時系列 (電力の使用量)
const power = await source('電力の使用量 (時系列)')
await openTab(power, 'timeseries', '時系列')
await page.locator('canvas').first().waitFor()
await shot(page, 'timeseries')

// 4. 画像, 5. 点群 (中身を見る)
const shapes = await source('図形 (画像)')
await openTab(shapes, 'samples', '中身を見る')
await shot(page, 'images')
const objects = await source('物体 (点群)')
await openTab(objects, 'samples', '中身を見る')
await page.getByRole('list', { name: '点群' }).getByRole('button').first().click()
await page.locator('canvas').first().waitFor()
await shot(page, 'pointcloud')

// 6. 音声 (1 件ずつの再生と波形)
const sounds = await source('sounds', path.join(work, 'sounds'))
await openTab(sounds, 'samples', '中身を見る')
await page
  .getByRole('list', { name: '音声' })
  .getByRole('button', { name: /low\.wav/ })
  .click()
await page.getByRole('img', { name: /番目の音声の波形/ }).waitFor()
await shot(page, 'audio')

// 7. 問題の設定から始めたデータの画面 (ML-Pathfinder の置き場から選ぶ). 始めると ② 調整する欄が開く
await page.goto(`${base}/`)
await page.locator('summary', { hasText: 'ほかの始め方' }).click()
await page.getByRole('button', { name: '問題から始める', exact: true }).click()
const stored = page.getByRole('list', { name: '保存した問題' })
await stored.getByRole('button', { name: /総菜の問題/ }).click()
await page.getByRole('button', { name: 'この問題から始める' }).click()
await page.getByRole('button', { name: '学習のプロジェクトへ書き出す' }).waitFor()
await shot(page, 'recipe')

// 8. 正解が画像の領域の問題の設定から開く, ファイルの組の書き出し
await page.goto(`${base}/`)
await page.locator('summary', { hasText: 'ほかの始め方' }).click()
await page.getByRole('button', { name: '問題から始める', exact: true }).click()
await stored.getByRole('button', { name: /領域の問題/ }).click()
await page.getByRole('button', { name: 'この問題から始める' }).click()
await page.getByLabel('作った処理の名前').waitFor()
await shot(page, 'pairs')

// 操作ガイドの図 (1600x1000 の JPEG): データを登録, 書き出したデータセットの一覧
await page.setViewportSize({ width: 1600, height: 1000 })
await page.goto(`${base}/`)
await page.getByRole('button', { name: 'データを登録' }).first().click()
await page.getByLabel('フォルダのパス').fill(path.join(work, 'home', 'samples'))
await page.getByRole('button', { name: '移動' }).click()
await page
  .getByRole('list', { name: 'フォルダの中身' })
  .getByRole('button', { name: /customers\.csv/ })
  .click()
await page.getByLabel('読み込み', { exact: true }).waitFor()
await shot(page, 'add', 'guide/add.jpg')
await page.goto(`${base}/sources/${customers}`)
// 目的変数を決めたデータは選ぶ欄が 1 行にたたまれているので, 「変える」で開いてから選ぶ
const target = page.getByRole('combobox', { name: '目的変数' })
const change = page.getByRole('button', { name: '変える', exact: true })
await target.or(change).first().waitFor({ timeout: 20_000 })
if (await change.isVisible()) await change.click()
await target.selectOption('churn')
await openFold(/^調整する/)
await page.getByRole('button', { name: '列の型から手順を作る (下書き)' }).click()
await page.getByText('学習に使う列').first().waitFor({ timeout: 20_000 })
await page.getByLabel('データセットの名前').fill('churn')
await page.getByRole('button', { name: '学習用に書き出す' }).click()
await page
  .getByText(/書き出しました/)
  .first()
  .waitFor()
await page.getByRole('link', { name: 'データセット' }).click()
await page.getByText('churn', { exact: true }).first().waitFor()
await shot(page, 'datasets', 'guide/datasets.jpg')

await browser.close()
