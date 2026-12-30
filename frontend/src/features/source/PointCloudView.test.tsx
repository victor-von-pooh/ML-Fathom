import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { PointsItem } from '../../api/types'
import { ThemeProvider } from '../../lib/theme'
import { PointCloudView } from './PointCloudView'

// 真ん中から前後, 左右, 上下に 1 つずつ置いた点と, 見分けるための色
const DOTS = {
  right: { at: [1, 0, 0], color: [1, 0, 0] },
  left: { at: [-1, 0, 0], color: [2, 0, 0] },
  back: { at: [0, 1, 0], color: [3, 0, 0] },
  front: { at: [0, -1, 0], color: [4, 0, 0] },
  top: { at: [0, 0, 1], color: [5, 0, 0] },
  bottom: { at: [0, 0, -1], color: [6, 0, 0] },
}
type Dot = keyof typeof DOTS

const CLOUD = {
  index: 0,
  points: Object.values(DOTS).flatMap((dot) => dot.at),
  colors: Object.values(DOTS).flatMap((dot) => dot.color),
} as unknown as PointsItem

// 一番新しく描いた図の点 (描いた順. 後のものほど手前)
let drawn: { dot: Dot; x: number; y: number }[] = []

/** 図の中の点の場所 */
const placeOf = (dot: Dot) => drawn.find((one) => one.dot === dot)!

/** 描いた順 (手前ほど大きい) */
const orderOf = (dot: Dot) => drawn.findIndex((one) => one.dot === dot)

/** 操作のあとで描き直されるまで待つ */
async function redrawn(act: () => void) {
  const before = drawn
  act()
  await waitFor(() => expect(drawn).not.toBe(before))
}

beforeEach(() => {
  // jsdom には canvas と ResizeObserver が無いため, 点を描いた場所だけを受け取る
  drawn = []
  const context = {
    fillStyle: '',
    setTransform: () => {
      drawn = []
    },
    fillRect(x: number, y: number) {
      const color = /^rgb\((\d+),/.exec(this.fillStyle)?.[1]
      const names = Object.keys(DOTS) as Dot[]
      if (color) drawn.push({ dot: names[Number(color) - 1]!, x, y })
    },
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as never)
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  )
  HTMLCanvasElement.prototype.setPointerCapture = () => {}
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

/** 点群の図を出し, 初めて描かれるまで待つ */
async function showCloud() {
  render(
    <ThemeProvider>
      <PointCloudView item={CLOUD} label="1 番目の点群" />
    </ThemeProvider>,
  )
  await waitFor(() => expect(drawn).toHaveLength(6))

  return screen.getByRole('img', { name: '1 番目の点群' })
}

test('初めは斜め上から見て、上の点と前の点が手前にある', async () => {
  await showCloud()

  expect(placeOf('top').y).toBeLessThan(placeOf('bottom').y)
  expect(orderOf('top')).toBeGreaterThan(orderOf('bottom'))
  expect(orderOf('front')).toBeGreaterThan(orderOf('back'))
  // 床の手前の点は, 奥の点より下に見える
  expect(placeOf('front').y).toBeGreaterThan(placeOf('back').y)
  expect(placeOf('right').x).toBeGreaterThan(placeOf('left').x)
})

test('手前の点は、ドラッグした指と同じ向きに動く', async () => {
  const canvas = await showCloud()
  const start = placeOf('front')
  fireEvent.pointerDown(canvas, { button: 0, pointerId: 1, clientX: 100, clientY: 100 })

  await redrawn(() => fireEvent.pointerMove(canvas, { pointerId: 1, clientX: 110, clientY: 100 }))
  const moved = placeOf('front')
  expect(moved.x).toBeGreaterThan(start.x + 1)

  await redrawn(() => fireEvent.pointerMove(canvas, { pointerId: 1, clientX: 110, clientY: 110 }))
  expect(placeOf('front').y).toBeGreaterThan(moved.y + 1)
})

test('手前の点は、押した矢印キーの向きに動き、0 で元の向きに戻る', async () => {
  const canvas = await showCloud()
  const start = placeOf('front')

  await redrawn(() => fireEvent.keyDown(canvas, { key: 'ArrowLeft' }))
  const moved = placeOf('front')
  expect(moved.x).toBeLessThan(start.x - 1)

  await redrawn(() => fireEvent.keyDown(canvas, { key: 'ArrowUp' }))
  expect(placeOf('front').y).toBeLessThan(moved.y - 1)

  await redrawn(() => fireEvent.keyDown(canvas, { key: '0' }))
  expect(placeOf('front')).toEqual(start)
})

test('値があれば, 点の色より値の色を先に使い, 数でない値は灰色にする', async () => {
  const fills: string[] = []
  const context = {
    fillStyle: '',
    setTransform: () => {
      fills.length = 0
    },
    fillRect() {
      fills.push(this.fillStyle)
    },
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as never)
  const item = { ...CLOUD, values: [0, 5, 10, null, 0, 0], low: 0, high: 10 }
  render(
    <ThemeProvider>
      <PointCloudView item={item} label="点群" shade="pressure" />
    </ThemeProvider>,
  )
  await waitFor(() => expect(fills.length).toBeGreaterThan(5))
  const dots = fills.slice(-6)
  expect(dots.filter((color) => color === 'hsl(220 70% 50%)')).toHaveLength(3)
  expect(new Set(dots)).toEqual(
    new Set(['hsl(220 70% 50%)', 'hsl(120 70% 50%)', 'hsl(20 70% 50%)', 'hsl(0 0% 60%)']),
  )
  expect(screen.getByRole('img', { name: 'pressure の色。青が 0、赤が 10' })).toBeInTheDocument()

  // 種類の番号は, 番号ごとの色にして, 点の数を並べる
  const labels = [0, 2].map((label) => ({ label, count: label + 1 }))
  const numbered = { ...item, values: [0, 2, 2, null, 0, 0], low: 0, high: 2, labels }
  render(
    <ThemeProvider>
      <PointCloudView item={numbered} label="部位" shade="part" />
    </ThemeProvider>,
  )
  await waitFor(() =>
    expect(new Set(fills.slice(-6))).toEqual(new Set(['#2563eb', '#16a34a', 'hsl(0 0% 60%)'])),
  )
  const list = screen.getByRole('list', { name: 'part の番号ごとの点の数' })
  expect(list).toHaveTextContent('番号 0: 1 点番号 2: 3 点')
})
