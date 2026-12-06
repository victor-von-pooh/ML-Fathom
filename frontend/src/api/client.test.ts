import { afterEach, expect, test, vi } from 'vitest'

import { ApiError, createApi, request } from './client'

afterEach(() => {
  vi.unstubAllGlobals()
})

/** エラーの応答を 1 つ返す fetch に差し替える */
function respond(response: Response) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => response),
  )
}

test('入力の検証のエラー (422) は欄ごとに 1 行の文にする', async () => {
  respond(
    Response.json(
      { detail: [{ loc: ['body', 'path'], msg: 'Field required' }] },
      { status: 422, statusText: 'Unprocessable Entity' },
    ),
  )
  const error = await request('/api/sources').catch((caught: unknown) => caught)
  expect(error).toBeInstanceOf(ApiError)
  expect((error as ApiError).status).toBe(422)
  expect((error as ApiError).message).toBe('path: Field required')
})

test('画面の文 message がある形はその文, 本文が JSON でなければ状態の番号と文', async () => {
  respond(Response.json({ detail: { message: '問題が他で変わりました' } }, { status: 409 }))
  await expect(request('/api/x')).rejects.toThrow('問題が他で変わりました')
  respond(new Response('oops', { status: 502, statusText: 'Bad Gateway' }))
  await expect(request('/api/x')).rejects.toThrow('502 Bad Gateway')
})

test('段を選んでいれば, 全ての呼び出しに段の名前をヘッダーで送る', async () => {
  const fetchMock = vi.fn(async () => Response.json([]))
  vi.stubGlobal('fetch', fetchMock)
  await createApi('/api/data', '天気').listSources()
  await createApi('/api/data').listSources()
  const headers = (call: unknown[]) => (call[1] as RequestInit).headers as Record<string, string>
  expect(headers(fetchMock.mock.calls[0] as unknown[])['x-ml-part']).toBe(
    encodeURIComponent('天気'),
  )
  expect(headers(fetchMock.mock.calls[1] as unknown[])['x-ml-part']).toBeUndefined()
})
