import { createContext, useContext } from 'react'

import { sliceParam, type ArrayViewData } from '../components/array-view-utils'
import { errorText, fetchApi } from '../components/common-utils'

import type {
  BesideColumn,
  Candidate,
  CaptureCloudExport,
  DataCheck,
  DatasetSummary,
  ExportResult,
  FinderInfo,
  FinderKind,
  FinderResult,
  GroupCheck,
  GroupChoice,
  GroupExport,
  GroupProblem,
  GroupProjectResult,
  GroupRequest,
  GroupSummary,
  GroupWritten,
  ImageMaskExport,
  Info,
  Listing,
  PairExportResult,
  PreviewResult,
  Profile,
  Recipe,
  Rows,
  ShapeResult,
  Source,
  TargetLength,
  TargetTextPlan,
  ItemPreview,
  PointsItem,
  ProblemCheck,
  ProblemList,
  ProblemPairs,
  ProblemPairsResult,
  ProblemReading,
  ProblemReread,
  ProblemStarted,
  ProblemWritten,
  StageProgress,
  PairSettings,
  ProjectPlace,
  Projection,
  ScatterResult,
  PriceRequest,
  PriceSummary,
  DemandRequest,
  DemandSummary,
  ReactionsExportResult,
  ReactionsResult,
  TrajectorySummary,
  UpliftRequest,
  UpliftSummary,
} from './types'
import type { Names } from '../lib/names'

/** API がエラーを返したときの例外 */
export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

/** エラーの応答から画面の文を作る (本文が JSON でなければ状態の番号と文) */
async function readError(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => undefined)
  return errorText(response.status, response.statusText, body)
}

/** JSON の API を呼ぶ */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchApi(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    throw new ApiError(response.status, await readError(response))
  }
  // 中身の無い応答 (消した場合の 204) は undefined
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  body: JSON.stringify(body),
})

/** 段に分けた問題で選んだ段の名前を送るヘッダー (URL エンコードした名前) */
export const PART_HEADER = 'x-ml-part'

/**
 * API の頭 (単独では `/api`, ML-Studio に載せたときは `/api/data` など) の下に送る呼び出す関数のまとまりを作る
 *
 * @param base - API の頭 (末尾の `/` は無し)
 * @param part - ML-Studio で選んだ段の名前 (段に分けた問題のときだけ. 全ての呼び出しのヘッダーで送る)
 */
export function createApi(base: string, part: string | null = null) {
  // 段を選んでいれば全ての呼び出しに段の名前を足す (サーバーが選んだ段の問題として読む)
  const call = <T>(path: string, init?: RequestInit): Promise<T> =>
    part === null
      ? request<T>(path, init)
      : request<T>(path, {
          ...init,
          headers: { ...init?.headers, [PART_HEADER]: encodeURIComponent(part) },
        })
  return {
    info: () => call<Info>(`${base}/info`),
    // 画面に出す名前の表 (タスク, 前処理の手順, 列の型, データの種類)
    names: () => call<Names>(`${base}/names`),
    browse: (path: string) => call<Listing>(`${base}/browse?path=${encodeURIComponent(path)}`),
    detect: (path: string) => call<Candidate[]>(`${base}/detect`, json('POST', { path })),
    // Finder のダイアログを使えるか (macOS で, 手元の画面から開いたときだけ使える)
    finder: () => call<FinderInfo>(`${base}/finder`),
    // Finder のダイアログを開く (選ぶか閉じるまで返らない)
    chooseInFinder: (kind: FinderKind) =>
      call<FinderResult>(`${base}/finder`, json('POST', { kind })),
    // 開いている Finder のダイアログを閉じる (待っている chooseInFinder は null を返す)
    stopFinder: () => call<{ stopped: boolean }>(`${base}/finder`, { method: 'DELETE' }),
    // 登録する前の確認 (読み込みはしない)
    check: (path: string) => call<DataCheck>(`${base}/check`, json('POST', { path })),
    // 生の CSV の読み方の案 (「読み方を決める」の初めの値)
    /** 読み方の案. 登録したデータの読み方を変えるときは, 選んだ区切り文字と文字コードを渡す */
    shape: (path: string, given: { sep?: string; encoding?: string } = {}) =>
      call<ShapeResult>(`${base}/shape`, json('POST', { path, ...given })),
    listSources: () => call<Source[]>(`${base}/sources`),
    addSamples: () => call<Source[]>(`${base}/samples`, json('POST', {})),
    createSource: (body: {
      path: string
      name?: string
      loader?: string
      options?: Record<string, unknown>
    }) => call<Source>(`${base}/sources`, json('POST', body)),
    updateSource: (
      id: string,
      body: Partial<Pick<Source, 'name' | 'target' | 'loader' | 'options'>>,
    ) => call<Source>(`${base}/sources/${id}`, json('PATCH', body)),
    deleteSource: (id: string) => call<void>(`${base}/sources/${id}`, { method: 'DELETE' }),
    setSourcePart: (id: string, part: string) =>
      call<Source>(`${base}/sources/${id}/part`, json('POST', { part })),
    profile: (id: string, task?: 'anomaly') =>
      call<Profile>(`${base}/sources/${id}/profile${task ? `?task=${task}` : ''}`),
    /** 画像や音声と一緒に置いた表の, 入力データに足せる列 */
    beside: (id: string) => call<{ columns: BesideColumn[] }>(`${base}/sources/${id}/beside`),
    /** 2 つの列の散布図. 列を省くと, 分析の結果から最初の組を選ぶ (color は空で色分けしない) */
    scatter: (id: string, pair?: { x: string; y: string; color: string }) =>
      call<ScatterResult>(
        `${base}/sources/${id}/scatter${pair ? `?${new URLSearchParams(pair).toString()}` : ''}`,
      ),
    /** 表の 1 行を 2 次元に縮めた図 */
    projection: (id: string) => call<Projection>(`${base}/sources/${id}/projection`),
    trajectory: (id: string) => call<TrajectorySummary>(`${base}/sources/${id}/trajectory`),
    reactions: (id: string) => call<ReactionsResult>(`${base}/sources/${id}/reactions`),
    exportReactions: (id: string, overwrite: boolean) =>
      call<ReactionsExportResult>(
        `${base}/sources/${id}/export_reactions`,
        json('POST', { overwrite }),
      ),
    uplift: (id: string, body: UpliftRequest) =>
      call<UpliftSummary>(`${base}/sources/${id}/uplift`, json('POST', body)),
    price: (id: string, body: PriceRequest) =>
      call<PriceSummary>(`${base}/sources/${id}/price`, json('POST', body)),
    demand: (id: string, body: DemandRequest) =>
      call<DemandSummary>(`${base}/sources/${id}/demand`, json('POST', body)),
    groups: (id: string, body: GroupRequest) =>
      call<GroupSummary>(`${base}/sources/${id}/groups`, json('POST', body)),
    exportGroups: (id: string, body: GroupExport) =>
      call<PairExportResult>(`${base}/sources/${id}/export_groups`, json('POST', body)),
    groupProblem: (id: string) => call<GroupProblem>(`${base}/sources/${id}/group_problem`),
    checkGroupProblem: (id: string, group: GroupChoice) =>
      call<GroupCheck>(`${base}/sources/${id}/group_problem/check`, json('POST', { group })),
    writeGroupProblem: (id: string, group: GroupChoice, version: string) =>
      call<GroupWritten>(
        `${base}/sources/${id}/group_problem/write`,
        json('POST', { group, version }),
      ),
    exportGroupProject: (id: string, overwrite: boolean) =>
      call<GroupProjectResult>(
        `${base}/sources/${id}/export_group_project`,
        json('POST', { overwrite }),
      ),
    rows: (
      id: string,
      params: {
        offset: number
        limit: number
        sort?: string
        descending?: boolean
        query?: string
      },
    ) => {
      const search = new URLSearchParams()
      for (const [key, value] of Object.entries(params)) {
        if (value !== undefined && value !== '') search.set(key, String(value))
      }
      return call<Rows>(`${base}/sources/${id}/rows?${search.toString()}`)
    },
    itemUrl: (id: string, index: number) => `${base}/sources/${id}/items/${index}`,
    item: <T>(id: string, index: number) => call<T>(`${base}/sources/${id}/items/${index}`),
    /** 1 件の点群と, 色分けに使う点ごとの値 (part は 1 点の値の番号. null は大きさ) */
    shadedPoints: (id: string, index: number, shade: string, part: number | null) => {
      const search = new URLSearchParams({ shade, ...(part !== null && { part: String(part) }) })
      return call<PointsItem>(`${base}/sources/${id}/items/${index}?${search.toString()}`)
    },
    itemAudioUrl: (id: string, index: number) => `${base}/sources/${id}/items/${index}/audio`,
    /** 件と組にした画像か音声 (column は相手の場所の列) */
    partnerUrl: (id: string, index: number, column: string) =>
      `${base}/sources/${id}/items/${index}?${new URLSearchParams({ column }).toString()}`,
    partner: <T>(id: string, index: number, column: string) =>
      call<T>(`${base}/sources/${id}/items/${index}?${new URLSearchParams({ column }).toString()}`),
    partnerAudioUrl: (id: string, index: number, column: string) =>
      `${base}/sources/${id}/items/${index}/audio?${new URLSearchParams({ column }).toString()}`,
    /** 数値の配列の 1 件の, 入力か正解の 1 つのチャンネルと切り口 */
    itemArray: (
      id: string,
      index: number,
      view: { side: 'input' | 'target'; channel: number; slice: number[] },
    ) => {
      const search = new URLSearchParams({ side: view.side, channel: String(view.channel) })
      if (view.slice.length > 0) search.set('slice', sliceParam(view.slice))
      return call<ArrayViewData>(`${base}/sources/${id}/items/${index}/array?${search.toString()}`)
    },
    captureFrameUrl: (
      id: string,
      index: number,
      frame: number,
      layer: 'image' | 'depth' | 'confidence',
      size: number,
    ) => `${base}/sources/${id}/items/${index}/frames/${frame}?layer=${layer}&size=${size}`,
    captureCloud: (id: string, index: number) =>
      call<PointsItem>(`${base}/sources/${id}/items/${index}/cloud`),
    recipe: (id: string) => call<Recipe>(`${base}/sources/${id}/recipe`),
    saveRecipe: (id: string, recipe: Recipe) =>
      call<Recipe>(`${base}/sources/${id}/recipe`, json('PUT', { recipe })),
    saveUndecided: (id: string, decisions: { id: string; title: string }[]) =>
      call<{ undecided: { id: string; title: string }[]; changed: boolean }>(
        `${base}/sources/${id}/undecided`,
        json('PUT', { decisions }),
      ),
    preview: (id: string, recipe: Recipe, upto: number) =>
      call<PreviewResult>(`${base}/sources/${id}/preview`, json('POST', { recipe, upto })),
    targetLength: (id: string, params: Omit<TargetTextPlan, 'length'>) =>
      call<TargetLength>(`${base}/sources/${id}/target_length`, json('POST', params)),
    itemPreview: (
      id: string,
      recipe: Recipe,
      count = 8,
      // 数値の配列だけ. 前と後を見せるチャンネルと切り口
      view?: { channel: number; slice: number[] },
    ) =>
      call<ItemPreview>(
        `${base}/sources/${id}/item_preview`,
        json('POST', { recipe, count, ...view }),
      ),
    exportDataset: (id: string, recipe: Recipe, name: string, overwrite: boolean) =>
      call<ExportResult>(`${base}/sources/${id}/export`, json('POST', { recipe, name, overwrite })),
    datasets: () => call<DatasetSummary[]>(`${base}/datasets`),
    exportImageMasks: (body: ImageMaskExport) =>
      call<PairExportResult>(`${base}/datasets/image_masks`, json('POST', body)),
    exportCaptureClouds: (body: CaptureCloudExport) =>
      call<PairExportResult>(`${base}/datasets/capture_clouds`, json('POST', body)),
    problems: () => call<ProblemList>(`${base}/problems`),
    progress: (problem: string) =>
      call<StageProgress>(`${base}/progress?problem=${encodeURIComponent(problem)}`),
    project: (id: string) => call<ProjectPlace>(`${base}/sources/${id}/project`),
    // undecided は書き出すときに残っている決めてほしいこと (進捗が, 残したまま書き出した
    // データセットを, 書き出し直すまで済みにしないため)
    exportProject: (
      id: string,
      recipe: Recipe,
      overwrite: boolean,
      undecided: { id: string; title: string }[],
    ) =>
      call<ExportResult>(
        `${base}/sources/${id}/export_project`,
        json('POST', { recipe, overwrite, undecided }),
      ),
    startFromProblem: (path: string) =>
      call<ProblemStarted>(`${base}/problems/start`, json('POST', { path })),
    problemPairs: (path: string) =>
      call<ProblemPairs>(`${base}/problems/pairs?path=${encodeURIComponent(path)}`),
    exportProblemPairs: (body: {
      path: string
      version: string
      export: PairSettings
      overwrite: boolean
      /** 外を指すリンクの先も写すか (問題の設定には反映さない) */
      follow_links: boolean
    }) => call<ProblemPairsResult>(`${base}/problems/pairs/export`, json('POST', body)),
    problemReading: (id: string) => call<ProblemReading>(`${base}/sources/${id}/problem/reading`),
    problemRecipe: (id: string) =>
      call<{ recipe: Recipe | null }>(`${base}/sources/${id}/problem/recipe`),
    rereadProblem: (id: string) =>
      call<ProblemReread>(`${base}/sources/${id}/problem/reread`, json('POST', {})),
    checkProblem: (id: string, recipe: Recipe) =>
      call<ProblemCheck>(`${base}/sources/${id}/problem/check`, json('POST', { recipe })),
    writeProblem: (
      id: string,
      recipe: Recipe,
      choices: Record<string, 'known' | 'drop' | 'unknown'>,
      version?: string,
    ) =>
      call<ProblemWritten>(
        `${base}/sources/${id}/problem/write`,
        json('POST', { recipe, choices, version }),
      ),
  }
}

/** 呼び出す関数のまとまりの型 */
export type Api = ReturnType<typeof createApi>

/** 単独の頭 `/api` の関数のまとまり (ルートの部品の外の既定. 画面の部品は useApi を使う) */
export const api: Api = createApi('/api')

/** ルートの部品が決めた呼び出す関数のまとまり (部品の外では単独の頭 `/api`) */
export const ApiContext = createContext<Api>(api)

/** ルートの部品が決めた API の頭の下に送る呼び出す関数のまとまりを使う */
export function useApi(): Api {
  return useContext(ApiContext)
}
