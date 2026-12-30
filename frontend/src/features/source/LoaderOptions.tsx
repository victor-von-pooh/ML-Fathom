import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Settings2 } from 'lucide-react'
import { useId, useRef, useState } from 'react'

import { useApi } from '../../api/client'
import type { LoaderInfo, Source } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { clearDraft } from '../../lib/drafts'
import { putSource } from '../../lib/sourceCache'
import { loaderName, optionName } from '../../lib/stepNames'
import { shapeGiven } from '../../lib/reshape'
import { useStage } from '../../lib/stage'

// 「読み方」で選ぶ設定 (ここでは出さない)
const READ_AS = new Set(['kind', 'time_column', 'text_column'])

// 表に整える設定 (ML-EDA の csv). 「読み方を決める」(「データを登録」と, 問題の設定の段階
// (ML-Pathfinder) にある) で選ぶので, ここでは出さずにそのまま残す (列の番号の並びや作る列の辞書を JSON で書かせないため)
const SHAPED = new Set(['header_row', 'data_start', 'columns', 'names', 'headers', 'derive'])

// 整数と null を値として読む設定 (それ以外は書いたとおりの文字)
const NUMERIC = new Set(['header', 'sheet'])

// ロボットの実演の記録の読み込み (ML-EDA の読み込みの名前)
const DEMONSTRATION_LOADER = 'lerobot'

// 真偽を選ぶ設定 (空は読み込みの既定. 取り違えた文字を送らないように選ばせる)
const BOOLEAN = new Set(['digest', 'extra_arrays', 'follow_links', 'split_frames'])

// 1 つの .npz の, 入力と正解のほかの配列も 1 件ごとに読む設定 (フォルダの組と同じ読み方になる)
const EXTRA_ARRAYS = 'extra_arrays'

// 録音を区間に分ける長さの設定. 分けるかが変わると, 保存したレシピの分割も替わる
const SOUND_PARTS = 'split_seconds'

// 学習に使うデータでは決めない設定. 録音の区間を重ねるのは, 学習したモデルの答えを 1 本の音につなぐとき
// だけで, 学習で重ねても同じ音が増えるだけになる (設定に書いてあれば, 外せるように出す)
const INFERENCE_ONLY = new Set(['split_overlap'])

// チャンネルの軸の設定 (数値の配列. ML-EDA の input_axis と target_axis) の選び方. 値と画面の名前
const AXIS_CHOICES: [string, string][] = [
  ['none', '無い'],
  ['first', '先頭の軸'],
  ['last', '最後の軸'],
]
const AXIS_KEYS = new Set(['input_axis', 'target_axis'])

// 画像と音声と配列のフォルダの分け方の選び方 (ML-EDA の FOLDER_WAYS と同じ値と名前). フォルダの
// 名前をクラスにするか, 名前の 1 か所だけが違うファイルを組にするか. 組は違う所を推定し, 推定が違った
// ときに, 続く 2 つから選ぶ
const FOLDER_CHOICES: [string, string][] = [
  ['class', 'クラス'],
  ['pair', '組'],
  ['pair_folder', '組 (フォルダごとに種類が違う)'],
  ['pair_file', '組 (ファイル名ごとに種類が違う)'],
]

// 画像か音声の組に, 種類の違うファイル (左右の写真と点群など) も全て足す分け方 (ML-EDA の EVERY_WAY と
// EVERY_NAME と同じ値と名前). 前の版の ML-EDA には無いので, 設定の説明に値があるときだけ出す
const EVERY_CHOICE: [string, string] = ['pair_all', '組 (種類の違うファイルも全て)']

// 数値の配列のフォルダだけの分け方 (全ての件を 1 つにまとめた .npy を, 配列ごとに置いたもの). 画像と音声の
// 読み込みでは使えないので出さない
const ARRAY_FOLDER_CHOICES: [string, string][] = [...FOLDER_CHOICES, ['stacked', 'まとめた配列']]

// 件ごとに長さの違う配列をそろえるときの, 短い件の後ろの埋め方と, 長い件の残す所の選び方 (ML-EDA の
// FILLS と CUTS と同じ値). データの気付きは「zero と書くと」のように値で直し方を伝えるので, 値も並べる
const LENGTH_CHOICES: Record<string, [string, string][]> = {
  length_fill: [
    ['mean', 'その件の平均 (mean)'],
    ['zero', '0 (zero)'],
    ['edge', '端の値 (edge)'],
  ],
  length_cut: [
    ['start', '先頭 (start)'],
    ['center', '真ん中 (center)'],
  ],
}

// 入力と正解にする配列の設定
const ARRAY_KEYS = new Set(['input', 'target'])

// 真と偽に読む文字 (ML-EDA の option_flag と同じ. 大文字と小文字, 前後の空白は区別しない)
const TRUE_WORDS = new Set(['true', '1', 'yes', 'on'])
const FALSE_WORDS = new Set(['false', '0', 'no', 'off', ''])

/**
 * 保存した真偽の設定を選ぶ欄の値にする (ML-EDA と同じ読み方. null は偽, 数は 0 だけが偽.
 * 知らない文字は書いてある文字のまま)
 */
function flagText(value: unknown): string {
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (value === null) return 'false'
  if (typeof value === 'number') return value === 0 ? 'false' : 'true'
  if (typeof value === 'string') {
    const word = value.trim().toLowerCase()
    if (TRUE_WORDS.has(word)) return 'true'
    if (FALSE_WORDS.has(word)) return 'false'
    return value
  }
  return JSON.stringify(value)
}

/** 保存した値を欄の文字にする (並びや辞書は JSON. 真偽の設定は flagText) */
function toText(key: string, value: unknown): string {
  if (value === undefined) return ''
  if (BOOLEAN.has(key)) return flagText(value)
  if (value === null) return 'null'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

/** 欄の文字を値にする (空は省略. 区切り文字の \t はタブ. sheets はシートの名前) */
function toValue(key: string, text: string, previous: unknown, sheets: string[]): unknown {
  if (text === '') return undefined
  // 真偽の設定の知らない文字は, 書いてあったとおりに戻す
  if (BOOLEAN.has(key)) return text === 'true' ? true : text === 'false' ? false : text
  if (typeof previous === 'object' && previous !== null) {
    try {
      return JSON.parse(text) as unknown
    } catch {
      return text
    }
  }
  // 数の名前のシート (2020 など) は名前のまま
  if (key === 'sheet' && sheets.includes(text)) return text
  if (NUMERIC.has(key)) {
    if (text.trim() === 'null') return null
    if (/^-?\d+$/.test(text.trim())) return Number(text.trim())
    return text
  }
  if (key === 'sep') return text.replace(/\\t/g, '\t')
  return text
}

/** 読み込みの設定 (Excel のシート, 区切り文字, 文字コードなど) を変える */
export function LoaderOptions({
  source,
  loader,
  sheets = [],
  arrays = [],
  kinds = false,
}: {
  source: Source
  loader?: LoaderInfo
  /** Excel のシートの名前 (分析の概要から. 数の名前のシートを番号と取り違えない) */
  sheets?: string[]
  /** 入力と正解に選べる配列の名前 (分析の結果の items の candidates) */
  arrays?: string[]
  /** 1 件に 2 種類以上の配列がそろう組として読んだか (arrays が配列の種類の名前になる) */
  kinds?: boolean
}) {
  const api = useApi()
  const queryClient = useQueryClient()
  // 読み方は前処理の後の列の型を変えるので, ML-Studio に進みを読み直してもらう
  const { onProgressChange } = useStage()
  const id = useId()
  const box = useRef<HTMLDivElement>(null)
  // 表に整える設定で読んでいるか (読み方を決めた CSV). header は表に整える設定と一緒には
  // 使えない (ML-EDA のエラー) ので, そのときは出さない
  // 同じ名前の設定を持つ他の読み込み (npy の columns) は今までどおり出す
  const csv = loader?.name === 'csv'
  const shaped = csv && Object.keys(source.options).some((key) => SHAPED.has(key))
  // header を隠すのは, ML-EDA が表に整える読み方で読むときだけ (作る列だけなら header は効く)
  const given = csv && shapeGiven(source.options)
  const keys = Object.keys(loader?.options ?? {}).filter(
    (key) =>
      !READ_AS.has(key) &&
      !(csv && SHAPED.has(key)) &&
      !(given && key === 'header') &&
      !(INFERENCE_ONLY.has(key) && source.options[key] === undefined),
  )
  const initial = Object.fromEntries(keys.map((key) => [key, toText(key, source.options[key])]))
  const [open, setOpen] = useState(false)
  const [texts, setTexts] = useState<Record<string, string>>(initial)
  const close = () => {
    setOpen(false)
    // 閉じたら設定を開くボタンに戻る
    box.current?.querySelector('button')?.focus()
  }
  const save = useMutation({
    mutationFn: () => {
      // 変えた欄だけを書き換え, 空にした欄は設定から外す (読み込みの既定)
      const options: Record<string, unknown> = { ...source.options }
      for (const key of keys) {
        if (texts[key] === initial[key]) continue
        const value = toValue(key, texts[key] ?? '', source.options[key], sheets)
        if (value === undefined) delete options[key]
        else options[key] = value
      }
      return api.updateSource(source.id, { options })
    },
    onSuccess: (updated) => {
      clearDraft(source.id)
      // 一覧を読み直す前に開き直しても, 新しい設定で開くようにする
      putSource(queryClient, updated)
      void queryClient.invalidateQueries({
        predicate: (query) => query.queryKey[0] === 'sources' || query.queryKey[1] === source.id,
      })
      // 列の変わったデータに前のレシピを当てないように, 読み直すまで前のレシピを出さない
      if (
        updated.loader === DEMONSTRATION_LOADER ||
        keys.includes('folders') ||
        keys.includes(EXTRA_ARRAYS)
      ) {
        void queryClient.resetQueries({ queryKey: ['recipe', source.id] })
      }
      onProgressChange()
      close()
    },
  })
  if (keys.length === 0) return null
  // 組の分け方を変えたら, 今の種類の名前は読み直した後には無いことがあるので, 選んであった名前を
  // 外し, 読み込み直してから選んでもらう
  const regrouped = kinds && texts.folders !== initial.folders
  const change = (key: string, value: string) => {
    const next = { ...texts, [key]: value }
    if (kinds && key === 'folders') {
      for (const name of ARRAY_KEYS) {
        const kept = initial[name] ?? ''
        if (arrays.includes(kept)) next[name] = value === initial.folders ? kept : ''
      }
    }
    setTexts(next)
  }
  // 選ぶ形の設定の選択肢 (数値の配列の入力と正解の配列の名前, チャンネルの軸, 長さのそろえ方, フォルダの
  // 分け方). 無ければ文字で書く
  const choicesOf = (key: string): [string, string][] | null => {
    if (AXIS_KEYS.has(key)) return AXIS_CHOICES
    if (key in LENGTH_CHOICES) return LENGTH_CHOICES[key]!
    if (key === 'folders') {
      if (loader?.name === 'array_folder') return ARRAY_FOLDER_CHOICES
      const every = loader?.options.folders?.includes(EVERY_CHOICE[0])
      return every ? [...FOLDER_CHOICES, EVERY_CHOICE] : FOLDER_CHOICES
    }
    if (ARRAY_KEYS.has(key) && (loader?.name === 'array_file' || kinds) && arrays.length > 0) {
      return regrouped ? [] : arrays.map((name) => [name, name])
    }
    return null
  }
  return (
    <div ref={box} className="relative">
      <Button
        icon={Settings2}
        aria-expanded={open}
        aria-controls={`${id}-form`}
        onClick={() => {
          setTexts(initial)
          save.reset()
          setOpen(!open)
        }}
      >
        読み込みの設定
      </Button>
      {open && (
        <form
          id={`${id}-form`}
          aria-label="読み込みの設定"
          onSubmit={(event) => {
            event.preventDefault()
            save.mutate()
          }}
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              event.preventDefault()
              close()
            }
          }}
          className="absolute left-0 z-20 mt-1 w-[min(24rem,calc(100vw-5rem))] space-y-2 rounded-xl border border-line bg-surface p-3 shadow-lg"
        >
          <p className="text-xs text-ink-3">
            {loader ? `「${loaderName(loader.name)}」の` : ''}読み込みの設定。空の欄は読み込みの既定
            (推定か最初のシートなど) です。 区切り文字のタブは \t、シートの番号は数 (0 が最初)
            で入れます。シートの名前が数のときは、名前のまま入れてください。
          </p>
          {shaped && (
            <p className="text-xs text-ink-3">
              列の名前の行、使う列、列の名前、作る列は、「読み方を決める」で決めたまま読みます。
            </p>
          )}
          {loader?.name === DEMONSTRATION_LOADER && (
            <p className="text-xs text-ink-3">
              {`「${optionName('chunk')}」か「${optionName('cameras')}」を変えると、正解か入力の列が変わるので、保存したレシピは初めのレシピに戻ります。`}
            </p>
          )}
          {keys.includes('folders') && (
            <p className="text-xs text-ink-3">
              {kinds
                ? `「${optionName('folders')}」「${optionName('input')}」「${optionName('target')}」を変えると、学習に使う配列が変わるので、保存したレシピは初めのレシピに戻ります。${regrouped ? '入力と正解の配列は、読み込み直した後に選びます。' : ''}`
                : `「${optionName('folders')}」を変えると、データの件数と列が変わるので、保存したレシピは初めのレシピに戻ります。`}
            </p>
          )}
          {keys.includes(EXTRA_ARRAYS) && (kinds || arrays.length > 1) && (
            <p className="text-xs text-ink-3">
              {kinds
                ? `「${optionName(EXTRA_ARRAYS)}」「${optionName('input')}」「${optionName('target')}」を変えると、学習に使う配列が変わるので、保存したレシピは初めのレシピに戻ります。`
                : `「${optionName(EXTRA_ARRAYS)}」を true にすると、入力と正解のほかの配列も 1 件ごとに書き出し、学習の式で一緒に使えます。学習に使う配列が変わるので、保存したレシピは初めのレシピに戻ります。`}
            </p>
          )}
          {keys.includes(SOUND_PARTS) && (
            <p className="text-xs text-ink-3">
              {`「${optionName(SOUND_PARTS)}」に秒数を入れると、長い録音を短い区間に分けて、1 区間を 1 件として学習できます。保存したレシピの分割が 1 件ずつなら、録音ごとに変わります。`}
            </p>
          )}
          {keys.map((key, index) => (
            <div
              key={key}
              className="grid grid-cols-[minmax(0,1fr)] items-start gap-1 text-sm sm:grid-cols-[6rem_minmax(0,1fr)] sm:gap-2"
            >
              <label htmlFor={`${id}-${key}`} title={key} className="text-xs sm:pt-1">
                {optionName(key)}
              </label>
              <span>
                {BOOLEAN.has(key) ? (
                  <select
                    id={`${id}-${key}`}
                    value={texts[key] ?? ''}
                    autoFocus={index === 0}
                    aria-describedby={`${id}-${key}-help`}
                    onChange={(event) => change(key, event.target.value)}
                    className="h-8 w-full rounded border border-line bg-surface px-2 font-mono text-sm"
                  >
                    <option value="">既定</option>
                    <option value="true">true</option>
                    <option value="false">false</option>
                    {/* 保存した知らない値も, 選んだまま見せる (ML-EDA が理由を返す) */}
                    {!['', 'true', 'false'].includes(initial[key] ?? '') && (
                      <option value={initial[key]}>{initial[key]}</option>
                    )}
                  </select>
                ) : choicesOf(key) ? (
                  <select
                    id={`${id}-${key}`}
                    value={texts[key] ?? ''}
                    autoFocus={index === 0}
                    aria-describedby={`${id}-${key}-help`}
                    onChange={(event) => change(key, event.target.value)}
                    className="h-8 w-full rounded border border-line bg-surface px-2 font-mono text-sm"
                  >
                    <option value="">既定</option>
                    {choicesOf(key)!.map(([value, name]) => (
                      <option key={value} value={value}>
                        {name}
                      </option>
                    ))}
                    {/* 保存した選択肢に無い値も, 選んだまま見せる (読み込みが理由を返す) */}
                    {!['', ...choicesOf(key)!.map(([value]) => value)].includes(
                      initial[key] ?? '',
                    ) &&
                      !(regrouped && arrays.includes(initial[key] ?? '')) && (
                        <option value={initial[key]}>{initial[key]}</option>
                      )}
                  </select>
                ) : (
                  <input
                    id={`${id}-${key}`}
                    value={texts[key] ?? ''}
                    autoFocus={index === 0}
                    aria-describedby={`${id}-${key}-help`}
                    onChange={(event) => change(key, event.target.value)}
                    className="h-8 w-full rounded border border-line bg-surface px-2 font-mono text-sm"
                  />
                )}
                <span id={`${id}-${key}-help`} className="text-xs text-ink-3">
                  {loader?.options[key]}
                </span>
              </span>
            </div>
          ))}
          {save.error && <ErrorBox error={save.error} />}
          <div className="flex justify-end gap-2">
            <Button type="button" onClick={close}>
              やめる
            </Button>
            <Button type="submit" variant="primary" disabled={save.isPending}>
              読み込み直す
            </Button>
          </div>
        </form>
      )}
    </div>
  )
}
