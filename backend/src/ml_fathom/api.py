import json
import logging
import math
import os
import re
import threading
import time
import wave
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import ml_eda
import ml_quest
import ml_quest.verdict
import numpy as np
import pandas as pd
import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from ml_eda import ITEM_STEPS, frame_view
from pydantic import BaseModel, Field

from ml_fathom import finder
from ml_fathom.array_kinds import kind_columns, kinds_view
from ml_fathom.array_target import (
    array_item,
    array_names,
    array_pairs,
    target_array,
    target_array_column,
)
from ml_fathom.array_view import array_view, parse_slice
from ml_fathom.audio_target import target_audio, target_audio_columns
from ml_fathom.beside import beside_columns
from ml_fathom.datasets import dataset_summary, items_model
from ml_fathom.formula import (
    fitting_findings,
    fitting_notes,
    text_columns,
    unit_changes,
    unused_columns,
)
from ml_fathom.items import (
    audio_rate,
    audio_response,
    capture_layer,
    features_view,
    item_response,
    item_view,
    mark_local,
    png_response,
    points_response,
)
from ml_fathom.jsonable import to_json
from ml_fathom.parts import part_index, project_records, started_as
from ml_fathom.samples import sample_target, write_samples
from ml_fathom.segment_target import target_segments
from ml_fathom.series import as_names, series_question, series_refusal
from ml_fathom.sound_parts import (
    FIRST_SPLIT,
    fitted_split,
    parts_changed,
    split_change,
)
from ml_fathom.store import SourceStore
from ml_fathom.text_target import target_text, text_target_at
from ml_fathom.trajectories import (
    TRAJECTORY_KIND,
    TRAJECTORY_LOADER,
    TRAJECTORY_SCORE,
    may_be_trajectory,
    read_summary,
    trajectory_files,
)
from ml_fathom.unexpected import message_of
from ml_fathom.usage import decisive_columns, effective_task

# ログ
LOGGER = logging.getLogger(__name__)

# 頭なしの router (頭は mount する側が決める)
router = APIRouter()

# 見本を書いて登録する処理を 1 つずつにする鍵
SAMPLES_LOCK = threading.Lock()

# ファイルの変化を調べた結果を使い回す秒数と, 場所ごとの (時刻, 結果)
STAMP_SECONDS = 3.0
STAMPS: dict[str, tuple[float, list[Any]]] = {}

# 読み込んだデータと分析の結果をキャッシュする数
CACHE_SIZE = 8

# 表の中身として一度に返す行の上限
MAX_ROWS = 500

# データセットの書き出しを 1 つずつにする鍵 (同じ名前の一時ディレクトリを
# 2 つの書き出しが同時に使わないように)
EXPORT_LOCK = threading.Lock()

# Finder のダイアログを 1 つずつにする鍵
FINDER_LOCK = threading.Lock()

# Finder のダイアログを使えないときに画面に出す文
FINDER_UNAVAILABLE = ("Finder のダイアログはこの環境では使えません。"
                      "一覧かパスで選んでください。")

# ファイルの組の書き出しの項目ごとに, 画面で選べる中身の手順 (登録簿の
# 種類と手順の名前). かけた後もその項目のファイルの形に収まるもので,
# ML-EDA の書き出しが受け付けるもの. 領域は画像の resize から ML-EDA が
# 決めるので無し
PAIR_STEPS: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "image_masks": {"image": ("image", ("resize", "grayscale", "rgb"))},
    "capture_clouds": {
        "capture": ("image", ("resize", "grayscale", "rgb")),
        "cloud": ("pointcloud", ("sample_points",)),
    },
}

# 上の項目では選べない引数. 元の数の縮め方は, 元の数にする手順と組で使うもので, フ
# ァイルに残す項目に書くと ML-EDA がエラーにする
PAIR_UNUSED: dict[str, tuple[str, ...]] = {"resize": ("method",)}

# 中身の手順の引数の上限 (手順を中身にかける前に確かめる. 大きすぎる値で
# 手元の計算機の記憶を使い切らないように. 同じ名前の引数はどの手順でも
# 同じ上限. 画像の辺は 4096 画素, 点の数は 100 万点, 音声の標本化の周波数
# は 192000 Hz, 長さは 600 秒, チャンネルは 32, 語彙の大きさと文の長さは
# 65536 まで)
STEP_LIMITS: dict[str, int | float] = {
    "width": 4096, "height": 4096, "points": 1_000_000,
    "rate": 192_000, "seconds": 600, "channels": 32,
    "max_tokens": 65_536, "length": 65_536,
}

# 書き出しの項目 (item_steps のキー) の, データセットの説明の項目の種類
# (エラーメッセージの名前を ML-EDA の ENTRY_KIND_NAMES から引くため)
ENTRY_KINDS: dict[str, str] = {
    "image": "image", "capture": "capture", "cloud": "point_cloud",
}


class Cache:
    def __init__(self, size: int):
        # キャッシュする数を保存
        self.size = size
        self.items: OrderedDict[str, Any] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: str) -> Any:
        """
        キャッシュした値を返す関数

        Parameters
        ----------
        key: str
            鍵

        Returns
        ----------
        value: Any
            値, 無ければ None
        """
        # 使ったものを新しい側に移す
        with self.lock:
            value = self.items.get(key)
            if value is not None:
                self.items.move_to_end(key)

        return value

    def put(self, key: str, value: Any) -> None:
        """
        値をキャッシュする関数 (多くなったら古いものから捨てる)

        Parameters
        ----------
        key: str
            鍵
        value: Any
            値

        Returns
        ----------
        None
        """
        # 上限を超えたら古いものを捨てる
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)


# 異常の検知を分析し, 問題の設定から始められる表の種類 (ML-EDA の異常の
# 検知が読むもの. 日時の列を見つけた表も中身は表なので timeseries も)
ANOMALY_KINDS = ("table", "timeseries")

# ロボットの実演の記録 (LeRobot の形のフォルダ) の, ML-EDA の読み込みの名前
DEMONSTRATION_LOADER = "lerobot"

# 読み込んだデータと分析の結果
DATA_CACHE = Cache(CACHE_SIZE)
PROFILE_CACHE = Cache(CACHE_SIZE * 4)

# 多視点の撮影の 1 件の中身 (各枚の場所と姿勢. 1 枚ずつの要求で読み直さ
# ないように)
CAPTURE_CACHE = Cache(CACHE_SIZE * 4)

# 記録した軌跡の要約
TRAJECTORY_CACHE = Cache(CACHE_SIZE * 4)

# レシピで前処理した後に学習に使う列に残る, 数値でない列 (names) と欠損の
# 残る列 (missing). 前と後の様子の注意, 書き出しの断り, 進みの次にすること
# で同じ結果を使う. 前処理の失敗も両方を None にしてキャッシュする
TEXT_CACHE = Cache(CACHE_SIZE * 4)

# 元の表で目的変数を決める列をキャッシュする (読み込んだ結果の鍵, 目的変数, タスク,
# 調べ方に関わる手順ごと. 問題のカードの確認と, 学習に使う列の確認で使い回す)
DECISIVE_CACHE = Cache(CACHE_SIZE * 4)

# 学習に使う列を持つデータの種類 (他は中身の配列を使い, 列が必ず空)
FEATURE_KINDS = ("table", "timeseries")


class SourceCreate(BaseModel):
    path: str = Field(description="ファイルかディレクトリ (~ から書ける)")
    name: Optional[str] = Field(None, description="表示の名前")
    loader: Optional[str] = Field(None, description="読み込み (省略で推定)")
    options: dict[str, Any] = Field(default_factory=dict)


class SourceUpdate(BaseModel):
    name: Optional[str] = None
    target: Optional[str] = None
    loader: Optional[str] = None
    options: Optional[dict[str, Any]] = None


class DetectRequest(BaseModel):
    path: str


class FinderRequest(BaseModel):
    kind: Literal["file", "folder"]


class ShapeRequest(BaseModel):
    path: str
    # 登録したデータの読み込みの設定で選んだ区切り文字と文字コード (新しく
    # 登録するときは無い)
    sep: Optional[str] = None
    encoding: Optional[str] = None


class RecipeBody(BaseModel):
    recipe: dict[str, Any]


class Undecided(BaseModel):
    id: str = Field(max_length=200, description="決めてほしいことの目印")
    title: str = Field(max_length=500, description="画面に出す題")


class UndecidedBody(BaseModel):
    decisions: list[Undecided] = Field(max_length=100)


class PreviewRequest(BaseModel):
    recipe: dict[str, Any]
    upto: int = Field(ge=0)


class ItemPreviewRequest(BaseModel):
    recipe: dict[str, Any]
    count: int = Field(8, ge=1, le=24)
    # 数値の配列だけ. 見せるチャンネルと, 空間が 3 次元以上のときの切り口
    channel: int = Field(0, ge=0)
    slice: Optional[list[int]] = Field(None, max_length=8)


class TargetLengthRequest(BaseModel):
    # 正解の文の手順の引数 (並びの長さは求めるので要らない)
    model: str = Field(min_length=1)
    revision: Optional[str] = None
    language: Optional[str] = None
    task: Optional[str] = None


class ExportRequest(BaseModel):
    recipe: dict[str, Any]
    name: str
    overwrite: bool = False


class PairSplit(BaseModel):
    # 分割のしかた (省略でグループがあれば group)
    method: Optional[Literal["random", "group", "none"]] = None
    # 正解の無い件を除くか unlabeled の分割に書くか (省略で除く)
    unlabeled: Optional[Literal["drop", "keep"]] = None
    valid: Annotated[float, Field(ge=0, lt=1)] = 0.2
    test: Annotated[float, Field(ge=0, lt=1)] = 0.0
    seed: int = 0


class PairOrigin(BaseModel):
    # 正解の出どころの種類 (確認は ML-EDA)
    type: str = "unknown"
    name: Optional[str] = None
    settings: dict[str, Any] = Field(default_factory=dict)


class PairExport(BaseModel):
    name: str
    overwrite: bool = False
    split: PairSplit = PairSplit()
    groups: Optional[dict[str, str]] = Field(
        None, description="件の id からグループ"
    )
    origin: PairOrigin = PairOrigin()
    item_steps: Optional[dict[str, list[dict[str, Any]]]] = Field(
        None, description="項目の名前から 1 件ごとの前処理の手順の並び"
    )
    follow_links: bool = Field(
        False, description="入力と正解のディレクトリの外を指すリンクの先も"
        "コピーするか"
    )


class ImageMaskExport(PairExport):
    images: str = Field(description="画像のディレクトリ")
    masks: str = Field(description="領域のディレクトリ")
    classes: Optional[dict[str, str]] = Field(
        None, description="領域の値から名前"
    )
    mask_suffix: str = ""


class CaptureCloudExport(PairExport):
    captures: str = Field(description="撮影のディレクトリ")
    clouds: str = Field(description="点群のディレクトリ")
    cloud_units: str = "meter"


def get_store(request: Request) -> SourceStore:
    """
    アプリのデータの保存場所を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    store: SourceStore
        保存場所
    """
    store: SourceStore = request.app.state.store

    return store


def find_source(request: Request, source_id: str) -> dict[str, Any]:
    """
    登録したデータを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    source: dict[str, Any]
        登録したデータ

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    source = get_store(request).get(source_id)
    if source is None:
        raise HTTPException(404, f"データ {source_id} が見つかりません。")

    return source


def source_key(source: dict[str, Any]) -> str:
    """
    読み込んだ結果をキャッシュする鍵を作る関数 (ファイルが変われば別の鍵)

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    key: str
        場所, 更新時刻, 読み込み, 設定から作った鍵
    """
    # 更新時刻 (ナノ秒), 大きさ, inode が変われば読み直す. ディレクトリは
    # 中のファイル (2 階層まで) の最新の更新時刻と数も見る. 中身を並べる
    # 画面は 1 件ごとに呼ぶので, 数秒の間は前に調べた結果を使う
    path = Path(source["path"])
    now = time.monotonic()
    remembered = STAMPS.get(source["path"])
    if remembered and now - remembered[0] < STAMP_SECONDS:
        stamp = remembered[1]
    else:
        stamp = file_stamp(path)
        STAMPS[source["path"]] = (now, stamp)
    key = json.dumps(
        [source["path"], stamp, source["loader"], source["options"]],
        sort_keys=True, default=str
    )

    return key


def file_stamp(path: Path) -> list[Any]:
    """
    ファイルかディレクトリが変わったかを見分ける値を返す関数

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ

    Returns
    ----------
    stamp: list[Any]
        更新時刻, 大きさ, inode (ディレクトリは中のファイルの数と最新の
        更新時刻も). 読めなければ [0]
    """
    # 中のファイルは 2 階層まで
    try:
        stat = path.stat()
        stamp: list[Any] = [stat.st_mtime_ns, stat.st_size, stat.st_ino]
        if path.is_dir():
            children = [*path.glob("*"), *path.glob("*/*")]
            stamp += [
                len(children),
                max((c.stat().st_mtime_ns for c in children), default=0),
            ]
    except OSError:
        stamp = [0]

    return stamp


def load_source(source: dict[str, Any]) -> ml_eda.Data:
    """
    登録したデータを読み込む関数 (キャッシュがあればそれを使う)

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Raises
    ----------
    HTTPException
        読めない場合は 422
    """
    data, _ = load_keyed(source)

    return data


def load_keyed(source: dict[str, Any]) -> tuple[ml_eda.Data, str]:
    """
    登録したデータを読み込み, キャッシュの鍵と共に返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    loaded: tuple[ml_eda.Data, str]
        読み込んだデータと, 読み込んだ結果の鍵 (source_key)

    Raises
    ----------
    HTTPException
        読めない場合は 422
    """
    # 記録した軌跡は表として読まず, 軌跡の要約だけを返す
    if source["loader"] == TRAJECTORY_LOADER:
        raise HTTPException(
            422, "記録した軌跡は表として読みません。「データを登録」"
            "で「読み込み」を「trajectory」にして登録し、軌跡の分析で見てください。"
        )
    # キャッシュがあれば使い, 無ければ読み込む
    key = source_key(source)
    data = DATA_CACHE.get(key)
    if data is not None:
        return data, key
    try:
        data = ml_eda.load_data(
            source["path"], loader=source["loader"], **source["options"]
        )
    except (
        OSError, ValueError, ImportError, TypeError, LookupError
    ) as error:
        raise HTTPException(422, f"読み込めませんでした: {error}") from error
    DATA_CACHE.put(key, data)

    return data, key


def source_view(source: dict[str, Any]) -> dict[str, Any]:
    """
    一覧に出す形にする関数 (ファイルがあるかと段の順を加える)

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    view: dict[str, Any]
        登録したデータと, ファイルがあるかと, 始めた問題での段の順と,
        始めた問題が正解が文の問題か (problem_text) と, 式で組み立てる問題か
        (problem_formula. 目的変数を決めずに書き出す)
    """
    # 始めたときの下書きは, 次の問題に手順を引き継ぐときだけ使う
    shown = {
        key: value for key, value in source.items() if key != "problem_draft"
    }
    view = {
        **shown, "exists": Path(source["path"]).exists(),
        "problem_part_index": part_index(
            source.get("problem"), source.get("problem_part")
        ),
        "problem_text": text_target_at(
            source.get("problem"), source.get("problem_part")
        ),
        "problem_formula": started_as(
            source.get("problem"), source.get("problem_part"),
            ml_quest.is_composed
        ),
    }

    return view


def item_step_infos() -> list[dict[str, Any]]:
    """
    バージョン 1 のレシピで選べる中身の手順を, 引数の上限を添えて返す関数

    画面が上限を超えた値を送る前に止められるように, 手順の引数のうち
    STEP_LIMITS にあるものの上限を添える

    Parameters
    ----------
    None

    Returns
    ----------
    steps: list[dict[str, Any]]
        手順 (op, kind, params, description, fits, limits) の並び
    """
    # 登録簿の順のまま, 引数の上限を添える
    steps = [
        {
            **item,
            "limits": {
                name: STEP_LIMITS[name] for name in item["params"]
                if name in STEP_LIMITS
            },
        }
        for item in ml_eda.describe_item_steps()
    ]

    return steps


def target_step_infos() -> list[dict[str, Any]]:
    """
    正解の手順 (レシピの target_steps. 正解の文の手順と区間の正解の手順) を,
    引数の上限を添えて返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    steps: list[dict[str, Any]]
        手順 (op, kinds, params, description, required, limits (引数の
        上限), minimums (引数の下限)) の並び
    """
    # 1 件ごとの前処理と同じ上限. 区間の正解の手順の刻みの秒は, ML-EDA の
    # 下限も添える (欄で書き出しと同じ決まりを先に示すため)
    steps = [
        {
            **item,
            "limits": {
                name: STEP_LIMITS[name] for name in item["params"]
                if name in STEP_LIMITS
            },
            "minimums": (
                {"step": ml_eda.SEGMENT_MIN_STEP}
                if item["op"] == "segment_frames" else {}
            ),
        }
        for item in ml_eda.describe_target_steps()
    ]

    return steps


def pair_steps() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    ファイルの組の書き出しの項目ごとに, 選べる中身の手順を返す関数

    ML-EDA の手順の登録簿を項目の種類で絞り, 省けない引数を添える

    Parameters
    ----------
    None

    Returns
    ----------
    steps: dict[str, dict[str, list[dict[str, Any]]]]
        書き出し (image_masks, capture_clouds) から, 項目の名前から手順
        (op, kind, params, description, fits, limits, required) の並び
    """
    # 登録簿の順のまま, 項目の種類と名前で絞る
    described = item_step_infos()
    steps: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for form, entries in PAIR_STEPS.items():
        steps[form] = {}
        for entry, (kind, ops) in entries.items():
            steps[form][entry] = [
                {
                    **item,
                    "params": {
                        name: text for name, text in item["params"].items()
                        if name not in PAIR_UNUSED.get(item["op"], ())
                    },
                    "required": list(ITEM_STEPS[item["op"]].required),
                }
                for item in described
                if item["kind"] == kind and item["op"] in ops
            ]

    return steps


def entry_name(entry: str) -> str:
    """
    書き出しの項目の画面の名前を返す関数

    名前は項目の種類の名前 (ML-EDA の ENTRY_KIND_NAMES) から引く

    Parameters
    ----------
    entry: str
        項目の名前 (item_steps のキー)

    Returns
    ----------
    name: str
        項目の種類の日本語の名前 (知らない項目は名前のまま)
    """
    kind = ENTRY_KINDS.get(entry)
    if kind is None:
        return entry
    return str(ml_eda.ENTRY_KIND_NAMES.get(kind, entry))


def check_step_limits(
    item_steps: Any, label: str = "1 件ごとの前処理の"
) -> None:
    """
    中身の手順の引数が上限 (STEP_LIMITS) を超えていないことを確かめる関数

    形のエラー (辞書でない, 整数でないなど) は ML-EDA が書き出すときに
    確かめるので, ここでは数の引数の大きさだけを見る

    Parameters
    ----------
    item_steps: Any
        項目の名前から中身の手順の並び (ファイルの組の書き出し), 手順の
        並び (バージョン 1 のレシピ), 無ければ None
    label: str = "1 件ごとの前処理の"
        手順の並びを渡したときの, エラーの文の頭 (正解の文の手順は
        「正解の文の」)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        上限を超えた引数があれば 422
    """
    # 項目ごとの手順の数の引数 (バージョン 1 のレシピの並びは 1 つの項目として)
    if isinstance(item_steps, list):
        item_steps = {label: item_steps}
    if not isinstance(item_steps, dict):
        return
    for entry, steps in item_steps.items():
        if not isinstance(steps, list):
            continue
        head = entry if entry == label else f"{entry_name(entry)}の"
        for number, spec in enumerate(steps, 1):
            if not isinstance(spec, dict):
                continue
            for name, highest in STEP_LIMITS.items():
                value = spec.get(name)
                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    continue
                if value > highest:
                    # 引数の名前は ML-EDA の表から (英字のキーを出さない)
                    op = str(spec.get("op"))
                    raise HTTPException(
                        422, f"{head}手順 {number} "
                        f"({ml_eda.STEP_NAMES.get(op, op)}) の"
                        f"{ml_eda.param_name(name, op)}は {highest} 以下に"
                        f"してください (入れた値は {value})。"
                    )


def check_recipe_limits(recipe: Any) -> None:
    """
    バージョン 1 のレシピの中身の手順の引数が上限を超えていないことを
    確かめる関数

    中身の手順を中身にかける処理 (数件で試す, 書き出し, プロジェクトへの
    書き出し) は全てこれを通す

    Parameters
    ----------
    recipe: Any
        レシピ (辞書でなければ確かめない)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        上限を超えた引数があれば 422
    """
    # レシピの item_steps と target_steps (並び)
    if isinstance(recipe, dict):
        check_step_limits(recipe.get("item_steps"))
        check_step_limits(recipe.get("target_steps"), "正解の文の")


@router.get("/info")
def get_info() -> dict[str, Any]:
    """
    読み込みと前処理の手順の一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    info: dict[str, Any]
        loaders, steps, item_steps (引数の上限付き), target_steps (正解の
        手順. 引数の上限と下限付き), pair_steps (ファイルの
        組の書き出しの項目ごとの中身の手順), kinds, バージョン, home
        (動かしているユーザーのホーム)
    """
    info = {
        "loaders": ml_eda.describe_loaders(),
        "steps": ml_eda.describe_steps(),
        "item_steps": item_step_infos(),
        "target_steps": target_step_infos(),
        "pair_steps": pair_steps(),
        "kinds": list(ml_eda.KINDS),
        "version": ml_eda.__version__,
        # このアプリを動かしているユーザーのホームの実パス (画面が場所を ~ から書くため. 記録や表示の
        # 場所は expanduser().resolve() なので, リンクを通るホームでも合うように解決する)
        "home": str(Path.home().resolve()),
    }

    return info


@router.get("/names")
def get_names() -> dict[str, dict[str, Any]]:
    """
    画面に出す日本語の名前の表を返す関数

    名前は値を決めているライブラリが持つ (タスク, 役割, 指標, 効果の見積もり
    の結果の種類, 評価の列, 良し悪しのバッジの語は ML-Quest, 前処理の手順と
    引数, 列の型, データの種類, 項目の種類, データセットの形, 読み込みと読み
    込みの設定, 分割のしかた, 正解の欠けた行の扱い, 異常の検知の行の分け方,
    正解の出どころ, エピソードの終わり方, 安全上の制約の結果は ML-EDA). 画面
    は名前の表を持たず, ここから読む

    Parameters
    ----------
    None

    Returns
    ----------
    names: dict[str, dict[str, Any]]
        tasks (タスク), steps (前処理の手順), params (手順の引数),
        step_params (手順ごとに意味の違う引数. 手順ごとの辞書), types (列の
        型), kinds (データの種類), entries (項目の種類), dataset_forms
        (データセットの形), loaders (読み込み),
        options (読み込みの設定), splits (分割のしかた), unlabeled (正解の
        欠けた行の扱い), anomaly_rows (異常の検知の行の分け方), guards (安全
        上の制約の結果), ends (エピソードの終わり方), origins (正解の出どこ
        ろ), roles (役割), metrics (指標), outcomes (効果の見積もりの結果の
        種類), evaluation_columns (評価の種類ごとの列. 群分けの group_summary
        と group_stability など), level_badges (良し悪しのバッジの語. キーは
        good, unclear, bad, unknown) ごとの, キーから名前への辞書
    """
    names: dict[str, dict[str, Any]] = {
        "tasks": dict(ml_quest.TASK_NAMES),
        "steps": dict(ml_eda.STEP_NAMES),
        "params": dict(ml_eda.PARAM_NAMES),
        "step_params": {
            op: dict(params)
            for op, params in ml_eda.STEP_PARAM_NAMES.items()
        },
        "types": dict(ml_eda.TYPE_NAMES),
        "kinds": dict(ml_eda.KIND_NAMES),
        "entries": dict(ml_eda.ENTRY_KIND_NAMES),
        "dataset_forms": dict(ml_eda.DATASET_FORM_NAMES),
        "loaders": dict(ml_eda.LOADER_NAMES),
        "options": dict(ml_eda.OPTION_NAMES),
        "splits": dict(ml_eda.SPLIT_METHOD_NAMES),
        "unlabeled": dict(ml_eda.UNLABELED_NAMES),
        "anomaly_rows": dict(ml_eda.ANOMALY_ROW_NAMES),
        "guards": dict(ml_eda.GUARD_NAMES),
        "ends": dict(ml_eda.END_NAMES),
        "origins": dict(ml_eda.ORIGIN_NAMES),
        "roles": dict(ml_quest.ROLE_NAMES),
        "metrics": dict(ml_quest.METRIC_NAMES),
        "outcomes": {
            str(choice["value"]): str(choice["label"])
            for choice in ml_quest.UPLIFT_OUTCOMES
        },
        "evaluation_columns": {
            kind: dict(columns)
            for kind, columns in ml_quest.EVALUATION_COLUMN_NAMES.items()
        },
        "level_badges": dict(ml_quest.verdict.LEVEL_BADGES),
    }

    return names


@router.get("/browse")
def browse(path: str = "~") -> dict[str, Any]:
    """
    ディレクトリの中身を返す関数 (データのファイルを選ぶため)

    Parameters
    ----------
    path: str = "~"
        ディレクトリ (~ から書ける)

    Returns
    ----------
    listing: dict[str, Any]
        path, parent, entries (名前, 場所, ディレクトリか, 大きさ)

    Raises
    ----------
    HTTPException
        ディレクトリでない場合は 404
    """
    # 隠しファイルを除いて, ディレクトリを先に名前の順で並べる
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise HTTPException(404, f"フォルダ {target} が見つかりません。")
    if not target.is_dir():
        raise HTTPException(404, f"{target} はフォルダではありません。")
    entries = []
    try:
        children = sorted(
            target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        )
    except PermissionError as error:
        name = target.name or str(target)
        raise HTTPException(
            403,
            f"{name} には、読み出しの権限がありません。権限を付けるか、"
            "別のフォルダを選んでください。",
        ) from error
    visible = [c for c in children if not c.name.startswith(".")]
    for child in visible[:1000]:
        try:
            size = child.stat().st_size if child.is_file() else None
        except OSError:
            continue
        entries.append({
            "name": child.name, "path": str(child),
            "is_dir": child.is_dir(), "size": size,
        })
    listing = {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else None,
        "home": str(Path.home()),
        "entries": entries,
        "truncated": len(visible) > 1000,
    }

    return listing


@router.post("/detect")
def detect(body: DetectRequest) -> list[dict[str, Any]]:
    """
    場所を読めそうな読み込みの候補を返す関数

    Parameters
    ----------
    body: DetectRequest
        場所

    Returns
    ----------
    candidates: list[dict[str, Any]]
        読み込み, 種類, 確率

    Raises
    ----------
    HTTPException
        場所が無い場合は 404
    """
    try:
        candidates = candidates_of(Path(body.path).expanduser())
    except FileNotFoundError as error:
        raise HTTPException(
            404, f"場所 {Path(body.path).expanduser()} が見つかりません。"
        ) from error

    return candidates


def local_screen(request: Request) -> bool:
    """
    要求が手元の画面 (127.0.0.1 か ::1) から来たかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    local: bool
        手元から来ていれば True
    """
    # 接続の相手のアドレス (中継のヘッダーは見ない)
    local = request.client is not None and finder.is_local(
        request.client.host)

    return local


@router.get("/finder")
def finder_info(request: Request) -> dict[str, Any]:
    """
    Finder のダイアログを使えるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    info: dict[str, Any]
        available (macOS で osascript があり, 手元の画面からの要求なら
        True)
    """
    # 画面は使えるときだけボタンを出す
    info = {"available": finder.available() and local_screen(request)}

    return info


@router.post("/finder")
def finder_choose(request: Request, body: FinderRequest) -> dict[str, Any]:
    """
    Finder のダイアログを開き, 選ばれた場所を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: FinderRequest
        選ぶ種類 (file か folder)

    Returns
    ----------
    result: dict[str, Any]
        path (選ばれた場所. 選ばずに閉じたか止めたら None)

    Raises
    ----------
    HTTPException
        使えない場合と手元の画面からでない場合は 501, 別のダイアログが開いて
        いれば 409, 時間内に選ばれなければ 504, 開けなければ 400
    """
    # ダイアログは 1 つずつ (待たずに断る)
    if not finder.available() or not local_screen(request):
        raise HTTPException(501, FINDER_UNAVAILABLE)
    if not FINDER_LOCK.acquire(blocking=False):
        raise HTTPException(409, ("Finder のダイアログがもう開いています。先に"
                                  "そちらで選ぶか閉じてください。"))
    try:
        path = finder.choose(body.kind)
    except finder.FinderTimeout as error:
        raise HTTPException(
            504, "時間内に選ばれなかったので、Finder のダイアログを閉じました。"
        ) from error
    except OSError as error:
        LOGGER.warning("Finder のダイアログを開けません", exc_info=error)
        raise HTTPException(400, finder.FAILED) from error
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    finally:
        FINDER_LOCK.release()
    result = {"path": path}

    return result


@router.delete("/finder")
def finder_stop(request: Request) -> dict[str, Any]:
    """
    開いている Finder のダイアログを閉じる関数 (待っている POST は path が
    None)

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    result: dict[str, Any]
        stopped (閉じたダイアログがあれば True)

    Raises
    ----------
    HTTPException
        手元の画面からでない場合は 501
    """
    # 手元の画面からでなければ断る. 開いていなければ何もしない
    if not local_screen(request):
        raise HTTPException(501, FINDER_UNAVAILABLE)
    result = {"stopped": finder.stop()}

    return result


# データを登録するのにかかる時間の目安. 手元の Mac で 1 回ずつ測った値
# (読み込みと概要の合計. 表は 17 MB で約 3.5 秒, 176 MB で約 18 秒. 画像は
# 2000 枚で約 10 秒) に幅を持たせたもの. 表は 1 秒に読める大きさ (速い時と
# 遅い時), ファイルの集まりは 1 件の秒数
TABLE_RATES = (20_000_000, 5_000_000)
ITEM_SECONDS = (0.003, 0.008)

# 表のように 1 つのファイルを丸ごと読む読み込み (時間とメモリは大きさで決まる)
TABLE_LOADERS = ("csv", "json", "parquet", "excel", "npy", "text_lines")

# 表を読むのに使うメモリの, ファイルの大きさに対する倍率 (100 万行の CSV で
# 測った値に幅を持たせたもの)
MEMORY_FACTORS = (2, 4)

# 1 件ごとの前処理の上限を超える件を探すときに, 中を見るファイルの数の上限
# (ヘッダーだけを読むが, 確認を数秒で返すため)
LIMIT_FILES = 200

# 読み込みごとの, 1 件ごとの前処理の上限と比べる中身の種類と, その拡張子を
# 引く読み込み (ファイルの組のデータセットは画像と点群を持つ)
LIMIT_KINDS: dict[str, tuple[str, ...]] = {
    "image_folder": ("image",),
    "pointcloud": ("cloud",),
    "audio_folder": ("audio",),
    "items": ("image", "cloud"),
}
KIND_LOADERS = {
    "image": "image_folder", "cloud": "pointcloud", "audio": "audio_folder",
}


def total_memory() -> Optional[int]:
    """
    この PC のメモリの量を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    total: Optional[int]
        バイトの数 (OS から求められなければ None)
    """
    # Linux と macOS はページの大きさと数から求める
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    result = total if total > 0 else None

    return result


def bytes_text(size: float) -> str:
    """
    バイトの数を画面の言い方 (1.0 GB など) にする関数

    画面の formatBytes と同じ形にする

    Parameters
    ----------
    size: float
        バイトの数

    Returns
    ----------
    text: str
        GB, MB, KB, B のどれかを付けた文字
    """
    # 1024 ごとに単位を上げる
    for unit, power in (("GB", 3), ("MB", 2), ("KB", 1)):
        if size >= 1024 ** power:
            return f"{size / 1024 ** power:.1f} {unit}"
    text = f"{int(size)} B"

    return text


def number_text(count: int) -> str:
    """
    数を画面の言い方 (1 万で割り切れれば「100 万」, それ以外は数字のまま)
    にする関数

    Parameters
    ----------
    count: int
        数

    Returns
    ----------
    text: str
        数の文字
    """
    # 万の単位
    if count >= 10_000 and count % 10_000 == 0:
        return f"{count // 10_000} 万"
    text = str(count)

    return text


def with_unit(count: int, unit: str) -> str:
    """
    数に単位を付ける関数 (「100 万点」「4096 画素」のように, 万の後は
    空けない)

    Parameters
    ----------
    count: int
        数
    unit: str
        単位

    Returns
    ----------
    text: str
        単位を付けた文字
    """
    # 万の後は詰める
    number = number_text(count)
    text = f"{number}{unit}" if number.endswith("万") else f"{number} {unit}"

    return text


def memory_reason(
    name: str, loader: str, size: int, memory: list[int]
) -> Optional[str]:
    """
    表を読むのに使うメモリの目安が, この PC のメモリを超えるときの理由と
    直し方の文を返す関数

    少ない側の目安でも超えるときだけ読めないとする. 直し方は, 多い側の
    目安でも載る大きさ (メモリの 1/4) を示す

    Parameters
    ----------
    name: str
        ファイルの名前
    loader: str
        読み込みの名前
    size: int
        ファイルの大きさ (バイト)
    memory: list[int]
        メモリの目安の [少ない, 多い]

    Returns
    ----------
    reason: Optional[str]
        理由と直し方 (メモリに載るか, メモリの量が分からなければ None)
    """
    # 少ない側の目安で比べる (目安は幅を持つため)
    total = total_memory()
    if total is None or memory[0] <= total:
        return None
    target = total // MEMORY_FACTORS[-1]
    reason = (
        f"{name} は {bytes_text(size)} あり、読むのにメモリを "
        f"{bytes_text(memory[0])}〜{bytes_text(memory[1])} ほど使います。"
        f"この PC のメモリ ({bytes_text(total)}) に載らないので読めません。"
        "使う列だけを残すか、行を分けて、1 つのファイルを "
        f"{bytes_text(target)} 以下にしてから選び直してください。"
    )
    if loader == "csv":
        reason += (
            "pandas なら、read_csv の usecols で使う列を選び、chunksize で"
            "行を分けて読んで、to_csv で書き出せます。"
        )

    return reason


def two_levels(root: Path) -> Iterator[Path]:
    """
    ディレクトリの直下と 1 つ下の, 隠しでないファイルを返す関数

    読めないディレクトリは飛ばす. 並びは OS の返す順

    Parameters
    ----------
    root: Path
        ディレクトリ

    Returns
    ----------
    files: Iterator[Path]
        ファイル
    """
    # 直下を見て, ディレクトリなら 1 つ下も見る
    pending = [(root, 1)]
    while pending:
        folder, depth = pending.pop(0)
        try:
            entries = sorted(os.scandir(folder), key=lambda item: item.name)
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir() and depth < 2:
                    pending.append((Path(entry.path), depth + 1))
                elif entry.is_file():
                    yield Path(entry.path)
            except OSError:
                continue


def limit_files(path: Path, kinds: tuple[str, ...]) -> tuple[
    list[tuple[str, Path]], bool
]:
    """
    1 件ごとの前処理の上限と比べるファイルを, 上限の数まで並べる関数

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    kinds: tuple[str, ...]
        中身の種類 (image, cloud, audio)

    Returns
    ----------
    files: list[tuple[str, Path]]
        中身の種類とファイル (LIMIT_FILES まで)
    more: bool
        上限の数を超えて, 見ていないファイルがあるか
    """
    # 拡張子は ML-EDA の読み込みから引く. 点群の .npy は表の .npy と
    # 見分けられないので, 点群の読み込みのときだけ見る
    extensions = {
        kind: tuple(
            suffix for suffix in ml_eda.LOADERS[KIND_LOADERS[kind]].extensions
            if suffix != ".npy" or kinds == ("cloud",)
        )
        for kind in kinds
    }
    candidates = [path] if path.is_file() else two_levels(path)
    files: list[tuple[str, Path]] = []
    for file in candidates:
        suffix = file.suffix.lower()
        kind = next(
            (kind for kind in kinds if suffix in extensions[kind]), None
        )
        if kind is None:
            continue
        if len(files) >= LIMIT_FILES:
            return files, True
        files.append((kind, file))

    return files, False


def cloud_points(path: Path) -> Optional[int]:
    """
    点群のファイルの点の数を, 中身を読まずに求める関数

    PLY と PCD はヘッダー, .npy は配列の形, .xyz と .pts は行の数から
    求める. 行は上限を超えたところで数えるのをやめる

    Parameters
    ----------
    path: Path
        点群のファイル

    Returns
    ----------
    points: Optional[int]
        点の数 (求められなければ None)
    """
    # 形式ごとに, ヘッダーか形だけを読む
    suffix = path.suffix.lower()
    try:
        if suffix == ".npy":
            shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
            return int(shape[0]) if shape else None
        if suffix in (".ply", ".pcd"):
            with open(path, "rb") as stream:
                head = stream.read(65_536).decode("ascii", errors="replace")
            for line in head.splitlines():
                parts = line.split()
                if suffix == ".ply" and parts[:2] == ["element", "vertex"]:
                    return int(parts[2])
                if suffix == ".pcd" and parts[:1] == ["POINTS"]:
                    return int(parts[1])
            return None
        lines = 0
        limit = int(STEP_LIMITS["points"])
        with open(path, "rb") as stream:
            while lines <= limit:
                block = stream.read(1 << 20)
                if not block:
                    break
                lines += block.count(b"\n")
    except (OSError, ValueError, IndexError):
        return None
    points = lines

    return points


def item_size(kind: str, path: Path) -> Optional[tuple[float, str]]:
    """
    1 件の中身の大きさを, 上限と比べる値と画面の言い方で返す関数

    Parameters
    ----------
    kind: str
        中身の種類 (image, cloud, audio)
    path: Path
        ファイル

    Returns
    ----------
    size: Optional[tuple[float, str]]
        比べる値 (画像は長い辺, 点群は点の数, 音声は秒) と, 例に出す文字
        (求められなければ None)
    """
    # 画像と音声はヘッダーだけを読む
    if kind == "image":
        side = image_size(path)
        if side is None:
            return None
        if isinstance(side, float):
            return side, huge_text(side)
        width, height = side
        return max(width, height), f"{width}×{height} 画素"
    if kind == "cloud":
        points = cloud_points(path)
        if points is None:
            return None
        return points, with_unit(points, "点")
    seconds = audio_seconds(path)
    if seconds is None:
        return None
    size = (seconds, f"{seconds:.0f} 秒")

    return size


def image_size(path: Path) -> Union[tuple[int, int], float, None]:
    """
    画像の幅と高さを, 画素を読まずにヘッダーから求める関数

    Pillow は画素の数が多すぎる画像 (約 1.78 億画素を超える) を開かずに
    DecompressionBombError を出すので, その画像は辺の上限を超えたとみなし,
    画素の数 (エラーの文から読めなければ無限大) を返す. Pillow の画素の数の
    上限 (MAX_IMAGE_PIXELS) は他の読み込みにも効くので書き換えない

    Parameters
    ----------
    path: Path
        画像のファイル

    Returns
    ----------
    size: Union[tuple[int, int], float, None]
        幅と高さ. 画素が多すぎる画像は画素の数. 読めなければ None
    """
    # 開くだけでは画素を読まない
    from PIL import Image

    try:
        with Image.open(path) as image:
            size: Union[tuple[int, int], float] = (
                int(image.width), int(image.height)
            )
    except Image.DecompressionBombError as error:
        found = re.search(r"\((\d+) pixels\)", str(error))
        return float(found.group(1)) if found else math.inf
    except Exception:
        return None

    return size


def huge_text(pixels: float) -> str:
    """
    画素が多すぎる画像の大きさを, 例に出す言い方にする関数

    Parameters
    ----------
    pixels: float
        画素の数 (分からなければ無限大)

    Returns
    ----------
    text: str
        「約 9.0 億画素」の形 (分からなければ「画素がとても多い画像」)
    """
    # 億の単位で丸める
    if math.isinf(pixels):
        return "画素がとても多い画像"
    text = f"約 {pixels / 100_000_000:.1f} 億画素"

    return text


def audio_seconds(path: Path) -> Optional[float]:
    """
    音声の長さ (秒) を, 中身を読まずにヘッダーから求める関数

    WAVE の PCM は標準ライブラリ, 他は soundfile で読む

    Parameters
    ----------
    path: Path
        音声のファイル

    Returns
    ----------
    seconds: Optional[float]
        長さ (読めなければ None)
    """
    # WAVE の PCM は標準ライブラリで読む. 浮動小数の WAVE と他の形式は
    # soundfile (無ければ求めない)
    try:
        with wave.open(str(path), "rb") as stream:
            frames, rate = stream.getnframes(), stream.getframerate()
    except Exception:
        try:
            import soundfile

            info = soundfile.info(str(path))
            frames, rate = int(info.frames), int(info.samplerate)
        except Exception:
            return None
    seconds = frames / max(rate, 1)

    return seconds


# 中身の種類ごとの, 上限 (STEP_LIMITS の引数), 上限の単位, 件の数え方,
# 何が超えたか, 直し方.
# 直し方は手元で動く道具の例を, コードを書かずに使える道具から添える
LIMIT_TEXTS: dict[str, dict[str, str]] = {
    "image": {
        "limit": "width", "measure": "画素", "unit": "枚", "name": "画像",
        "over": "辺が {limit}を超えています",
        "rule": "1 件ごとの前処理で扱える辺は {limit}までです。",
        "fix": "macOS のプレビューや GIMP などで、辺を {limit}以下に縮めるか"
               "切り分けてから選び直してください。",
    },
    "cloud": {
        "limit": "points", "measure": "点", "unit": "個", "name": "点群",
        "over": "点が {limit}を超えています",
        "rule": "1 件ごとの前処理で扱える点は {limit}までです。",
        "fix": "CloudCompare などで、{limit}以下に間引くか範囲ごとに分けて"
               "から選び直してください。",
    },
    "audio": {
        "limit": "seconds", "measure": "秒", "unit": "個", "name": "音声",
        "over": "長さが {limit}を超えています",
        "rule": "1 件ごとの前処理で扱える長さは {limit}までです。",
        "fix": "Audacity などで {limit}以下のファイルに分けてから選び直して"
               "ください (ffmpeg なら ffmpeg -i 元.wav -f segment "
               "-segment_time {number} 分けた_%03d.wav)。",
    },
}


def item_limit_notes(path: Path, loader: str) -> list[str]:
    """
    1 件ごとの前処理の上限 (画像の辺, 点の数, 音声の長さ) を超える件が
    あるときに, どの上限を超えたかと直し方の文を返す関数

    中身は読まずにヘッダーだけを見て, 先頭の LIMIT_FILES 個までを調べる

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    loader: str
        読み込みの名前

    Returns
    ----------
    notes: list[str]
        中身の種類ごとの文 (超える件が無ければ空)
    """
    # 種類ごとに, 超えた件の数と最初の例を集める
    kinds = LIMIT_KINDS.get(loader)
    if kinds is None:
        return []
    files, more = limit_files(path, kinds)
    checked: dict[str, int] = {}
    over: dict[str, list[tuple[str, str]]] = {}
    for kind, file in files:
        checked[kind] = checked.get(kind, 0) + 1
        size = item_size(kind, file)
        highest = STEP_LIMITS[LIMIT_TEXTS[kind]["limit"]]
        if size is not None and size[0] > highest:
            over.setdefault(kind, []).append((file.name, size[1]))

    # 1 件なら名前を, 複数なら数と例を出す. 全部を見ていなければ調べた数も
    notes = []
    for kind, found in over.items():
        texts = LIMIT_TEXTS[kind]
        number = int(STEP_LIMITS[texts["limit"]])
        limit = with_unit(number, texts["measure"])
        name, example = found[0]
        unit = texts["unit"]
        rest = ""
        if more:
            head = (
                f"先頭の {checked[kind]} {unit}だけを調べて、そのうち "
                f"{len(found)} {unit}は"
            )
            detail = f" (例: {name} は {example})"
            rest = f"ほかの{texts['name']}は調べていません。"
        elif len(found) == 1:
            head, detail = f"{name} は", f" ({example})"
        else:
            head = f"{texts['name']} {len(found)} {unit}は"
            detail = f" (例: {name} は {example})"
        notes.append(
            f"{head}{texts['over'].format(limit=limit)}{detail}。{rest}"
            f"{texts['rule'].format(limit=limit)}"
            f"{texts['fix'].format(limit=limit, number=number)}"
        )

    return notes


def place_limits(path: Path, loader: str) -> list[str]:
    """
    読む前に, 登録の前の確認 (/api/check) と同じ上限を調べる関数

    「問題から始める」は登録の前の確認を通らないので, 問題の設定に入れた
    データを読む前に使う. 表はメモリの目安がこの PC のメモリを超えれば
    読まずに止める. ファイルの集まりは, 1 件ごとの前処理の上限を超える件の
    文を返す. 文は登録の前の確認と同じ

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    loader: str
        読み込みの名前

    Returns
    ----------
    notes: list[str]
        1 件ごとの前処理の上限を超える件の文 (無ければ空)

    Raises
    ----------
    HTTPException
        表を読むメモリの目安がこの PC のメモリを超える場合は 422 (理由と
        直し方)
    """
    # 表の大きさは, 登録の前の確認と同じくファイルの大きさで見る
    if loader not in TABLE_LOADERS:
        return item_limit_notes(path, loader)
    if not path.is_file():
        return []
    size = path.stat().st_size
    memory = [size * factor for factor in MEMORY_FACTORS]
    reason = memory_reason(path.name, loader, size, memory)
    if reason is not None:
        raise HTTPException(422, reason)

    return []


@router.post("/check")
def check(body: DetectRequest) -> dict[str, Any]:
    """
    登録する前に, 読めるか, 読めない理由と直し方, 使わないもの, 大きさ,
    時間とメモリの目安を返す関数

    読み込みはしないので, 大きなデータでもすぐに返す. 表を読むメモリの
    目安がこの PC のメモリを超えれば読めないとし, 理由と直し方を返す.
    1 件ごとの前処理の上限を超える件があれば, 通知 (notes) に足す

    Parameters
    ----------
    body: DetectRequest
        場所

    Returns
    ----------
    result: dict[str, Any]
        ML-EDA の check_place の値 (readable, reason, notes, bytes, files,
        truncated, loader) と, seconds (登録にかかる秒の目安の [短い,
        長い]. 読めなければ None), memory (表を読むのに使うメモリの
        バイトの目安の [少ない, 多い]. 表でなければ None)

    Raises
    ----------
    HTTPException
        場所が無い場合は 404
    """
    # 記録した軌跡は ML-EDA の外の読み込みなので, 軌跡の候補があれば読める.
    # ほかの候補 (見出しだけの CSV の csv など) では読めない理由を消さない
    path = Path(body.path).expanduser()
    try:
        found: dict[str, Any] = dict(ml_eda.check_place(path))
        if not found["readable"] and any(
            item["loader"] == TRAJECTORY_LOADER
            for item in candidates_of(path)
        ):
            found.update(readable=True, reason=None, loader=TRAJECTORY_LOADER)
    except FileNotFoundError as error:
        raise HTTPException(404, f"場所 {path} が見つかりません。") from error
    seconds: Optional[list[float]] = None
    memory: Optional[list[int]] = None
    if found["readable"] and found["loader"] in TABLE_LOADERS:
        seconds = [found["bytes"] / rate for rate in TABLE_RATES]
        memory = [found["bytes"] * factor for factor in MEMORY_FACTORS]
        # この PC のメモリに載らない表は, 登録で止まるので先に断る
        reason = memory_reason(
            path.name, found["loader"], found["bytes"], memory
        )
        if reason is not None:
            found.update(readable=False, reason=reason, notes=[], loader=None)
            seconds = None
    elif found["readable"]:
        seconds = [found["files"] * each for each in ITEM_SECONDS]
        found["notes"] = [
            *found["notes"], *item_limit_notes(path, found["loader"])
        ]
    result = {**found, "seconds": seconds, "memory": memory}

    return result


# 「読み方を決める」の案を出す拡張子 (ML-EDA の csv 読み込みが読む拡張子) と,
# 案に返す先頭の行の数 (ML-EDA が案の推定に使う行と同じ)
SHAPE_SUFFIXES = (".csv", ".tsv", ".txt", ".dat", ".data")
SHAPE_LINES = 60


@router.post("/shape")
def suggest_shape(body: ShapeRequest) -> dict[str, Any]:
    """
    CSV の読み方の案 (「読み方を決める」の初めの値) を返す関数

    Parameters
    ----------
    body: ShapeRequest
        場所と, 登録したデータの読み込みの設定で選んだ区切り文字と文字
        コード (無ければ推定する)

    Returns
    ----------
    result: dict[str, Any]
        shape (ML-EDA の suggest_shape の戻り値. CSV でないか, 表の形の
        行が見つからなければ None)

    Raises
    ----------
    HTTPException
        場所が無い場合は 404. 区切り文字か文字コードを渡し, その値で案を
        求められない場合は ML-EDA の理由 (選び直す案内) を 422
    """
    # 案は ML-EDA の推定をそのまま使う (読み込みと同じ推定にするため)
    path = Path(body.path).expanduser()
    if not path.exists():
        raise HTTPException(404, f"場所 {path} が見つかりません。")
    shape: Optional[dict[str, Any]] = None
    if path.suffix.lower() in SHAPE_SUFFIXES and path.is_file():
        try:
            shape = ml_eda.suggest_shape(
                path, lines=SHAPE_LINES, sep=body.sep,
                encoding=body.encoding
            )
        except ValueError as error:
            # 選んだ値で求められなければ, 選び直せるように理由を返す
            # (2 文字以上の区切り文字は読み込みの設定で保存できるため)
            if body.sep is not None or body.encoding is not None:
                raise HTTPException(422, str(error)) from error
            shape = None
        except OSError:
            shape = None
    result = {"shape": shape}

    return result


def unreadable_message(path: Path) -> str:
    """
    読める読み込みが無い場所の, 理由と直し方の文を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    message: str
        ML-EDA の理由と直し方 (決められなければ, 読めないことだけ)
    """
    # 確認できないときも, 読めないことは言う
    try:
        reason = ml_eda.check_place(path)["reason"]
    except OSError:
        reason = None
    message = reason or f"{path.name} を読めません。"

    return message


def candidates_of(path: Path) -> list[dict[str, Any]]:
    """
    ML-EDA の読み込みの候補に, 記録した軌跡の候補を加える関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    candidates: list[dict[str, Any]]
        読み込み, 種類, 確率 (軌跡として読めれば, その候補が先頭)

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    """
    # 軌跡の表は普通の表としても読めるので, 軌跡を先に並べる
    candidates: list[dict[str, Any]] = ml_eda.detect(path)
    if may_be_trajectory(path):
        try:
            trajectory_summary(path)
        except HTTPException:
            return candidates
        candidates = [{
            "loader": TRAJECTORY_LOADER, "kind": TRAJECTORY_KIND,
            "score": TRAJECTORY_SCORE,
        }, *candidates]

    return candidates


@router.get("/sources")
def list_sources(request: Request) -> list[dict[str, Any]]:
    """
    登録したデータの一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    sources: list[dict[str, Any]]
        登録したデータ (新しい順)
    """
    sources = [source_view(item) for item in get_store(request).read()]

    return sources


@router.post("/sources", status_code=201)
def create_source(request: Request, body: SourceCreate) -> dict[str, Any]:
    """
    データを登録する関数 (読み込めることを確かめる)

    Parameters
    ----------
    request: Request
        リクエスト
    body: SourceCreate
        場所, 名前, 読み込み, 設定

    Returns
    ----------
    source: dict[str, Any]
        登録したデータ

    Raises
    ----------
    HTTPException
        場所が無い場合は 404, 読めない場合は 422
    """
    # 読み込みを決めて, 実際に読めることを確かめる
    path = Path(body.path).expanduser().resolve()
    if not path.exists():
        raise HTTPException(404, f"場所 {path} が見つかりません。")
    loader = body.loader
    if loader is None:
        candidates = candidates_of(path)
        if not candidates:
            raise HTTPException(422, unreadable_message(path))
        loader = candidates[0]["loader"]
    store = get_store(request)
    # 記録した軌跡は, 読めることを確かめて設定なしで登録する
    if loader == TRAJECTORY_LOADER:
        trajectory_summary(path)
        source = store.add(
            path, body.name or path.name, loader, TRAJECTORY_KIND, {}
        )
        return source_view(source)
    draft = {"path": str(path), "loader": loader, "options": body.options}
    data = load_source(draft)
    # クラスのフォルダから読んだラベルは, 初めから目的の列にする
    source = store.add(
        path, body.name or path.name, loader, data.kind, body.options
    )
    if data.roles.get("label"):
        source = store.update(
            source["id"], {"target": data.roles["label"]}
        ) or source
    # 数値の配列は, 正解の配列を指す列を目的の列にする (選ぶ列ではない)
    column = target_array_column(data)
    if column is not None:
        source = store.update(source["id"], {"target": column}) or source

    return source_view(source)


@router.post("/samples")
def add_samples(request: Request) -> list[dict[str, Any]]:
    """
    操作を試すための見本のデータを保存場所に書いて登録する関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    sources: list[dict[str, Any]]
        登録した見本 (登録済みの場所は登録し直さない. 途中で失敗した
        場合は, もう一度呼ぶと残りを登録する)

    Raises
    ----------
    HTTPException
        見本を書けない場合は 500
    """
    # 2 つの要求が同時に来ても 2 重に登録しないように, 全体を 1 つずつ
    store = get_store(request)
    with SAMPLES_LOCK:
        try:
            paths = write_samples(store.home / "samples")
        except OSError as error:
            raise HTTPException(
                500, f"見本を書けませんでした: {error}"
            ) from error
        registered = {item.get("path") for item in store.read()}
        sources = []
        # 一覧は新しいものが先なので, 表が先頭に来るように後ろから登録
        for name, path in reversed(paths.items()):
            if str(path.resolve()) in registered:
                continue
            source = create_source(
                request, SourceCreate(path=str(path), name=name, loader=None)
            )
            # 表と時系列は予測したい列を目的の列にする
            target = sample_target(name)
            if target:
                source = source_view(
                    store.update(source["id"], {"target": target}) or source
                )
            sources.append(source)

    return sources


@router.patch("/sources/{source_id}")
def update_source(
    request: Request, source_id: str, body: SourceUpdate
) -> dict[str, Any]:
    """
    データの名前, 目的の列, 読み込みの設定を変える関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: SourceUpdate
        変える項目

    Returns
    ----------
    source: dict[str, Any]
        変えた後のデータ

    Raises
    ----------
    HTTPException
        無い場合は 404, 読めない設定や無い列の場合は 422
    """
    # 読み込みの設定を変える場合は, 読めることを確かめて種類を更新. 名前と
    # 読み込みの null は無視し, 目的の列の空の文字は「なし」とする
    source = find_source(request, source_id)
    changes = body.model_dump(exclude_unset=True)
    for key in ("name", "loader", "options"):
        if changes.get(key) is None:
            changes.pop(key, None)
    if "target" in changes and not changes["target"]:
        changes["target"] = None
    merged = {**source, **{k: v for k, v in changes.items()}}
    if "loader" in changes or "options" in changes:
        data = load_source(merged)
        changes["kind"] = data.kind
        # 読み直して目的の列が無くなった場合 (ヘッダーの行を変えたなど) は外す
        if "target" not in changes and source.get("target") not in (
            None, *map(str, data.frame.columns)
        ):
            changes["target"] = None
            merged["target"] = None
        # 数値の配列は, 読み直した後の正解の配列を指す列にする (配列を
        # 選び直すと, 正解の有る無しが変わるため)
        if data.kind == "array" and "target" not in changes:
            changes["target"] = target_array_column(data)
            merged["target"] = changes["target"]
    target = changes.get("target")
    if target:
        data = load_source(merged)
        if target not in data.frame.columns:
            raise HTTPException(422, f"列 {target} がありません。")
    updated = get_store(request).update(source_id, changes)
    if updated is None:
        raise HTTPException(404, f"データ {source_id} が見つかりません。")

    # ロボットの実演で正解か入力の列が変わるか, フォルダの分け方が変わるか, 組と
    # して読んだ配列の入力か正解を選び直すと, 保存したレシピの列が合わなくなる.
    # 保存したものを消し, 分析の下書きから始め直す
    if demonstration_columns(source) != demonstration_columns(merged) or (
        folder_way(source) != folder_way(merged)
    ) or (
        "options" in changes and array_columns(source) != array_columns(merged)
    ):
        get_store(request).remove_recipe(source_id)
    elif parts_changed(source, merged):
        follow_parts(request, updated)

    return source_view(updated)


def follow_parts(
    request: Request, source: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    保存したレシピの分割を, 録音を区間に分けるかに合わせて書き直す関数

    ほかの手順は, 使う人が決めたまま残す

    Parameters
    ----------
    request: Request
        リクエスト
    source: dict[str, Any]
        設定を変えた後のデータの登録

    Returns
    ----------
    change: Optional[dict[str, Any]]
        替えた分割の before と after と, 画面の文 note (替えなければ None)
    """
    store = get_store(request)
    recipe = store.read_recipe(source["id"])
    if recipe is None or not isinstance(recipe.get("split"), dict):
        return None
    columns = [str(name) for name in load_source(source).frame.columns]
    split = fitted_split(
        recipe["split"], recommended_recipe(request, source).get("split"),
        columns
    )
    change = None
    if split != recipe["split"]:
        store.write_recipe(source["id"], {**recipe, "split": split})
        change = split_change(
            recipe["split"], split, source.get("options") or {}
        )

    return change


def folder_way(source: dict[str, Any]) -> str:
    """
    画像か音声か配列のフォルダの分け方 (クラスか組) の設定を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    way: str
        設定 folders の値 (書いていなければ, 読み込みの既定の class)
    """
    way = str((source.get("options") or {}).get("folders") or "class")

    return way


def array_columns(source: dict[str, Any]) -> Optional[tuple[Any, ...]]:
    """
    組として読んだ数値の配列の, 入力と正解と残りの種類の並びを返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    columns: Optional[tuple[Any, ...]]
        並び (kind_columns). 数値の配列でないか, 組として読んでいないか, 読めなけ
        れば None
    """
    if source.get("kind") != "array":
        return None
    try:
        columns = kind_columns(load_source(source))
    except HTTPException:
        # 設定が合わずに読めなくなっていたデータを直すとき
        columns = None

    return columns


def demonstration_columns(
    source: dict[str, Any]
) -> Optional[tuple[Any, Any]]:
    """
    ロボットの実演の, 正解と入力の列を決める読み込みの設定を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    settings: Optional[tuple[Any, Any]]
        まとめて出す行動の歩数と, 使うカメラ (書いていなければ None).
        ロボットの実演でなければ None
    """
    if source.get("loader") != DEMONSTRATION_LOADER:
        return None
    options = source.get("options") or {}
    settings = (options.get("chunk"), options.get("cameras"))

    return settings


@router.delete("/sources/{source_id}", status_code=204)
def delete_source(request: Request, source_id: str) -> Response:
    """
    データの登録を外す関数 (元のファイルは消さない)

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    response: Response
        空の応答

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    if not get_store(request).remove(source_id):
        raise HTTPException(404, f"データ {source_id} が見つかりません。")
    response = Response(status_code=204)

    return response


def segments_column(data: ml_eda.Data) -> Optional[str]:
    """
    音声のフォルダの区間の表から読んだ区間の列の名前を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    column: Optional[str]
        ML-EDA が区間の表 (segments.csv) を読んで足した列の名前 (ML-EDA の
        SEGMENTS_COLUMN). 区間の表の無いデータは None
    """
    # 画面は列の名前を文字で書かずに, ここで受け取った名前で区間の列を
    # 見分ける. 区間の表を読んだ記録は source の segments
    source = data.source if isinstance(data.source, dict) else {}
    column = (
        ml_eda.SEGMENTS_COLUMN
        if data.kind == "audio" and source.get("segments") is not None
        and ml_eda.SEGMENTS_COLUMN in data.frame.columns else None
    )

    return column


@router.get("/sources/{source_id}/profile")
def get_profile(
    request: Request, source_id: str,
    task: Optional[Literal["anomaly"]] = None
) -> dict[str, Any]:
    """
    データの分析の結果を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    task: Optional[Literal["anomaly"]] = None
        anomaly の場合は目的の列を異常の正解として数える (表と時系列だけ.
        他の種類では数えない)

    Returns
    ----------
    result: dict[str, Any]
        概要 (summary. ML-EDA の Data.summary に, 区間の列の名前
        segments_column, 正解の音声の列の名前 target_audio_columns, 組として
        読んだ配列の種類 array_kinds を足したもの) と ml_eda.profile の結果

    Raises
    ----------
    HTTPException
        無い場合は 404, 読めない場合は 422
    """
    # 目的の列とタスクごとに分析をキャッシュする. 異常の検知を読まない種類では
    # 数えない (概要と気付きをエラーにしないため)
    source = find_source(request, source_id)
    if source["kind"] not in ANOMALY_KINDS:
        task = None
    key = json.dumps([source_key(source), source.get("target"), task])
    texts = text_columns(source_problem(source))
    cached: Optional[dict[str, Any]] = PROFILE_CACHE.get(key)
    if cached is not None:
        return {**cached,
                "findings": fitting_findings(cached["findings"], texts)}
    data = load_source(source)
    target = source.get("target")
    if target and target not in data.frame.columns:
        target = None
    try:
        analysis = ml_eda.profile(data, target=target, task=task)
    except (ValueError, TypeError) as error:
        raise HTTPException(422, message_of(
            error, "分析に失敗しました", f"分析できませんでした: {error}"
        )) from error
    summary = to_json(data.summary())
    summary["segments_column"] = segments_column(data)
    summary["target_audio_columns"] = target_audio_columns(data)
    summary["array_kinds"] = kinds_view(data)
    result = {"summary": summary, **analysis}
    PROFILE_CACHE.put(key, result)

    # 文として学ぶ列は問題の設定で変わるので, キャッシュした後に除く
    return {**result, "findings": fitting_findings(result["findings"], texts)}


@router.get("/sources/{source_id}/beside")
def get_beside(request: Request, source_id: str) -> dict[str, Any]:
    """
    画像や音声と一緒に置いた表の, 入力データに足せる列を返す関数

    分析の結果 (get_profile) と分けるのは, 文の区切り方を比べるのに時間がかかり, 入力データを
    選ぶ欄を開くまで要らないため

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    result: dict[str, Any]
        columns (列ごとの使い方. beside_columns の結果. 足せる列の無いデータでは空)

    Raises
    ----------
    HTTPException
        無い場合は 404, 読めない場合は 422
    """
    # 正解の列が変わると, 正解の漏れも変わる
    source = find_source(request, source_id)
    key = json.dumps(["beside", source_key(source), source.get("target")])
    cached: Optional[dict[str, Any]] = PROFILE_CACHE.get(key)
    if cached is not None:
        return cached
    data = load_source(source)
    try:
        columns = beside_columns(
            data, source.get("target"), target_audio_columns(data)
        )
    except (ValueError, TypeError) as error:
        raise HTTPException(422, message_of(
            error, "表の列の分析に失敗しました",
            f"表の列を分析できませんでした: {error}"
        )) from error
    result: dict[str, Any] = to_json({"columns": columns})
    PROFILE_CACHE.put(key, result)

    return result


@router.get("/sources/{source_id}/trajectory")
def get_trajectory(request: Request, source_id: str) -> dict[str, Any]:
    """
    記録した軌跡の要約を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    summary: dict[str, Any]
        ML-EDA の describe_trajectory の結果

    Raises
    ----------
    HTTPException
        無い場合は 404, 軌跡でないか読めない場合は 422
    """
    # 表と隣の説明のどちらが変わっても読み直す
    source = find_source(request, source_id)
    if source["loader"] != TRAJECTORY_LOADER:
        raise HTTPException(
            422, f"{source['name']} は記録した軌跡ではありません。"
        )
    summary = trajectory_summary(Path(source["path"]))

    return summary


def trajectory_summary(path: Path) -> dict[str, Any]:
    """
    記録した軌跡の要約を返す関数 (キャッシュがあればそれを使う)

    候補を出すときに読んだ結果を, 登録と画面でも使い回す

    Parameters
    ----------
    path: Path
        表か説明

    Returns
    ----------
    summary: dict[str, Any]
        ML-EDA の describe_trajectory の結果

    Raises
    ----------
    HTTPException
        無い場合は 404, 読めない場合は 422
    """
    # 表と隣の説明のどちらが変わっても読み直す
    place = Path(os.path.abspath(path.expanduser()))
    key = json.dumps(
        [str(place), [file_stamp(p) for p in trajectory_files(place)]]
    )
    cached: Optional[dict[str, Any]] = TRAJECTORY_CACHE.get(key)
    if cached is not None:
        return cached
    summary = read_summary(place)
    TRAJECTORY_CACHE.put(key, summary)

    return summary


@router.get("/sources/{source_id}/rows")
def get_rows(
    request: Request, source_id: str,
    offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=MAX_ROWS),
    sort: Optional[str] = None, descending: bool = False,
    query: Optional[str] = None
) -> dict[str, Any]:
    """
    表の中身を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    offset: int = 0
        先頭から飛ばす行の数
    limit: int = 100
        返す行の数 (500 まで)
    sort: Optional[str] = None
        並べ替える列
    descending: bool = False
        大きい順か
    query: Optional[str] = None
        どれかの列に含む文字で絞り込む

    Returns
    ----------
    rows: dict[str, Any]
        全体の行数, 列, 行 (と元の行の位置)
    """
    # 絞り込みと並べ替えをしてから切り出す
    data = load_source(find_source(request, source_id))
    frame = data.frame
    if query:
        text = frame.astype(str)
        mask = text.apply(
            lambda column: column.str.contains(query, case=False, regex=False)
        ).any(axis=1)
        frame = frame[mask]
    if sort and sort in frame.columns:
        frame = frame.sort_values(
            sort, ascending=not descending, kind="stable",
            na_position="last"
        )
    page = frame.iloc[max(offset, 0):max(offset, 0) + min(limit, MAX_ROWS)]
    view = frame_view(page, len(page))
    rows = {
        "total": int(len(frame)),
        "offset": max(offset, 0),
        "columns": view["columns"],
        "rows": view["head"],
        "index": [int(i) for i in page.index],
    }

    return rows


@router.get("/sources/{source_id}/items/{index}")
def get_item(
    request: Request, source_id: str, index: int,
    size: Optional[int] = Query(None, ge=16, le=2048),
    column: Optional[str] = None, shade: Optional[str] = None,
    part: Optional[int] = Query(None, ge=0)
) -> Response:
    """
    画像や点群など, 1 件の中身を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    index: int
        行の位置
    size: Optional[int] = Query(None, ge=16, le=2048)
        画像を縮める長い辺の画素数 (一覧の小さな表示用)
    column: Optional[str] = None
        件と組にした画像か音声を返すときの, その場所の列
    shade: Optional[str] = None
        点群の点を色分けする, 点ごとの値の配列の場所の列
    part: Optional[int] = Query(None, ge=0)
        1 点の値が 2 つ以上のときに, 色分けに使う値の番号 (省略は, 二乗の和の平方根)

    Returns
    ----------
    response: Response
        画像は PNG, 点群と文と音声の波形は JSON
    """
    data = load_source(find_source(request, source_id))
    if not 0 <= index < len(data.frame):
        raise HTTPException(404, f"行 {index} が見つかりません。")
    response = item_response(data, index, size, column, shade, part)

    return response


@router.get("/sources/{source_id}/items/{index}/audio")
def get_item_audio(
    request: Request, source_id: str, index: int,
    column: Optional[str] = None
) -> Response:
    """
    音声の 1 件の先頭を, 再生用の WAVE で返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    index: int
        行の位置
    column: Optional[str] = None
        件と組にした音声を返すときの, その場所の列

    Returns
    ----------
    response: Response
        先頭の AUDIO_SECONDS 秒までの 16 bit の PCM の WAVE
    """
    data = load_source(find_source(request, source_id))
    if not 0 <= index < len(data.frame):
        raise HTTPException(404, f"行 {index} が見つかりません。")
    response = audio_response(data, index, column)

    return response


@router.get("/sources/{source_id}/items/{index}/array")
def get_item_array(
    request: Request, source_id: str, index: int,
    side: Literal["input", "target"] = "input",
    channel: int = Query(0, ge=0),
    slice_: Optional[str] = Query(None, alias="slice", max_length=64)
) -> Response:
    """
    数値の配列の 1 件の, 1 つのチャンネルと切り口を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    index: int
        行の位置
    side: Literal["input", "target"] = "input"
        入力の配列か正解の配列か
    channel: int = 0
        見せるチャンネルの番号
    slice_: Optional[str] = None
        空間が 3 次元以上のとき, 見せる 2 軸より前の軸の位置をカンマで区切った
        文字 (3,0 など). 省略は全て 0

    Returns
    ----------
    response: Response
        array_view の辞書 (形, チャンネルの名前, 値, 範囲, 間引いたか)

    Raises
    ----------
    HTTPException
        数値の配列のデータでない場合と, 正解の配列が無い場合, チャンネルか
        切り口が範囲の外の場合は 422, 無い行は 404
    """
    data = load_source(find_source(request, source_id))
    if data.kind != "array":
        raise HTTPException(422, "数値の配列のデータではありません。")
    if not 0 <= index < len(data.frame):
        raise HTTPException(404, f"行 {index} が見つかりません。")
    item = array_item(data, index, side)
    try:
        view = array_view(
            item, array_names(data, side), channel, parse_slice(slice_)
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    response = JSONResponse(view)
    response.headers["Cache-Control"] = "private, max-age=60"

    return response


@router.get("/sources/{source_id}/items/{index}/frames/{frame}")
def get_capture_frame(
    request: Request, source_id: str, index: int, frame: int,
    layer: Literal["image", "depth", "confidence"] = "image",
    size: Optional[int] = Query(None, ge=16, le=2048)
) -> Response:
    """
    多視点の撮影の 1 枚の画像, 深度, 信頼度を PNG で返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    index: int
        撮影の行の位置
    frame: int
        枚の番号
    layer: Literal["image", "depth", "confidence"] = "image"
        返す層
    size: Optional[int] = Query(None, ge=16, le=2048)
        縮める長い辺の画素数

    Returns
    ----------
    response: Response
        PNG (深度は欠けを除いた 2 % 点から 98 % 点で 0 から 255 に,
        信頼度は値のまま)
    """
    # 撮影の中身から, 撮影のディレクトリの中に限った場所だけを読む
    item = capture_of(request, source_id, index)
    try:
        array = capture_layer(item, frame, layer)
        response = png_response(array, size)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error
    response.headers["Cache-Control"] = "private, max-age=60"

    return response


@router.get("/sources/{source_id}/items/{index}/cloud")
def get_capture_cloud(
    request: Request, source_id: str, index: int
) -> Response:
    """
    多視点の撮影の点群を, 画面で描く点と色の JSON で返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    index: int
        撮影の行の位置

    Returns
    ----------
    response: Response
        点と色の JSON (5 万点まで間引く)
    """
    # 撮影のディレクトリの中の点群だけ
    item = capture_of(request, source_id, index)
    if not item.get("point_cloud"):
        raise HTTPException(404, f"撮影の点群 {index} が見つかりません。")
    try:
        cloud = ml_eda.read_cloud(Path(item["point_cloud"]))
    except Exception as error:
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error
    response = points_response(cloud)

    return response


def capture_of(
    request: Request, source_id: str, index: int
) -> dict[str, Any]:
    """
    多視点の撮影の 1 件の中身を返す関数 (読み込みが同じ間はキャッシュする)

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    index: int
        撮影の行の位置

    Returns
    ----------
    item: dict[str, Any]
        load_item で読んだ撮影の中身

    Raises
    ----------
    HTTPException
        多視点の撮影でない場合は 422, 無い行は 404, 読めない撮影は 422
    """
    # 種類と行の確認. 中身は読み込みの鍵と行の位置でキャッシュする
    source = find_source(request, source_id)
    data = load_source(source)
    if data.kind != "capture":
        raise HTTPException(422, "多視点の撮影のデータではありません。")
    if not 0 <= index < len(data.frame):
        raise HTTPException(404, f"行 {index} が見つかりません。")
    key = f"{source_key(source)}:{index}"
    item: Optional[dict[str, Any]] = CAPTURE_CACHE.get(key)
    if item is not None:
        return item
    try:
        item = data.load_item(index)
    except Exception as error:
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error
    CAPTURE_CACHE.put(key, item)

    return item


@router.get("/sources/{source_id}/recipe")
def get_recipe(request: Request, source_id: str) -> dict[str, Any]:
    """
    データごとに保存したレシピを返す関数 (無ければ空のレシピ)

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    recipe: dict[str, Any]
        レシピ
    """
    # 保存したものが無ければ, 目的の列だけを入れた空のレシピ. 数値の配列,
    # ロボットの実演, 画像か音声の組は, 分析が勧めるレシピを入れる (他の手順を
    # 足さずに書き出せるため). 学習用とテスト用に分けて置いた件は, そのとおりに
    # 分ける
    source = find_source(request, source_id)
    saved = get_store(request).read_recipe(source_id)
    if saved is not None:
        return saved
    recipe: dict[str, Any] = {
        "format_version": 1, "target": source.get("target"),
        "task": "none", "steps": [],
        "split": dict(FIRST_SPLIT), **recommended_recipe(request, source),
        **placed_split(source),
    }

    return recipe


def recommended_recipe(
    request: Request, source: dict[str, Any]
) -> dict[str, Any]:
    """
    分析が勧めるレシピを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    recommended: dict[str, Any]
        数値の配列は, 分析の items の recommended (task, target, item_steps,
        target_steps). ロボットの実演は, demonstrations の recommended (task,
        まとめた行動の列を並べた targets, steps, 実演ごとの split, 1 件ごとの
        前処理 item_steps, 他の入力 materials). 画像か音声の組は, 相手を並べた
        materials と, 相手の無い件を除く steps. 区間に分けた録音は, 録音ごとの
        split も. 点群と点ごとの値の組は, 値を並べた materials と steps. 他の種類,
        正解の配列の無い数値の配列と, 分析できないときは空
    """
    if source.get("loader") == DEMONSTRATION_LOADER:
        part = "demonstrations"
    elif source.get("kind") in ("array", "image", "audio", "pointcloud"):
        part = "items"
    else:
        return {}

    # 分析の結果は目的の列と読み込みごとにキャッシュしているので, 画面が先に
    # 分析していれば読み直さない. 組の無い画像と音声と点群では, 分析を待たせない.
    # 実演もカメラの画像を持つが, 相手ではなく入力なので, 組として扱わない
    paired = part == "items" and source.get("kind") != "array"
    split = False
    try:
        if paired:
            record = load_source(source).source
            split = bool(record.get("sound_split"))
            linked = record.get("paired_files") if (
                source["kind"] != "pointcloud"
            ) else [item for item in record.get("paired_arrays") or []
                    if item.get("along")]
            if not split and not linked:
                return {}
        profile = get_profile(request, source["id"])
    except HTTPException:
        return {}
    found = (profile.get(part) or {}).get("recommended")
    recommended: dict[str, Any] = found if isinstance(found, dict) else {}
    if paired:
        recommended = {**partner_recipe(recommended), **(
            {"split": recommended["split"]}
            if split and "split" in recommended else {}
        )}

    return recommended


def placed_split(source: dict[str, Any]) -> dict[str, Any]:
    """
    学習用とテスト用に分けて置いた件を, 置いたとおりに分けるレシピの分割を返す関数

    保存したレシピの分割は, 使う人が決めたものなので, 替えるときには使わない

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    recipe: dict[str, Any]
        split (フォルダの名前か, カメラの位置のファイルの名前から読んだ分け方の列で
        分ける. 検証用が無ければ, 学習用から取る取り方も). 画像, 音声, 点群でないか,
        分けて置いていないか, 読めなければ空
    """
    # 前のバージョンの ML-EDA は, 検証用の無い分け方で学習用から取れないので, 使わない.
    # 実演もカメラの画像を持つが, 分割は実演ごとに決める
    find = getattr(ml_eda, "written_splits", None)
    if find is None or source.get("loader") == DEMONSTRATION_LOADER or (
        source.get("kind") not in ("image", "audio", "pointcloud")
    ):
        return {}
    try:
        data = load_source(source)
    except HTTPException:
        return {}
    placed = (data.source.get("folder_split") or {}).get("column") or (
        data.source.get("cameras") or {}
    ).get("split_column")
    found = [item["split"] for item in find(data) if item["column"] == placed]
    recipe = {"split": {**FIRST_SPLIT, **found[0]}} if found else {}

    return recipe


def partner_recipe(recommended: dict[str, Any]) -> dict[str, Any]:
    """
    分析の下書きから, 組の相手の画像と音声と点群と, 点群の 1 点ずつの値だけを
    初めから入れるレシピを返す関数

    ほかの 1 件ごとの数値の配列は, フォルダに置いてあるだけで組になるので, 使うか
    を画面で選んでもらう. 画像と音声と点群の相手は, 組として読むことを選んだか, 正
    解の表に書いたものなので, 初めから入れる. 点ごとの値は, 点と同じ数だけ並べて置
    いたものなので, 初めから入れる

    Parameters
    ----------
    recommended: dict[str, Any]
        分析の items の recommended (materials と steps)

    Returns
    ----------
    recipe: dict[str, Any]
        materials と steps (初めから入れるものが無ければ空)
    """
    materials = [item for item in recommended.get("materials") or []
                 if item["kind"] in ("image", "audio", "pointcloud")
                 or item["kind"] == "array" and item.get("align")]
    if not materials:
        return {}
    columns = {item["column"] for item in materials}
    recipe = {"materials": materials, "steps": [
        step for step in recommended.get("steps") or []
        if step.get("column") in columns
    ]}

    return recipe


@router.put("/sources/{source_id}/recipe")
def put_recipe(
    request: Request, source_id: str, body: RecipeBody
) -> dict[str, Any]:
    """
    レシピを確かめて保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: RecipeBody
        レシピ

    Returns
    ----------
    recipe: dict[str, Any]
        保存したレシピ

    Raises
    ----------
    HTTPException
        形のエラーは 422
    """
    find_source(request, source_id)
    try:
        recipe: dict[str, Any] = ml_eda.load_recipe(body.recipe)
    except (ValueError, TypeError, AttributeError) as error:
        raise HTTPException(
            422, message_of(error, "レシピの読み込みに失敗しました")
        ) from error
    get_store(request).write_recipe(source_id, recipe)

    return recipe


def undecided_of(
    source: dict[str, Any], key: str = "undecided"
) -> list[dict[str, Any]]:
    """
    データに記録した, 決めてほしいことの残っている件を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ (画面が PUT /sources/{id}/undecided で記録した
        undecided と, 学習のプロジェクトへ書き出したときに残っていた件の
        exported_undecided を持つ)
    key: str = "undecided"
        読む記録 (今の残りは undecided, 書き出したときの残りは
        exported_undecided)

    Returns
    ----------
    undecided: list[dict[str, Any]]
        残っている件 (id と title). 記録が無いか壊れていれば空
    """
    # 形の合わない記録は飛ばす (壊れた記録のために進捗を失敗させない)
    saved = source.get(key)
    undecided = [
        item for item in (saved if isinstance(saved, list) else [])
        if isinstance(item, dict) and isinstance(item.get("title"), str)
    ]

    return undecided


@router.put("/sources/{source_id}/undecided")
def put_undecided(
    request: Request, source_id: str, body: UndecidedBody
) -> dict[str, Any]:
    """
    データの画面の「決めてほしいこと」に残っている件を記録する関数

    決めてほしいことは画面が分析とレシピから挙げ, 決めた目印はブラウザに
    記録する. 進捗 (GET /progress) が, 残っている間は書き出しを勧めず, 済みに
    しないように, 画面が残っている件を送る

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: UndecidedBody
        残っている件の目印と題 (無ければ空)

    Returns
    ----------
    result: dict[str, Any]
        記録した件 (undecided) と, 前の記録から変わったか (changed)

    Raises
    ----------
    HTTPException
        データが無ければ 404
    """
    source = find_source(request, source_id)
    decisions = [item.model_dump() for item in body.decisions]
    # 変わったときだけ書く. 変わったかを返し, 画面は変わったときだけ進捗を
    # 再取得する (開くたびに再取得しないため). 書き出したときの残り
    # (exported_undecided) はここでは消さない. 決めた後も, 書き出し直すまで
    # 書き出したデータセットは決める前のままだから
    changed = undecided_of(source) != decisions
    if changed:
        get_store(request).update(source_id, {"undecided": decisions})
    result = {"undecided": decisions, "changed": changed}

    return result


def text_key(
    data_key: str, recipe: dict[str, Any], task: Optional[str] = None,
    series: Optional[list[str]] = None, unused: Optional[list[str]] = None,
    texts: Optional[list[str]] = None
) -> str:
    """
    数値でない列をキャッシュする鍵を作る関数

    Parameters
    ----------
    data_key: str
        読み込んだ結果の鍵 (source_key. 読み込みに使った鍵をそのまま渡す)
    recipe: dict[str, Any]
        レシピ (形を整えてから鍵にする)
    task: Optional[str] = None
        問題の設定のタスク (レシピのタスクが空のとき, 目的変数を決める列が
        これで変わるため)
    series: Optional[list[str]] = None
        問題で答えた系列を分ける列 (系列を分けるかの問いがこれで変わるため)
    unused: Optional[list[str]] = None
        式で組み立てる問題の, 式で使わない列 (欠損を見る列がこれで変わる
        ため)
    texts: Optional[list[str]] = None
        式で組み立てる問題の, 文として学ぶ列 (数値でなくてよい列がこれで変わ
        るため)

    Returns
    ----------
    key: str
        読み込んだ結果の鍵, レシピ, 問題の設定の 4 つの値から作った鍵

    Raises
    ----------
    ValueError, TypeError, AttributeError
        レシピの形のエラー
    """
    # 保存したレシピと画面の下書きで, 同じ中身なら同じ鍵
    loaded = ml_eda.load_recipe(recipe)
    key = json.dumps(
        [data_key, loaded, task, series or [], unused, texts or []],
        sort_keys=True, default=str
    )

    return key


def numeric_column(values: pd.Series) -> bool:
    """
    列が数かを返す関数 (category 型は中の値の型で決める)

    Parameters
    ----------
    values: pd.Series
        列

    Returns
    ----------
    numeric: bool
        数の型か, 中の値が数の category 型なら True
    """
    # category 型は is_numeric_dtype が偽を返すので, 中の値の型で見る
    dtype = values.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        numeric = pd.api.types.is_numeric_dtype(dtype.categories.dtype)
    else:
        numeric = pd.api.types.is_numeric_dtype(dtype)

    return bool(numeric)


def checked_features(
    prepared: ml_eda.Prepared, unused: Optional[list[str]] = None
) -> list[str]:
    """
    前処理した後に, 数値でないか欠けた値があると学習できない列を返す関数

    目的変数の無いレシピ (task: none) は, 式で組み立てる問題の, 式で使う列だけ
    を見る (表の生成は, 骨組みが数でない列も欠損も扱うので見ない)

    Parameters
    ----------
    prepared: ml_eda.Prepared
        前処理の結果
    unused: Optional[list[str]] = None
        式で組み立てる問題の, 式で使わない列 (他の問題では None)

    Returns
    ----------
    names: list[str]
        列の名前 (学習に使う列の順. 学習用の分割が無ければ空)
    """
    untargeted = prepared.recipe.get("task") == "none"
    if "train" not in prepared.frames or (untargeted and unused is None):
        return []
    names = [str(name) for name in prepared.features
             if name not in (unused or [])]

    return names


def settled_columns(
    problem: Optional[dict[str, Any]], kind: str, task: Optional[str],
    features: list[str]
) -> list[str]:
    """
    問題から始めた表で, 数値でなくても欠けた値が残っても学習できる列を返す関数

    checked_features が見ない列と同じ. この列に手順を勧める注意は出さない

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (問題から始めていないか, 読めなければ None)
    kind: str
        データの種類
    task: Optional[str]
        レシピのタスク
    features: list[str]
        学習に使う列

    Returns
    ----------
    names: list[str]
        列の名前 (式で組み立てる問題では式で使わない列, 目的変数の無い他の
        問題では学習に使う列の全て. 問題から始めていなければ空)
    """
    if problem is None or kind not in FEATURE_KINDS:
        return []
    unused = unused_columns(problem)
    if unused is not None:
        return unused

    return features if task == "none" else []


def prepared_text(
    prepared: ml_eda.Prepared, unused: Optional[list[str]] = None,
    texts: Optional[list[str]] = None
) -> list[str]:
    """
    前処理した後に学習に使う列に残る, 数値でない列を返す関数

    ml_eda.prepare の注意 (「… は数値ではありません」) と同じ判定. ただし
    中身が数の category 型は数とみなし, 文として学ぶ列は除く

    Parameters
    ----------
    prepared: ml_eda.Prepared
        前処理の結果
    unused: Optional[list[str]] = None
        式で組み立てる問題の, 式で使わない列 (他の問題では None)
    texts: Optional[list[str]] = None
        式で組み立てる問題の, 文として学ぶ列

    Returns
    ----------
    names: list[str]
        数値でない列の名前 (学習に使う列の順)
    """
    # 分割ごとの表は同じ列の型なので, 学習用の表で見る
    names = [name for name in checked_features(prepared, unused)
             if name not in (texts or [])
             and not numeric_column(prepared.frames["train"][name])]

    return names


def prepared_missing(
    prepared: ml_eda.Prepared, unused: Optional[list[str]] = None,
    texts: Optional[list[str]] = None
) -> list[str]:
    """
    前処理した後に学習に使う列に残る, 欠損のある数値か文の列を返す関数

    ml_eda.prepare の注意 (「… に欠損が残っています」) と同じく, 正解の
    付いた分割 (train, valid, test) で見る. 文として学ぶ列のほかの数値でない列
    は, prepared_text で知らせるので含めない

    Parameters
    ----------
    prepared: ml_eda.Prepared
        前処理の結果
    unused: Optional[list[str]] = None
        式で組み立てる問題の, 式で使わない列 (他の問題では None)
    texts: Optional[list[str]] = None
        式で組み立てる問題の, 文として学ぶ列

    Returns
    ----------
    names: list[str]
        欠損のある列の名前 (学習に使う列の順)
    """
    frames = [
        frame for split, frame in prepared.frames.items()
        if split in ("train", "valid", "test")
    ]
    names = [
        name for name in checked_features(prepared, unused)
        if (name in (texts or []) or numeric_column(frames[0][name]))
        and any(bool(frame[name].isna().any()) for frame in frames)
    ]

    return names


def source_problem(source: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    問題から始めたデータの, 問題の設定を読んで返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (段に分けた問題では始めた段だけ). 問題から始めて
        いないか, 読めなければ None
    """
    # 問題の場所と段 (読めなくても他の確認は止めない)
    place = source.get("problem")
    if not isinstance(place, str):
        return None
    try:
        problem: dict[str, Any] = ml_quest.load_problem(Path(place))
        part = source.get("problem_part")
        if ml_quest.is_chained(problem) and isinstance(part, str):
            problem = ml_quest.part_problem(problem, part)
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            yaml.YAMLError):
        return None

    return problem


def source_task(source: dict[str, Any]) -> Optional[str]:
    """
    問題から始めたデータの, 問題の設定のタスクを返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    task: Optional[str]
        問題の設定 (段に分けた問題では始めた段) のタスク. 問題から始めて
        いないか, 読めなければ None
    """
    problem = source_problem(source)
    try:
        task = None if problem is None else ml_quest.active_value(
            problem, "ml.parts.0.task"
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return None

    return task if isinstance(task, str) else None


def source_group(source: dict[str, Any]) -> tuple[bool, Optional[str]]:
    """
    問題から始めたデータの, 問題の設定の相手をまとめる列を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    found: tuple[bool, Optional[str]]
        問題の設定を読めたか (問題から始めていなければ False) と, 相手を
        まとめる列 (group_column. 決めていなければ None)
    """
    problem = source_problem(source)
    if problem is None:
        return False, None
    try:
        group = ml_quest.active_value(problem, "ml.parts.0.group_column")
    except (ValueError, KeyError, TypeError, AttributeError):
        return False, None

    return True, (group if isinstance(group, str) and group else None)


def source_series(source: dict[str, Any]) -> list[str]:
    """
    問題から始めたデータの, 問題の設定の系列を分ける列を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    series: list[str]
        系列を分ける列 (series_by). 問題から始めていないか, 答えていないか,
        読めなければ空
    """
    problem = source_problem(source)
    try:
        series = None if problem is None else ml_quest.active_value(
            problem, "ml.parts.0.series_by"
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return []

    return as_names(series)


def all_decisive(
    data: ml_eda.Data, data_key: str, recipe: dict[str, Any],
    task: Optional[str]
) -> list[dict[str, str]]:
    """
    元の表で目的変数を決める列を, キャッシュした結果か新しく求めて返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    data_key: str
        読み込んだ結果の鍵
    recipe: dict[str, Any]
        レシピ
    task: Optional[str]
        レシピのタスクが空のときに使うタスク (問題の設定のタスク)

    Returns
    ----------
    found: list[dict[str, str]]
        usage.decisive_columns の結果 (表と時系列の他は空)
    """
    # 調べ方に関わるのは目的変数, タスク, 先へずらす手順と条件の手順だけ
    if data.kind not in FEATURE_KINDS:
        return []
    steps = [step for step in recipe.get("steps") or []
             if step.get("op") in ("lead", "condition")]
    key = json.dumps(
        [data_key, recipe.get("target"), effective_task(recipe, task),
         steps],
        sort_keys=True, default=str
    )
    cached: Optional[list[dict[str, str]]] = DECISIVE_CACHE.get(key)
    if cached is None:
        # 設定 (time_column, kind) を渡さずに読んだ表は, 日時の列が既に
        # 日時の型 (渡すと, 読み込みは他の列を日時にしない)
        options = (data.source or {}).get("options") or {}
        dated = not (options.get("time_column") or options.get("kind"))
        cached = decisive_columns(data.frame, recipe, task, dated)
        DECISIVE_CACHE.put(key, cached)

    return cached


def decisive_used(
    data: ml_eda.Data, data_key: str, recipe: dict[str, Any],
    prepared: ml_eda.Prepared, task: Optional[str]
) -> list[dict[str, str]]:
    """
    前処理した後に学習に使う列のうち, 目的変数を決める列を返す関数

    決まりは元の表の値で調べる (画面の文の境目の値を, 標準化する前の値に
    するため). one_hot で作った列は元の列に戻して突き合わせる (label_encode
    は名前を変えない). 表と時系列の他は調べない

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    data_key: str
        読み込んだ結果の鍵
    recipe: dict[str, Any]
        レシピ
    prepared: ml_eda.Prepared
        前処理の結果
    task: Optional[str]
        レシピのタスクが空のときに使うタスク (問題の設定のタスク)

    Returns
    ----------
    found: list[dict[str, str]]
        column, rule, message の並び (all_decisive の結果のうち, 学習に
        使う列)
    """
    # 学習に使う列 (one_hot で作った列は元の列) と同じ名前の元の列
    features = source_columns(prepared)
    found = [item for item in all_decisive(data, data_key, recipe, task)
             if item["column"] in features]

    return found


def source_columns(prepared: ml_eda.Prepared) -> set[str]:
    """
    学習に使う列を, one_hot で作った列は元の列に戻して返す関数

    Parameters
    ----------
    prepared: ml_eda.Prepared
        前処理の結果 (当てはめた値を含むレシピを見る)

    Returns
    ----------
    columns: set[str]
        学習に使う列の名前 (plan=premium は plan にする)
    """
    # one_hot の当てはめた値のカテゴリから, 作った列と元の列の対応
    origin: dict[str, str] = {}
    for step in prepared.recipe.get("steps") or []:
        state = step.get("state") if step.get("op") == "one_hot" else None
        categories = (state or {}).get("categories") or {}
        for name, values in categories.items():
            origin.update({f"{name}={value}": str(name) for value in values})
    columns = {origin.get(str(name), str(name))
               for name in prepared.features}

    return columns


def refused_series(question: Optional[dict[str, Any]]) -> list[str]:
    """
    系列を分けていないので書き出せない理由を返す関数

    Parameters
    ----------
    question: Optional[dict[str, Any]]
        series_question の結果

    Returns
    ----------
    reasons: list[str]
        理由の文 1 つ. 聞くことが無いか, 聞くだけで止めないなら空
    """
    if question is None or not question["refused"]:
        return []
    reasons = [series_refusal(question)]

    return reasons


def feature_issues(
    source: dict[str, Any], recipe: dict[str, Any],
    loaded: Optional[tuple[ml_eda.Data, str]] = None
) -> Optional[dict[str, list[str]]]:
    """
    レシピで前処理した後に学習に使う列に残る, 数値でない列と欠損のある列を
    返す関数

    キャッシュした結果か, 読み込み済みのデータだけを使う (渡されなければ読み込み
    と分析はしない. 進みの GET を重くしないため). 前処理の失敗もキャッシュする

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ
    recipe: dict[str, Any]
        レシピ
    loaded: Optional[tuple[ml_eda.Data, str]] = None
        読み込んだデータとその鍵 (無ければキャッシュした読み込みだけを使う)

    Returns
    ----------
    issues: Optional[dict[str, list[str]]]
        数値でない列 (names), 欠損のある列 (missing), 目的変数を決める列
        (decisive) の名前と, 系列を分けていないので書き出せない理由
        (series. 無ければ空). 読み込んでいないか, 前処理できなければ None
    """
    # 表と時系列のほかは学習に使う列が無い (中身の配列を使う)
    if source.get("kind") not in FEATURE_KINDS:
        return {"names": [], "missing": [], "decisive": [], "series": []}
    try:
        if loaded is None:
            data_key = source_key(source)
            data = DATA_CACHE.get(data_key)
        else:
            data, data_key = loaded
        task, answered = source_task(source), source_series(source)
        problem = source_problem(source)
        unused, texts = unused_columns(problem), text_columns(problem)
        key = text_key(data_key, recipe, task, answered, unused, texts)
        cached: Optional[dict[str, Any]] = TEXT_CACHE.get(key)
        if cached is None:
            if data is None:
                return None
            try:
                prepared = ml_eda.prepare(data, recipe, read_items=False)
                cached = {
                    "names": prepared_text(prepared, unused, texts),
                    "missing": prepared_missing(prepared, unused, texts),
                    "decisive": decisive_used(
                        data, data_key, recipe, prepared, task
                    ),
                    "series": refused_series(
                        series_question(data, recipe, answered)
                    ),
                }
            except (ValueError, KeyError, TypeError, AttributeError):
                cached = {"names": None, "missing": None, "decisive": None,
                          "series": None}
            TEXT_CACHE.put(key, cached)
    except Exception as error:
        # 想定外のエラーでも進みの応答を落とさない (ログに残す)
        LOGGER.warning("学習に使う列を調べられません", exc_info=error)
        return None
    if cached["names"] is None:
        return None
    issues = {
        "names": cached["names"], "missing": cached["missing"],
        "decisive": [item["column"] for item in cached["decisive"]],
        "series": cached["series"],
    }

    return issues


def text_features(
    source: dict[str, Any], recipe: dict[str, Any],
    loaded: Optional[tuple[ml_eda.Data, str]] = None
) -> Optional[list[str]]:
    """
    レシピで前処理した後に学習に使う列に残る, 数値でない列を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ
    recipe: dict[str, Any]
        レシピ
    loaded: Optional[tuple[ml_eda.Data, str]] = None
        読み込んだデータとその鍵 (無ければキャッシュした読み込みだけを使う)

    Returns
    ----------
    names: Optional[list[str]]
        数値でない列の名前. 読み込んでいないか, 前処理できなければ None
    """
    issues = feature_issues(source, recipe, loaded)
    names = None if issues is None else issues["names"]

    return names


@router.post("/sources/{source_id}/preview")
def preview(
    request: Request, source_id: str, body: PreviewRequest
) -> dict[str, Any]:
    """
    レシピの手順をかけた前と後の表を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: PreviewRequest
        レシピと, いくつ目の手順までかけるか

    Returns
    ----------
    result: dict[str, Any]
        前と後の行数, 列, 先頭の行, 足した列と消えた列,
        upto が全ての手順なら学習に使う列, 数値でない列, 欠損の残る列,
        式で組み立てる問題の文として学ぶ列 (written_columns),
        目的変数を決める列 (decisive_columns), 問題から始めたデータなら
        問題の相手をまとめる列 (problem_group. 決めていなければ None),
        系列を分ける列の問い (series. 聞くことが無ければ None), 式で使う値の
        単位を変える手順 (unit_changes),
        注意, 分割の後の気付き,
        異常の検知の行の数 (anomaly), 効果の見積もりの群の数 (uplift),
        価格の最適化の値段の範囲 (price), 需要の予測の発注を決める日の
        範囲と期間の合計 (demand)
    """
    source = find_source(request, source_id)
    data, data_key = load_keyed(source)
    try:
        result = ml_eda.preview(data, body.recipe, body.upto)
        if body.upto >= len(body.recipe.get("steps", [])):
            # 画像などは中身を読まずに, 手順の確認と注意だけをする
            prepared = ml_eda.prepare(data, body.recipe, read_items=False)
            # 学習に使う列に残る数値でない列 (書き出しを押せなくする. 進み
            # でも使うので, 読み込みに使った鍵でキャッシュする)
            # 画像などの表の列は式で使えないので見ない
            problem = source_problem(source)
            unused, texts = unused_columns(problem), text_columns(problem)
            idle = unused if data.kind in FEATURE_KINDS else None
            result["text_columns"] = prepared_text(prepared, idle, texts)
            # 学習に使う列に残る欠損 (数値でない列と同じく書き出しを押せなく
            # する. 学習の loss が nan になるため)
            result["missing_columns"] = prepared_missing(prepared, idle, texts)
            # 文として学ぶ列 (欠けた値の直し方に補完を勧めない)
            result["written_columns"] = texts
            # 式で使う値の単位を変える手順 (求めた値の単位も変わることを伝える)
            result["unit_changes"] = [] if unused is None else unit_changes(
                prepared.recipe, data.kind, unused
            )
            # 学習に使う列のうち, 目的変数を決める列 (答えそのものなので,
            # 書き出しを押せなくする)
            task = source_task(source)
            result["decisive_columns"] = decisive_used(
                data, data_key, body.recipe, prepared, task
            )
            # 問題から始めたデータの相手をまとめる列 (目的変数を決める列を
            # グループの列にする選択肢を, 問題で決めた列と食い違わせない
            # ため. 問題から始めていなければ書かない)
            linked, group = source_group(source)
            if linked:
                result["problem_group"] = group
            # 店ごとの表のように複数の系列が並ぶのに, 過去の値と正解の手順で
            # 分けていないときの問い (画面が「決めてほしいこと」で聞き, 決める
            # まで書き出しを押せなくする)
            answered = source_series(source)
            question = series_question(data, body.recipe, answered)
            result["series"] = question
            TEXT_CACHE.put(
                text_key(
                    data_key, body.recipe, task, answered, unused, texts
                ),
                {"names": result["text_columns"],
                 "missing": result["missing_columns"],
                 "decisive": result["decisive_columns"],
                 "series": refused_series(question)}
            )
            result["features"] = prepared.features
            result["notes"] = fitting_notes(
                prepared.notes, texts, settled_columns(
                    problem, data.kind, prepared.recipe.get("task"),
                    prepared.features
                )
            )
            # 分割の後に分かる気付き (分割をまたぐグループや画像の重なり)
            result["findings"] = prepared.findings
            result["splits"] = {
                name: int(len(frame))
                for name, frame in prepared.frames.items()
            }
            result["classes"] = prepared.classes
            # 異常の検知の正解の有る無しと分割ごとの行の数 (書き出しの説明の
            # anomaly と同じ形. 他のタスクでは None)
            result["anomaly"] = prepared.anomaly
            # 効果の見積もりの分割ごとの群の行の数と結果の平均 (書き出しの
            # 説明の uplift と同じ形. 他のタスクでは None)
            result["uplift"] = prepared.uplift
            # 価格の最適化の分割ごとの値段の範囲と売れた数の平均 (書き
            # 出しの説明の price と同じ形. 他のタスクでは None)
            result["price"] = prepared.price
            # 需要の予測の分割ごとの発注を決める日の範囲と期間の合計の平均
            # (書き出しの説明の demand と同じ形. 他のタスクでは None)
            result["demand"] = prepared.demand
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise HTTPException(
            422, message_of(error, "前処理の試しに失敗しました")
        ) from error

    converted: dict[str, Any] = to_json(result)

    return converted


@router.post("/sources/{source_id}/item_preview")
def item_preview(
    request: Request, source_id: str, body: ItemPreviewRequest
) -> dict[str, Any]:
    """
    画像, 文, 点群, 音声の中身の手順を, 数件にかけた前と後を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: ItemPreviewRequest
        レシピと件数

    Returns
    ----------
    result: dict[str, Any]
        items (index, label, before, after, shape) と, 当てはめに使った
        件数

    Raises
    ----------
    HTTPException
        中身を持たない種類か, 手順が誤っているか, 引数が上限を超えた場合は
        422
    """
    # 手順の引数の上限を確かめ, 少ない見本で当てはめて, 画面で見せる形に
    # する (画像の形のエラーも 422)
    check_recipe_limits(body.recipe)
    data = load_source(find_source(request, source_id))
    try:
        result = ml_eda.preview_items(data, body.recipe, body.count)
        # 当てはめた最後の vocabulary (書き出しと model_inputs と同じ)
        vocabulary = next(
            (
                spec.get("state") for spec in reversed(result["steps"])
                if spec.get("op") == "vocabulary"
            ),
            None,
        )
        # 学習済みのモデルの特徴の抽出をかけた後は音声でないので, 特徴として
        # 見せる (最後に置く手順なので, 最後の手順だけを見る)
        last = result["steps"][-1] if result["steps"] else {}
        extractor = (
            last.get("state") or {}
            if last.get("op") == "pretrained_feature_extractor" else None
        )
        if data.kind == "array":
            # 前も後も, 同じチャンネルの同じ場所の切り口を見せる
            return {
                "items": array_pairs(
                    data, result["items"], body.channel, body.slice,
                    result["steps"]
                ),
                "fit_rows": result["fit_rows"],
            }
        items = [
            {
                "index": item["index"],
                "label": item["label"],
                "shape": list(np.shape(item["after"])),
                "before": item_view(item["before"], data.kind),
                "after": features_view(item["after"], extractor)
                if extractor is not None else item_view(
                    item["after"], data.kind, True, vocabulary,
                    audio_rate(
                        result["steps"], int(item["before"]["sample_rate"])
                    ) if data.kind == "audio" else None,
                ),
            }
            for item in result["items"]
        ]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise HTTPException(
            422, message_of(error, "1 件ごとの前処理の試しに失敗しました")
        ) from error
    converted = {"items": items, "fit_rows": result["fit_rows"]}

    return converted


@router.post("/sources/{source_id}/target_length")
def target_length(
    request: Request, source_id: str, body: TargetLengthRequest
) -> dict[str, Any]:
    """
    正解の文を学習済みのモデルの tokenizer で番号にした長さから, 正解の文の
    手順の並びの長さを勧める関数

    分析した全ての行の目的変数の文で数える (表の手順で除く行も数えるので,
    勧める長さは書き出しに要る長さ以上になる). 長さを超える文は書き出しで
    止まるので, 書き出す前に収まる長さを示すため

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: TargetLengthRequest
        モデルの名前, 版, 言語と課題

    Returns
    ----------
    suggested: dict[str, Any]
        ML-EDA の suggest_target_length の結果 (count, longest, limit, over,
        length)

    Raises
    ----------
    HTTPException
        目的変数が無いか, tokenizer を読めない (transformers が無いなど)
        場合は 422
    """
    # 登録したデータの目的変数の列の文
    source = find_source(request, source_id)
    target = source.get("target")
    data = load_source(source)
    columns = [str(name) for name in data.frame.columns]
    if not target or str(target) not in columns:
        raise HTTPException(
            422, "正解の文の列が決まっていません。要点の「目的変数」で、"
            "正解の文の列を選んでください。"
        )
    column = data.frame.columns[columns.index(str(target))]
    # 文でない値 (数など) は tokenizer に渡せない (欠損は数えないので除く)
    values = data.frame[column].dropna().tolist()
    if not all(isinstance(value, str) for value in values):
        raise HTTPException(
            422, f"目的変数 {target} は文の列ではありません。要点の"
            "「目的変数」で、正解の文の列を選んでください。"
        )
    params = {
        key: value for key, value in body.model_dump().items()
        if value is not None
    }
    try:
        suggested: dict[str, Any] = ml_eda.suggest_target_length(
            values, params
        )
    except (ValueError, TypeError, OSError) as error:
        raise HTTPException(
            422, message_of(error, "正解の文の長さを数えられませんでした")
        ) from error

    return suggested


@router.post("/sources/{source_id}/export")
def export(
    request: Request, source_id: str, body: ExportRequest
) -> dict[str, Any]:
    """
    レシピで前処理して, 学習用のデータセットを書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: ExportRequest
        レシピ, 名前, 置き換えるか

    Returns
    ----------
    result: dict[str, Any]
        書き出した場所と dataset.yaml の中身と, 書き出しの注意 (notes. 前処理
        の試しと同じ文) と, モデルを組むときの数 (文として学ぶ列があるか, グ
        ラフのデータなら None. 入力の形は学習のコードが決めるため)

    Raises
    ----------
    HTTPException
        名前のエラー, 前処理の失敗, 上限を超えた手順の引数, 複数の系列を
        分けていないレシピは 422, 既にある場合は 409
    """
    # 手順の引数の上限を確かめ, 保存場所の datasets の下に書き出し, レシピも
    # 保存
    check_recipe_limits(body.recipe)
    store = get_store(request)
    source = find_source(request, source_id)
    data = load_source(source)
    # 別の系列の値が過去の値と正解に入る物は, 書き出さない
    reasons = refused_series(
        series_question(data, body.recipe, source_series(source))
    )
    if reasons:
        raise HTTPException(422, reasons[0])
    try:
        target = store.dataset_dir(body.name)
        with EXPORT_LOCK:
            info = ml_eda.export_dataset(
                data, body.recipe, target, name=body.name,
                overwrite=body.overwrite
            )
    except FileExistsError as error:
        raise HTTPException(409, f"{body.name} は既にあります。") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise HTTPException(
            422, message_of(error, "書き出しに失敗しました")
        ) from error
    store.write_recipe(source_id, ml_eda.load_recipe(body.recipe))

    # グラフは, モデルに何を入れるかを式で決めるので求めない
    problem = source_problem(source)
    texts = text_columns(problem)
    unknown = texts or data.kind == "graph"
    settled = settled_columns(
        problem, data.kind, info.get("task"),
        [item["name"] for item in info.get("features") or []]
    )
    result = {
        "path": str(target), "info": to_json(info),
        "notes": fitting_notes(info.get("notes") or [], texts, settled),
        "hints": None if unknown else model_hints(target, info),
    }

    return result


def model_hints(
    path: Path, info: dict[str, Any], parent: Optional[int] = None
) -> dict[str, Any]:
    """
    書き出したデータセットに合わせてモデルを組むときの数を求める関数

    Parameters
    ----------
    path: Path
        書き出したデータセットの場所
    info: dict[str, Any]
        dataset.yaml の中身
    parent: Optional[int] = None
        開いた書き出し先の親の記述子 (渡すと ML-EDA が親に対してリンクを
        たどらずに読み, path の途中は使わない)

    Returns
    ----------
    hints: dict[str, Any]
        input_shape (1 件の入力の形), input_dtype, vocabulary (文の語彙の
        大きさ. 文だけ), outputs (出力の幅. ML-EDA の model_inputs に従い,
        分類はクラスの数, 回帰と時系列の予測は予測する列の数, 異常の検知は
        学習に使う列の数, 効果を見積もる, 価格の最適化, 需要の予測は 1.
        目的が無ければ None), inputs (入力ごとの name, shape (1 件の形),
        dtype と, あれば vocabulary, row (中身の配列の行), tokenizer,
        feature_extractor, image_processor, local (手元のディレクトリの
        モデルか). 学習済みの tokenizer で番号にした文と, 注意のマスクも
        書いた音声は, 中身の配列の行で 2 つの入力に分ける. input_shape,
        input_dtype, vocabulary は先頭の入力のもの), target_text (正解の
        文の手順で書き出したものだけ. text_target.target_text),
        target_segments (区間の正解の手順で書き出したものだけ.
        segment_target.target_segments), target_audio (正解の音声の手順で
        書き出したものだけ. audio_target.target_audio), target_array (正解の
        配列の手順で書き出したものだけ. array_target.target_array)
    """
    # 入力の形と型と出力の幅は ML-EDA の model_inputs (バッチの次元を除く)
    model = ml_eda.model_inputs(path, parent=parent)
    single = model["inputs"][0]
    hints: dict[str, Any] = {
        "input_shape": [int(size) for size in single["shape"][1:]],
        "input_dtype": single["dtype"],
        "outputs": model["outputs"],
    }
    # 文の語彙の大きさも ML-EDA の model_inputs から (書き出したレシピの最後
    # の vocabulary. 文でなければ無い)
    if single.get("vocabulary") is not None:
        hints["vocabulary"] = single["vocabulary"]
    # 入力ごとの形 (学習済みのモデルの tokenizer の文は 2 つの入力を中身の配列
    # の行で分ける)
    inputs: list[dict[str, Any]] = []
    for entry in mark_local(model["inputs"]):
        one: dict[str, Any] = {
            "name": str(entry["name"]),
            "shape": [int(size) for size in entry["shape"][1:]],
            "dtype": str(entry["dtype"]),
        }
        for key in (
            "vocabulary", "row", "tokenizer", "feature_extractor",
            "image_processor", "local",
        ):
            if entry.get(key) is not None:
                one[key] = entry[key]
        inputs.append(one)
    hints["inputs"] = inputs
    # 正解の文の手順で書き出したものは, 正解の文の列, tokenizer, 先頭の
    # 番号, 並びの長さ (文を出すモデルの出力と生成の始まりに使う)
    text = target_text(model)
    if text is not None:
        hints["target_text"] = text
    # 区間の正解の手順で書き出したものは, 区間の列, クラス, 刻みの秒, そろえた
    # 秒数, 刻みの数 (刻みごとにクラスを出すモデルの出力に使う)
    segments = target_segments(model)
    if segments is not None:
        hints["target_segments"] = segments
    # 正解の音声の手順で書き出したものは, 正解の音声の列, チャンネル数, 1 件
    # の標本の数 (入力にそろう波形を出すモデルの出力に使う)
    audio = target_audio(model)
    if audio is not None:
        hints["target_audio"] = audio
    # 正解の配列の手順で書き出したものは, 正解の形と入力の標準化の値 (正解と
    # 同じ形の配列を出すモデルの出力と, 出力を元の単位に戻すときに使う)
    array = target_array(model)
    if array is not None:
        hints["target_array"] = array

    return hints


def problem_datasets(root: Path) -> list[tuple[Path, str]]:
    """
    ML-Pathfinder の保存場所の問題の設定から, プロジェクトの記録の書き出し先
    を集める関数

    Parameters
    ----------
    root: Path
        問題の設定の保存場所 (problems)

    Returns
    ----------
    places: list[tuple[Path, str]]
        書き出し先 (project.dataset) と問題の設定の名前 (読めない問題の
        設定と, 記録の無いものは飛ばす)
    """
    # problems/<識別子>/problem.yaml (保存場所が無いか読めなければ空)
    places: list[tuple[Path, str]] = []
    try:
        files = sorted(root.glob("*/problem.yaml")) if root.is_dir() else []
    except OSError:
        files = []
    for file in files:
        try:
            problem = ml_quest.load_problem(file)
        except (OSError, ValueError, TypeError, yaml.YAMLError):
            continue
        # 段に分けた問題は段ごとの記録
        for project in project_records(problem):
            written = (project.get("dataset") if isinstance(project, dict)
                       else None)
            if isinstance(written, str) and Path(written).is_absolute():
                places.append(
                    (Path(written), str(problem.get("name") or ""))
                )

    return places


@router.get("/datasets")
def list_datasets(request: Request) -> list[dict[str, Any]]:
    """
    書き出したデータセットの一覧を返す関数

    バージョン 1 は load_dataset, バージョン 2 は load_items で読み分け,
    読めないもの (知らないバージョンなど) も理由を付けて並べる

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    datasets: list[dict[str, Any]]
        名前, 場所, バージョン, 形 (table, items, unreadable), 作った時刻と,
        形ごとの中身 (新しい順. 時刻の無いものは後ろ). プロジェクトの
        ものは project (データか問題の設定の名前) と project_from (source
        か problem)
    """
    # datasets の下と, プロジェクトへ書き出した場所 (登録したデータと,
    # ML-Pathfinder の保存場所の問題の設定の記録) の dataset.yaml を
    # バージョンで読み分ける (同じ場所は 1 つ)
    store = get_store(request)
    root = store.home / "datasets"
    # (場所, プロジェクトの元の名前, 元の種類 (source か problem))
    places: list[tuple[Path, Optional[str], Optional[str]]] = []
    if root.is_dir():
        places = [(child, None, None) for child in sorted(root.iterdir())]
    for source in store.read():
        written = source.get("project_dataset")
        if isinstance(written, str):
            places.append(
                (Path(written), str(source.get("name") or ""), "source")
            )
    problems_dir: Path = request.app.state.problems_dir
    places += [(place, name, "problem")
               for place, name in problem_datasets(problems_dir)]
    datasets = []
    seen: set[str] = set()
    for place, project, origin in places:
        key = str(place.resolve())
        summary = dataset_summary(place) if place.is_dir() else None
        if summary is None or key in seen:
            continue
        seen.add(key)
        if project is not None:
            summary.update(project=project, project_from=origin)
        datasets.append(summary)
    datasets.sort(key=created_of, reverse=True)

    return datasets


def created_of(summary: dict[str, Any]) -> str:
    """
    一覧の 1 件の作った時刻を, 並べ替えの鍵にする関数

    Parameters
    ----------
    summary: dict[str, Any]
        一覧の 1 件

    Returns
    ----------
    key: str
        作った時刻の文字 (無ければ空)
    """
    # 時刻の無いもの (読めないもの) は後ろ
    key = str(summary.get("created_at") or "")

    return key


def pair_options(body: PairExport) -> dict[str, Any]:
    """
    ファイルの組の書き出しに共通の引数を作る関数

    Parameters
    ----------
    body: PairExport
        書き出しの要求

    Returns
    ----------
    options: dict[str, Any]
        split, groups, origin, name, overwrite, item_steps, follow_links
    """
    # 分割のしかたは, 選んだ場合だけ method を渡す (既定はグループの有無で)
    split: dict[str, Any] = {
        "valid": body.split.valid, "test": body.split.test,
        "seed": body.split.seed,
    }
    if body.split.method:
        split["method"] = body.split.method
    if body.split.unlabeled:
        split["unlabeled"] = body.split.unlabeled
    options = {
        "split": split, "groups": body.groups or None,
        "origin": body.origin.model_dump(), "name": body.name,
        "overwrite": body.overwrite, "item_steps": body.item_steps or None,
        "follow_links": body.follow_links,
    }

    return options


def pair_result(
    target: Path, info: dict[str, Any], model: dict[str, Any]
) -> dict[str, Any]:
    """
    ファイルの組の書き出しの結果を, 画面に返す形にする関数

    Parameters
    ----------
    target: Path
        書き出した場所
    info: dict[str, Any]
        ML-EDA の書き出しの結果 (dataset.yaml の中身と, 注意の項目
        notices)
    model: dict[str, Any]
        モデルに要るもの (items_model の結果)

    Returns
    ----------
    result: dict[str, Any]
        場所, dataset.yaml の中身 (notices を除く), 注意の文と, 注意の項目
        (code, count, message と添え), モデルに要るもの (model) と求め
        られない理由 (model_error)
    """
    # 注意の文は画面で並べ, 注意の目印は種類で案内を出し分けるので取り出す
    written = {key: value for key, value in info.items()
               if key != "notices"}
    result = {
        "path": str(target), "info": to_json(written),
        "notes": [str(note) for note in info.get("notes") or []],
        "notices": to_json(list(info.get("notices") or [])),
        **to_json(model),
    }

    return result


def exists_error(
    body: PairExport, error: FileExistsError
) -> HTTPException:
    """
    書き出す場所が既にある場合の 409 を作る関数

    Parameters
    ----------
    body: PairExport
        書き出しの要求
    error: FileExistsError
        ML-EDA のエラー (置き換えの指定が無いか, データセットでない場所)

    Returns
    ----------
    result: HTTPException
        409 (置き換えを指定した場合は ML-EDA の理由)
    """
    # 置き換えを指定していなければ名前で, していればデータセットでない場所
    detail = str(error) if body.overwrite else f"{body.name} は既にあります。"
    result = HTTPException(409, detail)

    return result


def export_message(error: Exception) -> str:
    """
    書き出しのエラーを画面に出す文にする関数

    Parameters
    ----------
    error: Exception
        書き出しのエラー

    Returns
    ----------
    message: str
        ML-EDA のエラーメッセージ (想定していないエラーは種類を添える)
    """
    # 入力のエラー (ValueError) はそのまま, 他は壊れたファイルなどとして
    if isinstance(error, ValueError):
        message = message_of(error, "書き出しに失敗しました")
    else:
        message = message_of(
            error, "書き出しに失敗しました",
            f"書き出せませんでした ({type(error).__name__}): {error}"
        )

    return message


@router.post("/datasets/image_masks")
def export_image_masks(
    request: Request, body: ImageMaskExport
) -> dict[str, Any]:
    """
    画像と領域の対を, バージョン 2 のデータセットに書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: ImageMaskExport
        画像と領域のディレクトリ, 値の名前, 領域の名前の終わり, 分割,
        グループ, 正解の出どころ, 名前, 置き換えるか, 外を指すリンクの
        先も写すか

    Returns
    ----------
    result: dict[str, Any]
        書き出した場所, dataset.yaml の中身, 注意

    Raises
    ----------
    HTTPException
        名前と組と手順のエラーは 422, 既にある場合は 409
    """
    # 手順の引数の上限を確かめ, 保存場所の datasets の下に書き出す
    check_step_limits(body.item_steps)
    store = get_store(request)
    try:
        target = store.dataset_dir(body.name)
        with EXPORT_LOCK:
            info = ml_eda.export_image_masks(
                Path(body.images).expanduser(),
                Path(body.masks).expanduser(), target,
                classes=body.classes or None,
                mask_suffix=body.mask_suffix, **pair_options(body)
            )
            # モデルに要るものも, 次の書き出しが入れ替える前に読む
            model = items_model(target, info.get("role"))
    except FileExistsError as error:
        raise exists_error(body, error) from error
    except Exception as error:  # noqa: BLE001 (壊れたファイルも理由を返す)
        raise HTTPException(422, export_message(error)) from error
    result = pair_result(target, info, model)

    return result


@router.post("/datasets/capture_clouds")
def export_capture_clouds(
    request: Request, body: CaptureCloudExport
) -> dict[str, Any]:
    """
    多視点の撮影と正解の点群の対を, バージョン 2 のデータセットに書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: CaptureCloudExport
        撮影と点群のディレクトリ, 点群の単位, 分割, グループ, 正解の
        出どころ, 名前, 置き換えるか, 外を指すリンクの先も写すか

    Returns
    ----------
    result: dict[str, Any]
        書き出した場所, dataset.yaml の中身, 注意

    Raises
    ----------
    HTTPException
        名前と組と手順のエラーは 422, 既にある場合は 409
    """
    # 手順の引数の上限を確かめ, 保存場所の datasets の下に書き出す
    check_step_limits(body.item_steps)
    store = get_store(request)
    try:
        target = store.dataset_dir(body.name)
        with EXPORT_LOCK:
            info = ml_eda.export_capture_clouds(
                Path(body.captures).expanduser(),
                Path(body.clouds).expanduser(), target,
                cloud_units=body.cloud_units, **pair_options(body)
            )
            # モデルに要るものも, 次の書き出しが入れ替える前に読む
            model = items_model(target, info.get("role"))
    except FileExistsError as error:
        raise exists_error(body, error) from error
    except Exception as error:  # noqa: BLE001 (壊れたファイルも理由を返す)
        raise HTTPException(422, export_message(error)) from error
    result = pair_result(target, info, model)

    return result
