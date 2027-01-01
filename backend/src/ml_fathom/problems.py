import dataclasses
import datetime as dt
import errno
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlencode

import ml_eda
import ml_quest
import yaml
from fastapi import APIRouter, HTTPException, Request
from ml_quest import is_column_part, is_items_part
from pydantic import BaseModel, ConfigDict, Field

from ml_fathom.api import (
    ANOMALY_KINDS,
    EXPORT_LOCK,
    FEATURE_KINDS,
    Undecided,
    all_decisive,
    check_recipe_limits,
    check_step_limits,
    export_message,
    feature_issues,
    find_source,
    follow_parts,
    get_store,
    load_keyed,
    load_source,
    model_hints,
    pair_result,
    place_limits,
    source_view,
    undecided_of,
    unreadable_message,
)
from ml_fathom.array_target import check_array_start, target_array
from ml_fathom.audio_target import (
    audio_counts,
    check_audio_start,
    target_audio,
)
from ml_fathom.carried import UNFIT, Laid, lay_recipe, refused, tidy
from ml_fathom.datasets import items_model
from ml_fathom.demand import DEMAND_KINDS
from ml_fathom.formula import (
    fitting_notes,
    listed,
    missing_advice,
    text_columns,
)
from ml_fathom.groups import (
    MAX_COLUMNS,
    MAX_GROUPS,
    check_group_columns,
    group_answers,
    is_group,
)
from ml_fathom.items import is_local_model
from ml_fathom.jsonable import to_json
from ml_fathom.parts import CURRENT_PART, part_names, save_scoped, scoped
from ml_fathom.places import (
    Parent,
    opened_path,
    opened_state,
    pinned_parent,
    same_parent,
)
from ml_fathom.reactions import (
    REACTIONS_KIND,
    copy_file,
    data_place,
    describe,
    file_state,
    is_rank,
    rank_answers,
    read_reactions,
)
from ml_fathom.segment_target import check_segments_start, target_segments
from ml_fathom.series import SERIES_STEPS, as_names
from ml_fathom.sound_parts import parts_changed
from ml_fathom.store import SourceStore
from ml_fathom.text_target import (
    kind_refusal,
    target_text,
    text_conflicts,
    text_kinds,
    text_start,
)
from ml_fathom.unexpected import message_of
from ml_fathom.uplift import UPLIFT_KINDS
from ml_fathom.usage import (
    chain_gap,
    known_dropped,
    to_unknown,
)
from ml_fathom.written_code import code_materials, code_refusal

# 頭なしの router (頭は mount する側が決める)
router = APIRouter()

# 値段を変えた記録の要約を求め, 価格の最適化の問題の設定から始められる
# データの種類 (ML-EDA の describe_price と価格の最適化が読むもの. 日時
# の列を見つけた表も中身は表なので timeseries も)
PRICE_KINDS = ("table", "timeseries")

LOGGER = logging.getLogger(__name__)

# 問題の答えから文の列を文として読んだときの通知
TEXT_NOTE = (
    "問題で学習に使う列を文の列 {name} だけにしたので、文として読みます。"
    "表として読むときは、データの「読み方」で文の列を外します。"
)

# ML-Pathfinder の問題の識別子 (12 桁の 16 進)
ID_PATTERN = re.compile(r"[0-9a-f]{12}")

# 問題の設定のファイルを読めないときの例外
READ_ERRORS = (OSError, ValueError, yaml.YAMLError)

# 確かめた後に問題の設定が他で変わったときの断りの文
CHANGED = (
    "問題が他で変わりました。読み込み直したので、見直してからもう一度"
    "反映してください。"
)

# 問題の設定の形が崩れているときに ML-Quest から出る例外
SHAPE_ERRORS = (ValueError, TypeError, AttributeError, KeyError)

# 書き出し直す理由 (答えかデータが変わった, 決めてほしいことを決める前に書き
# 出した, 書き出した後にレシピを変えた, 書き出したファイルが置き換わった)
StaleReason = Literal["answer", "undecided", "recipe", "replaced", "load"]

# 問題の設定のファイルの拡張子
SUFFIXES = (".yaml", ".yml")

# 生成の役割のうち登録したデータとレシピで書き出す正解の種類から, 合う
# データの種類 (ML-EDA の Data.kind. 日時の列を見つけた表は timeseries に
# なるが, 中身は表なので表を作る課題に使える)
GENERATE_KINDS = {"image": ("image",), "table": ("table", "timeseries")}

# クラスタリングの問題の設定から始められる表の種類 (群分けのタブが読むもの.
# 日時の列を見つけた表も中身は表なので timeseries も)
GROUP_KINDS = ("table", "timeseries")

# まだ扱えない課題を先へ進める方法. 節, 問い, 答えの名前は, 問題の設定の画面
# (ML-Quest) と同じ言葉で書く (ずれは tests/test_own_advice.py で分かる)
OWN_ADVICE = (
    "この課題を先へ進めるには、問題の設定の「作るもの」の節で、「学習のコード"
    "は、どのテンプレートから始めますか」に「合うテンプレートは無い」と答え直してください。"
    "データの分析から推論までの段階を、自分で用意するコードで進められます。"
)
# そう答えた課題で始めようとしたときの文
OWN_REFUSAL = (
    "「合うテンプレートは無い」と答えた問題は、学習のコードを自分で用意して進めるので、"
    "データの分析の段階は必要ありません。データを見たいときは、「データを登録」"
    "から入れて分析できます。"
)

# 問題の設定で読み方が変わった後に, 前の読み方のデータでの書き出しを断る文.
# データの分析の画面は開くと自動で読み直すので, 操作を求めるのは読み直せな
# かったとき (画面の一番上にボタンが出る) だけ
READING_REFUSAL = (
    "問題の設定でデータの読み方が変わったので、新しい読み方で読み直すまで書"
    "き出せません。読み直せなかったときは、画面の一番上の「新しい読み方で読み"
    "直す」を押してください。"
)
# 問題の設定で読み方が変わったときの, 問題のカードの食い違いの文
READING_CONFLICT = (
    "問題の設定でデータの読み方が変わりましたが、このデータはまだ前の読み方"
    "で読んでいます。新しい読み方で読み直すまで書き出せません。読み直せな"
    "かったときは、画面の一番上の「新しい読み方で読み直す」を押してください。"
)
# 画面で変えた読み込みの設定を, 読み直しで残せなかったときの通知
READING_KEPT_DROPPED = (
    "画面で変えた読み込みの設定は、問題の設定の読み方に合わないので戻しま"
    "した。"
)
# 問題にデータが入っていないときの, 始める操作と読み直しの断りの文
NO_DATA = (
    "問題にデータが入っていません。問題の設定の段階の「手元のデータはどこに"
    "ありますか」で入れてください。"
)
# 読み方の比べで除く設定 (問題の答えから毎回決める文の列)
DERIVED_OPTIONS = ("text_column",)
# 始めたときの読み方の記録が無いデータで比べる設定. 表に整える設定で,
# データの分析の画面では変えられず, 問題の設定の段階だけで決める
SHAPED_OPTIONS = (
    "header_row", "data_start", "columns", "names", "headers", "derive",
)
# ML-Quest の書き出しの関数の名前から, ファイルの組の書き出しの画面の欄
PAIR_FORMS = {
    "export_image_masks": "image_masks",
    "export_capture_clouds": "capture_clouds",
}


class ProblemStart(BaseModel):
    path: str = Field(description="problem.yaml か, それが入ったディレクトリ")


class ProblemCarry(BaseModel):
    path: str = Field(description="次の問題の problem.yaml の場所")
    previous: str = Field(description="前の問題の problem.yaml の場所")


class ProblemCheck(BaseModel):
    recipe: dict[str, Any]


class PartChoice(BaseModel):
    part: str = Field(min_length=1, description="段の名前")


class ProjectExport(BaseModel):
    recipe: dict[str, Any]
    overwrite: bool = Field(
        False, description="前に書き出したデータセットを上書きするか"
    )
    undecided: Optional[list[Undecided]] = Field(
        None, max_length=100,
        description="書き出すときに残っている決めてほしいこと (無ければ"
        "記録した残りを使う)"
    )


class ReactionsExport(BaseModel):
    overwrite: bool = Field(
        False, description="前に置いた反応の表を上書きするか"
    )


class GroupProjectExport(BaseModel):
    overwrite: bool = Field(
        False, description="前に置いた表を上書きするか"
    )


class GroupChoice(BaseModel):
    # 知らない欄は断り, 書いた欄だけを反映する (安定性の数え方はタブで選ば
    # ないので送らない)
    model_config = ConfigDict(extra="forbid")
    columns: Optional[list[str]] = Field(
        None, max_length=MAX_COLUMNS, description="グループを作る列"
    )
    id: Optional[str] = Field(
        None, description="行を見分ける列 (None は外す)"
    )
    k: Optional[int] = Field(
        None, ge=2, le=MAX_GROUPS, description="グループの数"
    )
    stability: Optional[Literal["seed", "sample"]] = Field(
        None, description="グループの安定性の算出方法"
    )


class GroupCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group: GroupChoice


class GroupWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group: GroupChoice
    version: str = Field(
        description="確認したときの問題のファイルの中身のハッシュ値"
    )


class PairsExport(BaseModel):
    # 知らない欄は断る (古い画面の item_steps を黙って捨てないため)
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="problem.yaml か, それが入ったディレクトリ")
    version: str = Field(
        description="確認したときの問題のファイルの中身のハッシュ値"
    )
    export: dict[str, Any] = Field(
        description="ML-Quest の書き出しの設定 (function, inputs, targets, "
        "split, groups, origin, options. 1 件ごとの前処理は options.item_steps)"
    )
    overwrite: bool = Field(
        False, description="前に書き出したデータセットを上書きするか"
    )
    # 問題の設定に反映しない欄 (外を写すかは書き出しのたびに選ぶもの)
    follow_links: bool = Field(
        False, description="入力と正解のディレクトリの外を指すリンクの先も"
        "コピーするか"
    )


class ProblemWrite(BaseModel):
    recipe: dict[str, Any]
    choices: dict[str, Literal["known", "drop", "unknown"]] = Field(
        default_factory=dict
    )
    version: str = Field(
        description="確認したときの問題のファイルの中身のハッシュ値"
    )


# グループで分ける分割 (相手をまとめる列で分ける. ML-EDA の分割の方法)
GROUP_SPLITS = ("group", "group_time", "stratified_group")


def problem_file(text: str) -> Path:
    """
    画面から受け取った問題の設定の場所を, problem.yaml の絶対パスにする
    関数

    Parameters
    ----------
    text: str
        problem.yaml か, それが入ったディレクトリ (~ から書ける)

    Returns
    ----------
    path: Path
        problem.yaml の絶対パス

    Raises
    ----------
    HTTPException
        無い場合は 404, YAML のファイルでない場合は 422
    """
    # ディレクトリなら中の problem.yaml (読めない場所の形は 422)
    try:
        path = Path(text.strip()).expanduser().resolve()
        if path.is_dir():
            path = path / "problem.yaml"
        found = path.is_file()
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(
            422, f"問題の場所として読めません: {error}"
        ) from error
    if not found:
        raise HTTPException(404, f"問題 {path} が見つかりません。")
    if path.suffix.lower() not in SUFFIXES:
        raise HTTPException(
            422, f"{path.name} は YAML のファイル (.yaml) ではありません。"
        )

    return path


def read_problem(path: Path) -> dict[str, Any]:
    """
    問題の設定を読み, 問題の設定のファイルであることを確かめる関数

    段に分けた問題は, リクエストで選んだ段だけを持つ問題の設定にする

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        読めない場合と, 問題の設定のファイルでない場合 (レシピなど) は 422
    """
    # 中身の目印は使わない
    problem, _ = read_problem_bytes(path)

    return problem


def read_problem_bytes(
    path: Path, part: Optional[str] = None, chosen: bool = False
) -> tuple[dict[str, Any], str]:
    """
    問題の設定を一度だけ読み, 同じ中身から問題の設定と中身のハッシュ値を作る関数

    読んだ後に外で保存されても, 目印と中身が別のバージョンから来ないように.
    段に分けた問題は, 選んだ段だけを持つ問題の設定 (ML-Quest の
    part_problem) にする

    Parameters
    ----------
    path: Path
        problem.yaml
    part: Optional[str] = None
        段の名前 (chosen が True のときだけ見る)
    chosen: bool = False
        part を使う場合は True (False ならリクエストで選んだ段)

    Returns
    ----------
    read: tuple[dict[str, Any], str]
        問題の設定 (バージョン 2) と, 同じ中身の sha256 の 16 進

    Raises
    ----------
    HTTPException
        読めない場合と, 問題の設定のファイルでない場合 (レシピなど) は 422
    """
    # バージョンの番号の他に, 名前と作った時刻 (ML-Quest が必ず書く) を
    # 持つこと. バージョン 1 は ML-Quest の load_problem と同じくバージョン 2
    # に移す
    try:
        data = path.read_bytes()
        loaded = yaml.safe_load(data.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(
                f"{path.name} は問題のファイルではありません "
                "(format_version がありません)。"
            )
        problem: dict[str, Any] = ml_quest.upgrade_problem(
            loaded, path.name
        )
    except READ_ERRORS as error:
        raise HTTPException(
            422, f"問題を読めません: {error}"
        ) from error
    if not isinstance(problem.get("name"), str) or not problem.get(
        "created_at"
    ):
        raise HTTPException(
            422, f"{path.name} は問題のファイルではありません。"
        )
    # 段を選ぶ前に始めたデータ (part が None) は, 元の段 (1 段目) のもの
    names = part_names(problem)
    if chosen and part is None and names:
        part = names[0]
    problem = scoped(problem, part if chosen else CURRENT_PART.get())
    read = (problem, hashlib.sha256(data).hexdigest())

    return read


def is_generate(problem: dict[str, Any]) -> bool:
    """
    役割が画像か表の生成 (生成で, 正解の種類が画像か表) かを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    generate: bool
        画像か表の生成の役割か
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外)
    part = ml_quest.PART
    role = ml_quest.active_value(problem, f"{part}.role")
    kind = ml_quest.active_value(problem, f"{part}.target.kind")
    generate = role == "generate" and kind in GENERATE_KINDS

    return generate


def is_anomaly(problem: dict[str, Any]) -> bool:
    """
    役割が異常の検知 (予測で, 正解の種類が異常) かを返す関数

    ML-Quest の is_anomaly_part と同じ決まり (公開の名前でないので, 公開の
    active_value で見分ける)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    anomaly: bool
        異常の検知の役割か
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外. 作り方は見ない)
    part = ml_quest.PART
    role = ml_quest.active_value(problem, f"{part}.role")
    kind = ml_quest.active_value(problem, f"{part}.target.kind")
    anomaly = bool(role == "predict" and kind == "anomaly")

    return anomaly


def is_logged(problem: dict[str, Any]) -> bool:
    """
    役割が, 効果の見積もりで方策でなく, 今ある記録から学ぶかを返す関数

    ML-Quest の is_logged_part と同じ決まり (公開の名前でないので, 公開の
    active_value で見分ける)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    logged: bool
        効果の見積もりか価格の最適化の役割か
    """
    # 役割, 方策か, 集め方の答え (要らない問いの古い答えは除外. 作り方は
    # 見ない)
    part = ml_quest.PART
    logged = bool(
        ml_quest.active_value(problem, f"{part}.role") == "effect"
        and ml_quest.active_value(problem, f"{part}.autonomous") is not True
        and ml_quest.active_value(problem, f"{part}.collect") == "log"
    )

    return logged


def is_uplift(problem: dict[str, Any]) -> bool:
    """
    役割が効果の見積もり (効果の見積もりで, 方策でなく, 今ある記録から
    配ったかの効果を見積もる) かを返す関数

    ML-Quest の is_uplift_part と同じ決まり (公開の名前でないので, 公開の
    active_value で見分ける)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    uplift: bool
        効果の見積もりの役割か
    """
    # 今ある記録から学び, 記録で変えたものが値段でない
    uplift = is_logged(problem) and ml_quest.active_value(
        problem, f"{ml_quest.PART}.varied"
    ) != "price"

    return uplift


def is_price(problem: dict[str, Any]) -> bool:
    """
    役割が価格の最適化 (今ある記録から学び, 記録で変えたものが
    値段) かを返す関数

    ML-Quest の is_price_part と同じ決まり (公開の名前でないので, 公開の
    active_value で見分ける. 記録で変えたものの問いを知らないバージョンの
    ML-Quest でも, 答えのまま見分ける)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    price: bool
        価格の最適化の役割か
    """
    # 今ある記録から学び, 記録で変えたものが値段
    price = is_logged(problem) and ml_quest.active_value(
        problem, f"{ml_quest.PART}.varied"
    ) == "price"

    return price


def price_supported() -> bool:
    """
    組の ML-Quest が価格の最適化の問題の設定を受け付けるかを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    supported: bool
        値段の列の問い (ml.parts.0.price.price) を持つバージョンか
    """
    # 公開の問いの並びで見分ける (受け付けないバージョンは効果の見積もりと
    # 取り違える)
    key = f"{ml_quest.PART}.price.price"
    supported = any(item.get("id") == key for item in ml_quest.QUESTIONS)

    return supported


def demand_supported() -> bool:
    """
    組の ML-Quest が需要の予測と発注の問題の設定を受け付けるかを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    supported: bool
        書き出す骨組みの型 (SKELETON_TYPES) に demand を持つバージョンか
    """
    # 骨組みの型の並び (受け付けないバージョンは持たないか, demand を含まない)
    supported = "demand" in getattr(ml_quest, "SKELETON_TYPES", ())

    return supported


def is_demand(problem: dict[str, Any]) -> bool:
    """
    役割が需要の予測と発注 (予測で, 正解の種類が先の期間の
    需要) かを返す関数

    受け付けるバージョンの ML-Quest では, 書き出す骨組みの型 (skeleton_type) で
    見分ける (決まりを写して持たないため). 受け付けないバージョンでは理由を
    出して止めるために, 答えのまま見分ける

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    demand: bool
        需要の予測と発注の役割か
    """
    # 受け付けるバージョンは ML-Quest の骨組みの型 (形の崩れた問題の設定は
    # 違う役割とし, 他の確認がエラーを返す)
    if demand_supported():
        try:
            demand = bool(ml_quest.skeleton_type(problem) == "demand")
        except SHAPE_ERRORS:
            demand = False
        return demand

    # 受け付けないバージョンは役割と正解の種類の答え
    part = ml_quest.PART
    demand = bool(
        ml_quest.active_value(problem, f"{part}.role") == "predict"
        and ml_quest.active_value(problem, f"{part}.target.kind") == "demand"
    )

    return demand


def choice_text(choices: list[dict[str, Any]], value: Any) -> str:
    """
    ML-Quest の選択肢の値を, 画面の言葉と値の組の文にする関数

    Parameters
    ----------
    choices: list[dict[str, Any]]
        選択肢 (value と label)
    value: Any
        答えの値 (答えていなければ None)

    Returns
    ----------
    text: str
        「言葉」(値) の文 (答えていなければ未定, 選択肢に無ければ値のまま)
    """
    # 言葉は説明の括弧の前まで
    if value is None:
        text = "未定"
        return text
    labels = [str(item["label"]).split(" (")[0] for item in choices
              if item["value"] == value]
    text = f"「{labels[0]}」({value})" if labels else str(value)

    return text


def next_step(problem: dict[str, Any]) -> str:
    """
    まだ扱えない課題を断る文に足す, 先へ進める方法を返す関数

    どのテンプレートから始めるかと正解の種類に答えていない問題は, 答えれば扱えるか
    もしれず, ファイルの組の役割は書き出しの画面で扱えるので, 足さない

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    text: str
        先へ進める方法 (足さないなら空の文字)
    """
    # 効果の見積もりには正解の種類が無い. 結果の集め方で決まる
    role = ml_quest.active_value(problem, f"{ml_quest.PART}.role")
    key = "collect" if role == "effect" else "target.kind"
    decided = role is not None and (
        ml_quest.active_value(problem, f"{ml_quest.PART}.{key}") is not None
    )
    text = OWN_ADVICE if decided and not is_items_part(problem) else ""

    return text


def require_recipe(problem: dict[str, Any]) -> None:
    """
    役割が, 登録したデータとレシピで書き出すもの (列の予測, 画像か
    表の生成, 異常の検知, 効果の見積もり, 価格の最適化, 需要の予測と
    発注, 正解が文, 時間の区間, 音声のどれかの予測, データを使う式)
    でなければ止める関数

    ML-Quest のバージョン 2 の問題の設定は, 役割 (作る, 並べるなど) と正解の
    種類 (領域, 点群など) を持つ. 登録したデータのレシピの下書きと反映
    は列の予測, 画像か表の生成, 異常の検知, 効果の見積もり, 価格の最適化,
    需要の予測と発注, 正解が文, 時間の区間, 音声のどれかの予測と, データを
    使う式の問題だけ (ファイルの組の役割は require_items)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2. load_problem がバージョン 1 を移したもの)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        他の役割は 422 (使えない役割と正解の種類, 理由, まだ扱えない
        課題を先へ進める方法, 使える役割の文). 価格の最適化か需要の予測と発注を受け付けないバージョン
        の ML-Quest でのそれぞれの問題の設定と, データを使わない式の問題も
        422
    """
    # 価格の最適化は, 受け付けるバージョンの ML-Quest でだけ (受け付けないバー
    # ジョンは効果の見積もりとしてレシピを作るため)
    if is_price(problem):
        if price_supported():
            return
        raise HTTPException(
            422, "問題を渡せません: 価格の最適化の問題です"
            "が、同梱の ML-Quest は価格の最適化に対応していないバージョンです。ML-Quest "
            "を価格の最適化に対応するバージョンに更新してください。"
        )
    # 需要の予測と発注も, 受け付けるバージョンの ML-Quest でだけ
    if is_demand(problem):
        if demand_supported():
            return
        raise HTTPException(
            422, "問題を渡せません: 需要の予測と発注の問題"
            "ですが、同梱の ML-Quest は需要の予測と発注に対応していないバージョンです。"
            "ML-Quest を需要の予測と発注に対応するバージョンに更新してください。"
        )
    # 使えない役割と正解の種類を, 画面の選択肢と同じ言葉で
    if is_column_part(problem) or is_generate(problem) or (
        is_anomaly(problem) or is_uplift(problem) or ml_quest.is_text_target(problem)
        or ml_quest.is_segments_target(problem)
        or ml_quest.is_audio_target(problem)
        or ml_quest.is_array_target(problem)
    ):
        return
    # 式で組み立てる問題は, 式がデータを使うときだけ. 要るかと理由の文は進み
    # と同じ所 (ML-Quest の stage_needs) から取る
    if ml_quest.is_composed(problem):
        need = ml_quest.stage_needs(problem)["data"]
        if need["needed"]:
            return
        raise HTTPException(422, need["reason"])
    part = ml_quest.PART
    role = ml_quest.active_value(problem, f"{part}.role")
    kind = ml_quest.active_value(problem, f"{part}.target.kind")
    if is_rank(problem):
        raise HTTPException(
            422, "ランキングの問題にはレシピがありません (反応の表をファイル "
            "1 つのままテンプレートに渡し、分割はテンプレートが時刻で行うため)。反応の表"
            "の分析の画面から、そのまま学習のプロジェクトへ書き出してください。"
        )
    if is_group(problem):
        raise HTTPException(
            422, "クラスタリングの問題にはレシピがありません (表をファイル 1 つ"
            "のままテンプレートに渡し、分割はテンプレートが行うため)。グループ分けのタブから、"
            "そのまま学習のプロジェクトへ書き出してください。"
        )
    if ml_quest.is_own(problem):
        raise HTTPException(422, OWN_REFUSAL)
    advice = ""
    if role == "effect" and ml_quest.active_value(
        problem, f"{part}.autonomous"
    ) is True:
        why = ("方策は行動の結果を環境とのやり取りで集めるので、データの"
               "分析の段階を通りません")
    else:
        why = "この役割と正解の種類はまだ扱えません"
        advice = next_step(problem)
    # 役割の名前は ML-Quest の表から引く (段階をまたいで同じ名前にするため).
    # 表に無い役割はキーのまま出す (エラーの文を作る途中で止まらないように)
    def roles(key: str) -> str:
        return str(ml_quest.ROLE_NAMES.get(key, key))

    raise HTTPException(
        422,
        f"この問題の役割 {choice_text(ml_quest.ROLES, role)} "
        f"(正解の種類 {choice_text(ml_quest.TARGET_KINDS, kind)}) は"
        f"「問題から始める」と問題の設定への反映には使えません ({why})。"
        f"{advice}{'「問題から始める」を' if advice else ''}"
        "使えるのは次の 5 つの場合です。"
        f"「{roles('predict')}」で、正解の種類が表の列、画像の領域、点群、"
        "異常、予測期間の需要、文、時間の区間、音声、数値の配列のどれかの場合。"
        f"「{roles('generate')}」で、正解の種類が画像、表、文のどれかの場合。"
        f"「{roles('rank')}」か「{roles('group')}」の場合。"
        f"「{roles('effect')}」の場合 (価格の最適化を含む)。"
        f"「{roles('compose')}」で、式がデータを使う場合。"
        "データは「データを登録」から入れて分析できます。"
    )


def require_items(problem: dict[str, Any]) -> None:
    """
    役割がファイルの組 (予測で, 正解が画像の領域か点群) でなければ
    止める関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        列の予測と画像か表の生成なら 422 (データの画面から始める), 他は
        require_recipe と同じ 422
    """
    # 列の予測と画像か表の生成は登録したデータで始める
    if is_items_part(problem):
        return
    if is_column_part(problem) or is_generate(problem) or is_rank(problem) or (
        is_group(problem) or is_anomaly(problem) or is_uplift(problem)
        or is_price(problem) or is_demand(problem) or ml_quest.is_text_target(problem)
        or ml_quest.is_segments_target(problem)
        or ml_quest.is_audio_target(problem)
        or ml_quest.is_array_target(problem) or ml_quest.is_composed(problem)
    ):
        raise HTTPException(
            422, "この問題は列の予測か、画像か表の生成か、異常の検知か、"
            "効果の見積もりか、価格の最適化か、需要の予測と発注か、"
            "ランキングか、クラスタリングか、式で組み立てる問題か、正解が文、"
            "時間の区間、音声、数値の配列のどれかの問題です。"
            "データの画面の「問題から始める」で始めてください。"
        )
    require_recipe(problem)


def linked_problem(
    request: Request, source_id: str
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """
    登録したデータと, 始めた問題の設定の場所と中身を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    linked: tuple[dict[str, Any], Path, dict[str, Any]]
        登録したデータ, problem.yaml の場所, 問題の設定

    Raises
    ----------
    HTTPException
        linked_versioned と同じ
    """
    # 中身の目印は使わない
    source, path, problem, _ = linked_versioned(request, source_id)
    linked = (source, path, problem)

    return linked


def linked_versioned(
    request: Request, source_id: str
) -> tuple[dict[str, Any], Path, dict[str, Any], str]:
    """
    登録したデータと, 始めた問題の設定の場所, 中身と, 同じ中身から作った
    中身のハッシュ値を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    linked: tuple[dict[str, Any], Path, dict[str, Any], str]
        登録したデータ, problem.yaml の場所, 問題の設定, 中身のハッシュ値

    Raises
    ----------
    HTTPException
        問題の設定から始めていないか無い場合は 404, 読めないか別の問題の
        設定に置き換わった場合は 422
    """
    # 登録したデータに持つ場所と, 始めたときの作った時刻
    source = find_source(request, source_id)
    text = source.get("problem")
    if not isinstance(text, str):
        raise HTTPException(
            404, f"データ {source_id} は問題から始めたデータではありません。"
        )
    path = problem_file(text)
    # 始めたときの段 (段に分けた問題から始めたデータだけが持つ)
    problem, version = read_problem_bytes(
        path, source_part(source), chosen=True
    )
    created = source.get("problem_created")
    if created and str(problem.get("created_at")) != created:
        raise HTTPException(
            422, f"{path} が始めたときと別の問題に替わっています。"
        )
    linked = (source, path, problem, version)

    return linked


def source_part(source: dict[str, Any]) -> Optional[str]:
    """
    段に分けた問題から始めたデータの, 始めたときの段の名前を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    part: Optional[str]
        段の名前 (段が 1 つの問題から始めたデータは None)
    """
    # 文字の名前だけ
    part = source.get("problem_part")

    return part if isinstance(part, str) else None


def chosen_part(path: Path) -> Optional[str]:
    """
    始める問題が段に分けた問題なら, リクエストで選んだ段の名前を返す関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    part: Optional[str]
        段の名前 (段が 1 つの問題は None. 登録したデータに残す)
    """
    # 読めた後なので, 段に分けた問題なら選んだ段は必ずある
    try:
        whole = ml_quest.load_problem(path)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return None
    part = CURRENT_PART.get() if part_names(whole) else None

    return part


def version_of(path: Path) -> str:
    """
    問題の設定のファイルの中身のハッシュ値 (sha256) を返す関数

    更新の時刻は秒の単位なので, 同じ秒の変更も見分けられるように中身で

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    version: str
        中身の sha256 の 16 進
    """
    # ファイルの中身の要約 (読んだ後に消えた場合も 422)
    try:
        version = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise HTTPException(
            422, f"問題を読めません: {error}"
        ) from error

    return version


def unchanged(path: Path, version: str) -> None:
    """
    問題の設定のファイルが, 確かめたときから変わっていないことを確かめる
    関数

    Parameters
    ----------
    path: Path
        problem.yaml
    version: str
        確かめたときの中身のハッシュ値

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        変わった場合は 409
    """
    # 中身の目印の比べ
    if version_of(path) != version:
        raise HTTPException(409, CHANGED)


def apply_of(
    problem: dict[str, Any], recipe: dict[str, Any],
    kind: Optional[str] = None
) -> dict[str, Any]:
    """
    レシピを問題の設定に試しに反映する関数 (形は確かめない. 保存はしない)

    ML-Quest の apply_recipe で反映する. 正解が文の問題では, ML-Quest に無い
    食い違い (書けないデータの種類, 正解の文の手順と 1 件ごとの前処理の
    モデルの違い. text_target.text_conflicts) を足す

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (レシピで書き出す役割)
    recipe: dict[str, Any]
        ML-EDA のレシピ (load_recipe で確かめたもの)
    kind: Optional[str] = None
        登録したデータの種類 (正解が文の問題で, 書けない種類を食い違いに
        するため)

    Returns
    ----------
    trial: dict[str, Any]
        problem, changes, conflicts, choices

    Raises
    ----------
    ValueError
        反映できない答えの場合
    """
    # 正解が文の問題は, ML-Quest に無い確かめを足す
    trial: dict[str, Any] = ml_quest.apply_recipe(problem, recipe)
    if ml_quest.is_text_target(problem):
        trial["conflicts"] = [*trial["conflicts"],
                              *text_conflicts(recipe, kind)]

    return trial


def trial_of(
    problem: dict[str, Any], recipe: dict[str, Any],
    kind: Optional[str] = None
) -> dict[str, Any]:
    """
    レシピを問題の設定に試しに反映する関数 (保存はしない)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    recipe: dict[str, Any]
        ML-EDA のレシピ
    kind: Optional[str] = None
        登録したデータの種類 (apply_of に渡す)

    Returns
    ----------
    trial: dict[str, Any]
        apply_recipe の結果 (problem, changes, conflicts, choices)

    Raises
    ----------
    HTTPException
        レシピの形のエラーと, 反映できない答えは 422
    """
    # レシピで書き出す役割であることと, レシピの形を確かめてから
    require_recipe(problem)
    try:
        checked = ml_eda.load_recipe(recipe)
        trial = apply_of(problem, checked, kind)
    except SHAPE_ERRORS as error:
        raise HTTPException(422, str(error)) from error

    return trial


# 列の使い方を確かめる, 列の予測のタスク (決めていないレシピも)
COLUMN_TASKS = (None, "", "classification", "regression", "forecasting")


def group_answer(
    trial: dict[str, Any], problem: dict[str, Any], recipe: dict[str, Any]
) -> dict[str, Any]:
    """
    レシピのグループの分割の列を, 問題の相手をまとめる列に答える関数

    目的変数を決める列のカードで「グループの列にして削除する」を選ぶと,
    レシピの分割がグループの分割になる. 問題で相手をまとめる列を決めて
    いなければ, 反映するときに同じ列を問題に答える (問題とレシピの食い
    違いを残さないため). 問題で決めていれば何もしない (画面はこの場合に
    選択肢を出さない). 問題の列 (information.columns) に無い列 (手順で
    作った列など) と, 目的変数, 時刻の列, 時刻で分ける列は答えず, ML-Quest
    の食い違いの注意を残す (答えると ML-Quest が断るため)

    Parameters
    ----------
    trial: dict[str, Any]
        trial_of の結果
    problem: dict[str, Any]
        段だけを持つ問題の設定
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    answered: dict[str, Any]
        trial と同じ形. 答えたなら, problem に答えを入れ, changes に足し,
        相手をまとめる列の食い違いの注意を除く
    """
    # グループの分割で列があり, 問題で決めていないときだけ
    key = "ml.parts.0.group_column"
    split = recipe.get("split") or {}
    column = split.get("column")
    if split.get("method") not in GROUP_SPLITS or not isinstance(
        column, str
    ) or not column or ml_quest.active_value(problem, key):
        return trial

    # 問題の列で, 目的変数と時刻の列でないものだけ
    columns = ml_quest.active_value(problem, "information.columns") or []
    reserved = {
        recipe.get("target"),
        ml_quest.active_value(problem, "ml.parts.0.target.column"),
        ml_quest.active_value(problem, "ml.parts.0.time_column"),
        ml_quest.active_value(problem, "ml.parts.0.split_time_column"),
    }
    if column not in columns or column in reserved:
        return trial
    try:
        updated = ml_quest.answer(trial["problem"], key, column)
    except ValueError:
        return trial
    answered = {
        **trial,
        "problem": updated,
        "changes": [*trial["changes"],
                    f"相手をまとめる列を {column} に反映した"],
        "conflicts": [item for item in trial["conflicts"]
                      if item["id"] != key or item["level"] == "error"],
    }

    return answered


# 系列を分ける列の問い
SERIES_KEY = "ml.parts.0.series_by"


def series_conflict(problem: dict[str, Any], recipe: dict[str, Any]) -> str:
    """
    系列を分けていないレシピの, 問題との食い違いの文を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        段だけを持つ問題の設定
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    message: str
        文. 問題で答えた列が手順に入っていなければ, その列を書く
    """
    wanted = as_names(ml_quest.active_value(problem, SERIES_KEY))
    left_out = any(
        not set(wanted) <= set(as_names(step.get("by")))
        for step in recipe.get("steps") or []
        if step.get("op") in SERIES_STEPS
    )
    if wanted and left_out:
        reason = (
            f"問題では {' と '.join(wanted)} で系列を分けると答えていますが、"
            "レシピの手順に入っていません。"
        )
    else:
        reason = (
            "同じ時刻の行が何行もありますが、レシピの手順では系列を分けきれて"
            "いません。"
        )
    message = f"{reason}「決めてほしいこと」で、系列の分け方を決めてください。"

    return message


def series_answer(
    trial: dict[str, Any], problem: dict[str, Any], recipe: dict[str, Any]
) -> dict[str, Any]:
    """
    レシピの系列を分ける列を, 問題の系列を分ける列に答える関数

    問題は, 今のやり方 (前の日と同じ量など) の損と, 結論のまとめ方にも系列を
    分ける列を使う. 問題で決めていなければ, 反映するときに同じ列を答える.
    決めた列とレシピが違えば注意を足す (レシピで分けていないことは, 値が
    混ざるときに別に知らせる)

    Parameters
    ----------
    trial: dict[str, Any]
        trial_of の結果
    problem: dict[str, Any]
        段だけを持つ問題の設定
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    answered: dict[str, Any]
        trial と同じ形. 答えたなら, problem に答えを入れ, changes に足す
    """
    # どの手順も同じ列で分けていて, 問題で聞いている (時系列の予測) ときだけ
    found = {tuple(as_names(step.get("by")))
             for step in recipe.get("steps") or []
             if step.get("op") in SERIES_STEPS}
    by = list(found.pop()) if len(found) == 1 else []
    if not by or ml_quest.active_value(
        problem, "ml.parts.0.task"
    ) != "forecasting":
        return trial
    wanted = as_names(ml_quest.active_value(problem, SERIES_KEY))
    if wanted:
        if set(wanted) == set(by):
            return trial
        conflicts = [*trial["conflicts"], {
            "level": "warning", "id": SERIES_KEY,
            "message": f"系列を分ける列が、問題では {' と '.join(wanted)}、"
                       f"レシピでは {' と '.join(by)} です。どちらかに"
                       "そろえてください。",
        }]
        return {**trial, "conflicts": conflicts}

    # 問題の列で, 目的変数と時刻の列でないものだけ
    columns = ml_quest.active_value(problem, "information.columns") or []
    reserved = {
        recipe.get("target"),
        ml_quest.active_value(problem, "ml.parts.0.target.column"),
        ml_quest.active_value(problem, "ml.parts.0.time_column"),
    }
    if not set(by) <= set(columns) or set(by) & reserved:
        return trial
    try:
        updated = ml_quest.answer(trial["problem"], SERIES_KEY, by)
    except ValueError:
        return trial
    answered = {
        **trial, "problem": updated,
        "changes": [*trial["changes"],
                    f"系列を分ける列を {' と '.join(by)} に反映した"],
    }

    return answered


def checked_trial(
    source: dict[str, Any], path: Path, problem: dict[str, Any],
    recipe: dict[str, Any]
) -> dict[str, Any]:
    """
    レシピを問題の設定に試しに反映し, 学習に使う列の確認を足す関数

    ML-Quest の apply_recipe の結果に, 次のものを足す. 問題の設定で読み方が
    変わったのに前の読み方で読んでいる (エラー), 足した入力データのせいで学習の
    コードを書き出せない (注意), 目的変数を決める列を学習に使う (エラー),
    複数の系列を分けていない (エラー), 問題で分かる列をレシピで削除している
    (選ぶ問い),
    前の段が予測しない列を後ろの段で使う (注意). 目的変数を決める列は,
    分かる列に移す答えを選べなくする

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ
    path: Path
        problem.yaml
    problem: dict[str, Any]
        段だけを持つ問題の設定
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    trial: dict[str, Any]
        trial_of と同じ形 (problem, changes, conflicts, choices)

    Raises
    ----------
    HTTPException
        trial_of と同じ
    """
    # 問題の設定で変えた読み方を, 前の読み方のデータで見逃さない (確認と
    # 反映の両方で止める)
    trial = trial_of(problem, recipe, source.get("kind"))
    if recipe.get("materials"):
        # データセットは書き出せるので止めない (コードを自分で書く人もいる)
        plain = {key: value for key, value in recipe.items()
                 if key != "materials"}
        refusal = code_refusal(
            trial_of(problem, plain, source.get("kind"))["problem"],
            trial["problem"]
        )
        trial = trial if refusal is None else {**trial, "conflicts": [
            *trial["conflicts"], {
                "level": "warning", "id": "data.code",
                "message": "このレシピでは、学習のコードを書き出せません。"
                           f"{refusal}",
            }
        ]}
    if reading_changed(source):
        trial = {**trial, "conflicts": [{
            "level": "error", "id": "data.reading",
            "message": READING_CONFLICT,
        }, *trial["conflicts"]]}

    # 列の予測のレシピだけ
    if recipe.get("task") not in COLUMN_TASKS:
        return trial
    trial = group_answer(trial, problem, recipe)
    trial = series_answer(trial, problem, recipe)

    # 元の表で目的変数を決める列と, そのうち学習に使う列 (読めなければ
    # 確かめない. 読めない理由は前処理の欄に出る)
    decisive: dict[str, dict[str, str]] = {}
    used: list[str] = []
    mixed: list[str] = []
    if source.get("kind") in FEATURE_KINDS:
        try:
            data, data_key = load_keyed(source)
        except HTTPException:
            data = None
        if data is not None:
            decisive = {item["column"]: item for item in all_decisive(
                data, data_key, recipe,
                ml_quest.active_value(problem, "ml.parts.0.task")
            )}
            issues = feature_issues(source, recipe, (data, data_key))
            used = list((issues or {}).get("decisive") or [])
            mixed = list((issues or {}).get("series") or [])
    target = recipe.get("target")
    conflicts = list(trial["conflicts"])
    conflicts += [{
        "level": "error", "id": "information.known",
        "message": f"{name} の値だけで目的変数 {target} が決まるので、学習"
                   f"に使えません。レシピで {name} を削除してください。理由は"
                   "下の「決めてほしいこと」にあります。",
    } for name in used if name in decisive]
    # 複数の系列が並ぶのに, 過去の値と正解の手順で分けていない (問題で後から
    # 答えても, 保存したレシピには入らない). 起きることは「決めてほしいこと」に出る
    if mixed:
        conflicts.append({
            "level": "error", "id": SERIES_KEY,
            "message": series_conflict(problem, recipe),
        })

    # ML-Quest の選ぶ問いのうち, 目的変数を決める列は削除だけ
    choices = []
    for choice in trial["choices"]:
        found = decisive.get(choice["column"])
        if found is not None:
            asked = str(choice["message"]).rstrip("。")
            choice = {
                **choice, "options": ["drop"],
                "message": f"{asked}。{found['rule']}{found['guess']}"
                           + ("その場合、学習には使えません。"
                              if found["guess"] else "学習には使えません。"),
            }
        choices.append(choice)
    choices += known_dropped(problem, recipe, decisive)

    # 前の段が予測しない列
    try:
        whole = ml_quest.load_problem(path)
    except READ_ERRORS:
        whole = None
    gap = None if whole is None else chain_gap(
        whole, source_part(source), problem, recipe
    )
    if gap is not None:
        conflicts.append(gap)
    checked = {**trial, "conflicts": conflicts, "choices": choices}

    return checked


def recipe_reading(
    problem: dict[str, Any], recipe: dict[str, Any], load: dict[str, Any],
    notes: list[str]
) -> tuple[Path, str, dict[str, Any], ml_eda.Data]:
    """
    問題の設定に入れたデータを, 問題の設定で決めた読み方で読む関数

    レシピで書き出す役割の問題で, 始めるときと, 問題の設定で読み方が
    変わった後に読み直すときに使う.
    問題で学習に使う列が文の列 1 つだけなら, 文として読む

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (レシピで書き出す役割)
    recipe: dict[str, Any]
        ML-Quest の recipe_from が返したレシピ
    load: dict[str, Any]
        ML-Quest の recipe_from が返した読み方 (path, loader, options)
    notes: list[str]
        通知の文の並び (文として読んだ旨を足す)

    Returns
    ----------
    loaded: tuple[Path, str, dict[str, Any], ml_eda.Data]
        データの場所, 読み込みの名前, 読み込みの設定, 読み込んだデータ

    Raises
    ----------
    HTTPException
        データが無ければ 404, 読めないか, 役割に合わなければ 422
    """
    # 読めること, 目的の列があること (画像か表の生成は目的の列が無く,
    # データの種類が正解の種類に合うこと. 異常の検知は表であることと, 答えた
    # 正解の列と行の id の列があること. 効果の見積もりは表であることと,
    # 結果の列, 処置の列と行の id の列があること. 価格の最適化は表で
    # あることと, 答えた売れた数, 値段, 原価, 商品の id, 行の id の列がある
    # こと. 需要の予測と発注は表であることと, 答えた日ごとの売れた数,
    # 商品の id, 日付, 在庫の数, 行の id の列があること. 正解が時間の区間の
    # 問題は音声であることと, 区間の表を読んだ区間の列があること. 正解が
    # 音声の問題は音声であることと, 目的の列が正解の音声を指す列であること.
    # 正解が数値の配列の問題は数値の配列であることと, 正解の配列を選んで
    # いること. 式で組み立てる問題は, 式が正解の配列を使うときだけ, 目的の列が
    # あること)
    data_path = Path(load["path"])
    if not data_path.exists():
        raise HTTPException(404, f"データ {data_path} が見つかりません。")
    options = dict(load.get("options") or {})
    loader = load.get("loader")
    if not loader:
        candidates = ml_eda.detect(data_path)
        if not candidates:
            raise HTTPException(422, unreadable_message(data_path))
        loader = candidates[0]["loader"]
    # 登録の前の確認と同じく, メモリに載らない表は読まずに断り, 1 件ごとの
    # 前処理の上限を超える件は通知に足す
    notes.extend(place_limits(data_path, str(loader)))
    data = load_source(
        {"path": str(data_path), "loader": loader, "options": options}
    )
    target = recipe.get("target")
    text = known_text_column(problem, data, target)
    if text is not None:
        options = {**options, "text_column": text}
        data = load_source(
            {"path": str(data_path), "loader": loader, "options": options}
        )
        notes.append(TEXT_NOTE.format(name=text))
    if is_generate(problem):
        kind = ml_quest.active_value(problem, f"{ml_quest.PART}.target.kind")
        # 名前はデータの種類の名前 (ML-EDA の KIND_NAMES) から引く
        name = ml_eda.KIND_NAMES[kind]
        if data.kind not in GENERATE_KINDS[kind]:
            raise HTTPException(
                422, f"{data_path.name} は{name}のデータではありません。"
                f"作るものが{name}の問題には、問題の設定の段階の「手元"
                f"のデータは」で{name}のデータを入れてください。"
            )
    elif is_anomaly(problem):
        check_anomaly_start(data, data_path, recipe)
    elif is_uplift(problem):
        check_uplift_start(data, data_path, recipe)
    elif is_price(problem):
        check_price_start(data, data_path, recipe)
    elif is_demand(problem):
        check_demand_start(data, data_path, recipe)
    elif ml_quest.is_text_target(problem):
        # 正解の文の手順を書ける種類だけ. 正解の文の列は登録するときに
        # 決める (問題の問いに無いため)
        if data.kind not in text_kinds():
            raise HTTPException(422, kind_refusal(data_path.name, data.kind))
        if target and target not in [str(n) for n in data.frame.columns]:
            raise HTTPException(
                422, f"正解の文の列 {target} がデータにありません。"
            )
    elif ml_quest.is_segments_target(problem):
        check_segments_start(data, data_path, target)
    elif ml_quest.is_audio_target(problem):
        check_audio_start(data, data_path, target)
    elif ml_quest.is_array_target(problem):
        check_array_start(data, data_path, target)
    elif ml_quest.is_composed(problem) and target is None:
        # 目的変数の無い問題. 式で使う名前がデータにあるかは, 問題の設定の段階で
        # ML-Quest が確かめる
        pass
    elif target not in [str(name) for name in data.frame.columns]:
        raise HTTPException(
            422, f"目的変数 {target} がデータにありません。"
        )
    loaded = (data_path, str(loader), options, data)

    return loaded


@router.post("/problems/start", status_code=201)
def start_from_problem(
    request: Request, body: ProblemStart
) -> dict[str, Any]:
    """
    問題の設定から, データを登録してレシピのテンプレートを保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: ProblemStart
        問題の設定の場所

    Returns
    ----------
    started: dict[str, Any]
        source (登録したデータ. ファイルの組の役割では None),
        problem (problem.yaml の場所), form (ファイルの組の書き出しの画面の
        欄. 列の予測, 画像か表の生成, 異常の検知, 効果の見積もり, 価格の
        最適化と需要の予測と発注では None), notes
        (通知の文の並び), tab (開くタブ. クラスタリングでは export, 他は
        None)

    Raises
    ----------
    HTTPException
        問題の設定かデータが無ければ 404, 渡せないか読めなければ 422
    """
    # 渡せる問題の設定と, 入れたデータ. ファイルの組の役割は登録せず,
    # 書き出しの画面へ
    path = problem_file(body.path)
    problem = read_problem(path)
    if is_items_part(problem):
        draft = pairs_draft(problem)
        started: dict[str, Any] = {
            "source": None, "problem": str(path),
            "form": PAIR_FORMS[draft["export"]["function"]],
            "notes": pairs_notes(draft), "tab": None,
        }
        return started
    if is_rank(problem):
        started = start_rank(request, path, problem)
        return started
    if is_group(problem):
        started = start_group(request, path, problem)
        return started
    require_recipe(problem)
    try:
        start = ml_quest.recipe_from(problem)
        recipe = ml_eda.load_recipe(start["recipe"])
    except SHAPE_ERRORS as error:
        raise HTTPException(
            422, f"問題を渡せません: {error}"
        ) from error
    load = start["load"]
    if load is None:
        raise HTTPException(422, NO_DATA)

    # 読めることと, 目的の列などがあることを確認して登録し, レシピを保存
    notes = [str(note) for note in start["notes"]]
    data_path, loader, options, data = recipe_reading(
        problem, recipe, load, notes
    )
    # 正解が文の問題は, 正解の文の列を読み込んだデータから決める (決め
    # られなければ画面で選ぶ). ML-Quest の通知を, 決めた後のものに替える
    filled = text_start(problem, start, data)
    if filled is not start:
        notes = [str(note) for note in filled["notes"]] + notes[
            len(start["notes"]):
        ]
        recipe = ml_eda.load_recipe(filled["recipe"])
    # 前の問題で決めた手順があれば, 下書きに重ねて始める
    store = get_store(request)
    draft = recipe
    laid = laid_recipe(
        store, path, problem, draft, [str(name) for name in data.frame.columns]
    )
    recipe = laid.recipe
    target = recipe.get("target")
    source = store.add(data_path, problem["name"], loader, data.kind, options)
    # 通知 (作るものの落とす列と欠損, 画像の大きさなど) は画面の問題の
    # 設定のカードに出し続けるので, 登録したデータに持つ
    source = store.update(source["id"], {
        "target": target, "problem": str(path),
        "problem_part": chosen_part(path),
        "problem_created": str(problem["created_at"]),
        "problem_notes": [*notes, *laid.notes],
        "problem_load": reading_mark(load, loader, options),
        "problem_draft": draft, "problem_carried": laid.notes,
    }) or source
    notes = [*notes, *laid.notes]
    store.write_recipe(source["id"], recipe)
    started = {"source": source_view(source), "problem": str(path),
               "form": None, "notes": notes, "tab": None}

    return started


def laid_recipe(
    store: SourceStore, path: Path, problem: dict[str, Any],
    draft: dict[str, Any], columns: list[str]
) -> Laid:
    """
    前の問題で決めた手順の記録があれば, 始めるレシピの下書きに重ねる関数

    記録は消さない (データを入れ直して始め直しても, もう一度使うため)

    Parameters
    ----------
    store: SourceStore
        保存場所
    path: Path
        始める問題の problem.yaml の絶対パス
    problem: dict[str, Any]
        始める問題の設定
    draft: dict[str, Any]
        問題の答えから作ったレシピ
    columns: list[str]
        始めるデータの列

    Returns
    ----------
    laid: Laid
        始めるレシピと, 引き継いだものと引き継がなかったものの文 (記録が
        無ければ, 下書きのままで文は空)
    """
    part = chosen_part(path)
    record = next((
        item for item in store.read_carried()
        if item["problem"] == str(path) and item.get("part") == part
        and item.get("created") == str(problem["created_at"])
    ), None)
    if record is None:
        return Laid(draft, [])
    try:
        laid = lay_recipe(
            record["name"], record["draft"], record["recipe"], draft,
            set(record["columns"]) - set(columns),
        )
        laid = Laid(ml_eda.load_recipe(laid.recipe), laid.notes)
    except SHAPE_ERRORS as error:
        LOGGER.warning("前の問題の手順を重ねられませんでした: %s", error)
        laid = refused(str(record.get("name")), draft, UNFIT)

    return laid


def trained_source(
    request: Request, problem: dict[str, Any], path: Path
) -> Optional[dict[str, Any]]:
    """
    学習に使ったデータセットを書き出した, 登録したデータを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の絶対パス

    Returns
    ----------
    source: Optional[dict[str, Any]]
        登録したデータ. 書き出していなければ, この問題から始めた最も新しい
        もの (始めていなければ None)

    Raises
    ----------
    OSError
        目印のファイルか保存場所を読めない場合
    """
    # 学習のプロジェクトを書き出していない問題は, 書き出し先が無い
    try:
        source = exported_source(
            request, problem, path, project_record(problem)
        )
    except HTTPException:
        source = None
    if source is None:
        source = next(linked_sources(request, problem, path), None)

    return source


def carried_record(
    request: Request, path: Path
) -> Optional[dict[str, Any]]:
    """
    問題で決めた手順を, 次の問題の始まりに使う記録にする関数

    Parameters
    ----------
    request: Request
        リクエスト
    path: Path
        問題の problem.yaml の絶対パス (段に分けた問題は CURRENT_PART の段)

    Returns
    ----------
    record: Optional[dict[str, Any]]
        name, draft, recipe, columns (SourceStore.keep_carried と同じ).
        レシピを使わない役割か, 分析を始めていないか, 答えから作った下書きの
        ままなら None
    """
    try:
        problem = read_problem(path)
        require_recipe(problem)
        source = trained_source(request, problem, path)
    except (HTTPException, OSError):
        return None
    recipe = get_store(request).read_recipe(source["id"]) if source else None
    if source is None or recipe is None:
        return None

    # 比べる元の下書き. 手順を反映した問題では, 反映した手順が次の問題にも写って
    # いる. 始めたときの下書きの記録が無いデータは, 今の答えから作り直す
    draft = ml_quest.get_value(problem, "data.recipe") or source.get(
        "problem_draft"
    )
    try:
        if draft is None:
            draft = start_recipe(problem, source)["recipe"]
        draft, recipe = (ml_eda.load_recipe(tidy(item))
                         for item in (draft, recipe))
    except (HTTPException, OSError, *SHAPE_ERRORS):
        return None
    if tidy(draft) == tidy(recipe):
        return None

    # 前のデータが残っていなければ, 無くなった列は分からない
    try:
        columns = [str(name) for name in load_source(source).frame.columns]
    except (HTTPException, OSError):
        columns = []
    record = {
        "name": str(problem["name"]), "draft": draft, "recipe": recipe,
        "columns": columns,
    }

    return record


@router.post("/problems/carry")
def carry_recipe(request: Request, body: ProblemCarry) -> dict[str, Any]:
    """
    前の問題で決めた手順を, 次の問題をこの段階で始めるときに使うようにする
    関数

    今の手順を写しておくので, 後で前の問題を変えても消しても, 次の問題は
    変わらない. 次の問題はまだ始めない (データを替えてから始められるように).
    同じ問題にもう一度頼まれたら, 前の写しと入れ替える

    Parameters
    ----------
    request: Request
        リクエスト
    body: ProblemCarry
        次の問題と前の問題の場所

    Returns
    ----------
    carried: dict[str, Any]
        parts (手順を写した段の名前の並び. 段が 1 つの問題では [null].
        写すものが無ければ空)

    Raises
    ----------
    HTTPException
        問題が無ければ 404, 読めないか, 記録を書けなければ 422
    """
    path, previous = problem_file(body.path), problem_file(body.previous)
    try:
        whole, before = (
            ml_quest.load_problem(place) for place in (path, previous)
        )
    except SHAPE_ERRORS + READ_ERRORS as error:
        raise HTTPException(422, f"問題を読めません: {error}") from error

    # 段ごとに写す. 次の問題は, 前の問題と同じ段を持つ
    records = []
    for part in part_names(before) or [None]:
        token = CURRENT_PART.set(part)
        try:
            record = carried_record(request, previous)
        finally:
            CURRENT_PART.reset(token)
        if record is not None:
            records.append({
                "problem": str(path), "created": str(whole["created_at"]),
                "part": part, **record,
            })
    try:
        get_store(request).keep_carried(str(path), records)
    except OSError as error:
        raise HTTPException(
            422, f"データの分析の保存場所に書けません: {error}"
        ) from error
    carried = {"parts": [record["part"] for record in records]}

    return carried


def reading_mark(
    load: dict[str, Any], loader: str,
    options: Optional[dict[str, Any]] = None, read_by: Optional[str] = None
) -> dict[str, Any]:
    """
    問題の設定の読み方の記録を作る関数

    始めたときと読み直したときに, 登録したデータに持つ. 後で問題の設定の
    今の読み方と比べるためと, 今の設定と比べてデータの分析の画面で変えた
    設定を見分けるため

    Parameters
    ----------
    load: dict[str, Any]
        ML-Quest の recipe_from が返した読み方 (path, loader, options)
    loader: str
        問題の設定の読み方で使った読み込みの名前 (問題の設定に無ければ推定
        したもの. 画面で変えて残した読み込みではない)
    options: Optional[dict[str, Any]] = None
        登録した読み込みの設定. 問題の答えから決めた設定 (DERIVED_OPTIONS.
        文の列) をここから写す. 画面が, 触っていない文の列を変えた項目と
        数えないため (読み方の比べでは, この設定を除く)
    read_by: Optional[str] = None
        登録した読み込みの名前 (データの分析の画面で変えて残したもの. None なら
        loader と同じ)

    Returns
    ----------
    mark: dict[str, Any]
        loader (問題の設定の読み込み. 無ければ None), used_loader (問題の
        設定の読み方で使った読み込み), options (問題の設定の読み込みの設定
        と, 問題の答えから決めた設定), decided (DERIVED_OPTIONS のうち,
        問題の設定が決めていた設定の名前. 答えが無くなったことに気付くため),
        noted (通知を求めたときに登録した読み込み loader と設定 options. 後
        で設定を変えたら, 画面が通知を古いものとして折りたたむ)
    """
    # JSON に書けない値は文字にそろえる
    given = dict(load.get("options") or {})
    for key in DERIVED_OPTIONS:
        if options is not None and key in options:
            given[key] = options[key]
    mark = {
        "loader": load.get("loader") or None,
        "used_loader": loader,
        "options": json.loads(json.dumps(given, default=str)),
        "decided": decided_options(load),
        "noted": {"loader": read_by or loader, "options": json.loads(
            json.dumps(given if options is None else options, default=str)
        )},
    }

    return mark


def decided_options(load: dict[str, Any]) -> list[str]:
    """
    問題の答えから決める設定のうち, 問題の設定が決めているものの名前を返す
    関数

    文の列は, 問題の設定で「入力の文の列はどれですか」に答えれば問題の設定が
    決め, 答えていなければ始めるときにデータから決める (known_text_column)

    Parameters
    ----------
    load: dict[str, Any]
        ML-Quest の recipe_from が返した読み方 (path, loader, options)

    Returns
    ----------
    names: list[str]
        DERIVED_OPTIONS のうち, 値のある設定の名前
    """
    options = load.get("options") or {}
    names = [key for key in DERIVED_OPTIONS if options.get(key)]

    return names


def comparable(
    options: Any, keys: Optional[tuple[str, ...]] = None
) -> str:
    """
    読み込みの設定を, 比べられる文字列にする関数

    Parameters
    ----------
    options: Any
        読み込みの設定
    keys: Optional[tuple[str, ...]] = None
        比べる設定の名前 (None なら, 問題の答えから決める設定を除いた全て)

    Returns
    ----------
    text: str
        キーの順をそろえた JSON
    """
    # 辞書でなければ空として比べる
    given = options if isinstance(options, dict) else {}
    picked = {
        key: value for key, value in given.items()
        if (key in keys if keys is not None else key not in DERIVED_OPTIONS)
    }
    text = json.dumps(picked, sort_keys=True, default=str)

    return text


def problem_reading(
    source: dict[str, Any]
) -> Optional[tuple[dict[str, Any], bool]]:
    """
    問題の設定が今決めている読み方を返す関数 (問題から始めたデータで使う)

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    reading: Optional[tuple[dict[str, Any], bool]]
        ML-Quest の recipe_from が返す読み方 (path, loader, options) と, 問題
        の設定の段階で, 今の答えでデータを読み直していないか (読み直すまで新
        しい読み方は決まらないので, 前の読み方を返す). 次の場合は None. 問題
        から始めていない, 問題を読めない, 別の問題に替わった, レシピで書き出
        す役割でない, データを入れていない
    """
    # 読めない問題の設定は比べない (理由は問題のカードと書き出しで出る)
    text = source.get("problem")
    if not isinstance(text, str):
        return None
    try:
        path = problem_file(text)
        problem, _ = read_problem_bytes(
            path, source_part(source), chosen=True
        )
    except HTTPException:
        return None
    created = source.get("problem_created")
    if created and str(problem.get("created_at")) != created:
        return None
    try:
        require_recipe(problem)
        stale = ml_quest.stale_message(problem) is not None
        load: Optional[dict[str, Any]] = (
            data_place(problem) if stale
            else ml_quest.recipe_from(problem)["load"]
        )
    except (HTTPException, *SHAPE_ERRORS):
        return None
    reading = None if load is None else (load, stale)

    return reading


def reading_changed(source: dict[str, Any]) -> bool:
    """
    問題の設定の読み方が, 登録したデータを始めたときから変わったかを返す
    関数

    データの場所が変わった場合は False を返す. 問題の設定でデータを入れ
    直した場合で, この問題から始め直す別の流れで扱うため. 問題の設定の段
    階で, 今の答えでデータを読み直していなければ True を返す. 始めたときの
    読み方の記録が無いデータは, 表に整える設定 (作る列など) だけを比べる.
    比べる相手は登録したデータの設定. 文の列は, 問題の設定が始めたときか
    今決めていれば比べる (入力の文の列の答えを変えたか, 消したか, 正解の
    種類を変えて問わなくなった場合). どちらでも決めていなければ, 始める
    ときにデータから決めた文の列なので比べない

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    changed: bool
        変わっていれば True (比べられなければ False)
    """
    # 同じ場所のデータだけを比べる
    reading = problem_reading(source)
    if reading is None:
        return False
    load, stale = reading
    try:
        same = Path(str(load["path"])).resolve() == Path(
            str(source.get("path"))
        ).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    if stale or not same:
        return same
    mark = source.get("problem_load")
    if not isinstance(mark, dict):
        return comparable(load.get("options"), SHAPED_OPTIONS) != comparable(
            source.get("options"), SHAPED_OPTIONS
        )

    # decided は後から足した項目なので, 前に保存した記録には無い
    recorded = mark.get("decided")
    names = {*decided_options(load),
             *(recorded if isinstance(recorded, list) else [])}
    chosen = tuple(key for key in DERIVED_OPTIONS if key in names)
    changed = (
        (load.get("loader") or None) != mark.get("loader")
        or comparable(load.get("options")) != comparable(mark.get("options"))
        or comparable(load.get("options"), chosen) != comparable(
            mark.get("options"), chosen
        )
    )

    return changed


def detected_loader(source: dict[str, Any]) -> Optional[str]:
    """
    登録したデータのファイルを読める読み込みの候補の先頭を返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    loader: Optional[str]
        読み込みの名前 (候補が無いか調べられなければ None)
    """
    # 始めるときと同じ推定
    try:
        candidates = ml_eda.detect(Path(str(source.get("path"))))
    except (OSError, ValueError, TypeError):
        return None
    loader = str(candidates[0]["loader"]) if candidates else None

    return loader


def kept_reading(
    source: dict[str, Any], load: dict[str, Any]
) -> tuple[Optional[str], dict[str, Any]]:
    """
    問題の設定で変えた新しい読み方に, 分析の画面で変えた設定を残す関数

    始めたときの記録と今の値が違う項目は, データの分析の画面で変えたものと
    見なす. 問題の設定がその項目を変えていなければ, 画面で変えた値を残す.
    画面で消した項目は消したままにする. 読み込みの名前も同じように扱う.
    比べる相手は実際に使った読み込み (used_loader) で, 記録が無ければ問題の
    設定の読み込みか, 推定したもの

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ
    load: dict[str, Any]
        問題の設定の新しい読み方 (path, loader, options)

    Returns
    ----------
    kept: tuple[Optional[str], dict[str, Any]]
        読み込みの名前 (None なら推定する) と読み込みの設定. 記録が無ければ
        問題の設定の読み方のまま
    """
    # 記録が無ければ, どれを画面で変えたかが分からない
    loader = load.get("loader") or None
    options = dict(load.get("options") or {})
    mark = source.get("problem_load")
    if not isinstance(mark, dict) or not isinstance(
        mark.get("options"), dict
    ):
        return loader, options

    # 読み込みの名前 (画面の「別の形式で読む」で変えたもの). 実際に使った
    # 読み込みの記録が無ければ, 問題の設定の読み込みか推定したものと比べる
    used = mark.get("used_loader")
    if not isinstance(used, str):
        used = mark.get("loader") or detected_loader(source)
    if isinstance(used, str) and source.get("loader") != used and (
        loader == mark.get("loader")
    ):
        loader = source.get("loader")

    # 読み込みの設定の項目ごと
    before = mark["options"]
    current = source.get("options") or {}
    for key in set(before) | set(current):
        if key in DERIVED_OPTIONS:
            continue
        mine = comparable({key: current.get(key)}, (key,))
        if mine == comparable({key: before.get(key)}, (key,)):
            continue
        # 問題の設定が同じ項目を変えていれば, 問題の設定の値
        if comparable({key: options.get(key)}, (key,)) != comparable(
            {key: before.get(key)}, (key,)
        ):
            continue
        if key in current:
            options[key] = current[key]
        else:
            options.pop(key, None)
    kept = (loader, options)

    return kept


@router.get("/sources/{source_id}/problem/reading")
def get_problem_reading(request: Request, source_id: str) -> dict[str, Any]:
    """
    問題の設定でデータの読み方が変わったかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    reading: dict[str, Any]
        changed (変わっていれば True. 問題から始めていないデータは False)

    Raises
    ----------
    HTTPException
        データが無ければ 404
    """
    # 比べられないときは変わっていないとする
    source = find_source(request, source_id)
    reading = {"changed": reading_changed(source)}

    return reading


@router.get("/sources/{source_id}/problem/recipe")
def get_problem_recipe(
    request: Request, source_id: str
) -> dict[str, Any]:
    """
    始めた問題の設定から作る既定のレシピを返す関数

    問題から始めたときに保存するレシピと同じものを, 今の問題の設定から
    作り直す. データの画面の「調整する」の欄の要約で, 既定から変えた
    項目を数えるために使う

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    default: dict[str, Any]
        recipe (既定のレシピ. 問題から始めていないデータと, 問題の設定を
        読めないか役割がレシピを持たない場合は None)

    Raises
    ----------
    HTTPException
        データが無ければ 404
    """
    # 問題から始めていないデータは比べる既定が無い
    source = find_source(request, source_id)
    recipe: Optional[dict[str, Any]] = None
    if source.get("problem"):
        try:
            _, _, problem = linked_problem(request, source_id)
            require_recipe(problem)
            # 正解が文の問題は, 始めたときと同じく正解の文の列を読み込んだ
            # データから決める (始めた直後に変えた項目と数えないため)
            start = start_recipe(problem, source)
            recipe = ml_eda.load_recipe(start["recipe"])
        except (HTTPException, OSError, *SHAPE_ERRORS):
            recipe = None
    default = {"recipe": recipe}

    return default


@router.post("/sources/{source_id}/problem/reread")
def reread_problem(request: Request, source_id: str) -> dict[str, Any]:
    """
    問題の設定で変わった読み方で, 登録したデータを読み直す関数

    保存したレシピと, ブラウザの編集中のレシピは変えない. ただし, 録音を区間
    に分けるかが変わったときは, 保存したレシピの分割だけを合わせる (無作為のま
    までは, 同じ録音の区間が学習用と検証用の両方に入る). データの分析の画面で
    変えた読み方は, kept_reading で残せるものを残す. 残すと読めないか目的の列
    が無くなる場合は, 問題の設定の読み方に戻して通知を足す

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    reread: dict[str, Any]
        source (読み直した後のデータ), notes (始めたときの通知を求め直した
        もの), split (替えた分割の before と after と, 画面の文 note. 替えな
        ければ None)

    Raises
    ----------
    HTTPException
        データ, 問題の設定, データのファイルが無ければ 404. 問題の設定で
        データを入れ直した場合は 409. 問題を渡せない, 読めない, 役割に
        合わない場合は 422 (どの場合も登録したデータは変えない)
    """
    # 問題の設定から始めたデータであること (読めないか替わった問題は断る)
    source, _, problem = linked_problem(request, source_id)
    require_recipe(problem)
    try:
        start = ml_quest.recipe_from(problem)
        recipe = ml_eda.load_recipe(start["recipe"])
    except SHAPE_ERRORS as error:
        raise HTTPException(
            422, f"問題の設定に直す所があるので、読み直せません。{error}"
        ) from error
    load = start["load"]
    if load is None:
        raise HTTPException(422, NO_DATA)

    # 始めるときと同じ確認をして, 問題の設定の読み方で読む
    base = [str(note) for note in start["notes"]]
    notes = list(base)
    data_path, loader, options, data = recipe_reading(
        problem, recipe, load, notes
    )
    try:
        moved = data_path.resolve() != Path(str(source["path"])).resolve()
    except (OSError, RuntimeError, ValueError):
        moved = True
    if moved:
        raise HTTPException(
            409, "問題の設定でデータを入れ直したので、読み直せません。データ"
            "の分析の一覧にある「この問題から始める」を押して、新しいデータ"
            "から始め直してください。"
        )

    # 画面で変えた読み方を残して, 同じ確認をし直す (読めないか目的の列が
    # 無くなれば, 問題の設定の読み方に戻す). 記録には, 残した読み込みで
    # なく問題の設定の読み方で使った読み込みを持つ (次の読み直しでも, 画面で
    # 変えたものと見分けるため)
    problem_loader = loader
    kept_loader, kept_options = kept_reading(source, load)
    if (kept_loader, comparable(kept_options)) != (
        load.get("loader") or None, comparable(load.get("options") or {})
    ):
        kept_notes = list(base)
        try:
            data_path, loader, options, data = recipe_reading(
                problem, recipe,
                {**load, "loader": kept_loader, "options": kept_options},
                kept_notes,
            )
            notes = kept_notes
        except (HTTPException, OSError, RuntimeError, *SHAPE_ERRORS):
            notes.append(READING_KEPT_DROPPED)
    # 前の問題の手順を引き継いだことは, 読み直しても変わらない
    notes = [*notes, *(source.get("problem_carried") or [])]
    columns = [str(name) for name in data.frame.columns]
    target = source.get("target")
    changes = {
        "loader": loader, "options": options,
        "kind": data.kind, "problem_notes": notes,
        "problem_load": reading_mark(load, problem_loader, options, loader),
        "target": target if target in columns else recipe.get("target"),
    }
    updated = get_store(request).update(source_id, changes)
    if updated is None:
        raise HTTPException(404, f"データ {source_id} が見つかりません。")
    split = follow_parts(request, updated) if parts_changed(
        source, updated
    ) else None
    reread = {"source": source_view(updated), "notes": notes, "split": split}

    return reread


def known_text_column(
    problem: dict[str, Any], data: ml_eda.Data, target: Any
) -> Optional[str]:
    """
    問題で学習に使ってよいと答えた列が文の列 1 つだけなら, その列の名前を
    返す関数

    表のまま読むと, 列の型から作る手順が文の列を削除し, 学習に使う列が
    無くなる. 問題の答えから文として読むことが決まるので, データの分析の
    段階で同じことを聞き直さないため

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    data: ml_eda.Data
        表として読んだデータ
    target: Any
        目的の列の名前

    Returns
    ----------
    name: Optional[str]
        文として読む列 (表でない, 既に文として読む, 列が 1 つでない, 文の列
        でない場合は None)
    """
    # 表で, 予測の時点で分かる列が目的の列でない 1 つだけ
    if data.kind not in ("table", "timeseries"):
        return None
    known = ml_quest.active_value(problem, "information.known")
    columns = [str(name) for name in data.frame.columns]
    if (not isinstance(known, list) or len(known) != 1
            or str(known[0]) == str(target) or str(known[0]) not in columns):
        return None

    # ML-EDA の分析と同じ型の推定で文の列か (その列だけを分析する. 時刻の列が
    # 無くなるので, 時系列として読んだ表も役割の無い表として渡す)
    name = str(known[0])
    column = data.frame.columns[columns.index(name)]
    single = dataclasses.replace(
        data, frame=data.frame[[column]], kind="table", roles={}
    )
    try:
        info = ml_eda.profile(single)["columns"].get(name) or {}
    except (ValueError, TypeError):
        return None
    found = name if info.get("type") == "text" else None

    return found


def check_anomaly_start(
    data: ml_eda.Data, data_path: Path, recipe: dict[str, Any]
) -> None:
    """
    異常の検知の問題の設定から始める表を確かめる関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ入れたデータ
    data_path: Path
        入れたデータの場所
    recipe: dict[str, Any]
        ML-Quest の recipe_from のレシピ (task: anomaly)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        表か時系列でない場合と, 正解の列か行の id の列が表に無い場合は 422
    """
    # ML-EDA の異常の検知が読む種類 (表と時系列). 正解の列と行の id の列
    # (答えたときだけレシピにある)
    if data.kind not in ANOMALY_KINDS:
        raise HTTPException(
            422, f"{data_path.name} は表ではありません (種類 {data.kind})。"
            "異常の検知の問題には、問題の設定の段階の「手元のデータはどこにありますか」"
            "で異常スコアに使う列がある表を入れてください。"
        )
    columns = [str(name) for name in data.frame.columns]
    for key, title in (("target", "異常の正解の列"), ("id", "行の id の列")):
        name = recipe.get(key)
        if name is not None and name not in columns:
            raise HTTPException(
                422, f"{title} {name} がデータにありません。"
            )


def check_uplift_start(
    data: ml_eda.Data, data_path: Path, recipe: dict[str, Any]
) -> None:
    """
    効果の見積もりの問題の設定から始める表を確かめる関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ入れたデータ
    data_path: Path
        入れたデータの場所
    recipe: dict[str, Any]
        ML-Quest の recipe_from のレシピ (task: uplift)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        表か時系列でない場合と, 結果の列, 処置の列か行の id の列が表に無い
        場合は 422
    """
    # ML-EDA の効果を見積もるが読む種類 (表と時系列). 結果の列と処置の列
    # (必ずある) と, 行の id の列 (答えたときだけレシピにある)
    if data.kind not in UPLIFT_KINDS:
        raise HTTPException(
            422, f"{data_path.name} は表ではありません (種類 {data.kind})。"
            "効果の見積もりの問題には、問題の設定の段階の「手元のデータ"
            "は」で処置の列と結果の列がある表を入れてください。"
        )
    columns = [str(name) for name in data.frame.columns]
    for key, title in (("target", "結果の列"), ("treatment", "処置の列"),
                       ("id", "行の id の列")):
        name = recipe.get(key)
        if name is not None and name not in columns:
            raise HTTPException(
                422, f"{title} {name} がデータにありません。"
            )


def check_price_start(
    data: ml_eda.Data, data_path: Path, recipe: dict[str, Any]
) -> None:
    """
    価格の最適化の問題の設定から始める表を確かめる関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ入れたデータ
    data_path: Path
        入れたデータの場所
    recipe: dict[str, Any]
        ML-Quest の recipe_from のレシピ (task: price)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        表か時系列でない場合と, 売れた数, 値段, 原価, 商品の id か行の id
        の列が表に無い場合は 422
    """
    # ML-EDA の価格の最適化が読む種類 (表と時系列). 売れた数の列と値段
    # の列 (必ずある) と, 原価, 商品の id, 行の id の列 (答えたときだけ
    # レシピにある)
    if data.kind not in PRICE_KINDS:
        raise HTTPException(
            422, f"{data_path.name} は表ではありません (種類 {data.kind})。"
            "価格の最適化の問題には、問題の設定の段階の「手元のデータ"
            "は」で値段の列と販売数の列がある表を入れてください。"
        )
    columns = [str(name) for name in data.frame.columns]
    for key, title in (("target", "販売数の列"), ("price", "値段の列"),
                       ("cost", "原価の列"), ("product", "商品の id の列"),
                       ("id", "行の id の列")):
        name = recipe.get(key)
        if name is not None and name not in columns:
            raise HTTPException(
                422, f"{title} {name} がデータにありません。"
            )


def check_demand_start(
    data: ml_eda.Data, data_path: Path, recipe: dict[str, Any]
) -> None:
    """
    需要の予測と発注の問題の設定から始める表を確かめる関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ入れたデータ
    data_path: Path
        入れたデータの場所
    recipe: dict[str, Any]
        ML-Quest の recipe_from のレシピ (task: demand)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        表か時系列でない場合と, 日ごとの売れた数, 商品の id, 日付, 在庫の数
        か行の id の列が表に無い場合は 422
    """
    # ML-EDA の需要の予測が読む種類 (表と時系列). 日ごとの売れた数, 商品の
    # id と日付の列 (必ずある) と, 在庫の数と行の id の列 (答えたときだけ
    # レシピにある)
    if data.kind not in DEMAND_KINDS:
        raise HTTPException(
            422, f"{data_path.name} は表ではありません (種類 {data.kind})。"
            "需要の予測と発注の問題には、問題の設定の段階の「手元の"
            "データは」で商品の id、日付と日ごとの販売数の列がある表を入れ"
            "てください。"
        )
    columns = [str(name) for name in data.frame.columns]
    for key, title in (("target", "日ごとの販売数の列"),
                       ("product", "商品の id の列"), ("date", "日付の列"),
                       ("stock", "在庫の数の列"), ("id", "行の id の列")):
        name = recipe.get(key)
        if name is not None and name not in columns:
            raise HTTPException(
                422, f"{title} {name} がデータにありません。"
            )


def project_reason(problem: dict[str, Any]) -> Optional[str]:
    """
    問題の設定から骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        ML-Quest の project_error の文 (書き出せれば None)
    """
    # 形の崩れた問題の設定も理由の文にする
    try:
        error = ml_quest.project_error(problem)
    except SHAPE_ERRORS as shape:
        return message_of(
            shape, "問題の読み込みに失敗しました", f"問題を渡せません: {shape}"
        )
    reason = f"問題を渡せません: {error}" if error else None

    return reason


def skeleton_reason(problem: dict[str, Any]) -> Optional[str]:
    """
    ランキングかクラスタリングの問題の設定から始められない理由を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (ランキングかクラスタリングで学習する役割)

    Returns
    ----------
    reason: Optional[str]
        骨組みを書き出せない理由 (ML-Quest の project_error) か, データを
        入れていない旨 (始められれば None)
    """
    # 骨組みを書き出せること (入れたデータが表か, 出力の形が順位か群かも)
    reason_text = project_reason(problem)
    if reason_text is None and data_place(problem) is None:
        reason_text = (
            "データが入っていません (問題の設定の段階の「手元のデータはどこにありますか」で"
            "入れてください)。"
        )

    return reason_text


def load_place(
    problem: dict[str, Any], what: str
) -> tuple[Path, str, dict[str, Any], ml_eda.Data]:
    """
    ランキングかクラスタリングの問題の設定に入れた表を, 問題の設定の読み方で
    読む関数

    読み方が無ければ, 骨組みの load_data と同じく読み込みの候補の先頭

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (ランキングかクラスタリングで学習する役割)
    what: str
        理由の文の表の呼び方 (ランキングの反応の表など)

    Returns
    ----------
    loaded: tuple[Path, str, dict[str, Any], ml_eda.Data]
        表の場所, 読み込みの名前, 読み込みの設定, 読み込んだ表

    Raises
    ----------
    HTTPException
        データが無ければ 404, 渡せないか, ファイルでないか読めなければ 422
    """
    # 骨組みを書き出せて, データを入れてあること
    reason = skeleton_reason(problem)
    place = data_place(problem)
    if reason or place is None:
        raise HTTPException(422, reason)
    data_path = Path(place["path"])
    if not data_path.exists():
        raise HTTPException(404, f"データ {data_path} が見つかりません。")
    if not data_path.is_file():
        raise HTTPException(
            422, f"{data_path.name} はファイルではありません。{what}は"
            "ファイル 1 つで入れてください。"
        )
    loader = place["loader"]
    if not loader:
        candidates = ml_eda.detect(data_path)
        if not candidates:
            raise HTTPException(422, unreadable_message(data_path))
        loader = candidates[0]["loader"]
    # 登録の前の確認と同じく, メモリに載らない表は読まずに断る
    place_limits(data_path, str(loader))
    options = place["options"]
    data = load_source(
        {"path": str(data_path), "loader": loader, "options": options}
    )
    loaded = (data_path, str(loader), options, data)

    return loaded


def register_linked(
    request: Request, path: Path, problem: dict[str, Any],
    loaded: tuple[Path, str, dict[str, Any], ml_eda.Data], kind: str
) -> dict[str, Any]:
    """
    読んだ表を, 始めた問題の設定と結んで登録する関数 (レシピは保存しない)

    Parameters
    ----------
    request: Request
        リクエスト
    path: Path
        problem.yaml
    problem: dict[str, Any]
        問題の設定
    loaded: tuple[Path, str, dict[str, Any], ml_eda.Data]
        load_place の結果
    kind: str
        登録するデータの種類

    Returns
    ----------
    source: dict[str, Any]
        登録したデータ
    """
    # 始めたときの通知は無い
    data_path, loader, options, _ = loaded
    store = get_store(request)
    source = store.add(data_path, problem["name"], loader, kind, options)
    source = store.update(source["id"], {
        "problem": str(path),
        "problem_part": chosen_part(path),
        "problem_created": str(problem["created_at"]),
        "problem_notes": [],
    }) or source

    return source


def start_rank(
    request: Request, path: Path, problem: dict[str, Any]
) -> dict[str, Any]:
    """
    ランキングの問題の設定から, 入れた反応の表を登録する関数

    並べるはレシピを持たないので, レシピは保存しない. 読み方は問題の設定の
    手元のデータの読み方 (骨組みの学習のスクリプトと同じ)

    Parameters
    ----------
    request: Request
        リクエスト
    path: Path
        problem.yaml
    problem: dict[str, Any]
        問題の設定 (ランキングで学習する役割)

    Returns
    ----------
    started: dict[str, Any]
        source (登録したデータ), problem, form (None), notes (空), tab
        (None)

    Raises
    ----------
    HTTPException
        データが無ければ 404, 渡せないか, 反応の表として読めなければ 422
    """
    # 問題の設定の列で反応の表として読めること
    loaded = load_place(problem, "ランキングの反応の表")
    read_reactions(loaded[3], rank_answers(problem))
    source = register_linked(request, path, problem, loaded, REACTIONS_KIND)
    started: dict[str, Any] = {
        "source": source_view(source), "problem": str(path), "form": None,
        "notes": [], "tab": None,
    }

    return started


def start_group(
    request: Request, path: Path, problem: dict[str, Any]
) -> dict[str, Any]:
    """
    クラスタリングの問題の設定から, 入れた表を登録する関数

    まとめるはレシピを持たないので, レシピは保存しない. 読み方は問題の設定
    の手元のデータの読み方 (骨組みの学習のスクリプトと同じ). 種類は読み
    込みのまま (表か時系列) で, 表の分析も使える

    Parameters
    ----------
    request: Request
        リクエスト
    path: Path
        problem.yaml
    problem: dict[str, Any]
        問題の設定 (クラスタリングで学習する役割)

    Returns
    ----------
    started: dict[str, Any]
        source (登録したデータ), problem, form (None), notes (空), tab
        (export. ① の書き出しを指し, ② と ③ を開かない)

    Raises
    ----------
    HTTPException
        データが無ければ 404, 渡せないか, 表として読めないか, 答えた列が
        表に無ければ 422
    """
    # 群分けのタブが読む種類で, 骨組みが読む列があること
    loaded = load_place(problem, ml_eda.DATASET_FORM_NAMES["group"])
    data = loaded[3]
    if data.kind not in GROUP_KINDS:
        raise HTTPException(
            422, f"{loaded[0].name} は表として読めません (読み込みの種類 "
            f"{data.kind})。クラスタリングの問題には、問題の設定の段階の「手元"
            "のデータは」で 1 行が 1 つの対象の表を入れてください。"
        )
    check_group_columns(data, group_answers(problem))
    source = register_linked(request, path, problem, loaded, data.kind)
    started: dict[str, Any] = {
        "source": source_view(source), "problem": str(path), "form": None,
        "notes": [], "tab": "export",
    }

    return started


def pairs_draft(problem: dict[str, Any]) -> dict[str, Any]:
    """
    ファイルの組の役割の問題の設定から, 書き出しの設定の下書きを返す
    関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    start: dict[str, Any]
        ML-Quest の recipe_from の結果 (export と notes)

    Raises
    ----------
    HTTPException
        渡せない問題の設定は 422
    """
    # 渡せること (確認にエラーが無いこと) も ML-Quest で
    try:
        start: dict[str, Any] = ml_quest.recipe_from(problem)
    except SHAPE_ERRORS as error:
        raise HTTPException(
            422, f"問題を渡せません: {error}"
        ) from error

    return start


def pairs_notes(draft: dict[str, Any]) -> list[str]:
    """
    ファイルの組の役割の下書きの通知に, 1 件ごとの前処理の上限を超える件の
    文を足して返す関数

    登録の前の確認 (/api/check) と同じ文にする. 問題の設定に入れたデータの
    場所が無ければ足さない

    Parameters
    ----------
    draft: dict[str, Any]
        pairs_draft の結果 (load と notes)

    Returns
    ----------
    notes: list[str]
        下書きの通知と, 上限を超える件の文
    """
    # 進捗では読まないので, 始めるときと書き出しの画面の下書きだけで調べる
    notes = [str(note) for note in draft["notes"]]
    load = draft.get("load")
    if load and Path(load["path"]).exists():
        notes.extend(place_limits(Path(load["path"]), "items"))

    return notes


@router.get("/problems/pairs")
def get_problem_pairs(request: Request, path: str) -> dict[str, Any]:
    """
    ファイルの組の役割の問題の設定の, 書き出しの設定の下書きと書き出し
    先を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    path: str
        problem.yaml か, それが入ったディレクトリ

    Returns
    ----------
    result: dict[str, Any]
        name, path, version (書き出すときに送り返す中身のハッシュ値), form (画面の
        欄), export (書き出しの設定. 反映した設定があればそれ), notes,
        project (書き出し先とその様子と古さ. get_project と同じ形)

    Raises
    ----------
    HTTPException
        無ければ 404, 読めないか渡せないかファイルの組の役割でなければ
        422
    """
    # 中身の目印は読む前に (読んだ後に変わっても書き出しで気付く)
    found = problem_file(path)
    version = version_of(found)
    problem = read_problem(found)
    require_items(problem)
    draft = pairs_draft(problem)
    result = {
        "name": problem.get("name"), "path": str(found), "version": version,
        "form": PAIR_FORMS[draft["export"]["function"]],
        "export": draft["export"], "notes": pairs_notes(draft),
        "project": with_stale(
            request, project_place_checked(project_record(problem)), problem, found,
            False
        ),
    }

    return result


def pair_call(
    settings: dict[str, Any], parent: Parent, overwrite: bool,
    follow_links: bool = False
) -> dict[str, Any]:
    """
    書き出しの設定のまま, ML-EDA のファイルの組の書き出しを呼ぶ関数

    Parameters
    ----------
    settings: dict[str, Any]
        ML-Quest が決まった形にした書き出しの設定 (中身の手順は
        options.item_steps)
    parent: Parent
        開いた書き出し先の親 (ML-EDA は親の記述子に対して書く)
    overwrite: bool
        前のデータセットを置き換えるか
    follow_links: bool = False
        入力と正解のディレクトリの外を指すリンクの先も写すか (書き出し先
        は変わらず開いた親の中)

    Returns
    ----------
    info: dict[str, Any]
        書き出した dataset.yaml の中身
    """
    # 関数は ML-Quest が確かめた 2 つのどちらか. 中身の手順は他の引数から
    # 取り出して 1 度だけ渡す
    function = getattr(ml_eda, settings["function"])
    options = dict(settings["options"])
    item_steps = options.pop("item_steps", None)
    info: dict[str, Any] = function(
        Path(settings["inputs"]).expanduser(),
        Path(settings["targets"]).expanduser(), parent.place,
        split=settings["split"] or None, groups=settings["groups"],
        origin=settings["origin"] or None, name=parent.place.name,
        overwrite=overwrite, item_steps=item_steps or None,
        follow_links=follow_links, parent=parent.fd, **options
    )

    return info


@router.post("/problems/pairs/export")
def export_problem_pairs(
    request: Request, body: PairsExport
) -> dict[str, Any]:
    """
    ファイルの組を問題の設定のプロジェクトの書き出し先に書き出し, 書き出し
    の設定を問題の設定に反映する関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: PairsExport
        問題の設定の場所, 確かめたときの中身のハッシュ値, 書き出しの設定 (中身の
        手順も含む), 置き換えるか, 外を指すリンクの先も写すか

    Returns
    ----------
    result: dict[str, Any]
        書き出した場所, dataset.yaml の中身, 注意 (pair_result と同じ) と,
        changes (反映した点), conflicts (注意の食い違い), version (反映
        した後の中身のハッシュ値)

    Raises
    ----------
    HTTPException
        設定の形のエラー, ディレクトリが無い, 書き出し先がプロジェクトの外か
        プロジェクトそのもの, 書き出しのエラーは 422, プロジェクトが無ければ
        404, 問題の設定が変わった, 食い違いのエラー,
        置き換えられない書き出し先は 409
    """
    # 確かめたときから変わっていない問題の設定に, 試しに反映する
    path = problem_file(body.path)
    unchanged(path, body.version)
    problem = read_problem(path)
    require_items(problem)
    options = body.export.get("options")
    if isinstance(options, dict):
        check_step_limits(options.get("item_steps"))
    try:
        trial: dict[str, Any] = ml_quest.apply_recipe(problem, body.export)
    except SHAPE_ERRORS as error:
        raise HTTPException(422, str(error)) from error
    errors = [item["message"] for item in trial["conflicts"]
              if item["level"] == "error"]
    if errors:
        raise HTTPException(409, " / ".join(errors))
    updated = trial["problem"]
    settings = ml_quest.get_value(updated, "data.export")
    if not settings["inputs"] or not settings["targets"]:
        raise HTTPException(
            422, "入力と正解のフォルダを選んでください。"
        )

    # 書き出し先と, 置き換えてよいか (書き出しと同じ鍵の中で)
    try:
        with EXPORT_LOCK, pinned_export(project_record(problem)) as (
            target, parent
        ):
            state = opened_state(parent)
            if state == "occupied":
                raise HTTPException(
                    409, f"{target} はデータセットではないので上書きしません。"
                )
            if state == "dataset" and not body.overwrite:
                raise HTTPException(
                    409, f"{target} には既にデータセットがあります。上書きし"
                    "てよいかを確認してから書き出してください。"
                )
            info = pair_call(
                settings, parent, body.overwrite, body.follow_links
            )
            # モデルに要るものも開いた親を通した読み込み (パスは読まない)
            model = items_model(parent.place, info.get("role"), parent.fd)
    except HTTPException:
        raise
    except FileExistsError as error:
        raise HTTPException(409, str(error)) from error
    except Exception as error:  # noqa: BLE001 (壊れたファイルも理由を返す)
        raise HTTPException(422, export_message(error)) from error

    # 書き出した答えのバージョンは, 反映できなくても残す (データセットは
    # 書き出し済み)
    remember_answers(get_store(request), updated, path)

    # 保存の直前にも変わっていないこと (変わっていれば反映しない)
    if version_of(path) != body.version:
        raise HTTPException(
            409, f"{target} に書き出しましたが、問題が他で変わったので"
            "反映していません。開き直して書き出し直してください。"
        )
    try:
        save_scoped(updated, path, CURRENT_PART.get())
    except OSError as error:
        raise HTTPException(
            422, f"問題の設定に保存できません: {error}"
        ) from error
    result = {
        **pair_result(target, info, model), "changes": trial["changes"],
        "conflicts": trial["conflicts"], "version": version_of(path),
    }

    return result


@router.post("/sources/{source_id}/problem/check")
def check_problem(
    request: Request, source_id: str, body: ProblemCheck
) -> dict[str, Any]:
    """
    編集中のレシピを問題の設定に試しに反映した結果を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: ProblemCheck
        編集中のレシピ

    Returns
    ----------
    result: dict[str, Any]
        name (問題の設定の名前), path, version (反映するときに送り返す
        中身のハッシュ値), changes, conflicts, choices, differs (反映すると
        問題の設定が変わるか. 画面が反映のボタンを出すかに使う),
        target_text (正解が文の問題だけ. text_card), target_segments
        (正解が時間の区間の問題だけ. segments_card), target_audio (正解が
        音声の問題だけ. audio_card), target_array (正解が数値の配列の問題
        だけ. array_card)
    """
    # 保存はしない
    source, path, problem = linked_problem(request, source_id)
    trial = checked_trial(source, path, problem, body.recipe)
    result = {
        "name": problem.get("name"), "path": str(path),
        "version": version_of(path),
        "changes": trial["changes"], "conflicts": trial["conflicts"],
        "choices": trial["choices"],
        "differs": same_json(trial["problem"]) != same_json(
            reflected_base(problem, source)
        ),
    }
    # 正解が文の問題では正解の文の様子, 正解が時間の区間の問題では区間の
    # 正解の様子, 正解が音声の問題では正解の音声の様子 (組んだ手順と書き
    # 出したもの)
    if ml_quest.is_text_target(problem):
        result["target_text"] = text_card(problem, body.recipe)
    elif ml_quest.is_segments_target(problem):
        result["target_segments"] = segments_card(problem, body.recipe)
    elif ml_quest.is_audio_target(problem):
        result["target_audio"] = audio_card(problem, body.recipe, source)
    elif ml_quest.is_array_target(problem):
        result["target_array"] = array_card(problem, body.recipe)

    return result


def exported_inputs(problem: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    学習のプロジェクトの書き出し先のデータセットの, モデルの入力を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    model: Optional[dict[str, Any]]
        ML-EDA の model_inputs の結果. 書き出していないか, 読めなければ
        None
    """
    # データセットのあるときだけ読む (外を指すリンクは ML-EDA が断る)
    record = project_record(problem)
    try:
        place = project_place(record)
        if place.get("state") != "dataset" or record is None:
            return None
        model: dict[str, Any] = ml_eda.model_inputs(Path(record["dataset"]))
    except (HTTPException, OSError, RuntimeError, yaml.YAMLError,
            *SHAPE_ERRORS):
        return None

    return model


def text_card(
    problem: dict[str, Any], recipe: dict[str, Any]
) -> dict[str, Any]:
    """
    正解が文の問題の, 問題のカードに出す正解の文の様子を返す関数

    書き出したデータセットが文の正解を持つことを, 学習のプロジェクトへ
    書き出す前と後の両方で確かめられるようにする

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (正解が文の問題)
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    card: dict[str, Any]
        column (編集中のレシピの正解の文の列), planned (編集中のレシピの
        正解の文の手順の model, revision, length, language, task. 無ければ
        None), exported (学習のプロジェクトの書き出し先のデータセットの
        text_target.target_text. 書き出していないか, 正解の文の手順で書き
        出していないか, 読めなければ None)
    """
    # 編集中のレシピの最後の正解の文の手順
    steps = [step for step in recipe.get("target_steps") or []
             if isinstance(step, dict)]
    planned = None
    if steps:
        planned = {key: steps[-1].get(key) for key in (
            "model", "revision", "length", "language", "task"
        )}
        # 手元のディレクトリのモデルはリビジョンを持たない
        model = planned.get("model")
        planned["local"] = bool(model) and is_local_model(str(model))

    # 書き出し先のデータセット
    model = exported_inputs(problem)
    exported = None if model is None else target_text(model)
    card = {"column": recipe.get("target"), "planned": planned,
            "exported": exported}

    return card


def segments_card(
    problem: dict[str, Any], recipe: dict[str, Any]
) -> dict[str, Any]:
    """
    正解が時間の区間の問題の, 問題のカードに出す区間の正解の様子を返す
    関数

    書き出したデータセットが区間の正解を持つことを, 学習のプロジェクトへ
    書き出す前と後の両方で確かめられるようにする. 編集中のレシピで
    書き出すもの (刻みの秒と刻みの数) は, 正解の手順の欄と同じく画面が
    レシピから数える

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (正解が時間の区間の問題)
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    card: dict[str, Any]
        column (編集中のレシピの区間の列), exported (学習のプロジェクトの
        書き出し先のデータセットの segment_target.target_segments. 書き
        出していないか, 区間の正解の手順で書き出していないか, 読めなければ
        None)
    """
    model = exported_inputs(problem)
    exported = None if model is None else target_segments(model)
    card = {"column": recipe.get("target"), "exported": exported}

    return card


def audio_card(
    problem: dict[str, Any], recipe: dict[str, Any], source: dict[str, Any]
) -> dict[str, Any]:
    """
    正解が音声の問題の, 問題のカードに出す正解の音声の様子を返す関数

    書き出したデータセットが正解の音声を持つことを, 学習のプロジェクトへ
    書き出す前と後の両方で確かめられるようにする. 編集中のレシピで
    書き出すもの (そろえる秒とチャンネル数) は, 正解の手順の欄と同じく
    画面がレシピから数える

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (正解が音声の問題)
    recipe: dict[str, Any]
        編集中のレシピ
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    card: dict[str, Any]
        column (編集中のレシピの目的の列), files (入力の件から外した正解の
        音声の数), missing (見つからない音声を指す行の数. どちらも読めな
        ければ None), exported (学習のプロジェクトの書き出し先のデータ
        セットの audio_target.target_audio. 書き出していないか, 正解の
        音声の手順で書き出していないか, 読めなければ None)
    """
    # 正解の音声の数は登録したデータの読み込みの記録から (読めなければ数を
    # 出さず, 確認は止めない)
    try:
        counts = audio_counts(load_source(source))
    except HTTPException:
        counts = {"files": None, "missing": None}
    model = exported_inputs(problem)
    exported = None if model is None else target_audio(model)
    card = {"column": recipe.get("target"), **counts, "exported": exported}

    return card


def array_card(
    problem: dict[str, Any], recipe: dict[str, Any]
) -> dict[str, Any]:
    """
    正解が数値の配列の問題の, 問題のカードに出す正解の配列の様子を返す関数

    書き出したデータセットが正解の配列を持つことを, 学習のプロジェクトへ
    書き出す前と後の両方で確かめられるようにする

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (正解が数値の配列の問題)
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    card: dict[str, Any]
        column (編集中のレシピの目的の列), exported (学習のプロジェクトの
        書き出し先のデータセットの array_target.target_array. 書き出して
        いないか, 正解の配列の手順で書き出していないか, 読めなければ None)
    """
    model = exported_inputs(problem)
    exported = None if model is None else target_array(model)
    card = {"column": recipe.get("target"), "exported": exported}

    return card


def start_recipe(
    problem: dict[str, Any], source: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    始めたときのデータの読み方とレシピを作り直す関数

    ML-Quest の recipe_from に, 正解が文の問題では登録したデータから決めた
    正解の文の列を入れる (text_start). 既定のレシピと, 反映する差を比べる
    元を, 始めたときと同じレシピにするため

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    source: Optional[dict[str, Any]] = None
        登録したデータ (無ければ正解の文の列は決めない)

    Returns
    ----------
    start: dict[str, Any]
        recipe_from と同じ形

    Raises
    ----------
    ValueError
        問題を渡せない場合
    OSError
        登録したデータを読めない場合
    """
    start: dict[str, Any] = ml_quest.recipe_from(problem)
    if source is not None and ml_quest.is_text_target(problem):
        start = text_start(problem, start, load_source(source))

    return start


def reflected_base(
    problem: dict[str, Any], source: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    反映する差を比べる元の問題の設定を返す関数

    まだ反映していない問題の設定はレシピ (data.recipe) を持たない. その
    ときは, 始めたときのレシピ (start_recipe. 既定のレシピと同じ) を反映
    した形を元にする. 始めたままのレシピを, 反映する差と見ないため

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    source: Optional[dict[str, Any]] = None
        登録したデータ (正解が文の問題で, 正解の文の列を決めるため)

    Returns
    ----------
    base: dict[str, Any]
        比べる元の問題の設定 (始めたときのレシピを作れなければ, 問題の
        設定のまま)
    """
    # 反映したレシピを持てば, そのまま比べる
    if (problem.get("data") or {}).get("recipe") is not None:
        return problem
    try:
        start = start_recipe(problem, source)
        trial = apply_of(problem, ml_eda.load_recipe(start["recipe"]))
    except (HTTPException, OSError, *SHAPE_ERRORS):
        return problem
    base: dict[str, Any] = trial["problem"]

    return base


def without_none(value: Any) -> Any:
    """
    辞書の値が None の鍵を, 入れ子の中まで外す関数

    Parameters
    ----------
    value: Any
        外す前の値

    Returns
    ----------
    cleaned: Any
        None の鍵を外した値 (辞書と並びは作り直し, 他はそのまま)
    """
    # 辞書と並びだけをたどる
    cleaned: Any = value
    if isinstance(value, dict):
        cleaned = {
            key: without_none(item) for key, item in value.items()
            if item is not None
        }
    elif isinstance(value, list):
        cleaned = [without_none(item) for item in value]

    return cleaned


def same_json(value: Any) -> str:
    """
    比べるために, 値を鍵の順をそろえた JSON の文字にする関数

    辞書の値が None の鍵は外す. 画面は書いていない項目を null で送る
    (レシピの target など) ので, 無い鍵と同じに扱うため

    Parameters
    ----------
    value: Any
        比べる値

    Returns
    ----------
    text: str
        鍵の順をそろえた JSON の文字 (JSON に書けない値は文字にする)
    """
    text = json.dumps(
        without_none(value), sort_keys=True, default=str, ensure_ascii=False
    )

    return text


@router.post("/sources/{source_id}/problem/write")
def write_problem(
    request: Request, source_id: str, body: ProblemWrite
) -> dict[str, Any]:
    """
    選んだ答えとともに, レシピを問題の設定に反映する関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: ProblemWrite
        レシピ, 選ぶ問いへの答え (列ごとに known か drop), 確かめたときの
        問題の設定の中身のハッシュ値

    Returns
    ----------
    result: dict[str, Any]
        changes (変えた点の文), recipe (ここに保存したレシピ), path

    Raises
    ----------
    HTTPException
        確かめた後に問題の設定が変わった場合, 答えていない選ぶ問いとエラーの
        食い違いがある場合, 反映した後に渡せないか前処理にかけられない
        場合は 409
    """
    # 確かめた後に変わっていないこと (読む前と後の中身の目印も同じ)
    source, path, problem = linked_problem(request, source_id)
    unchanged(path, body.version)

    # 選ぶ問いに全て, 選べる答えで答え, エラーが無いこと
    trial = checked_trial(source, path, problem, body.recipe)
    columns = [choice["column"] for choice in trial["choices"]]
    missing = [name for name in columns if name not in body.choices]
    if missing:
        raise HTTPException(
            409, f"{'、'.join(missing)} をどう扱うかを選んでください。"
        )
    wrong = [choice["column"] for choice in trial["choices"]
             if body.choices[choice["column"]] not in choice["options"]]
    if wrong:
        raise HTTPException(
            409, f"{'、'.join(wrong)} は、その答えを選べません。他の答えを"
            "選び直してください。"
        )
    errors = [item["message"] for item in trial["conflicts"]
              if item["level"] == "error"]
    if errors:
        raise HTTPException(409, " / ".join(errors))

    # 選んだ答えを重ね, 渡せることと前処理にかけられることを確かめて保存
    updated = trial["problem"]
    changes = list(trial["changes"])
    for name in columns:
        option = body.choices[name]
        if option == "unknown":
            updated = to_unknown(updated, name)
            changes.append(f"{name} を予測の時点で分からない列にした")
            continue
        updated = ml_quest.resolve_choice(updated, name, option)
        changes.append(
            f"{name} を予測の時点で分かる列にした" if option == "known"
            else f"{name} をレシピで削除した"
        )
    try:
        ml_quest.handoff(updated)
        recipe = ml_eda.load_recipe(
            ml_quest.get_value(updated, "data.recipe")
        )
        ml_eda.prepare(load_source(source), recipe, read_items=False)
    except SHAPE_ERRORS as error:
        raise HTTPException(
            409, f"反映すると使えなくなります: {error}"
        ) from error
    unchanged(path, body.version)
    try:
        save_scoped(updated, path, source_part(source))
    except OSError as error:
        raise HTTPException(
            422, f"問題の設定に保存できません: {error}"
        ) from error
    # 目印は残し直さない (書き出したデータセットは反映の前の答えで作った
    # もので, 書き出し直すまで古いと出すため)
    get_store(request).write_recipe(source_id, recipe)
    result = {"changes": changes, "recipe": recipe, "path": str(path)}

    return result


def project_record(problem: dict[str, Any]) -> Optional[dict[str, str]]:
    """
    問題の設定から, ML-Quest がプロジェクトを作ったときの記録を取り出す
    関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    record: Optional[dict[str, str]]
        path, dataset, model_spec のうち書いてあるもの (無ければ None)
    """
    # 文字で書いた欄だけ (プロジェクトを作っていなければ記録は無い)
    found = problem.get("project")
    record: Optional[dict[str, str]] = None
    if isinstance(found, dict):
        record = {
            key: found[key] for key in ("path", "dataset", "model_spec")
            if isinstance(found.get(key), str) and found[key]
        } or None

    return record


def answer_key(record: Optional[dict[str, str]]) -> str:
    """
    問題の答えのバージョンを残す鍵 (書き出し先の解決済みの場所) を返す関数

    Parameters
    ----------
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録

    Returns
    ----------
    key: str
        export_place が確かめた書き出し先の, 親を解決した場所

    Raises
    ----------
    HTTPException
        export_place のエラー
    """
    # 書き出し先そのものがリンクでも, 名前は解決しない (書き出しと同じ場所)
    target = export_place(record)
    key = str(resolve_loop_checked(target.parent) / target.name)

    return key


def remember_answers(
    store: SourceStore, problem: dict[str, Any], path: Path,
    recipe: Optional[str] = None, stamped: bool = True,
    load: Optional[str] = None, source_id: Optional[str] = None
) -> None:
    """
    書き出し先に, 問題の場所と書き出したときの目印を残す関数

    目印は, ML-Quest の dataset_answer_version で求めたデータセットに効く
    答えのバージョン, 問題に入れたデータ (data.source), 保存したレシピの
    バージョン, 書き出したファイルの大きさと更新時刻 (ランキングとクラス
    タリングだけ). バージョンを求められない問題は, バージョンを None にして
    残す (この段階で書き出したことは進みに要る. 古いバージョンを今の
    バージョンのように見せないため, 前の記録は残さない)

    Parameters
    ----------
    store: SourceStore
        アプリの保存場所
    problem: dict[str, Any]
        書き出しに使った (反映した後の) 問題の設定
    path: Path
        問題の設定 (problem.yaml) の場所
    recipe: Optional[str] = None
        書き出しが保存したレシピのバージョン (recipe_version. レシピを使わ
        ない書き出しは None)
    stamped: bool = True
        書き出したファイルの大きさと更新時刻を残すか (書き出し先が登録した
        表そのもので写さなかったときは False. 元の表を直しただけで古いと
        出さないため)
    load: Optional[str] = None
        始めたデータの読み方のバージョン (load_version. レシピを使わない
        書き出しは None)
    source_id: Optional[str] = None
        書き出した登録したデータの ID (レシピと読み方を比べる相手. レシピを
        使わない書き出しは None)

    Returns
    ----------
    None
    """
    # 鍵は export_place が確かめた書き出し先 (記録が無い問題は残す先が無い)
    try:
        record = project_record(problem)
        dataset = answer_key(record)
        # 問題の設定の段階が元の表を写すのは, ランキングとクラスタリング
        stamp = (
            dataset_stamp(export_place(record))
            if stamped and (is_rank(problem) or is_group(problem)) else None
        )
    except HTTPException:
        return
    try:
        version: Optional[str] = ml_quest.dataset_answer_version(problem)
    except (ValueError, KeyError, TypeError, AttributeError):
        version = None
    try:
        store.write_answer(
            dataset, str(path), version, data_source(problem), recipe,
            stamp, load, source_id
        )
    except OSError:
        # 書き出しは済んでいる. 目印は store がアプリの中に持つので, 進捗は
        # 済みと数える (他の記録は消さない)
        return


def dataset_stamp(target: Path) -> Optional[str]:
    """
    書き出し先のファイルの大きさと更新時刻を返す関数

    問題の設定の段階は, ランキングとクラスタリングの書き出し先に元の表を
    写す. 写すときは元のファイルの更新時刻を保つので, この段階で書き出した
    ときの値と比べれば, 写し直されたかが分かる

    Parameters
    ----------
    target: Path
        書き出し先 (project.dataset)

    Returns
    ----------
    stamp: Optional[str]
        "<大きさ>:<更新時刻 (ns)>" (ファイルでないか, 読めなければ None)
    """
    # データセットのディレクトリは問題の設定の段階が写さないので比べない
    try:
        if not target.is_file():
            return None
        info = target.stat()
    except OSError:
        return None
    stamp = f"{info.st_size}:{info.st_mtime_ns}"

    return stamp


def data_source(problem: dict[str, Any]) -> Optional[str]:
    """
    問題に入れたデータ (data.source) を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    source: Optional[str]
        data.source の値のまま (入れていないか, 文字でなければ None. 段に
        分けた問題では今の段の値)
    """
    # データを入れ直すと, コピーの場所が替わる (同じ元のファイルで変わって
    # いなければ替わらない)
    value = ml_quest.active_value(problem, "data.source")
    source = value if isinstance(value, str) and value else None

    return source


def load_version(source: dict[str, Any]) -> str:
    """
    登録したデータの読み方 (読み込みと読み込みの設定) のバージョンを返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ

    Returns
    ----------
    version: str
        loader と options を, キーの順をそろえた JSON にして求めた sha256
        (16 進)
    """
    # データの画面の「読み込みの設定」「読み方」で変えると違う値になる.
    # 問題の設定で変えた読み方は, データセットに効く答えのバージョンが
    # 先に変わるので, そちらで古くなる
    text = json.dumps(
        {"loader": source.get("loader"), "options": source.get("options")},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str
    )
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return version


def recipe_version(recipe: Optional[dict[str, Any]]) -> Optional[str]:
    """
    保存したレシピのバージョン (中身の sha256) を返す関数

    Parameters
    ----------
    recipe: Optional[dict[str, Any]]
        保存したレシピ (SourceStore.read_recipe の結果)

    Returns
    ----------
    version: Optional[str]
        キーを並べた JSON の sha256 の 16 進. レシピが無ければ None
    """
    # 中身だけで決める (保存した時刻のような値を入れると, 同じレシピを保存
    # し直しただけで古いと出るため)
    if recipe is None:
        return None
    text = json.dumps(
        recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str
    )
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return version


def modified_at(path: Path) -> Optional[str]:
    """
    ファイルの更新時刻を ISO 8601 の文字にする関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    stamp: Optional[str]
        手元のタイムゾーンの更新時刻 (読めなければ None)
    """
    # 一覧の並べ替えと表示の時刻
    try:
        moment = dt.datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        stamp = None
        return stamp
    stamp = moment.astimezone().isoformat(timespec="seconds")

    return stamp


def problem_entry(path: Path) -> dict[str, Any]:
    """
    ML-Pathfinder の保存場所の問題の設定を, 一覧の 1 件にする関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    entry: dict[str, Any]
        場所, 名前, 作った時刻, 更新時刻, 始められるか, 始められない理由,
        プロジェクトの記録
    """
    # 読めないものも理由を付けて並べる (名前はディレクトリの名前)
    entry: dict[str, Any] = {
        "path": str(path), "name": path.parent.name, "created_at": None,
        "updated_at": modified_at(path), "startable": False,
        "reason": None, "project": None,
    }
    try:
        problem = read_problem(path)
    except HTTPException as error:
        entry["reason"] = str(error.detail)
        return entry
    entry.update(
        name=problem["name"], created_at=str(problem["created_at"]),
        project=project_record(problem)
    )

    # 始めるときと同じ確認 (列の予測, 画像か表の生成と異常の検知では
    # データを入れてあること. ファイルの組の役割ではディレクトリを
    # 画面で選ぶので不要)
    if is_rank(problem) or is_group(problem):
        entry["reason"] = skeleton_reason(problem)
        entry["startable"] = entry["reason"] is None
        return entry
    try:
        if not is_items_part(problem):
            require_recipe(problem)
        load = ml_quest.recipe_from(problem)["load"]
    except HTTPException as error:
        entry["reason"] = str(error.detail)
        return entry
    except SHAPE_ERRORS as error:
        entry["reason"] = message_of(
            error, "問題の読み込みに失敗しました", f"問題を渡せません: {error}"
        )
        return entry
    if is_items_part(problem):
        entry["startable"] = True
    elif load is None:
        entry["reason"] = (
            "データが入っていません (問題の設定の段階の「手元のデータはどこにありますか」で"
            "入れてください)。"
        )
    else:
        entry["startable"] = True

    return entry


def updated_of(entry: dict[str, Any]) -> str:
    """
    一覧の 1 件の更新時刻を, 並べ替えの鍵にする関数

    Parameters
    ----------
    entry: dict[str, Any]
        一覧の 1 件

    Returns
    ----------
    key: str
        更新時刻の文字 (無ければ空)
    """
    # 時刻の無いものは後ろ
    key = str(entry.get("updated_at") or "")

    return key


@router.get("/problems")
def list_problems(request: Request) -> dict[str, Any]:
    """
    ML-Pathfinder の保存場所にある問題の設定の一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト (request.app.state.problems_dir が問題の設定の保存場所)

    Returns
    ----------
    result: dict[str, Any]
        root (保存場所の problems), problems (更新の新しい順の 1 件の並び),
        error (保存場所を読めない場合の理由)
    """
    # problems/<識別子>/problem.yaml (保存場所が無ければ空). 始めたときの場所
    # (problem_file) と比べられるように, 保存場所は実際のパスにする
    root: Path = request.app.state.problems_dir
    files: list[Path] = []
    error = None
    try:
        root = root.resolve()
        if root.is_dir():
            files = [
                child / "problem.yaml" for child in sorted(root.iterdir())
                if (child / "problem.yaml").is_file()
            ]
    except OSError as reason:
        error = f"{root} を読めません: {reason}"
    problems = [problem_entry(file) for file in files]
    problems.sort(key=updated_of, reverse=True)
    result = {"root": str(root), "problems": problems, "error": error}

    return result


def place_state(path: Path) -> str:
    """
    書き出し先の今の様子を返す関数

    Parameters
    ----------
    path: Path
        書き出し先

    Returns
    ----------
    state: str
        missing (無い), dataset (前に書き出したデータセット), occupied
        (データセットでないディレクトリかファイル, シンボリックリンク)
    """
    # 置き換えてよいのは dataset.yaml を持つディレクトリだけ (リンクの先は
    # 書き換えない)
    if path.is_symlink():
        state = "occupied"
    elif not path.exists():
        state = "missing"
    elif path.is_dir() and (path / "dataset.yaml").is_file():
        state = "dataset"
    else:
        state = "occupied"

    return state


def resolve_loop_checked(path: Path) -> Path:
    """
    循環したリンクを見つけて場所を解決する関数

    Python 3.12 以前の `Path.resolve()` は循環したリンクで RuntimeError になるが,
    3.13 以降は例外にならず場所を返す. バージョンによらず同じ扱い
    (RuntimeError) にするため, 解決の前に調べる

    Parameters
    ----------
    path: Path
        解決する場所 (無くてもよい)

    Returns
    ----------
    resolved: Path
        解決した場所

    Raises
    ----------
    RuntimeError
        途中に循環したリンクがある場合
    """
    try:
        os.stat(path)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise RuntimeError(f"Symlink loop from {path}") from error
    resolved = path.resolve()

    return resolved


def export_place(record: Optional[dict[str, str]]) -> Path:
    """
    プロジェクトの記録から, 書き出し先を決めて確かめる関数

    Parameters
    ----------
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録

    Returns
    ----------
    target: Path
        書き出し先 (project.dataset)

    Raises
    ----------
    HTTPException
        記録 (dataset と path) が無いか絶対パスでない場合と, 書き出し先が
        プロジェクトの中でない場合は 422, プロジェクトが無い場合は 404
    """
    # 記録の書き出し先 (学習のスクリプトがデータセットを読む場所)
    text = (record or {}).get("dataset")
    if not text:
        raise HTTPException(
            422, "学習のプロジェクトのデータセットの場所が記録されていません。"
            "問題の設定の段階で学習のプロジェクトを書き出してください。"
        )
    project = (record or {}).get("path")
    if not project:
        raise HTTPException(
            422, "学習のプロジェクトの場所が記録されていません。問題の設定の"
            "段階で学習のプロジェクトを書き出し直してください。"
        )
    target = Path(text)
    root = Path(project)
    if not target.is_absolute() or not root.is_absolute():
        raise HTTPException(
            422, "記録された学習のプロジェクトとデータセットの場所が絶対パス"
            "ではありません。問題の設定の段階で学習のプロジェクトを書き出し"
            "直してください。"
        )

    # プロジェクトがあること (消したか動かしたプロジェクトの場所に作らない
    # ように)
    if not root.is_dir():
        raise HTTPException(
            404, f"学習のプロジェクト {project} が見つかりません。消したか動かした"
            "場合は、問題の設定の段階で学習のプロジェクトを書き出し直してください。"
        )

    # 書き出し先はプロジェクトの中だけ (.. と途中のリンクをたどった後で
    # 比べる. 書き換えた記録で外のファイルを置き換えないように). 書き出し先
    # そのものが中を指すリンクはここでは通し, 置き換えないかは呼び出し側の
    # place_state か file_state が決める
    base = root.resolve()
    place = resolve_loop_checked(target.parent) / target.name
    places = (place, resolve_loop_checked(target))
    if target.name in ("", "..") or base in places or not all(
        item.is_relative_to(base) for item in places
    ):
        raise HTTPException(
            422, f"書き出し先 {target} が学習のプロジェクト {project} の中に"
            "ありません。外には書き出さないので、問題の設定の段階で"
            "学習のプロジェクトを書き出し直してください。"
        )

    return target


def changed_message(target: Path, parent: Parent) -> str:
    """
    書いている最中に書き出し先の途中が替わった場合の理由の文を返す関数

    Parameters
    ----------
    target: Path
        書き出し先 (記録のまま)
    parent: Parent
        書き出しに使った, 開いた親

    Returns
    ----------
    message: str
        データセットを書けた場所と, 替わった先に書いていないことの文
    """
    # 書けた場所は開いた親の今の場所 (求められなければ開いた時の場所)
    place = opened_path(parent.fd) or parent.place.parent
    message = (
        f"書いている最中に {target} の途中のフォルダが別の場所に"
        f"替わりました。データセットは {place / target.name} に書き、"
        f"今の {target} の先には書いていません。確認してからもう一度"
        "書き出してください。"
    )

    return message


@contextmanager
def pinned_export(
    record: Optional[dict[str, str]]
) -> Iterator[tuple[Path, Parent]]:
    """
    書き出し先を確かめ, 書く直前に親を一段ずつ作って開く関数

    export_place の確認と書き込みの間に途中の場所がリンクに替わっても,
    プロジェクトの外に書かないように, 書く直前に親の実体を比べ直し, 途中を
    リンクをたどらずに開く (pinned_parent). コピー (copy_file) も ML-EDA
    の書き出し (引数 parent) も, 開いた親の記述子に対して書く

    Parameters
    ----------
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録

    Yields
    ----------
    places: tuple[Path, Parent]
        書き出し先 (記録のまま. 結果と理由の文に使う) と, 開いた親

    Raises
    ----------
    HTTPException
        export_place と pinned_parent のエラー (書き出し先がプロジェクトの外,
        途中がリンクに替わったなどは 422, プロジェクトが無ければ 404)
    """
    # 確かめた記録には場所 (project.path) がある
    target = export_place(record)
    root = Path((record or {})["path"])
    with pinned_parent(root, target) as parent:
        yield target, parent


@router.get("/sources/{source_id}/project")
def get_project(request: Request, source_id: str) -> dict[str, Any]:
    """
    始めた問題の設定のプロジェクトの書き出し先と, その様子を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    result: dict[str, Any]
        project (プロジェクトの場所), dataset (書き出し先), state (missing,
        dataset, occupied. 書き出し先が無ければ None), ready (書き出せるか),
        reason (書き出せない理由), stale (書き出した後に問題の答えが変わった
        か), stale_summary (古いときの文). 前に書き出した学習のコードと比べ
        られる問題では, code (コードと, 反映したレシピが入力データを使うか.
        code_materials の結果) も
    """
    # 記録と書き出し先の様子
    source, path, problem = linked_problem(request, source_id)
    single = is_rank(problem) or is_group(problem)
    record = project_record(problem)
    result = with_stale(
        request, project_place_checked(record, single=single), problem, path,
        single
    )
    code = code_materials(problem, path, (record or {}).get("path"))
    if code is not None:
        result["code"] = code
    # 問題の設定で読み方が変わった後は, 書き出しと同じ理由で断る
    if result["ready"] and reading_changed(source):
        result["ready"] = False
        result["reason"] = READING_REFUSAL

    return result


@router.post("/sources/{source_id}/part")
def set_part(
    request: Request, source_id: str, body: PartChoice
) -> dict[str, Any]:
    """
    段を選ぶ前に始めたデータに, 段の名前を記録する関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: PartChoice
        段の名前

    Returns
    ----------
    source: dict[str, Any]
        段を記録した後のデータ

    Raises
    ----------
    HTTPException
        問題から始めていない場合は 404, 段を記録済みの場合は 409, 段に
        分けた問題でないか無い段の名前の場合は 422
    """
    # 記録の無いデータだけ (始めたときの段は替えない)
    source = find_source(request, source_id)
    text = source.get("problem")
    if not isinstance(text, str):
        raise HTTPException(
            404, f"データ {source_id} は問題から始めたデータではありません。"
        )
    if source_part(source) is not None:
        raise HTTPException(
            409, f"データ {source_id} の段は始めたときに決まっています。"
        )
    path = problem_file(text)
    try:
        names = part_names(ml_quest.load_problem(path))
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        raise HTTPException(
            422, f"問題を読めません: {error}"
        ) from error
    if not names:
        raise HTTPException(422, f"{path} は段に分けた問題ではありません。")
    if body.part not in names:
        raise HTTPException(422, f"段 {body.part} がありません。")
    # 確認と書き込みは同じロックの中 (同時に送っても先の段を替えない)
    updated, filled = get_store(request).fill(
        source_id, "problem_part", body.part
    )
    if updated is None:
        raise HTTPException(404, f"データ {source_id} が見つかりません。")
    if not filled:
        raise HTTPException(
            409, f"データ {source_id} の段は始めたときに決まっています。"
        )
    viewed = source_view(updated)

    return viewed


def project_place_checked(
    record: Optional[dict[str, str]], single: bool = False
) -> dict[str, Any]:
    """
    project_place を, 読めない場所 (権限, 循環したリンク) を 422 にして呼ぶ関数

    進捗以外の API で書き出し先の様子を返すときに使う (進捗は呼び出しの外で
    同じ 422 にする). 文には場所と例外の文を出さない

    Parameters
    ----------
    record: Optional[dict[str, str]]
        project_record の結果
    single: bool = False
        書き出し先がファイル 1 つか

    Returns
    ----------
    place: dict[str, Any]
        project_place の結果

    Raises
    ----------
    HTTPException
        project_place のエラーと, 読めない場所 (422)
    """
    try:
        place = project_place(record, single=single)
    except (OSError, RuntimeError) as error:
        LOGGER.warning("書き出し先を調べられません", exc_info=error)
        raise HTTPException(
            422, "書き出し先を調べられません (権限と、循環したリンクが無い"
            "ことを確認してください)。"
        ) from error

    return place


def project_place(
    record: Optional[dict[str, str]], single: bool = False
) -> dict[str, Any]:
    """
    プロジェクトの記録から, 書き出し先とその様子を返す関数

    Parameters
    ----------
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録
    single: bool = False
        書き出し先がファイル 1 つ (ランキングの反応の表, クラスタリングの表) か

    Returns
    ----------
    result: dict[str, Any]
        project, dataset, state (missing, dataset, occupied. ファイル 1 つ
        では dataset の代わりに file. 書き出し先が無ければ None), ready
        (書き出せるか), reason (書き出せない理由)
    """
    # 書き出せない理由も画面に出す
    result: dict[str, Any] = {
        "project": (record or {}).get("path"),
        "dataset": (record or {}).get("dataset"),
        "state": None, "ready": False, "reason": None,
    }
    try:
        target = export_place(record)
    except HTTPException as error:
        result["reason"] = str(error.detail)
        return result
    state = file_state(target) if single else place_state(target)
    result["state"] = state
    if state == "occupied":
        result["reason"] = (
            f"{target} はファイルではないので上書きしません。" if single
            else f"{target} はデータセットではないので上書きしません。"
        )
    else:
        result["ready"] = True

    return result


def progress_problem(
    request: Request, problem_id: str
) -> tuple[dict[str, Any], Path]:
    """
    問題の保存場所の直下の識別子から, 問題の設定とその場所を読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        識別子 (ML-Pathfinder と同じ 12 桁の 16 進)

    Returns
    ----------
    found: tuple[dict[str, Any], Path]
        問題の設定と, problem.yaml の場所

    Raises
    ----------
    HTTPException
        無いか形の違う識別子, 保存場所の外を指すリンク, リンクか普通の
        ファイルでない problem.yaml は 404, 壊れたファイルと読めない場所は
        422
    """
    # 形の違う識別子と, ファイルでないか保存場所の外を指すものは無い物と同じ
    missing = HTTPException(404, f"問題 {problem_id} が見つかりません。")
    if not ID_PATTERN.fullmatch(problem_id):
        raise missing
    root: Path = request.app.state.problems_dir
    try:
        place = root / problem_id
        path = place / "problem.yaml"
        # 厳密な解決での循環したリンクの OSError (3.12 以前は RuntimeError)
        resolved = place.resolve(strict=True)
        if resolved.parent != root.resolve() or path.is_symlink() or (
            not path.is_file()
        ):
            raise missing
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        raise missing from error
    except (OSError, RuntimeError) as error:
        # 画面に出さない例外の文のログ
        LOGGER.warning("問題の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "問題の場所を調べられません (権限と、循環したリンクが無い"
            "ことを確認してください)。"
        ) from error
    problem = read_problem(path)

    return problem, path


def has_no_data(problem: dict[str, Any]) -> bool:
    """
    問題にデータが入っていないかを返す関数

    一覧の始められない理由と同じ確認 (ファイルの組はディレクトリを画面で
    選ぶので入っていなくてよい)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    empty: bool
        データが入っていなければ True (確かめられなければ False)
    """
    # 役割の型ごとの入れ方 (型が使えないなどの別の理由は数えない)
    if is_items_part(problem):
        return False
    if is_rank(problem) or is_group(problem):
        return data_place(problem) is None
    try:
        require_recipe(problem)
        empty = ml_quest.recipe_from(problem)["load"] is None
    except (HTTPException, *SHAPE_ERRORS):
        empty = False

    return empty


def progress_of(
    request: Request, problem: dict[str, Any], path: Path
) -> dict[str, Any]:
    """
    問題の設定と書き出し先の様子から, データの分析の段階の進みを決める
    関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所 (残したバージョンの問題と比べる)

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next (次にすること. 無ければ None. 学習に使う
        列に数値でない列か欠損が残る間は, 状態によらず学習できる形にする手順を
        作る案内)
    """
    # 要らない問題を先に採る (前提が足りなくても進める物が無いため).
    # ML-Quest が理由の文を返せば, その文を出す
    need = ml_quest.stage_needs(problem)["data"]
    if need["needed"] is False:
        return {
            "state": "skip", "back": None, "next": None,
            "summary": need.get(
                "reason", "この問題ではデータの分析の段階は必要ありません。"
            ),
        }
    if has_no_data(problem):
        return {
            "state": "blocked", "back": "problem", "next": None,
            "summary": "データが入っていません (問題の設定の段階の"
            "「手元のデータはどこにありますか」で入れてください)。",
        }
    single = is_rank(problem) or is_group(problem)
    record = project_record(problem)
    place = project_place(record, single=single)
    state = place["state"]
    if state is None:
        return {"state": "blocked", "back": "problem", "next": None,
                "summary": place["reason"]}
    thing = "ファイル" if single else "データセット"
    if state == "missing":
        return {"state": "none", "back": None,
                "next": text_next(request, problem, path) or progress_next(
                    request, problem, path, again=False
                ),
                "summary": f"{thing}をまだ書き出していません。"}
    if state == "occupied":
        # 書き出し先を空けるのは画面の外の操作
        return {"state": "none", "back": None, "next": None,
                "summary": f"書き出し先 {place['dataset']} が{thing}でない"
                "ので、空けてから書き出してください。"}

    # この段階で書き出したかは, この問題の目印で決める (問題の設定の段階が
    # 写したファイルや, 別の問題が書き出したものは, 書き出し先にあっても
    # 済みにしない)
    try:
        answer = answer_state(request, problem, path, record)
    except OSError:
        return {"state": "none", "back": None,
                "next": text_next(request, problem, path) or progress_next(
                    request, problem, path, again=False
                ),
                "summary": f"この段階の{thing}の書き出しの記録を読めません。"
                "書き出し直してください。"}
    if answer == "replaced":
        return {"state": "stale", "back": None,
                "next": text_next(request, problem, path) or progress_next(
                    request, problem, path, again=True, reason="replaced"
                ),
                "summary": replaced_summary(thing)}
    if answer == "missing":
        return {"state": "none", "back": None,
                "next": text_next(request, problem, path) or progress_next(
                    request, problem, path, again=False
                ),
                "summary": f"書き出し先に{thing}はありますが、この段階で書き"
                "出した記録がありません。書き出し直すと「済み」になります。"}
    # 決めてほしいことが残る間と, 残したまま書き出したデータセットは, 済み
    # にしない (確認せずに書き出したものを, 学習・評価の段階へ進めないため)
    if answer in ("unknown", "current", "recipe", "load"):
        undecided = undecided_summary(request, problem, path)
        if undecided is not None:
            return {"state": "stale", "back": None,
                    "next": text_next(request, problem, path) or progress_next(
                        request, problem, path, again=True, reason="undecided"
                    ),
                    "summary": undecided}
    # 読み方とレシピはこの段階で直すので, 戻る段階は無い. 次にすることは,
    # 比べたデータ (書き出したデータ) を指す
    compared = (
        exported_source(request, problem, path, record)
        if answer in ("load", "recipe") else None
    )
    if answer == "load":
        return {"state": "stale", "back": None,
                "next": text_next(request, problem, path, compared)
                or progress_next(
                    request, problem, path, again=True, reason="load",
                    source=compared
                ),
                "summary": load_stale_summary()}
    if answer == "recipe":
        return {"state": "stale", "back": None,
                "next": text_next(request, problem, path, compared)
                or progress_next(
                    request, problem, path, again=True, reason="recipe",
                    source=compared
                ),
                "summary": recipe_stale_summary()}
    if answer == "unknown":
        return {
            "state": "done", "back": None,
            "next": text_next(request, problem, path),
            "summary": f"{thing}を書き出しました (書き出したときの答えと"
            "データを記録していないので、今と同じかは分かりません)。",
        }
    if answer == "stale":
        return {"state": "stale", "back": "problem",
                "next": text_next(request, problem, path) or progress_next(
                    request, problem, path, again=True
                ),
                "summary": stale_summary(thing)}
    progress = {"state": "done", "back": None,
                "next": text_next(request, problem, path),
                "summary": f"{thing}を書き出しました。"}

    return progress


def data_paths(problem: dict[str, Any]) -> set[Path]:
    """
    問題に今入れているデータの場所 (コピーと元の場所) を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    paths: set[Path]
        解決した場所 (data.source と data.origin. 入れていないか, 解決
        できない場所は含めない)
    """
    # 始めるときはコピーを読み, コピーが無ければ元の場所を読む (data_place)
    paths: set[Path] = set()
    for value in (ml_quest.active_value(problem, "data.source"),
                  ml_quest.get_value(problem, "data.origin")):
        if not isinstance(value, str) or not value:
            continue
        try:
            paths.add(Path(value).resolve())
        except (OSError, RuntimeError, ValueError):
            continue

    return paths


def linked_sources(
    request: Request, problem: dict[str, Any], path: Path
) -> Iterator[dict[str, Any]]:
    """
    この問題から始めた登録したデータを, 新しく登録した順に返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所

    Returns
    ----------
    sources: Iterator[dict[str, Any]]
        始めた問題の場所と始めたときの created_at が同じデータ (登録は
        先頭に加えるので新しい順)

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 別の問題に替わったデータと, 段に分けた問題の別の段から始めたデータは
    # 指さない
    here = path.resolve()
    created = str(problem.get("created_at"))
    part = CURRENT_PART.get()
    try:
        names = part_names(ml_quest.load_problem(path))
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        names = []
    for source in get_store(request).read():
        # 段を選ぶ前に始めたデータは 1 段目のもの
        started = source_part(source) or (names[0] if names else None)
        if names and started != part:
            continue
        text = source.get("problem")
        if not isinstance(text, str):
            continue
        # 解決できない記録 (権限, 循環したリンク, ヌル文字) は 1 件ずつ
        # 飛ばす (壊れた記録で全体を落とさない)
        try:
            same = Path(text).resolve() == here
        except (OSError, RuntimeError, ValueError):
            continue
        if not same:
            continue
        if source.get("problem_created") in (None, created):
            yield source


def is_current(source: dict[str, Any], paths: set[Path]) -> bool:
    """
    始めたデータが, 問題に今入れているデータから始めた物かを返す関数

    Parameters
    ----------
    source: dict[str, Any]
        登録したデータ
    paths: set[Path]
        data_paths の結果 (空なら比べない)

    Returns
    ----------
    current: bool
        今のデータの場所と同じか, 今の場所が分からなければ True
    """
    # 問題の設定でデータを入れ直すと, 前のデータから始めた物は今の物でない
    if not paths:
        return True
    try:
        current = Path(str(source.get("path"))).resolve() in paths
    except (OSError, RuntimeError, ValueError):
        current = False

    return current


def started_source(
    request: Request, problem: dict[str, Any], path: Path
) -> Optional[dict[str, Any]]:
    """
    この問題に今入れているデータから始めた登録したデータのうち, 最も新しく
    登録した物を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所

    Returns
    ----------
    source: Optional[dict[str, Any]]
        始めた問題の場所と始めたときの created_at が同じで, 場所が今の
        データの場所と同じデータ (登録は先頭に加えるので最初の物). 無ければ
        None (問題の設定でデータを入れ直した後の, 前のデータから始めた物も
        指さない)

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 前のデータから始めた物は飛ばす
    paths = data_paths(problem)
    for source in linked_sources(request, problem, path):
        if is_current(source, paths):
            return source

    return None


def data_replaced(
    request: Request, problem: dict[str, Any], path: Path
) -> bool:
    """
    この問題から始めたデータが, 前に入れていたデータの物だけかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所

    Returns
    ----------
    replaced: bool
        始めたデータがあり, どれも今のデータから始めた物でなければ True

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 始めたデータが無ければ入れ直しではない
    paths = data_paths(problem)
    sources = list(linked_sources(request, problem, path))
    replaced = bool(sources) and not any(
        is_current(source, paths) for source in sources
    )

    return replaced


def text_next(
    request: Request, problem: dict[str, Any], path: Path,
    source: Optional[dict[str, Any]] = None
) -> Optional[dict[str, Any]]:
    """
    学習に使う列に目的変数を決める列, 数値でない列か欠損が残るときの,
    次にすることを返す関数

    始めたデータの保存したレシピで前処理した後の列を, データの画面の前処理
    の注意 (「… は数値ではありません」「… に欠損が残っています」) と
    同じ判定で見る. 書き出しで断る順 (目的変数を決める列, 数値でない列,
    欠損) に知らせる. 読み込んでいないデータは読まない (進みの GET を重く
    しないため)

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    source: Optional[dict[str, Any]] = None
        見るデータ (レシピか読み方を比べたデータ. None なら, この問題から
        始めたデータのうち最も新しい物)

    Returns
    ----------
    next: Optional[dict[str, Any]]
        データの画面で, 目的変数を決める列を削除する案内, 系列を分ける列を
        決める案内, 決めてほしいことを決める案内か, 学習できる形にする手順を
        作る案内. レシピの前処理
        を使わない問題, 始めたデータが無い, どれも残らないときは None

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 並べる, まとめる, ファイルの組はレシピの前処理を使わない
    if is_items_part(problem) or is_rank(problem) or is_group(problem):
        return None
    if source is None:
        source = started_source(request, problem, path)
    if source is None:
        return None
    # 生成では骨組みが数でない列を種類の列として扱うので, 列は見ない
    # (決めてほしいことは見る)
    recipe = get_store(request).read_recipe(source["id"])
    issues = (
        None if recipe is None or is_generate(problem)
        else feature_issues(source, recipe)
    ) or {}
    names, missing = issues.get("names") or [], issues.get("missing") or []
    decisive = issues.get("decisive") or []
    # 目的変数を決める列は, 書き出しで最初に断るので先に案内する
    if decisive:
        detail = (
            f"{decisive[0]} の値で目的変数が決まるので、この列を削除します。"
            if len(decisive) == 1
            else f"{decisive[0]} などの列の値で目的変数が決まるので、これらの列を"
            "削除します。"
        )
        step = {"label": "目的変数を決める列を削除する", "detail": detail,
                "path": f"/sources/{source['id']}?tab=recipe"}
        return step
    # 系列を分けていないレシピも書き出しで断る. 決めてほしいことの記録は
    # データの画面を開かないと残らないので, 記録より先に見る
    if issues.get("series"):
        step = {"label": "系列を分ける列を決める",
                "detail": "同じ時刻の行が何行もあり、過去の値や正解に別の系列の値が"
                          "入ります。どの列で分けるかを選びます。",
                "path": f"/sources/{source['id']}?tab=recipe"}
        return step
    # 決めてほしいことが残る間は, 確認しないまま書き出さないよう, 書き出し
    # と学習できる形にする手順より先に案内する
    undecided = undecided_of(source)
    if undecided:
        step = {"label": "決めてほしいことを決める",
                "detail": undecided_detail(undecided),
                "path": f"/sources/{source['id']}?tab=recipe"}
        return step
    if names and ml_quest.is_composed(problem):
        # 番号にするかは式での使い方で決まるので, 手順はユーザーが足す
        shown = names[0] if len(names) == 1 else f"{names[0]} など"
        step = {"label": "カテゴリの列を番号に直す",
                "detail": f"式で使う列 ({shown}) が数値ではありません。カテゴリの"
                          "列なら、「ラベルエンコード」の手順を足します。",
                "path": f"/sources/{source['id']}?tab=recipe"}
        return step
    if names:
        detail = (
            f"{names[0]} が数値でないので、学習できる形にして保存します。"
            if len(names) == 1
            else f"{names[0]} などの数値でない列を、学習できる形にして保存します。"
        )
    elif missing and ml_quest.is_composed(problem):
        # 埋めるか行を消すかで式の答えが変わるので, 手順はユーザーが選ぶ. 文
        # として学ぶ列は, 埋めると間違った文を学ぶので補完を勧めない
        shown = missing[0] if len(missing) == 1 else f"{missing[0]} など"
        written = set(missing) & set(text_columns(problem))
        how = "削除する" if written else "削除するか、値を補完する"
        step = {"label": "欠けた値を無くす",
                "detail": f"式で使う列 ({shown}) に欠けた値が残っています。その"
                          f"行を{how}手順を足します。",
                "path": f"/sources/{source['id']}?tab=recipe"}
        return step
    elif missing:
        detail = (
            f"{missing[0]} に欠損が残っているので、学習できる形にして保存します。"
            if len(missing) == 1
            else f"{missing[0]} などの欠損が残る列を、学習できる形にして保存します。"
        )
    else:
        return None
    step = {"label": "学習できる形にする手順を作る", "detail": detail,
            "path": f"/sources/{source['id']}?tab=recipe"}

    return step


def undecided_detail(undecided: list[dict[str, Any]]) -> str:
    """
    決めてほしいことが残るときの, 次にすることの理由の文を返す関数

    Parameters
    ----------
    undecided: list[dict[str, Any]]
        残っている件 (1 件以上)

    Returns
    ----------
    detail: str
        残っている件の数と最初の題, 決めてから書き出すこと
    """
    # ML-Studio は label と detail を別の行に出すので, detail だけで読める
    # 文にする
    first = undecided[0]["title"]
    rest = f"など {len(undecided)} 件" if len(undecided) > 1 else ""
    detail = (
        f"「{first}」{rest}が残っています。「決めてほしいこと」で決めて"
        "から、「学習のプロジェクトへ書き出す」を押してください。"
    )

    return detail


def undecided_summary(request: Request, problem: dict[str, Any],
                      path: Path) -> Optional[str]:
    """
    始めたデータに決めてほしいことが残るか, 残したまま書き出したときの,
    段階の様子の文を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所

    Returns
    ----------
    summary: Optional[str]
        残っている件の数と, 決めてから書き出し直すこと. 今は残っていない
        が, 残したまま書き出したなら書き出し直すこと. どちらでもなければ
        None

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    if is_items_part(problem) or is_rank(problem) or is_group(problem):
        return None
    source = started_source(request, problem, path)
    if source is None:
        return None
    undecided = undecided_of(source)
    if undecided:
        summary = (
            f"決めてほしいことが {len(undecided)} 件残っています。「決めて"
            "ほしいこと」で決めてから、書き出し直してください。"
        )
        return summary
    if not undecided_of(source, "exported_undecided"):
        return None
    summary = (
        "決めてほしいことを決める前に書き出したデータセットです。決めた"
        "内容で書き出し直してください。"
    )

    return summary


def decisive_refusal(names: list[str]) -> str:
    """
    学習に使う列に目的変数を決める列があるときの, 書き出しを断る理由を返す
    関数

    Parameters
    ----------
    names: list[str]
        目的変数を決める列の名前

    Returns
    ----------
    message: str
        列と, 削除する案内
    """
    shown = listed(names)
    message = (
        f"学習に使う列 ({shown}) の値で目的変数が決まるので、書き出せません。"
        f"「決めてほしいこと」で {shown} を削除してください。"
    )

    return message


def text_refusal(
    names: list[str], missing: bool = False, formula: bool = False,
    texts: Optional[list[str]] = None
) -> str:
    """
    学習に使う列に数値でない列か欠損が残るときの, 書き出しを断る理由を返す
    関数

    Parameters
    ----------
    names: list[str]
        数値でない列か欠損のある列の名前
    missing: bool = False
        欠損のある列なら True
    formula: bool = False
        式で組み立てる問題か (足す手順をユーザーが選ぶ案内にする)
    texts: Optional[list[str]] = None
        式で組み立てる問題の, 文として学ぶ列 (欠けた値の補完を勧めない)

    Returns
    ----------
    message: str
        残る列と, 学習できる形にする手順を作る案内
    """
    shown = listed(names)
    if missing and formula:
        message = (
            f"式で使う列 ({shown}) に欠けた値が残っているので書き出しません。"
            f"{missing_advice(names, texts or [])}"
        )
    elif missing:
        message = (
            f"学習に使う列 ({shown}) に欠損が残っているので書き出しません。"
            "学習・評価の段階の学習で loss が nan になり、失敗するためです。"
            "「学習できる形にする手順を作る」か「気付きから手順を足す」で欠損を"
            "埋めてから書き出してください。"
        )
    elif formula:
        message = (
            f"式で使う列 ({shown}) は数値でないので書き出しません。カテゴリの"
            "列なら、「ラベルエンコード」の手順を足してから書き出してください。"
            "文や日時の列は、そのままでは式で使えません。"
        )
    else:
        message = (
            f"学習に使う列に数値でない列 ({shown}) が残っているので書き出しま"
            "せん。学習・評価の段階の学習が失敗するためです。「学習できる形に"
            "する手順を作る」で学習できる形にしてから書き出してください。"
        )

    return message


def progress_next(
    request: Request, problem: dict[str, Any], path: Path, again: bool,
    reason: StaleReason = "answer",
    source: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    書き出していないか古いときの, 次にすること (ML-Studio の「次にすること」)
    を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    again: bool
        書き出し直すか (stale)
    reason: StaleReason = "answer"
        書き出し直す理由. answer (答えかデータが変わった), undecided (決めて
        ほしいことを決める前に書き出した), recipe (書き出した後にレシピを
        変えた), replaced (書き出したファイルが置き換わった), load (書き
        出した後に読み方を変えた). answer の他は答えが変わっていない
    source: Optional[dict[str, Any]] = None
        指すデータ (レシピか読み方を比べたデータ. None なら, この問題から
        始めたデータのうち最も新しい物)

    Returns
    ----------
    next: dict[str, Any]
        label (ボタンの文), detail (理由の 1 行), path (段階の頭からの
        行き先. 頭なら None)

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 書き出す所が開ける物なら, そこを指す. 前処理と群分けのタブでは書き
    # 出しの欄が下にあるので, 欄の見出しを添える. label は書き出しのボタ
    # ンの文と同じにし, 書き出し直すことは detail で伝える
    # ML-Studio は label と detail を別の行に出すので, detail はそれだけで
    # 読める文にする
    label = "学習のプロジェクトへ書き出す"
    detail = (
        "書き出した後に問題の答えかデータが変わりました。書き出し直し"
        "ます。" if again
        else "書き出すと、学習・評価の段階がこのデータで学習できます。"
    )
    if again and reason == "replaced":
        detail = (
            "書き出した後に、書き出し先のファイルが変わりました。問題の設定の"
            "段階で書き出し直した可能性があります。書き出し直してください。"
        )
    if is_items_part(problem):
        # ファイルの組はデータを登録せず, 始めたときと同じ書き出しの画面
        try:
            form = PAIR_FORMS[pairs_draft(problem)["export"]["function"]]
        except (HTTPException, *SHAPE_ERRORS):
            form = None
        if form is not None:
            query = urlencode({"form": form, "problem": str(path.resolve())})
            return {"label": label, "detail": detail,
                    "path": f"/datasets/export?{query}"}
    else:
        if source is None:
            source = started_source(request, problem, path)
        if source is not None:
            # ランキングは書き出しのタブ, クラスタリングは ① の書き出しの欄
            group = is_group(problem)
            tab = "export" if is_rank(problem) or group else "recipe"
            if not is_rank(problem):
                detail = export_detail(group, again, reason)
            return {"label": label, "detail": detail,
                    "path": f"/sources/{source['id']}?tab={tab}"}
    start = {
        "label": "この問題から始める",
        # ボタンの名前を「」で囲み, 押すと何が起きるかを言う (detail だけを
        # 読んでも, どのボタンを押すかが分かるようにするため)
        "detail": (
            "「この問題から始める」を押すと、問題の設定で入れ直したデータで"
            "始め直します。"
            if data_replaced(request, problem, path)
            else "書き出した後に問題の答えかデータが変わりました。「この"
            "問題から始める」で始め直してから書き出し直します。" if again
            else "「この問題から始める」を押すと、問題のデータを登録して分析と"
            "前処理を始めます。"
        ),
        "path": None,
    }

    return start


def export_detail(
    group: bool, again: bool, reason: StaleReason = "answer"
) -> str:
    """
    次にすることが書き出しの欄のときの, 理由の文を返す関数

    データの画面の「保存と書き出し」の欄は, ① 決める欄の中で, 決めてほしい
    ことの有無で位置が変わる. そのため位置を言わずに欄の見出しで指す

    Parameters
    ----------
    group: bool
        クラスタリングの問題から始めたデータか (書き出しの欄は ① の頭に
        あり, 名前もバーの label と同じなので, detail では欄の名前を
        言わない)
    again: bool
        書き出し直すか (stale)
    reason: StaleReason = "answer"
        書き出し直す理由 (progress_next と同じ. undecided, recipe, load は
        データの画面だけ)

    Returns
    ----------
    detail: str
        理由と, 書き出しの欄の見出し
    """
    # クラスタリングは欄を指さず短くする (欄の名前はバーの文と同じため).
    # データの画面の「学習のプロジェクトへ書き出す」は, 編集中の手順でも
    # そのまま保存して書き出すので, 先に「レシピを保存」を押さなくてよい
    where = "「保存と書き出し」の欄"
    if group and again and reason == "replaced":
        detail = (
            "書き出した後に、書き出し先のファイルが変わりました。問題の設定の"
            "段階で書き出し直した可能性があります。書き出し直してください。"
        )
    elif group and again:
        detail = (
            "書き出した後に問題の答えかデータが変わりました。書き出し直して"
            "ください。"
        )
    elif group:
        detail = "書き出すと、学習・評価の段階がこのデータで学習できます。"
    elif again and reason == "undecided":
        detail = (
            "決めてほしいことを決める前に書き出しました。「学習のプロジェク"
            "トへ書き出す」で書き出し直してください。"
        )
    elif again and reason == "load":
        detail = (
            "書き出した後にデータの読み方を変えました。「学習のプロジェクトへ"
            "書き出す」で書き出し直してください。"
        )
    elif again and reason == "recipe":
        detail = (
            "書き出した後にレシピを変えました。「学習のプロジェクトへ書き出"
            "す」で書き出し直してください。"
        )
    elif again and reason == "replaced":
        detail = (
            "書き出した後に、書き出し先のファイルが変わりました。問題の設定の"
            f"段階で書き出し直した可能性があります。{where}で書き出し直して"
            "ください。"
        )
    elif again:
        detail = (
            "書き出した後に問題の答えかデータが変わりました。「学習のプロジェ"
            "クトへ書き出す」で書き出し直します。"
        )
    else:
        detail = f"{where}で書き出すと、学習・評価の段階がこのデータで学習できます。"

    return detail


def stale_summary(thing: str) -> str:
    """
    書き出した後に, データセットに効く答えか問題に入れたデータが変わった
    ときの文を返す関数

    進みの state (stale) と書き出しの欄の古さで同じ文を使う

    Parameters
    ----------
    thing: str
        書き出した物の呼び名 (ファイル, データセット)

    Returns
    ----------
    summary: str
        変わった旨 (バージョンは答えのハッシュ値なので, どの問いかは
        分からない) と, 上書きして書き出し直す案内
    """
    # バージョンは答えの sha256 なので, どの問いかは分からない
    summary = (
        f"{thing}を書き出した後に、問題の答え (目的変数や列の役割など) か、"
        "問題に入れたデータが変わりました。上書きして書き出し直してください。"
    )

    return summary


def answer_state(
    request: Request, problem: dict[str, Any], path: Path,
    record: Optional[dict[str, str]]
) -> str:
    """
    書き出したときの目印が今と違うかを返す関数 (進みと書き出しの欄の古さの
    判定を 1 か所に持つ)

    目印は, データセットに効く答えのバージョン, 問題に入れたデータ, 保存した
    レシピのバージョン, 始めたデータの読み方のバージョン. 損得の値のような
    データセットに効かない答えを変えても古くしない. 答えかデータが変わった
    ときを, 読み方とレシピを変えたときより先に採る (戻る先が問題の設定の
    段階になるため). 読み方を変えたときは, レシピより先に採る (読み方を
    変えると, 同じレシピでも違うデータセットになるため)

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所 (残した目印の問題と比べる)
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録 (書き出し先を確かめた物)

    Returns
    ----------
    state: str
        current (同じ), stale (答えかデータが違う), recipe (答えとデータは
        同じか比べられないが, 保存したレシピが違う), load (答えとデータは
        同じか比べられないが, 始めたデータの読み方が違う), unknown (この問題の
        目印はあるが, どちらかのバージョンを求められないか, 答えの全体の
        バージョンだけを持つ前の形の目印で比べる値が無い), missing (目印が
        無いか, 別の問題の目印. この段階でこの問題から書き出していない),
        replaced (この問題の目印はあるが, 書き出したファイルがその後に
        置き換わった. 問題の設定の段階が元の表を写し直したときなど)

    Raises
    ----------
    OSError
        目印のファイルか保存場所を読めない
    """
    answer = get_store(request).get_answer(answer_key(record), repair=False)
    if answer is None or answer["problem"] is None or (
        Path(answer["problem"]).resolve() != path.resolve()
    ):
        return "missing"
    # 書き出したファイルが置き換わっていれば, 答えより先に採る (前処理して
    # いない元の表を済みと見せないため. 前の形の目印は比べない)
    stamp = answer.get("dataset_stamp")
    if stamp is not None and dataset_stamp(export_place(record)) != stamp:
        return "replaced"
    # 前の形の目印 (答えの全体のバージョンだけ) は比べる値が無い
    version = ml_quest.dataset_answer_version(problem)
    if version is None or answer["dataset_answer_version"] is None:
        state = "unknown"
    elif (
        answer["dataset_answer_version"] != version
        or answer["data_source"] != data_source(problem)
    ):
        return "stale"
    else:
        state = "current"
    exported = answer.get("source_id")
    if load_changed(
        request, problem, path, answer.get("load_version"), exported
    ):
        return "load"
    if recipe_changed(
        request, problem, path, answer["recipe_version"], exported
    ):
        return "recipe"

    return state


def replaced_summary(thing: str) -> str:
    """
    書き出した後に書き出し先のファイルが変わったときの文を返す関数

    進みの state (stale) と書き出しの欄の古さで同じ文を使う

    Parameters
    ----------
    thing: str
        書き出した物 (ファイルかデータセット)

    Returns
    ----------
    summary: str
        変わった旨, 考えられる原因, 書き出し直す案内
    """
    # 判定するのは大きさと更新時刻が変わったことだけなので, 原因は
    # 断定しない (手で直したときや同期のツールで置き換わったときも同じ)
    summary = (
        f"この段階で書き出した後に、書き出し先の{thing}が変わりました。問題"
        "の設定の段階で書き出し直した可能性があります。上書きして書き出し"
        "直してください。"
    )

    return summary


def exported_source(
    request: Request, problem: dict[str, Any], path: Path,
    record: Optional[dict[str, str]]
) -> Optional[dict[str, Any]]:
    """
    書き出し先の目印から, レシピと読み方を比べたデータを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録 (書き出し先を確かめた物)

    Returns
    ----------
    source: Optional[dict[str, Any]]
        compared_source と同じ (次にすることが, 比べたデータを指すため)

    Raises
    ----------
    OSError
        目印のファイルか保存場所を読めない
    """
    answer = get_store(request).get_answer(answer_key(record), repair=False)
    exported = answer.get("source_id") if answer else None
    source = compared_source(request, problem, path, exported)

    return source


def compared_source(
    request: Request, problem: dict[str, Any], path: Path,
    exported: Optional[str]
) -> Optional[dict[str, Any]]:
    """
    書き出した後のレシピと読み方を比べる, 登録したデータを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    exported: Optional[str]
        目印に残した書き出したデータの ID

    Returns
    ----------
    source: Optional[dict[str, Any]]
        ID のデータ. ID の無い前の形の目印と, そのデータの登録を外した
        ときは, この問題から始めたデータのうち最も新しい物 (無ければ None)

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 同じ問題から 2 回始めて古い方で書き出したときに, 新しい方と比べない.
    # 登録を外したときは比べずに済みにせず, 最も新しい物と比べる (前の
    # 読み方のデータを学習へ進めないため)
    source = get_store(request).get(exported) if exported else None
    if source is None:
        source = started_source(request, problem, path)

    return source


def recipe_changed(
    request: Request, problem: dict[str, Any], path: Path,
    marked: Optional[str], exported: Optional[str] = None
) -> bool:
    """
    書き出した後に, 始めたデータの保存したレシピが変わったかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    marked: Optional[str]
        目印に残したレシピのバージョン (レシピを使わない書き出しと前の形の
        目印は None)
    exported: Optional[str] = None
        目印に残した書き出したデータの ID (前の形の目印は None で, 始めた
        データのうち最も新しい物と比べる)

    Returns
    ----------
    changed: bool
        比べられて違えば True. 目印にバージョンが無い, 始めたデータか
        そのレシピが無いときは比べられないので False

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 比べる値が無ければ古いと言い切らない
    if marked is None:
        return False
    source = compared_source(request, problem, path, exported)
    if source is None:
        return False
    current = recipe_version(get_store(request).read_recipe(source["id"]))
    changed = current is not None and current != marked

    return changed


def load_changed(
    request: Request, problem: dict[str, Any], path: Path,
    marked: Optional[str], exported: Optional[str] = None
) -> bool:
    """
    書き出した後に, 始めたデータの読み方を変えたかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    marked: Optional[str]
        目印に残した読み方のバージョン (レシピを使わない書き出しと前の形の
        目印は None)
    exported: Optional[str] = None
        目印に残した書き出したデータの ID (前の形の目印は None で, 始めた
        データのうち最も新しい物と比べる)

    Returns
    ----------
    changed: bool
        比べられて違えば True. 目印にバージョンが無いか, 始めたデータが
        無いときは比べられないので False

    Raises
    ----------
    OSError
        保存場所の場所を解決できない
    """
    # 比べる値が無ければ古いと言い切らない
    if marked is None:
        return False
    source = compared_source(request, problem, path, exported)
    changed = source is not None and load_version(source) != marked

    return changed


def load_stale_summary() -> str:
    """
    書き出した後にデータの読み方を変えたときの文を返す関数

    進みの state (stale) と書き出しの欄の古さで同じ文を使う

    Returns
    ----------
    summary: str
        読み方を変えた旨と, 今の読み方で書き出し直す案内
    """
    summary = (
        "データセットを書き出した後にデータの読み方を変えました。今の読み方で"
        "書き出し直してください。"
    )

    return summary


def recipe_stale_summary() -> str:
    """
    書き出した後にレシピを変えたときの文を返す関数

    進みの state (stale) と書き出しの欄の古さで同じ文を使う

    Returns
    ----------
    summary: str
        レシピを変えた旨と, 今のレシピで書き出し直す案内
    """
    summary = (
        "データセットを書き出した後にレシピを変えました。今のレシピで書き出し"
        "直してください。"
    )

    return summary


def with_stale(
    request: Request, result: dict[str, Any], problem: dict[str, Any],
    path: Path, single: bool
) -> dict[str, Any]:
    """
    書き出し先の様子に, 書き出した後に答えが変わったか (stale) を足す関数

    書き出し先が書き出したもの (dataset, file) でなければ偽. 判定できない
    ときも偽 (古いと言い切れないため)

    Parameters
    ----------
    request: Request
        リクエスト
    result: dict[str, Any]
        project_place の結果
    problem: dict[str, Any]
        問題の設定
    path: Path
        problem.yaml の場所
    single: bool
        書き出し先がファイル 1 つか

    Returns
    ----------
    result: dict[str, Any]
        stale (古いか), stale_summary (古いときの文. 他は None) を足した
        もの
    """
    # 書き出していなければ比べない
    result["stale"] = False
    result["stale_summary"] = None
    if result.get("state") not in ("dataset", "file"):
        return result
    try:
        answer = answer_state(
            request, problem, path, project_record(problem)
        )
    except (OSError, RuntimeError, HTTPException, ValueError):
        return result
    if answer == "stale":
        result["stale"] = True
        result["stale_summary"] = stale_summary(
            "ファイル" if single else "データセット"
        )
    elif answer == "load":
        result["stale"] = True
        result["stale_summary"] = load_stale_summary()
    elif answer == "recipe":
        result["stale"] = True
        result["stale_summary"] = recipe_stale_summary()
    elif answer == "replaced":
        result["stale"] = True
        result["stale_summary"] = replaced_summary(
            "ファイル" if single else "データセット"
        )

    return result


@router.get("/progress")
def get_progress(
    request: Request, problem: str, part: Optional[str] = None
) -> dict[str, Any]:
    """
    ML-Studio の段階の並びに出す, データの分析の段階の進みを問題の単位で
    返す関数

    登録したデータを介さず, 問題の記録の書き出し先から引く. 動いている
    処理は無いので running は返さない

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (保存場所の直下のディレクトリの名前)

    Returns
    ----------
    progress: dict[str, Any]
        state (skip, blocked, stale, done, none), summary (短い文), back
        (blocked と stale では問題の設定の段階の鍵 problem. 他は None),
        next (none と stale での次にすること. 学習に使う列に数値でない列が
        残れば done でも. 他は None)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 壊れた問題のファイルは 422
    """
    # 読めない場所は 422 (例外の文は出さない). 形のエラーは握らず 500
    # 段に分けた問題では, ML-Studio が引数で渡した段で決める
    if part is not None:
        CURRENT_PART.set(part)
    found, path = progress_problem(request, problem)
    try:
        progress = progress_of(request, found, path)
    except (OSError, RuntimeError) as error:
        LOGGER.warning("書き出し先を調べられません", exc_info=error)
        raise HTTPException(
            422, "書き出し先を調べられません (権限と、循環したリンクが無い"
            "ことを確認してください)。"
        ) from error

    return progress


@router.post("/sources/{source_id}/export_project")
def export_project(
    request: Request, source_id: str, body: ProjectExport
) -> dict[str, Any]:
    """
    レシピで前処理して, 問題の設定のプロジェクトの書き出し先に書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: ProjectExport
        レシピ, 前に書き出したデータセットを置き換えるか

    Returns
    ----------
    result: dict[str, Any]
        書き出した場所と dataset.yaml の中身と, 書き出しの注意 (notes) と,
        モデルを組むときの数 (文として学ぶ列があるか, グラフなら None. 入力
        の形は学習のコードが決めるため)

    Raises
    ----------
    HTTPException
        記録が無いか前処理の失敗か上限を超えた手順の引数と, 書き出し先が
        プロジェクトの外かプロジェクトそのものの場合は 422, プロジェクトが
        無ければ 404,
        データセットでないものがあるか, 置き換えを指定せずにデータセット
        がある場合は 409. 学習に使う列に数値でない列か欠損が残れば 422
    """
    # 手順の引数の上限と, 書き出し先と, 置き換えてよいか (確認と書き出し
    # の間に変わらないように, 書き出しと同じ鍵の中で確かめる)
    check_recipe_limits(body.recipe)
    source, path, problem = linked_problem(request, source_id)
    require_recipe(problem)
    # 問題の設定で読み方が変わった後に, 前の読み方のデータで書き出さない
    if reading_changed(source):
        raise HTTPException(422, READING_REFUSAL)
    record = project_record(problem)
    data, data_key = load_keyed(source)

    # 学習に使う列に数値でない列が残れば, 学習が失敗するので書き出さない
    # (データの画面の前処理の注意と同じ判定. 前処理の失敗は書き出しの
    # エラーで返す). 生成では骨組みが数でない列を種類の列として扱うので
    # 確かめない
    issues = None if is_generate(problem) else feature_issues(
        source, body.recipe, (data, data_key)
    )
    # 目的変数を決める列は答えそのものなので, 学習に使わせない
    if issues and issues.get("decisive"):
        raise HTTPException(422, decisive_refusal(issues["decisive"]))
    # 別の系列の値が過去の値と正解に入る物も書き出さない
    if issues and issues["series"]:
        raise HTTPException(422, issues["series"][0])
    if issues and issues["names"]:
        raise HTTPException(422, text_refusal(
            issues["names"], formula=ml_quest.is_composed(problem)
        ))
    # 欠損が残れば, 学習の loss が nan になるので同じく書き出さない
    if issues and issues["missing"]:
        raise HTTPException(422, text_refusal(
            issues["missing"], True, ml_quest.is_composed(problem),
            text_columns(problem)
        ))
    try:
        with EXPORT_LOCK, pinned_export(record) as (target, parent):
            state = opened_state(parent)
            if state == "occupied":
                raise HTTPException(
                    409, f"{target} はデータセットではないので上書きしません。"
                )
            if state == "dataset" and not body.overwrite:
                raise HTTPException(
                    409, f"{target} には既にデータセットがあります。上書きし"
                    "てよいかを確認してから書き出してください。"
                )
            info = ml_eda.export_dataset(
                data, body.recipe, parent.place, name=target.name,
                overwrite=body.overwrite, parent=parent.fd
            )

            # モデルの入力の数も開いた親を通した読み込み (パスは読まない)
            # と, 書き出し先のパスが今も開いた親を通るかの確認
            # グラフは, モデルに何を入れるかを式で決めるので求めない
            unknown = text_columns(problem) or data.kind == "graph"
            hints = None if unknown else model_hints(
                parent.place, info, parent.fd
            )
            if not same_parent(parent):
                raise HTTPException(422, changed_message(target, parent))
    except FileExistsError as error:
        raise HTTPException(409, str(error)) from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise HTTPException(
            422, message_of(error, "書き出しに失敗しました")
        ) from error
    except OSError as error:
        raise HTTPException(
            422, f"{target} に書き出せません: {error}"
        ) from error
    # 書き出してレシピを保存し, 書き出した場所を記録する (一覧に並べるため).
    # 書き出したときに残っていた決めてほしいことも残す. 後で決めても, 書き
    # 出し直すまでは進捗を済みにしないため (書き出したデータセットは決める
    # 前のまま). 残りが 0 件で書き出し直すと空になる
    store = get_store(request)
    store.write_recipe(source_id, ml_eda.load_recipe(body.recipe))
    undecided = undecided_of(source) if body.undecided is None else [
        item.model_dump() for item in body.undecided
    ]
    store.update(source_id, {
        "project_dataset": str(target), "undecided": undecided,
        "exported_undecided": undecided,
    })
    # 保存したものを読み直して求める (進みが読むものと同じ形で比べるため)
    remember_answers(
        store, problem, path, recipe_version(store.read_recipe(source_id)),
        load=load_version(source), source_id=source_id
    )
    # 表では, 学習を止める列 (数値でないか欠けた値が残る列) を上で断ったので,
    # 残る列は学習のコードが扱うか, 使わない. 手順を勧める注意は返さない
    settled = [
        item["name"] for item in info.get("features") or []
    ] if data.kind in FEATURE_KINDS else []
    result = {
        "path": str(target), "info": to_json(info),
        "notes": fitting_notes(
            info.get("notes") or [], text_columns(problem), settled
        ),
        "hints": hints,
    }

    return result


def copy_to_project(
    record: Optional[dict[str, str]], data_path: Path, overwrite: bool,
    what: str
) -> tuple[Path, bool]:
    """
    登録した表をファイル 1 つのまま, プロジェクトの書き出し先に写す関数

    書き出し先と, 置き換えてよいかは, 確認とコピーの間に変わらないように,
    コピーと同じ鍵の中で確かめる. 骨組みは問題の設定の読み方で読むので,
    拡張子が違えば (読み方を決めていないときの候補が変わるので) コピーしない

    Parameters
    ----------
    record: Optional[dict[str, str]]
        問題の設定のプロジェクトの記録
    data_path: Path
        登録した表
    overwrite: bool
        前に置いたファイルを置き換えるか
    what: str
        理由の文の表の呼び方 (反応の表など)

    Returns
    ----------
    copied: tuple[Path, bool]
        書き出し先と, 写したか (書き出し先が登録した表そのものなら False)

    Raises
    ----------
    HTTPException
        記録が無い, 書き出し先がプロジェクトの外かプロジェクトそのもの,
        拡張子が書き出し先と違う, 書けない場合は 422, プロジェクトが無ければ
        404, ファイルでないものがあるか, 置き換えを指定せずにファイルが
        ある場合は 409
    """
    # 書き出し先の様子と拡張子を確かめてから写す
    try:
        with EXPORT_LOCK, pinned_export(record) as (target, parent):
            state = opened_state(parent, single=True)
            if state == "occupied":
                raise HTTPException(
                    409, f"{target} はファイルではないので上書きしません。"
                )
            if state == "file" and not overwrite:
                raise HTTPException(
                    409, f"{target} には既にファイルがあります。上書きして"
                    "よいかを確認してから書き出してください。"
                )
            if target.suffix.lower() != data_path.suffix.lower():
                raise HTTPException(
                    422, f"書き出し先 {target.name} と{what} "
                    f"{data_path.name} の拡張子が違います。問題の設定の段階で"
                    "学習のプロジェクトを書き出し直してください。"
                )
            done = copy_file(data_path, parent)
    except OSError as error:
        raise HTTPException(
            422, f"{what}を書き出せません: {error}"
        ) from error
    copied = (target, done)

    return copied


def linked_rank(
    request: Request, source_id: str
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """
    ランキングの問題の設定から始めたデータと, 問題の設定を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    linked: tuple[dict[str, Any], Path, dict[str, Any]]
        登録したデータ, problem.yaml の場所, 問題の設定

    Raises
    ----------
    HTTPException
        問題の設定から始めていなければ 404, ランキングでなくなっていれば 422
    """
    # 始めた後に役割を答え直した場合も断る
    linked = linked_problem(request, source_id)
    if not is_rank(linked[2]):
        raise HTTPException(
            422, "この問題はランキングで学習する役割ではありません。"
            "問題から始め直してください。"
        )

    return linked


@router.get("/sources/{source_id}/reactions")
def get_reactions(request: Request, source_id: str) -> dict[str, Any]:
    """
    ランキングの問題の設定の列で, 反応の表の要約を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    result: dict[str, Any]
        name (問題の設定の名前), path (problem.yaml), k (並べる件数の答え),
        summary (ML-EDA の describe_reactions の結果)

    Raises
    ----------
    HTTPException
        問題の設定から始めていなければ 404, ランキングでないか反応の表として
        読めなければ 422
    """
    # 読み込み済みの表を渡し, 読み直さない
    source, path, problem = linked_rank(request, source_id)
    answers = rank_answers(problem)
    reactions = read_reactions(load_source(source), answers)
    result = {
        "name": problem.get("name"), "path": str(path), "k": answers["k"],
        "summary": describe(reactions),
    }

    return result


@router.post("/sources/{source_id}/export_reactions")
def export_reactions(
    request: Request, source_id: str, body: ReactionsExport
) -> dict[str, Any]:
    """
    反応の表をファイル 1 つのまま, 問題の設定のプロジェクトの骨組みが読む
    場所 (config の data.dataset) に写す関数

    前処理はかけない (並べるはレシピを持たず, 分割は骨組みが時刻で行う)

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: ReactionsExport
        前に置いた反応の表を置き換えるか

    Returns
    ----------
    result: dict[str, Any]
        path (書き出した場所), copied (写したか. 書き出し先が登録した表
        そのものなら False), reactions (骨組みが反応とみなす行の数),
        dropped (骨組みが除く行の数)

    Raises
    ----------
    HTTPException
        記録が無い, 反応の表として読めない, 書き出し先がプロジェクトの外か
        プロジェクトそのもの, 拡張子が書き出し先と違う, 書けない場合は 422,
        プロジェクトが無ければ 404, ファイルでないものがあるか, 置き換えを
        指定せずにファイルがある場合は 409
    """
    # 骨組みが読めること (列, 時刻) を写す前に確かめる
    source, path, problem = linked_rank(request, source_id)
    record = project_record(problem)
    data_path = Path(source["path"])
    summary = describe(
        read_reactions(load_source(source), rank_answers(problem))
    )

    target, copied = copy_to_project(
        record, data_path, body.overwrite, ml_eda.KIND_NAMES["reactions"]
    )
    remember_answers(get_store(request), problem, path, stamped=copied)
    result = {
        "path": str(target), "copied": copied,
        "reactions": summary["reactions"],
        "dropped": summary["dropped"]["total"],
    }

    return result


def linked_group(
    request: Request, source_id: str
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """
    クラスタリングの問題の設定から始めたデータと, 問題の設定を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    linked: tuple[dict[str, Any], Path, dict[str, Any]]
        登録したデータ, problem.yaml の場所, 問題の設定

    Raises
    ----------
    HTTPException
        問題の設定から始めていなければ 404, クラスタリングでなくなっていれば
        422
    """
    # 始めた後に役割を答え直した場合も断る
    linked = linked_problem(request, source_id)
    require_group(linked[2])

    return linked


def require_group(problem: dict[str, Any]) -> None:
    """
    問題の設定がクラスタリングで学習する役割であることを確かめる関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        クラスタリングでなくなっていれば 422
    """
    # 始めた後に役割を答え直した場合
    if not is_group(problem):
        raise HTTPException(
            422, "この問題はクラスタリングで学習する役割ではありません。"
            "問題から始め直してください。"
        )


@router.get("/sources/{source_id}/group_problem")
def get_group_problem(request: Request, source_id: str) -> dict[str, Any]:
    """
    始めた問題の設定の, クラスタリングの答えとプロジェクトの書き出し先を
    返す関数

    群分けのタブが, 欄を問題の設定の答えで埋めるために開くたびに読む

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    result: dict[str, Any]
        name (問題の設定の名前), path (problem.yaml), group (群を作る列,
        行を見分ける列, 群の数, 安定性の数え方とその言葉. クラスタリングで学習
        する役割でなければ None), project (書き出し先とその様子.
        group が None なら None)

    Raises
    ----------
    HTTPException
        問題の設定から始めていなければ 404, 読めなければ 422
    """
    # クラスタリングでなくなっていても名前と場所は返す (画面はカードにそう出す)
    _, path, problem = linked_problem(request, source_id)
    result: dict[str, Any] = {
        "name": problem.get("name"), "path": str(path), "group": None,
        "project": None,
    }
    if not is_group(problem):
        return result
    answers = group_answers(problem)
    choices = next(
        (item.get("choices") or [] for item in ml_quest.QUESTIONS
         if item.get("id") == f"{ml_quest.PART}.group.stability"), []
    )
    label = [str(item["label"]).split(" (")[0] for item in choices
             if item.get("value") == answers["stability"]]
    answers["stability_label"] = label[0] if label else answers["stability"]
    result["group"] = answers
    result["project"] = with_stale(
        request, project_place_checked(project_record(problem), single=True),
        problem, path, True
    )

    return result


def group_trial(
    problem: dict[str, Any], group: GroupChoice
) -> dict[str, Any]:
    """
    群分けのタブの選び方を問題の設定に試しに反映する関数 (保存はしない)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (クラスタリングで学習する役割)
    group: GroupChoice
        選び方 (書いた欄だけを反映する)

    Returns
    ----------
    trial: dict[str, Any]
        ML-Quest の apply_group の結果 (problem, changes, conflicts,
        choices)

    Raises
    ----------
    HTTPException
        apply_group が断る選び方 (骨組みを組めない問題の設定になるもの)
        は理由を付けて 422
    """
    # 書いた欄だけ (書かない欄は今の答えのまま)
    chosen = group.model_dump(exclude_unset=True)
    try:
        trial: dict[str, Any] = ml_quest.apply_group(problem, chosen)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

    return trial


@router.post("/sources/{source_id}/group_problem/check")
def check_group_problem(
    request: Request, source_id: str, body: GroupCheck
) -> dict[str, Any]:
    """
    群分けのタブの選び方を, 始めた問題の設定に試しに反映した結果を返す
    関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: GroupCheck
        選び方

    Returns
    ----------
    result: dict[str, Any]
        name (問題の設定の名前), path, version (反映するときに送り返す
        中身のハッシュ値), changes (反映すると変わる点の文)

    Raises
    ----------
    HTTPException
        問題の設定から始めていなければ 404, クラスタリングでなくなっているか,
        反映できない選び方は 422
    """
    # 保存はしない. 変わる点と目印は同じ中身から
    _, path, problem, version = linked_versioned(request, source_id)
    require_group(problem)
    trial = group_trial(problem, body.group)
    result = {
        "name": problem.get("name"), "path": str(path), "version": version,
        "changes": trial["changes"],
    }

    return result


@router.post("/sources/{source_id}/group_problem/write")
def write_group_problem(
    request: Request, source_id: str, body: GroupWrite
) -> dict[str, Any]:
    """
    群分けのタブの選び方を, 始めた問題の設定の ml.parts.<n>.group に反映
    して保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: GroupWrite
        選び方と, 確かめたときの問題の設定の中身のハッシュ値

    Returns
    ----------
    result: dict[str, Any]
        changes (変えた点の文), group (反映した後の答え. group_answers
        の結果), path, version (反映した後の中身のハッシュ値)

    Raises
    ----------
    HTTPException
        問題の設定から始めていなければ 404, クラスタリングでなくなっているか,
        反映できない選び方か, 保存できなければ 422, 確かめた後に問題の
        設定が変わった場合は 409
    """
    # 確かめた後に変わっていないこと (反映する中身と目印は同じ読みから.
    # 保存の直前にも見る)
    source, path, problem, version = linked_versioned(request, source_id)
    if version != body.version:
        raise HTTPException(409, CHANGED)
    require_group(problem)
    trial = group_trial(problem, body.group)
    updated = trial["problem"]
    unchanged(path, body.version)
    try:
        save_scoped(updated, path, source_part(source))
    except OSError as error:
        raise HTTPException(
            422, f"問題の設定に保存できません: {error}"
        ) from error
    # 目印は残し直さない (problem/write と同じ)
    result = {
        "changes": trial["changes"], "group": group_answers(updated),
        "path": str(path), "version": version_of(path),
    }

    return result


@router.post("/sources/{source_id}/export_group_project")
def export_group_project(
    request: Request, source_id: str, body: GroupProjectExport
) -> dict[str, Any]:
    """
    クラスタリングの問題の設定から始めた表をファイル 1 つのまま, プロジェクトの
    骨組みが読む場所 (config の data.dataset) に写す関数

    前処理はかけない (まとめるはレシピを持たず, 分割は骨組みが行う). 骨組み
    は問題の設定の読み方で読み, 答えた列だけを使う

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: GroupProjectExport
        前に置いた表を置き換えるか

    Returns
    ----------
    result: dict[str, Any]
        path (書き出した場所), copied (写したか. 書き出し先が登録した表
        そのものなら False), rows (行の数), columns (骨組みが群を作る列),
        id (骨組みが行を見分ける列か None)

    Raises
    ----------
    HTTPException
        記録が無い, 答えた列が表に無い, 書き出し先がプロジェクトの外か
        プロジェクトそのもの, 拡張子が書き出し先と違う, 書けない場合は 422,
        プロジェクトが無ければ 404, ファイルでないものがあるか, 置き換えを
        指定せずにファイルがある場合は 409
    """
    # 骨組みが読めること (今の問題の設定の答えの列) を写す前に確かめる
    source, path, problem = linked_group(request, source_id)
    data = load_source(source)
    answers = group_answers(problem)
    check_group_columns(data, answers)
    # 始めた後に答え直した場合も, 始めるのと同じ ML-Quest の確認で断る
    reason = project_reason(problem)
    if reason:
        raise HTTPException(422, reason)
    target, copied = copy_to_project(
        project_record(problem), Path(source["path"]), body.overwrite,
        ml_eda.DATASET_FORM_NAMES["group"],
    )
    remember_answers(get_store(request), problem, path, stamped=copied)
    result = {
        "path": str(target), "copied": copied, "rows": len(data.frame),
        "columns": answers["columns"], "id": answers["id"],
    }

    return result
