"""
正解が文の問題 (役割が予測か生成で, 正解の種類が文) を, 問題から始めて反映
するときに, ML-Quest に無い確かめを足す決まり (docs/DESIGN.md の 11 の節の
「正解が文の問題」)

雛形と反映は ML-Quest の recipe_from と apply_recipe が受け持ち, 役割は
ML-Quest の is_text_target で見分ける. ここでは, データの種類が正解の文の
手順を書けるものか, 正解の文の手順と 1 件ごとの前処理のモデルが違わないか,
読み込んだデータからの正解の文の列の推定を受け持つ. 正解の文は ML-EDA の
レシピの正解の文の手順 (target_steps) で番号の並びにする
"""
import functools
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
import pandas as pd
import yaml
from fastapi import HTTPException

from ml_fathom.items import is_local_model
from ml_fathom.parts import scoped

# 正解の文の手順の名前 (ML-EDA の target_steps に書ける唯一の手順)
TARGET_STEP = "pretrained_tokenizer"

# 1 件ごとの前処理のうち, 既製のモデルを読む手順 (正解の文の tokenizer と
# 同じモデルを既定にする相手)
PRETRAINED_ITEM_STEPS = ("pretrained_tokenizer", "pretrained_feature_extractor")

# 正解の文の列を目的変数にしたときの通知
TARGET_NOTE = (
    "正解の文の列は、読み込んだデータの文字の列から {name} を選んで目的"
    "変数にしました。違う列なら、要点の「目的変数」で選び直してください。"
)
# 正解の文の列を決められなかったときの通知
NO_TARGET_NOTE = (
    "正解の文の列を決められませんでした。要点の「目的変数」で、正解の文の"
    "列を選んでください。"
)
def text_target_at(
    problem_path: Optional[str], part: Optional[str]
) -> bool:
    """
    登録したデータの始めた問題 (段に分けた問題なら, その段) が, 正解が文の
    問題かを返す関数

    画面が, 正解の文の列を分類の目的変数と推定しないためと, 正解の文の
    手順が無いことを済まないとするため. 一覧の行ごとに問題を読み直さない
    よう, ファイルの更新の時刻ごとに覚える

    Parameters
    ----------
    problem_path: Optional[str]
        始めた問題の problem.yaml の場所 (問題から始めていなければ None)
    part: Optional[str]
        記録した段の名前

    Returns
    ----------
    text: bool
        正解が文の問題か (問題が無いか読めなければ偽)
    """
    if not problem_path:
        return False
    try:
        stamp = Path(problem_path).stat().st_mtime_ns
    except OSError:
        return False
    text = cached_text_target(str(problem_path), part, stamp)

    return text


@functools.lru_cache(maxsize=64)
def cached_text_target(path: str, part: Optional[str], stamp: int) -> bool:
    """
    問題が正解が文の問題かを, ファイルの更新の時刻ごとに覚えて返す関数

    Parameters
    ----------
    path: str
        problem.yaml の場所
    part: Optional[str]
        段の名前
    stamp: int
        ファイルの更新の時刻 (ナノ秒. 変わったら読み直す)

    Returns
    ----------
    text: bool
        正解が文の問題か (読めないか段が無ければ偽)
    """
    try:
        problem = scoped(ml_quest.load_problem(Path(path)), part)
        text = bool(ml_quest.is_text_target(problem))
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError,
            HTTPException):
        return False

    return text


def text_kinds() -> tuple[str, ...]:
    """
    正解の文の手順を書けるデータの種類を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    kinds: tuple[str, ...]
        ML-EDA の describe_target_steps の書ける種類 (画像, 文, 点群, 音声)
    """
    # 手順は 1 つだけなので, その手順の種類
    kinds = tuple(
        str(kind) for step in ml_eda.describe_target_steps()
        if step["op"] == TARGET_STEP for kind in step["kinds"]
    )

    return kinds


def kinds_text() -> str:
    """
    正解の文の手順を書けるデータの種類を, 画面の言葉で並べた文を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    text: str
        「画像、文、点群、音声」のような文
    """
    # 名前はデータの種類の名前 (ML-EDA の KIND_NAMES) から引く
    text = "、".join(
        str(ml_eda.KIND_NAMES.get(kind, kind)) for kind in text_kinds()
    )

    return text


def kind_refusal(name: str, kind: str) -> str:
    """
    正解が文の問題に合わないデータを断る文を返す関数

    Parameters
    ----------
    name: str
        データの名前 (ファイルかディレクトリの名前)
    kind: str
        読み込んだデータの種類

    Returns
    ----------
    message: str
        合わない理由と, 使えるデータと, 表の中の文の列から文を出す方法の文
    """
    # 表の行から文を出す課題は, ML-EDA の target_steps が受けない
    message = (
        f"{name} は{ml_eda.KIND_NAMES.get(kind, kind)}のデータです。正解が"
        f"文の問題で使えるのは、{kinds_text()}のデータの 1 件ごとの中身から"
        "文を出す場合です。表の行から文を出す課題には使えません。表の中の文の"
        "列から文を出すなら、問題の設定の段階の「読み方を変える」で、入力の"
        "列を「文の列」にして文として読んでください。"
    )

    return message


def target_candidate(data: ml_eda.Data) -> Optional[str]:
    """
    読み込んだデータから, 正解の文の列を 1 つに決められればその名前を返す
    関数

    役割の列 (ファイルの場所, 文として読む列など) を除く文字の列のうち,
    値が 2 種類以上ある列が 1 つだけならその列とする (読み込みが足す
    形式やエラーの列は, 値が 1 種類か空なので除かれる). 分析の型は使わ
    ない. 短い文の少ない件では, 文の列がカテゴリと推定されるため

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    name: Optional[str]
        正解の文の列 (決められなければ None)
    """
    # 文字の列から役割の列と値の少ない列を除く
    roles = {str(name) for name in data.roles.values()}
    found = []
    for column in data.frame.columns:
        values = data.frame[column]
        if str(column) in roles or not (
            pd.api.types.is_object_dtype(values)
            or pd.api.types.is_string_dtype(values)
        ):
            continue
        filled = values.dropna()
        if not filled.map(lambda value: isinstance(value, str)).all():
            continue
        if filled.nunique() >= 2:
            found.append(str(column))
    name = found[0] if len(found) == 1 else None

    return name


def pretrained_item(recipe: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    1 件ごとの前処理のうち, 最後の既製のモデルの手順を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ

    Returns
    ----------
    step: Optional[dict[str, Any]]
        pretrained_tokenizer か pretrained_feature_extractor の手順 (無ければ
        None)
    """
    # 最後の手順がモデルの入力を決める
    steps = [step for step in recipe.get("item_steps") or []
             if isinstance(step, dict)
             and step.get("op") in PRETRAINED_ITEM_STEPS]
    step = steps[-1] if steps else None

    return step


def text_conflicts(
    recipe: dict[str, Any], kind: Optional[str]
) -> list[dict[str, str]]:
    """
    正解が文の問題のレシピの, ML-Quest の apply_recipe が返さない食い違い
    を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        編集中のレシピ
    kind: Optional[str]
        登録したデータの種類 (分からなければ None)

    Returns
    ----------
    conflicts: list[dict[str, str]]
        level, id, message の並び. 書けないデータの種類はエラー. 正解の
        文の手順のモデルかリビジョンが 1 件ごとの前処理と違うのは注意
        (入力と出力を別のモデルで組む場合もあるので止めない)
    """
    # 書けない種類
    conflicts = []
    if kind is not None and kind not in text_kinds():
        conflicts.append({
            "level": "error", "id": "data.recipe",
            "message": f"このデータは{ml_eda.KIND_NAMES.get(kind, kind)}です。"
                       f"正解の文の手順を使えるのは、{kinds_text()}のデータ"
                       "だけです。",
        })

    # 正解の文の手順と, 1 件ごとの前処理のモデル
    steps = [step for step in recipe.get("target_steps") or []
             if isinstance(step, dict) and step.get("op") == TARGET_STEP]
    item = pretrained_item(recipe)
    if not steps or item is None or not item.get("model"):
        return conflicts
    if str(steps[-1].get("model")) != str(item["model"]):
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": f"正解の文の手順のモデル {steps[-1].get('model')} が、"
                       f"1 件ごとの前処理のモデル {item['model']} と違います。"
                       "1 つの既製のモデルで入力を読み文を出す場合 (Whisper な"
                       "ど) は、モデルの作成・選定の段階で必ず止まるので、"
                       "同じモデルにしてください。",
        })
    elif (str(steps[-1].get("revision") or "main")
          != str(item.get("revision") or "main")):
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": f"正解の文の手順のリビジョン "
                       f"{steps[-1].get('revision') or 'main'} が、1 件ごとの"
                       f"前処理のリビジョン {item.get('revision') or 'main'} "
                       "と違います。1 つの既製のモデルで入力を読み文を出す"
                       "場合は、モデルの作成・選定の段階で止まるので、同じ"
                       "リビジョンにしてください。",
        })

    return conflicts


def target_text(model: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    書き出したデータセットのモデルの入力から, 文の正解の様子を返す関数

    Parameters
    ----------
    model: dict[str, Any]
        ML-EDA の model_inputs の結果

    Returns
    ----------
    text: Optional[dict[str, Any]]
        column (正解の文の列), model, revision (tokenizer の名前と版),
        local (手元のディレクトリのモデルか), length (並びの長さ), prefix
        (全ての件の先頭の番号), language, task, vocabulary (語彙の数. 文を
        出すモデルの出力の幅). 正解の文の手順で書き出していなければ None
    """
    # 正解の文の手順で書き出したものだけ
    if model.get("target_kind") != "text":
        return None
    source = model.get("target_tokenizer") or {}
    sequence = model.get("target_sequence") or {}
    name = source.get("model")
    text = {
        "column": model.get("target"),
        "model": name, "revision": source.get("revision"),
        "local": bool(is_local_model(name)),
        "length": sequence.get("length"), "prefix": sequence.get("prefix"),
        "language": sequence.get("language"), "task": sequence.get("task"),
        "vocabulary": model.get("outputs"),
    }

    return text
