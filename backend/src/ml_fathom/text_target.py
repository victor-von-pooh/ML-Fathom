"""
正解が文の問題 (役割が予測か生成で, 正解の種類が文) を, 問題から始めて反映
する決まり (docs/DESIGN.md の 11 の節の「正解が文の問題」)

ML-Quest の recipe_from と apply_recipe はこの役割を受けないので, 同じ形の
結果をここで作る. 正解の文は ML-EDA のレシピの正解の文の手順 (target_steps)
で番号の並びにする. 役割は ML-Quest の公開の active_value で見分け, 書き出す
雛形の型 (skeleton_type) は見ない
"""
import copy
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

# 正解が文の問題の役割 (ML-Quest の正解の種類「文」を選べる役割)
TEXT_ROLES = ("predict", "generate")

# 正解の文の手順の名前 (ML-EDA の target_steps に書ける唯一の手順)
TARGET_STEP = "pretrained_tokenizer"

# 1 件ごとの前処理のうち, 既製のモデルを読む手順 (正解の文の tokenizer と
# 同じモデルを既定にする相手)
PRETRAINED_ITEM_STEPS = ("pretrained_tokenizer", "pretrained_feature_extractor")

# 雛形の分割 (ML-Quest の他の役割の雛形と同じ割合)
DRAFT_SPLIT = {"method": "random", "valid": 0.15, "test": 0.15, "seed": 0}

# 正解の文の列を目的変数にしたときの通知
TARGET_NOTE = (
    "正解の文の列を目的変数 {name} にしました。違う列なら、要点の「目的"
    "変数」で選び直してください。"
)
# 正解の文の列を決められなかったときの通知
NO_TARGET_NOTE = (
    "正解の文の列を決められませんでした。要点の「目的変数」で、正解の文の"
    "列を選んでください。"
)
# 正解の文の手順を組むよう促す通知
STEP_NOTE = (
    "正解の文は、「1 件ごとの前処理」の下の「正解の文の手順」で、既製の"
    "モデルの tokenizer を使って番号の並びにします。"
)


def is_text_target(problem: dict[str, Any]) -> bool:
    """
    役割が正解が文の問題 (予測か生成で, 正解の種類が文) かを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    text: bool
        正解が文の問題か
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外. 作り方は見ない)
    part = ml_quest.PART
    role = ml_quest.active_value(problem, f"{part}.role")
    kind = ml_quest.active_value(problem, f"{part}.target.kind")
    text = bool(role in TEXT_ROLES and kind == "text")

    return text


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
        text = is_text_target(problem)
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


def text_draft() -> dict[str, Any]:
    """
    正解が文の問題のレシピの雛形を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    recipe: dict[str, Any]
        タスクを決めない (task: none), 手順の無い, 無作為の分割のレシピ
        (目的変数は登録するときに決める)
    """
    # 正解の文は値をそのまま学ぶタスクでないので task: none (ML-EDA の
    # target_steps の決まり). 正解の文の手順はモデルの名前が要るので画面で
    recipe = {"format_version": 1, "task": "none", "steps": [],
              "split": dict(DRAFT_SPLIT)}

    return recipe


def text_start(problem: dict[str, Any]) -> dict[str, Any]:
    """
    正解が文の問題から, データの読み方とレシピの雛形を作る関数

    ML-Quest の recipe_from と同じ形を返す. 反映したレシピがあればそれを
    返す

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (正解が文の問題)

    Returns
    ----------
    start: dict[str, Any]
        load (場所, 読み込みの種類と設定. データを入れていなければ None),
        recipe (ML-EDA のレシピ), export (None), notes (通知の文の並び)

    Raises
    ----------
    ValueError
        問題を後続の段階に渡せない場合 (ML-Quest の handoff の文)
    """
    # 受け渡しのデータの分析の値 (場所と読み込み. 時刻の列は答えから)
    problem = ml_quest.upgrade_problem(problem)
    data = ml_quest.handoff(problem)["data"]
    source = data.get("source")
    load = None
    if source:
        options = dict(source.get("options") or {})
        if data.get("time_column"):
            options["time_column"] = data["time_column"]
        load = {"path": source["source"], "loader": source.get("loader"),
                "options": options}

    # 反映したレシピがあればそれ. 無ければ雛形
    saved = ml_quest.get_value(problem, "data.recipe")
    recipe = copy.deepcopy(saved) if isinstance(saved, dict) else text_draft()
    start = {"load": load, "recipe": recipe, "export": None,
             "notes": [] if isinstance(saved, dict) else [STEP_NOTE]}

    return start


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
    正解が文の問題のレシピの食い違いを返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        編集中のレシピ
    kind: Optional[str]
        登録したデータの種類 (分からなければ None)

    Returns
    ----------
    conflicts: list[dict[str, str]]
        level, id, message の並び. 書けないデータの種類, 正解の文の列が
        無い, タスクを決めている, 正解の文の手順が無いはエラー. 正解の文の
        手順のモデルが 1 件ごとの前処理のモデルと違う, 検証用の分割が無い
        は注意
    """
    # 書けない種類と, 目的変数とタスク
    conflicts = []
    if kind is not None and kind not in text_kinds():
        conflicts.append({
            "level": "error", "id": "data.recipe",
            "message": f"このデータは{ml_eda.KIND_NAMES.get(kind, kind)}です。"
                       f"正解の文の手順を使えるのは、{kinds_text()}のデータ"
                       "だけです。",
        })
    if not recipe.get("target"):
        conflicts.append({
            "level": "error", "id": "data.recipe",
            "message": "正解の文の列が決まっていません。要点の「目的変数」"
                       "で、正解の文の列を選んでください。",
        })
    if recipe.get("task") not in (None, "none"):
        conflicts.append({
            "level": "error", "id": "data.recipe",
            "message": "正解が文の問題では、タスクを決めません。「目的と分"
                       "割」のタスクを「決めない」にしてください。",
        })

    # 正解の文の手順と, 1 件ごとの前処理のモデル
    steps = [step for step in recipe.get("target_steps") or []
             if isinstance(step, dict) and step.get("op") == TARGET_STEP]
    item = pretrained_item(recipe)
    if not steps:
        conflicts.append({
            "level": "error", "id": "data.recipe",
            "message": "正解の文を番号の並びにする手順がありません。「正解の"
                       "文の手順」で、既製のモデルの tokenizer を選んで"
                       "ください。",
        })
    elif item is not None and item.get("model") and (
        str(steps[-1].get("model")) != str(item["model"])
    ):
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": f"正解の文の手順のモデル {steps[-1].get('model')} が、"
                       f"1 件ごとの前処理のモデル {item['model']} と違います。"
                       "1 つの既製のモデルで入力を読み文を出す場合 (Whisper な"
                       "ど) は、モデルの作成・選定の段階で必ず止まるので、"
                       "同じモデルにしてください。",
        })
    elif item is not None and item.get("model") and (
        str(steps[-1].get("revision") or "main")
        != str(item.get("revision") or "main")
    ):
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": f"正解の文の手順のリビジョン "
                       f"{steps[-1].get('revision') or 'main'} が、1 件ごとの"
                       f"前処理のリビジョン {item.get('revision') or 'main'} "
                       "と違います。1 つの既製のモデルで入力を読み文を出す"
                       "場合は、モデルの作成・選定の段階で止まるので、同じ"
                       "リビジョンにしてください。",
        })

    # 検証用の分割が無いと, 学習で最も良いモデルを選べない
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method", "random") == "none" or split.get("valid", 1) == 0:
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": "検証用の分割がありません。学習で最も良いモデルを"
                       "選べないので、検証用の割合を 0 より大きくして"
                       "ください。",
        })

    return conflicts


def text_apply(
    problem: dict[str, Any], recipe: dict[str, Any],
    kind: Optional[str] = None
) -> dict[str, Any]:
    """
    正解が文の問題に, レシピを試しに反映する関数 (保存はしない)

    ML-Quest の apply_recipe と同じ形を返す. 問題の答えは変えず, レシピを
    data.recipe に持つ (正解の文の列は問題の問いに無いため)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (正解が文の問題)
    recipe: dict[str, Any]
        ML-EDA のレシピ
    kind: Optional[str] = None
        登録したデータの種類 (分からなければ種類は確かめない)

    Returns
    ----------
    trial: dict[str, Any]
        problem (レシピを data.recipe に持つ問題の設定. バージョン 2),
        changes (空), conflicts, choices (空)
    """
    # 写しに持つ (元の問題の設定は変えない)
    updated = copy.deepcopy(ml_quest.upgrade_problem(problem))
    data = updated.get("data")
    if not isinstance(data, dict):
        data = {}
        updated["data"] = data
    data["recipe"] = copy.deepcopy(recipe)
    trial = {"problem": updated, "changes": [],
             "conflicts": text_conflicts(recipe, kind), "choices": []}

    return trial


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
