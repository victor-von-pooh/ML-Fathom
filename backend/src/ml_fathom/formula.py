"""
式で組み立てる問題から始めたデータの決まり

式は書き出した値をそのまま使う. 式で使わない列, 文として学ぶ列, 値の単位を
変える手順を決める
"""
from typing import Any, Optional

import ml_quest

# 値の単位を変える手順 (ML-EDA の op). 表の手順と 1 件ごとの前処理
UNIT_STEPS = ("log", "standardize", "minmax")
UNIT_ITEM_STEPS = (
    "normalize", "standardize_array", "normalize_cloud",
    "pretrained_feature_extractor", "pretrained_image_processor",
)

# 1 件の中身を式で書く名前 (ML-Quest の CONTENT_NAMES)
CONTENT_NAMES = {"image": "image", "audio": "audio", "pointcloud": "points",
                 "array": "array", "graph": "graph"}

# 値の種類が多いことだけを理由に手順を勧める気付き
DISTINCT_CODES = ("id_like", "high_cardinality")


def unused_columns(problem: Optional[dict[str, Any]]) -> Optional[list[str]]:
    """
    式で組み立てる問題の, 式で使わない列を返す関数

    ML-Quest のレシピの下書きが落とす列から決める

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定

    Returns
    ----------
    columns: Optional[list[str]]
        列の名前 (式で組み立てる問題でなければ None)
    """
    if problem is None or not ml_quest.is_composed(problem):
        return None
    fresh = {**problem, "data": {**(problem.get("data") or {}),
                                 "recipe": None}}
    try:
        steps = ml_quest.recipe_from(fresh)["recipe"]["steps"]
    except (ValueError, KeyError, TypeError, AttributeError):
        return []
    columns = [str(name) for step in steps if step["op"] == "drop_columns"
               for name in step["columns"]]

    return columns


def text_columns(problem: Optional[dict[str, Any]]) -> list[str]:
    """
    式で組み立てる問題の, 文として学ぶ列を返す関数

    言語モデルの調整の問いと答えなど. 数にせず文字のまま書き出す

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定

    Returns
    ----------
    columns: list[str]
        列の名前 (無ければ空)
    """
    if problem is None:
        return []
    try:
        columns = [str(name) for name in ml_quest.written_columns(problem)]
    except (ValueError, KeyError, TypeError, AttributeError):
        return []

    return columns


def fitting_notes(
    notes: list[str], texts: list[str],
    settled: Optional[list[str]] = None
) -> list[str]:
    """
    前処理の注意から, そのままでよい列に手順を勧める文を除く関数

    Parameters
    ----------
    notes: list[str]
        ML-EDA の前処理の注意
    texts: list[str]
        文として学ぶ列 (この列を数にするよう勧める注意は除く)
    settled: Optional[list[str]] = None
        欠けた値が残ってもよい列 (この列を埋めるよう勧める注意も除く)

    Returns
    ----------
    fitting: list[str]
        残りの注意 (元の順)
    """
    fine = settled or []
    heads = tuple(
        f"列 {name} は数値ではありません (" for name in [*texts, *fine]
    ) + tuple(f"列 {name} に欠損が残っています (" for name in fine)
    fitting = [note for note in notes if not note.startswith(heads)]

    return fitting


def fitting_findings(
    findings: list[dict[str, Any]], texts: list[str]
) -> list[dict[str, Any]]:
    """
    分析の気付きを, 文として学ぶ列に合わせる関数

    問いは全て違うので ID らしい列の削除を勧めない. 欠けた値が多いことは,
    直し方を行の削除に替えて伝える

    Parameters
    ----------
    findings: list[dict[str, Any]]
        ML-EDA の分析の気付き (code, columns など)
    texts: list[str]
        文として学ぶ列

    Returns
    ----------
    fitting: list[dict[str, Any]]
        合わせた気付き (元の順)
    """
    fitting = []
    for item in findings:
        written = set(item["columns"]) <= set(texts)
        if written and item["code"] in DISTINCT_CODES:
            continue
        if written and item["code"] == "high_missing":
            # 欠損の割合の後に続く, 列の削除と補完の勧め
            head, mark, _ = item["message"].partition("欠損しています。")
            item = {**item, "message": (
                f"{head}{mark}欠けている行を「欠損のある行の削除」の手順で除いて"
                "ください。"
            )}
        fitting.append(item)

    return fitting


def listed(names: list[str]) -> str:
    """
    列の名前を文に並べる関数

    Parameters
    ----------
    names: list[str]
        列の名前

    Returns
    ----------
    shown: str
        並べた名前 (列が多いときは先頭の 5 つ)
    """
    shown = "、".join(names[:5]) + (" など" if len(names) > 5 else "")

    return shown


def missing_advice(missing: list[str], texts: list[str]) -> str:
    """
    式で使う列に欠けた値が残るときの, 直し方の文を返す関数

    文として学ぶ列には補完を勧めない (間違った文を正解として学ぶため)

    Parameters
    ----------
    missing: list[str]
        欠けた値の残る列
    texts: list[str]
        文として学ぶ列

    Returns
    ----------
    advice: str
        直し方の文
    """
    written = [name for name in missing if name in texts]
    others = [name for name in missing if name not in texts]
    if not written:
        advice = (
            "「欠損のある行の削除」か「欠損の補完」の手順を足してから書き出し"
            "てください。"
        )
        return advice
    advice = (
        f"{listed(written)} は、欠けている行を「欠損のある行の削除」の手順で"
        "除いてください。補完すると、間違った文を学習に使うことになります。"
    )
    if others:
        advice += (
            f"{listed(others)} は「欠損のある行の削除」か「欠損の補完」の手順"
            "を足してください。"
        )

    return advice


def unit_changes(
    recipe: dict[str, Any], kind: str, unused: list[str]
) -> list[dict[str, Any]]:
    """
    式で使う値の単位を変える手順を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        前処理した後のレシピ
    kind: str
        データの種類
    unused: list[str]
        式で使わない列

    Returns
    ----------
    changes: list[dict[str, Any]]
        op (手順) と names (変えた列か中身の名前) の並び
    """
    # 画像などの表の列は式で使えないので, 中身の手順だけを見る
    changes = []
    for step in recipe.get("steps") or [] if kind not in CONTENT_NAMES else []:
        changed = (step.get("state") or {}).get("columns") or []
        names = [str(name) for name in changed if name not in unused]
        if step.get("op") in UNIT_STEPS and names:
            changes.append({"op": step["op"], "names": names})
    contents = [(CONTENT_NAMES.get(kind), recipe), *(
        (str(material.get("name")), material)
        for material in recipe.get("materials") or []
    )]
    changes += [
        {"op": step["op"], "names": [name]}
        for name, content in contents if name is not None
        for step in content.get("item_steps") or []
        if step.get("op") in UNIT_ITEM_STEPS
    ]

    return changes
