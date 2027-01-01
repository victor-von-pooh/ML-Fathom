"""
式で組み立てる問題から始めたデータの決まり

式は, 書き出した値をそのまま使う. 式で使わない列 (欠けた値が残っても書き出し
を止めない列), 文として学ぶ列 (数にせずに書き出す列) と, 書き出す値の単位を変
える手順 (求めた値の単位も変わることを画面で伝える手順) を決める
"""
from typing import Any, Optional

import ml_quest

# 値の単位を変える手順 (ML-EDA の op). 表の手順と 1 件ごとの前処理
UNIT_STEPS = ("log", "standardize", "minmax")
UNIT_ITEM_STEPS = (
    "normalize", "standardize_array", "normalize_cloud",
    "pretrained_feature_extractor", "pretrained_image_processor",
)

# データの種類ごとの, 1 件の中身を式で書く名前 (ML-Quest の CONTENT_NAMES).
# グラフには前処理の手順が無いので, 単位が変わることはない
CONTENT_NAMES = {"image": "image", "audio": "audio", "pointcloud": "points",
                 "array": "array", "graph": "graph"}

# 値の種類が多いことだけを理由に, 列の削除やエンコードを勧める気付き
DISTINCT_CODES = ("id_like", "high_cardinality")


def unused_columns(problem: Optional[dict[str, Any]]) -> Optional[list[str]]:
    """
    式で組み立てる問題の, 式で使わない列を返す関数

    ML-Quest のレシピの下書きが, 使わない列を落とすことから決める. 反映した
    レシピが問題に残っていれば, 除いてから下書きを作る

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (問題から始めていないか, 読めなければ None)

    Returns
    ----------
    columns: Optional[list[str]]
        列の名前 (下書きを作れなければ空. 式で組み立てる問題でなければ None)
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

    言語モデルの調整の問いと答えなど. 学習のコードが番号の並びにするので, 文字
    のまま書き出す

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (問題から始めていないか, 読めなければ None)

    Returns
    ----------
    columns: list[str]
        列の名前 (文として学ぶ列が無ければ空)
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
        文として学ぶ列 (text_columns の結果). 数にするよう勧める文を除く
    settled: Optional[list[str]] = None
        数でなくても, 欠けた値が残ってもよい列 (使わない列か, 学習のコードが
        扱う列). 欠けた値を埋めるよう勧める文も除く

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

    問いが全て違うのは当たり前なので, ID らしい列として削除を勧めない. 欠けた
    値が多いことは, 直し方を行の削除に替えて伝える

    Parameters
    ----------
    findings: list[dict[str, Any]]
        ML-EDA の分析の気付き (code, columns など)
    texts: list[str]
        文として学ぶ列 (text_columns の結果)

    Returns
    ----------
    fitting: list[dict[str, Any]]
        文として学ぶ列に合わせた気付き (元の順)
    """
    fitting = []
    for item in findings:
        written = set(item["columns"]) <= set(texts)
        if written and item["code"] in DISTINCT_CODES:
            continue
        if written and item["code"] == "high_missing":
            # 「… は 40% が欠損しています。」の後の, 列の削除と補完の勧め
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

    問いや答えの文を決まった文で埋めると, 間違った文を正解として学ぶので, 文と
    して学ぶ列には補完を勧めない

    Parameters
    ----------
    missing: list[str]
        欠けた値の残る列
    texts: list[str]
        文として学ぶ列 (text_columns の結果)

    Returns
    ----------
    advice: str
        直し方 (文として学ぶ列とほかの列の両方があれば, 分けて書く)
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
            f"{listed(others)} は、「欠損のある行の削除」か「欠損の補完」の手順"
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
        前処理した後のレシピ (手順の state に, 変えた列の名前が残る)
    kind: str
        データの種類
    unused: list[str]
        式で使わない列

    Returns
    ----------
    changes: list[dict[str, Any]]
        op (手順) と names (変えた列の名前. 1 件ごとの前処理では, 式で使う
        中身の名前か, 足した入力データの名前) の並び
    """
    # 画像などの表の列 (幅や場所) は式で使えないので, 中身の手順だけを見る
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
