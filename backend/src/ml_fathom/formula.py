"""
式で組み立てる問題から始めたデータの決まり

式は, 書き出した値をそのまま使う. 式で使わない列 (欠けた値が残っても書き出し
を止めない列) と, 書き出す値の単位を変える手順 (求めた値の単位も変わることを
画面で伝える手順) を決める
"""
from typing import Any, Optional

import ml_quest

# 値の単位を変える手順 (ML-EDA の op). 表の手順と 1 件ごとの前処理
UNIT_STEPS = ("log", "standardize", "minmax")
UNIT_ITEM_STEPS = (
    "normalize", "standardize_array", "normalize_cloud",
    "pretrained_feature_extractor", "pretrained_image_processor",
)

# データの種類ごとの, 1 件の中身を式で書く名前 (ML-Quest の CONTENT_NAMES)
CONTENT_NAMES = {"image": "image", "audio": "audio", "pointcloud": "points",
                 "array": "array"}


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
        中身の名前か, 足した材料の名前) の並び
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
