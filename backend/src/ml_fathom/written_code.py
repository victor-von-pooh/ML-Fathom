"""
前に書き出した学習のコードが, 反映した入力データに合うかの確認

学習のコードは, 問題の設定の段階が, 書き出したときの答えから作る. 入力データを足したレシピを後
から反映しても, コードは入力データが 1 つのまま変わらず, 足した入力データを使わずに学習が終わる. どこに
もエラーが出ないので, ここで見つける
"""
from pathlib import Path
from typing import Any, Optional

import ml_quest
import yaml

# 書き出し先に ML-Quest が置く, 書き出したときの問題の設定のコピー
COPY_NAME = "problem.yaml"


def has_materials(problem: dict[str, Any]) -> bool:
    """
    学習のコードを作るときに, 1 件に足した入力データがあるかを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (段だけを持つもの)

    Returns
    ----------
    found: bool
        反映したレシピに入力データがあれば True. 反映する前は, ML-Quest が作る初めのレシピ
        で見る (実演のように, 初めから入力データが入る問題がある)

    Raises
    ----------
    ValueError
        問題に直すところがあって, レシピを作れない場合
    """
    recipe = ml_quest.recipe_from(problem)["recipe"] or {}
    found = bool(recipe.get("materials"))

    return found


def code_materials(
    problem: dict[str, Any], path: Path, project: Optional[str]
) -> Optional[dict[str, bool]]:
    """
    前に書き出した学習のコードと, 今の問題の設定が, 足した入力データを使うかを返す関数

    コードが変わるのは入力データの有る無しだけで, 列や名前を変えても同じコードで学習できる
    ので, 有る無しだけを返す

    Parameters
    ----------
    problem: dict[str, Any]
        今の問題の設定 (段だけを持つもの)
    path: Path
        problem.yaml の場所
    project: Optional[str]
        書き出した学習のプロジェクトの場所

    Returns
    ----------
    found: Optional[dict[str, bool]]
        written (書き出したコードが入力データを使うか) と reflected (反映したレシピに入力データが
        あるか). コピーを読めないか, 別の問題から書き出したものか, コードを書き出し直せ
        ない問題なら None. 式で組み立てる問題も, 使う入力データを式で決めるので None
    """
    if project is None or ml_quest.is_composed(problem):
        return None
    try:
        copy = ml_quest.load_problem(Path(project) / COPY_NAME)
        origin = ml_quest.problem_origin(copy)
        if origin is None or Path(origin).resolve() != path.resolve():
            return None
        found = {"written": has_materials(copy),
                 "reflected": has_materials(problem)}
        refused = ml_quest.project_error(problem) is not None
    except (OSError, RuntimeError, ValueError, TypeError, KeyError,
            AttributeError, yaml.YAMLError):
        return None

    return None if refused else found


def code_refusal(
    plain: dict[str, Any], added: dict[str, Any]
) -> Optional[str]:
    """
    入力データを足すと学習のコードを書き出せなくなるときの, 理由の文を返す関数

    Parameters
    ----------
    plain: dict[str, Any]
        入力データを外したレシピを反映した, 問題の設定
    added: dict[str, Any]
        入力データを足したレシピを反映した, 問題の設定

    Returns
    ----------
    reason: Optional[str]
        ML-Quest が書き出しを断る文 (入力データを足しても書き出せるか, 入力データが無くても書き出
        せなければ None)
    """
    if ml_quest.project_error(plain) is not None:
        return None
    reason: Optional[str] = ml_quest.project_error(added)

    return reason
