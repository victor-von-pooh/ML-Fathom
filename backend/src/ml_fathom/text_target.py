"""
正解が文の問題 (役割が予測か生成で, 正解の種類が文) に, ML-Quest に無い
確認を足す決まり

テンプレートと反映は ML-Quest が受け持つ. ここで受け持つのは次の 3 つ.

- データの種類が正解の文の手順を書けるかの確認
- 正解の文の手順と 1 件ごとの前処理のモデルの食い違い
- 正解の文の列の推定
"""
import copy
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
import pandas as pd

from ml_fathom.items import is_local_model
from ml_fathom.parts import started_as

# 正解の文の手順の名前
TARGET_STEP = "pretrained_tokenizer"

# 1 件ごとの前処理のうち, 学習済みのモデルを読む手順
PRETRAINED_ITEM_STEPS = (
    "pretrained_tokenizer", "pretrained_feature_extractor",
    "pretrained_image_processor",
)

# 正解の文の列を目的変数にしたときの通知
TARGET_NOTE = (
    "正解の文の列は読み込んだデータの文字の列から {name} を選んで目的"
    "変数にしました。違う列なら、要点の「目的変数」で選び直してください。"
)
# 正解の文の手順を組むよう促す通知 (ML-Quest の通知の代わり)
STEP_NOTE = (
    "正解の文は「1 件ごとの前処理」の下の「正解の文の手順」で、学習済みの"
    "モデルの tokenizer を使って番号の並びにします。"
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

    画面が, 正解の文の列を分類の目的変数と推定しないため

    Parameters
    ----------
    problem_path: Optional[str]
        始めた問題の problem.yaml の場所
    part: Optional[str]
        記録した段の名前

    Returns
    ----------
    text: bool
        正解が文の問題か (問題が無いか読めなければ偽)
    """
    text = started_as(problem_path, part, ml_quest.is_text_target)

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
    # 名前は ML-EDA の KIND_NAMES から引く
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
        データの名前
    kind: str
        読み込んだデータの種類

    Returns
    ----------
    message: str
        合わない理由と, 使えるデータと, 表の列から文を出す方法の文
    """
    # 表の行から文を出す課題は ML-EDA の target_steps が受けない
    message = (
        f"{name} は{ml_eda.KIND_NAMES.get(kind, kind)}のデータです。正解が"
        f"文の問題で使えるのは{kinds_text()}のデータの 1 件ごとの中身から"
        "文を出す場合です。表の行から文を出す課題には使えません。表の中の文の"
        "列から文を出すなら、CSV や Excel などの表のファイルを入れ、問題の"
        "設定の段階で、役割を「予測する」、正解の種類と出力の形を「文」に"
        "して、「入力の文の列はどれですか」に答えてください。"
    )

    return message


def target_candidate(data: ml_eda.Data) -> Optional[str]:
    """
    読み込んだデータから, 正解の文の列を 1 つに決められればその名前を返す
    関数

    役割の列を除く文字の列のうち, 値が 2 種類以上ある列が 1 つだけならその
    列とする. 分析の型は使わない (短い文の少ない件では, カテゴリと推定される
    ため)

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


def text_start(
    problem: dict[str, Any], start: dict[str, Any], data: ml_eda.Data
) -> dict[str, Any]:
    """
    ML-Quest の recipe_from の結果に, 読み込んだデータから決めた正解の文の
    列を入れる関数

    列を決められたときは, その列を入れたレシピで recipe_from を作り直す
    (列が決まっていない通知を残さないため)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    start: dict[str, Any]
        ML-Quest の recipe_from の結果
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    filled: dict[str, Any]
        recipe_from と同じ形 (決められなければ start のまま)
    """
    recipe = start.get("recipe")
    if (not ml_quest.is_text_target(problem) or not isinstance(recipe, dict)
            or recipe.get("target")):
        return start
    saved = isinstance(ml_quest.get_value(problem, "data.recipe"), dict)
    found = target_candidate(data)
    if found is None:
        # テンプレートは ML-Quest が通知を出すので, 反映したレシピだけ
        notes = [*start["notes"], *([NO_TARGET_NOTE] if saved else [])]
        filled = {**start, "notes": notes}
        return filled

    # 列を入れたレシピを反映した形で作り直す
    chosen = {**recipe, "target": found}
    notes = list(start["notes"])
    if not saved:
        staged = copy.deepcopy(problem)
        staged.setdefault("data", {})["recipe"] = chosen
        notes = list(ml_quest.recipe_from(staged)["notes"])
        if not chosen.get("target_steps"):
            notes.append(STEP_NOTE)
    notes.append(TARGET_NOTE.format(name=found))
    filled = {**start, "recipe": chosen, "notes": notes}

    return filled


def pretrained_item(recipe: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    1 件ごとの前処理のうち, 最後の学習済みのモデルの手順を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ

    Returns
    ----------
    step: Optional[dict[str, Any]]
        pretrained_tokenizer, pretrained_feature_extractor,
        pretrained_image_processor のどれかの手順 (無ければ None)
    """
    # 最後の手順がモデルの入力を決める
    steps = [step for step in recipe.get("item_steps") or []
             if isinstance(step, dict)
             and step.get("op") in PRETRAINED_ITEM_STEPS]
    step = steps[-1] if steps else None

    return step


def same_model(left: str, right: str) -> bool:
    """
    学習済みのモデルの名前が同じかを返す関数

    モデルの作成・選定の段階が tokenizer と文を出すノードを比べる決まりに
    そろえる

    Parameters
    ----------
    left: str
        名前か手元のディレクトリ
    right: str
        名前か手元のディレクトリ

    Returns
    ----------
    same: bool
        同じ名前か, ~ を展開して同じディレクトリなら True
    """
    folders = [Path(name).expanduser() for name in (left, right)]
    if all(folder.is_dir() for folder in folders):
        same = folders[0].resolve() == folders[1].resolve()
        return same
    same = left == right

    return same


def is_commit(revision: str) -> bool:
    """
    リビジョンがコミットのハッシュ (16 進の 40 文字) かを返す関数

    どちらもハッシュのときだけ比べられる (ブランチやタグは同じ名前でも
    中身が変わりうるため)

    Parameters
    ----------
    revision: str
        リビジョン

    Returns
    ----------
    commit: bool
        コミットのハッシュか
    """
    commit = len(revision) == 40 and all(
        char in "0123456789abcdef" for char in revision
    )

    return commit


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
        登録したデータの種類

    Returns
    ----------
    conflicts: list[dict[str, str]]
        level, id, message の並び. 正解の文の手順を書けない種類はエラー,
        モデルの食い違いは注意 (入力と出力を別のモデルで組むこともあるので
        止めないため)
    """
    # 正解の文の手順を書けない種類
    conflicts = []
    if kind is not None and kind not in text_kinds():
        conflicts.append({
            "level": "error", "id": "data.recipe",
            "message": f"このデータは{ml_eda.KIND_NAMES.get(kind, kind)}です。"
                       f"正解の文の手順を使えるのは{kinds_text()}のデータ"
                       "だけです。",
        })

    # 正解の文の手順と, 1 件ごとの前処理のモデル
    steps = [step for step in recipe.get("target_steps") or []
             if isinstance(step, dict) and step.get("op") == TARGET_STEP]
    item = pretrained_item(recipe)
    if not steps or item is None or not item.get("model"):
        return conflicts
    step = steps[-1]
    if not same_model(str(step.get("model")), str(item["model"])):
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": f"正解の文の手順のモデル {step.get('model')} が、"
                       f"1 件ごとの前処理のモデル {item['model']} と違います。"
                       "1 つの学習済みのモデルで入力を読み文を出すなら、文を出す"
                       "モデルと同じ学習済みのモデルの tokenizer にしてください。",
        })
    elif all(is_commit(value) for value in (
        str(step.get("revision") or "main"), str(item.get("revision") or "main")
    )) and step.get("revision") != item.get("revision"):
        conflicts.append({
            "level": "warning", "id": "data.recipe",
            "message": f"正解の文の手順のリビジョン {step.get('revision')} が、"
                       "1 件ごとの前処理のリビジョン "
                       f"{item.get('revision')} と違います。1 つの学習済みのモデル"
                       "で入力を読み文を出すなら、文を出すモデルと同じ"
                       "リビジョンの tokenizer にしてください。",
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
        column (正解の文の列), model と revision (tokenizer の名前と
        バージョン),
        local, length, prefix, language, task, vocabulary の辞書. 正解の文の
        手順で書き出していなければ None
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
