"""
学習に使う列の確認

目的変数を決める列 (rain が 1 以上なら umbrella が 1 のように, 1 つの列の値
の範囲で目的変数が決まる列) と, 問題の列の使い方とレシピの食い違いを
求める. 問題の設定とレシピの食い違いのうち, ML-Quest の apply_recipe が
返さないもの (分かる列をレシピで削除している, 前の段が予測しない列を後ろの
段で使う) をここで足す
"""
from typing import Any, Optional

import ml_quest
import pandas as pd

# 目的変数を決める列を調べる最少の行の数 (少ないと偶然そろうため)
DECISIVE_ROWS = 30

# 目的変数を決める列を調べる, 分類のクラスの数の上限
DECISIVE_CLASSES = 20

# 一致しない行の割合の上限 (全ての行に対して)
DECISIVE_SLACK = 0.002

# 一致しない行の, 最も少ないクラスの行に対する割合の上限 (偏ったクラスで,
# どの列でも少ないクラスを外すだけで一致して見えないように)
DECISIVE_MINORITY = 0.05

# 調べる行の上限 (大きな表は無作為に選んだ行で調べる)
DECISIVE_SAMPLE = 200_000

# 段の問題の列の使い方の場所 (段だけを持つ問題の設定では 0 番の段)
PART = "ml.parts.0"


def number_text(value: float) -> str:
    """
    境目の値を画面の文の数にする関数

    Parameters
    ----------
    value: float
        値

    Returns
    ----------
    text: str
        有効数字 6 桁までの数 (整数は小数点を付けない)
    """
    # 整数は 1.0 でなく 1
    text = f"{value:.6g}"

    return text


def decisive_rule(
    values: pd.Series, labels: pd.Series
) -> Optional[dict[str, Any]]:
    """
    1 つの数の列の値の範囲で, 分類の目的変数が決まるかを調べる関数

    列の値で並べ, 同じ値の行の多いクラスを値のクラスとする. 隣り合う同じ
    クラスの値をまとめた範囲が, クラスの数の 2 倍までに収まり, 全ての
    クラスが現れ, 一致しない行がわずかなら, 決まるとする

    Parameters
    ----------
    values: pd.Series
        列 (数か真偽値)
    labels: pd.Series
        目的変数

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        rows (調べた行の数), misses (一致しない行の数), runs (値の範囲の
        並び. low, high, label). 決まらない場合, 数の列でない場合と,
        行が少ない場合は None
    """
    # 数か真偽値の列で, 両方に値がある行
    if not (pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)):
        return None
    pair = pd.DataFrame({
        "x": values.astype(float), "y": labels.astype(str)
    }).dropna()
    pair = pair[~pair["y"].isin(["nan", "None", "<NA>"])]
    rows = len(pair)
    classes = pair["y"].nunique()
    if rows < DECISIVE_ROWS or not 2 <= classes <= DECISIVE_CLASSES:
        return None

    # 値ごとの多いクラスと, それに一致しない行
    counts = pair.groupby(["x", "y"]).size().unstack(fill_value=0)
    major = counts.idxmax(axis=1)
    misses = int((counts.sum(axis=1) - counts.max(axis=1)).sum())
    smallest = int(pair["y"].value_counts().min())
    if misses > min(DECISIVE_SLACK * rows, DECISIVE_MINORITY * smallest):
        return None

    # 隣り合う同じクラスの値をまとめた範囲
    runs: list[dict[str, Any]] = []
    for value, label in zip(
        major.index.astype(float), major.astype(str), strict=True
    ):
        if runs and runs[-1]["label"] == label:
            runs[-1]["high"] = float(value)
        else:
            runs.append({"low": float(value), "high": float(value),
                         "label": str(label)})
    if len(runs) > 2 * classes or {run["label"] for run in runs} != set(
        pair["y"].unique()
    ):
        return None
    rule = {"rows": rows, "misses": misses, "runs": runs}

    return rule


def rule_text(column: str, target: str, rule: dict[str, Any]) -> str:
    """
    目的変数を決める列の決まりを, 画面の文にする関数

    Parameters
    ----------
    column: str
        列
    target: str
        目的変数
    rule: dict[str, Any]
        decisive_rule の結果

    Returns
    ----------
    text: str
        決まりと, 一致する行の数の文
    """
    # 範囲が 2 つなら境目の値で. それより多ければ範囲ごとと書く
    runs = rule["runs"]
    if len(runs) == 2:
        low, high = runs
        text = (
            f"{column} が {number_text(high['low'])} 以上なら {target} は "
            f"{high['label']}、{number_text(low['high'])} 以下なら "
            f"{low['label']} です。"
        )
    else:
        text = f"{column} の値の範囲ごとに、{target} の値が 1 つに決まります。"
    rows, misses = rule["rows"], rule["misses"]
    text += (
        f"{rows:,} 行の全てで一致します。" if misses == 0
        else f"{rows:,} 行のうち {rows - misses:,} 行で一致します。"
    )

    return text


def decisive_columns(
    frame: pd.DataFrame, recipe: dict[str, Any]
) -> list[dict[str, str]]:
    """
    元の表で, 分類の目的変数を決める列を求める関数

    タスクが分類 (決めていないときは目的変数のクラスが少ない) で, 目的変数
    を先へずらさないレシピだけを調べる (先へずらすと, 同じ行の値は答えに
    ならないため)

    Parameters
    ----------
    frame: pd.DataFrame
        元の表
    recipe: dict[str, Any]
        レシピ (target, task, steps を見る)

    Returns
    ----------
    found: list[dict[str, str]]
        column (列), rule (決まりの文), message (学習に使うとまずい理由と,
        すること) の並び (表の列の順)
    """
    # 分類で, 目的変数が表にあり, 先へずらさないこと
    target = recipe.get("target")
    task = recipe.get("task")
    steps = recipe.get("steps") or []
    if not isinstance(target, str) or target not in frame.columns:
        return []
    if any(step.get("op") == "lead" for step in steps):
        return []
    labels = frame[target]
    if task and task != "classification":
        return []
    if not task and (
        pd.api.types.is_float_dtype(labels)
        or labels.nunique() > DECISIVE_CLASSES
    ):
        return []

    # 大きな表は無作為に選んだ行で
    if len(frame) > DECISIVE_SAMPLE:
        frame = frame.sample(n=DECISIVE_SAMPLE, random_state=0)
        labels = frame[target]

    # 列ごとに
    found = []
    for name in frame.columns:
        column = str(name)
        if column == target:
            continue
        rule = decisive_rule(frame[name], labels)
        if rule is None:
            continue
        text = rule_text(column, target, rule)
        message = (
            f"{text}{target} は {column} から作った列かもしれません。予測する"
            f"ときに {column} の値がまだ分からないなら、学習に使うと検証では"
            "良く当たって見えても、実際の予測には使えません。分かるなら、"
            "モデルを使わずにこの決まりで答えられます。どちらの場合も、学習に"
            f"使う列から {column} を削除してください。"
        )
        found.append({"column": column, "rule": text, "message": message})

    return found


def dropped_columns(recipe: dict[str, Any]) -> set[str]:
    """
    レシピの列を削除する手順で削除する列を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    dropped: set[str]
        drop_columns の列
    """
    # drop_columns の列を全て
    dropped: set[str] = set()
    for step in recipe.get("steps") or []:
        if step.get("op") == "drop_columns":
            dropped |= {str(name) for name in step.get("columns") or []}

    return dropped


def mentioned(recipe: dict[str, Any], column: str) -> bool:
    """
    列を削除する手順の他の手順か分割が, 列を使うかを返す関数

    過去の値や日時の分解のように, 使った後に削除する列は, 学習に使わない
    列とは数えないため

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ
    column: str
        列

    Returns
    ----------
    used: bool
        使う手順か分割があれば True
    """
    # 手順の columns, column, by, time と, 分割の列
    for step in recipe.get("steps") or []:
        if step.get("op") == "drop_columns":
            continue
        names = step.get("columns")
        if isinstance(names, list) and column in names:
            return True
        by = step.get("by")
        if isinstance(by, list) and column in by:
            return True
        if column in (step.get("column"), step.get("time")):
            return True
    used = (recipe.get("split") or {}).get("column") == column

    return bool(used)


def known_dropped(
    problem: dict[str, Any], recipe: dict[str, Any],
    decisive: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    """
    問題で予測の時点で分かる列なのに, レシピで削除している列の選ぶ問いを
    返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        段だけを持つ問題の設定
    recipe: dict[str, Any]
        編集中のレシピ
    decisive: dict[str, dict[str, str]]
        目的変数を決める列 (列の名前から decisive_columns の 1 つ)

    Returns
    ----------
    choices: list[dict[str, Any]]
        column, options (use か unknown), message の並び. 目的変数を決める
        列は, 学習に使えないので unknown だけ
    """
    # 目的変数, 相手をまとめる列, 時刻の列と, 他の手順で使う列は除く
    target = recipe.get("target")
    skipped = {
        target, ml_quest.active_value(problem, f"{PART}.group_column"),
        ml_quest.active_value(problem, f"{PART}.split_time_column"),
        ml_quest.active_value(problem, f"{PART}.time_column"),
    }
    dropped = dropped_columns(recipe)
    choices = []
    for name in ml_quest.active_value(problem, "information.known") or []:
        column = str(name)
        if column in skipped or column not in dropped or mentioned(
            recipe, column
        ):
            continue
        found = decisive.get(column)
        if found is not None:
            choices.append({
                "column": column, "options": ["unknown"],
                "message": f"{column} は問題では予測の時点で分かる列ですが、"
                           f"レシピで削除しています。{found['rule']}"
                           f"{target} は {column} から作った列かもしれません。"
                           f"予測するときに {column} が分かるなら、モデルを"
                           "使わずにこの決まりで答えられます。分からないなら、"
                           "学習に使っても実際の予測には使えません。問題でも"
                           "予測の時点で分からない列にしてください。",
            })
            continue
        choices.append({
            "column": column, "options": ["use", "unknown"],
            "message": f"{column} は問題では予測の時点で分かる列ですが、"
                       "レシピで削除しているので、学習に使いません。レシピで"
                       "使いますか、問題で予測の時点で分からない列にしますか。",
        })

    return choices


def chain_gap(
    whole: dict[str, Any], part: Optional[str], problem: dict[str, Any],
    recipe: dict[str, Any]
) -> Optional[dict[str, str]]:
    """
    段に分けた問題で, 前の段が予測しない列を後ろの段で学習に使うときの
    注意を返す関数

    推論で段をつなぐと, 後ろの段には前の段の予測 (つなぎの列) と, 推論する
    ファイルの列がそのまま入る. つなぎでない列は, 予測する時点の値に
    ならない

    Parameters
    ----------
    whole: dict[str, Any]
        段に分けた元の問題の設定
    part: Optional[str]
        段の名前
    problem: dict[str, Any]
        段だけを持つ問題の設定
    recipe: dict[str, Any]
        編集中のレシピ

    Returns
    ----------
    found: Optional[dict[str, str]]
        level, id, message (つなぎのある段で, つなぎでない列を使うときだけ.
        他は None)
    """
    # つなぎのある段だけ
    if part is None or not ml_quest.is_chained(whole):
        return None
    parts = whole["ml"]["parts"]
    entry = next((item for item in parts if isinstance(item, dict)
                  and item.get("id") == part), None)
    links = entry.get("from") if entry is not None else None
    if not isinstance(links, list) or not links:
        return None
    linked = [link for link in links if isinstance(link, dict)]

    # 学習に使う元の列のうち, つなぎ, 目的変数, 時刻の列, 相手をまとめる
    # 列でないもの
    skipped = {str(link.get("column")) for link in linked} | {
        str(recipe.get("target")),
        str(ml_quest.active_value(problem, f"{PART}.group_column")),
        str(ml_quest.active_value(problem, f"{PART}.split_time_column")),
        str(ml_quest.active_value(problem, f"{PART}.time_column")),
    }
    dropped = dropped_columns(recipe)
    columns = ml_quest.active_value(problem, "information.columns") or []
    extra = [str(name) for name in columns
             if str(name) not in skipped and str(name) not in dropped]
    if not extra:
        return None
    names = "、".join(extra)
    before = "」「".join(dict.fromkeys(str(link.get("part"))
                                      for link in linked))
    given = "、".join(str(link.get("column")) for link in linked)
    found = {
        "level": "warning", "id": "information.known",
        "message": f"{names} は「{before}」の段が予測しない列です。推論で段を"
                   f"つなぐと、「{part}」の段には「{before}」の段の予測 "
                   f"({given}) が入りますが、{names} には推論するファイルの"
                   "値がそのまま入り、予測する時点の値にはなりません。段を"
                   f"つないで使うなら、{names} をレシピで削除してください。",
    }

    return found


def to_unknown(problem: dict[str, Any], column: str) -> dict[str, Any]:
    """
    問題で, 列を予測の時点で分からない列に移す関数

    Parameters
    ----------
    problem: dict[str, Any]
        段だけを持つ問題の設定
    column: str
        列

    Returns
    ----------
    updated: dict[str, Any]
        移した後の問題の設定
    """
    # 分かる列から外し, 分からない列に足す
    known = [name for name in ml_quest.active_value(
        problem, "information.known"
    ) or [] if name != column]
    unknown = list(ml_quest.active_value(problem, "information.unknown")
                   or [])
    updated: dict[str, Any] = ml_quest.answer(
        problem, "information.known", known or None
    )
    updated = ml_quest.answer(
        updated, "information.unknown",
        unknown + ([column] if column not in unknown else [])
    )

    return updated

