"""
学習に使う列の確認

目的変数を決める列 (rain が 1 以上なら umbrella が 1, plan が premium なら
churned が yes のように, 1 つの列の値で目的変数が決まる列) と, 問題の列の使い方とレシピの食い違いを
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

# 文字列とカテゴリの列で, 値の種類の行の数に対する割合の上限 (1 つの値に
# 平均 5 行以上. 名前のような細かい列が偶然そろうのを外すため)
DECISIVE_VALUES = 0.2

# 決まりの文で, 値とクラスの組を並べて書く値の種類の上限
DECISIVE_LISTED = 4

# 調べる行の上限 (大きな表は無作為に選んだ行で調べる)
DECISIVE_SAMPLE = 200_000

# 連番とみなす, 値の異なる割合と 1 刻みの割合の下限
SEQUENCE_UNIQUE = 0.95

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
        小数点以下 10 桁までの数 (指数の形にせず, 整数は小数点を付けない)
    """
    # 1000000 を 1e+06 にせず, 1.0 を 1 に
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"

    return text


def labeled_pairs(
    values: pd.Series, labels: pd.Series, numeric: bool
) -> Optional[pd.DataFrame]:
    """
    列と目的変数の両方に値がある行を, 調べられるときだけ返す関数

    Parameters
    ----------
    values: pd.Series
        列
    labels: pd.Series
        目的変数
    numeric: bool
        列の値を数にするなら True, 文字列にするなら False

    Returns
    ----------
    pair: Optional[pd.DataFrame]
        x (列の値) と y (クラスの文字列) の表. 行が少ない場合と, クラスの
        数が範囲の外の場合は None
    """
    # 両方に値がある行
    pair = pd.DataFrame({
        "x": values.astype(float) if numeric else values,
        "y": labels.astype(str),
    }).dropna()
    pair = pair[~pair["y"].isin(["nan", "None", "<NA>"])]
    if not numeric:
        pair["x"] = pair["x"].astype(str)
    classes = pair["y"].nunique()
    if len(pair) < DECISIVE_ROWS or not 2 <= classes <= DECISIVE_CLASSES:
        return None

    return pair


def majority_misses(pair: pd.DataFrame) -> tuple[pd.Series, Optional[int]]:
    """
    値ごとに一番多いクラスと, それに一致しない行の数を求める関数

    Parameters
    ----------
    pair: pd.DataFrame
        labeled_pairs の結果

    Returns
    ----------
    found: tuple[pd.Series, Optional[int]]
        値ごとのクラス (値の順) と, 一致しない行の数. 一致しない行が
        上限 (全体の 0.2% と, 最も少ないクラスの行数の 5% の小さい方) を
        超えるなら, 行の数は None
    """
    # 値ごとの多いクラスと, それに一致しない行
    counts = pair.groupby(["x", "y"]).size().unstack(fill_value=0)
    major = counts.idxmax(axis=1).astype(str)
    misses = int((counts.sum(axis=1) - counts.max(axis=1)).sum())
    smallest = int(pair["y"].value_counts().min())
    limit = min(DECISIVE_SLACK * len(pair), DECISIVE_MINORITY * smallest)

    return major, (misses if misses <= limit else None)


def value_rule(
    values: pd.Series, labels: pd.Series
) -> Optional[dict[str, Any]]:
    """
    1 つの文字列かカテゴリの列の値ごとに, 分類の目的変数が決まるかを調べる
    関数

    値ごとに一番多いクラスを, その値のクラスとする. 全てのクラスがどれかの
    値のクラスになり, 一致しない行がわずかなら, 決まるとする. 値の種類が
    行の数の 1/5 より多い列は調べない

    Parameters
    ----------
    values: pd.Series
        列 (文字列かカテゴリ)
    labels: pd.Series
        目的変数

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        rows (調べた行の数), misses (一致しない行の数), groups (クラスごと
        の値の並び. label, values. 行の多いクラスの順). 決まらない場合と,
        調べない場合は None
    """
    # 行とクラスの数, 値の種類
    pair = labeled_pairs(values, labels, numeric=False)
    if pair is None or pair["x"].nunique() > DECISIVE_VALUES * len(pair):
        return None

    # 値ごとの多いクラスが, 全てのクラスに行き渡ること
    major, misses = majority_misses(pair)
    if misses is None or set(major) != set(pair["y"].unique()):
        return None

    # クラスごとの値 (行の多い値の順)
    rows = pair["x"].value_counts()
    groups = [
        {"label": str(label), "values": sorted(
            (str(value) for value in major.index[major == label]),
            key=lambda value: -int(rows[value]),
        )}
        for label in pair["y"].value_counts().index
    ]
    rule = {"rows": len(pair), "misses": misses, "groups": groups}

    return rule


def decisive_rule(
    values: pd.Series, labels: pd.Series
) -> Optional[dict[str, Any]]:
    """
    1 つの列の値で, 分類の目的変数が決まるかを調べる関数

    数の列は値の範囲で調べる. 列の値で並べ, その値の行で一番多いクラスを,
    その値のクラスとする. 隣り合う同じクラスの値をまとめた範囲が, クラスの
    数の 2 倍までに収まり, 全てのクラスが現れ, 一致しない行がわずかなら,
    決まるとする. 文字列とカテゴリの列は value_rule で値ごとに調べる. 日時の
    列は調べない

    Parameters
    ----------
    values: pd.Series
        列
    labels: pd.Series
        目的変数

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        rows (調べた行の数), misses (一致しない行の数) と, 数の列では
        runs (値の範囲の並び. low, high, label), 文字列とカテゴリの列では
        groups (value_rule の結果). 決まらない場合, 日時の列の場合と,
        行が少ない場合は None
    """
    # 文字列とカテゴリの列は値ごとに. 日時の列は調べない
    if pd.api.types.is_datetime64_any_dtype(values) or (
        pd.api.types.is_timedelta64_dtype(values)
    ):
        return None
    if not (pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)):
        return value_rule(values, labels)

    # 数か真偽値の列で, 両方に値がある行
    pair = labeled_pairs(values, labels, numeric=True)
    if pair is None:
        return None
    rows = len(pair)
    classes = pair["y"].nunique()

    # 値ごとの多いクラスと, それに一致しない行
    major, misses = majority_misses(pair)
    if misses is None:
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


def is_sequence(values: pd.Series, classes: int) -> bool:
    """
    行番号や年のような, 整数の連番の列かを返す関数

    目的変数で並べた表では, 行番号や年の列も値の範囲で目的変数が決まって
    見えるので, 目的変数を決める列から外す. 次のどちらかなら連番とする.
    整数の値が表の行の順に増えるか減るだけで, 値の種類がクラスの数より
    多い (目的変数と同じ 2 値の列は外さない). または, 値がほぼ全て異なり,
    並べると 1 ずつ増える

    Parameters
    ----------
    values: pd.Series
        元の表の行の順の列
    classes: int
        目的変数のクラスの数

    Returns
    ----------
    sequence: bool
        整数の連番なら True
    """
    # 欠損を除いた数の列で, 全て整数の値
    if not pd.api.types.is_numeric_dtype(values) or (
        pd.api.types.is_bool_dtype(values)
    ):
        return False
    numbers = values.dropna().astype(float)
    if len(numbers) < 2 or not bool((numbers % 1 == 0).all()):
        return False

    # 行の順に単調で値の種類がクラスより多いか, ほぼ全て異なる 1 刻み
    unique = numbers.drop_duplicates().sort_values()
    if len(unique) > classes and (
        numbers.is_monotonic_increasing or numbers.is_monotonic_decreasing
    ):
        return True
    steps = unique.diff().dropna()
    sequence = len(unique) >= SEQUENCE_UNIQUE * len(numbers) and bool(
        (steps == 1).mean() >= SEQUENCE_UNIQUE
    )

    return sequence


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
    # 文字列とカテゴリの列は値ごと. 数の列は範囲が 2 つなら境目の値で,
    # それより多ければ範囲ごとと書く
    runs = rule.get("runs") or []
    groups = rule.get("groups")
    if groups is not None:
        pairs = [(value, group["label"]) for group in groups
                 for value in group["values"]]
        if len(pairs) <= DECISIVE_LISTED:
            (value, label), *rest = pairs
            text = f"{column} が {value} なら {target} は {label}" + "".join(
                f"、{value} なら {label}" for value, label in rest
            ) + " です。"
        else:
            text = f"{column} の値ごとに、{target} の値が 1 つに決まります。"
    elif len(runs) == 2:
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


def reason_text(
    column: str, target: str, rule: str, by_value: bool = False
) -> str:
    """
    目的変数を決める列を学習に使うとまずい理由の, 画面の文を作る関数

    Parameters
    ----------
    column: str
        列
    target: str
        目的変数
    rule: str
        決まりの文
    by_value: bool = False
        文字列とカテゴリの列で, 値ごとに決まるなら True

    Returns
    ----------
    message: str
        決まり, 理由, することの文
    """
    # 値ごとに決まる列は, 分かる場合に対応表で足りることと, 問題の設定を
    # 見直すことを案内する (削除するしかないので, 戻る先を示す)
    message = (
        f"{rule}{target} は {column} から作った列かもしれません。予測する"
        f"ときに {column} の値がまだ分からないなら、学習に使うと検証では"
        "良く当たって見えても、実際の予測には使えません。"
    )
    if by_value:
        message += (
            f"学習に使う列から {column} を削除してください。予測するときに "
            f"{column} の値が分かるなら、機械学習は要らず、{column} と "
            f"{target} の対応表で答えが出ます。問題の設定で、機械学習を"
            "使うかを見直してください。"
        )
    else:
        message += (
            "分かるなら、モデルを使わなくても、この条件で答えが出ます。"
            f"どちらの場合も、学習に使う列から {column} を削除してください。"
        )

    return message


def made_from(
    frame: pd.DataFrame, target: str, steps: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """
    レシピの条件の手順 (condition) で目的変数を作る元の列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        元の表
    target: str
        目的変数
    steps: list[dict[str, Any]]
        レシピの手順

    Returns
    ----------
    found: list[dict[str, str]]
        decisive_columns と同じ形 (元の表にある元の列だけ)
    """
    # 目的変数を名前にして, 別の列から作る手順
    found = []
    for step in steps:
        column = step.get("column")
        if step.get("op") != "condition" or step.get("name") != target or (
            not isinstance(column, str) or column == target
            or column not in frame.columns
        ):
            continue
        rule = f"{target} は、レシピの手順で {column} から作っています。"
        message = (
            f"{rule}予測するときに {column} の値がまだ分からないなら、学習に"
            "使うと検証では良く当たって見えても、実際の予測には使えません。"
            "分かるなら、モデルを使わなくても、この手順で答えが出ます。"
            f"どちらの場合も、学習に使う列から {column} を削除してください。"
        )
        found.append({"column": column, "rule": rule, "guess": "",
                      "message": message})

    return found


def effective_task(
    recipe: dict[str, Any], task: Optional[str]
) -> Optional[str]:
    """
    目的変数を決める列を調べるときのタスクを返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ
    task: Optional[str]
        レシピのタスクを決めていないときに使うタスク (問題の設定のタスク)

    Returns
    ----------
    chosen: Optional[str]
        レシピのタスク. 決めていない (空か none) なら task
    """
    # ML-EDA は決めていないタスクを none にする
    written = recipe.get("task")
    chosen = task if written in (None, "", "none") else str(written)

    return chosen


def decisive_columns(
    frame: pd.DataFrame, recipe: dict[str, Any], task: Optional[str] = None
) -> list[dict[str, str]]:
    """
    元の表で, 分類の目的変数を決める列を求める関数

    タスクが分類で, 目的変数を先へずらさないレシピだけを調べる (先へ
    ずらすと, 同じ行の値は答えにならないため). レシピのタスクを決めて
    いない (空か none) なら task を使い, それも無ければ調べない. 行番号や年のような整数の連番の
    列は除く. 目的変数を条件の手順で別の列から作るなら, その列を返す

    Parameters
    ----------
    frame: pd.DataFrame
        元の表
    recipe: dict[str, Any]
        レシピ (target, task, steps を見る)
    task: Optional[str] = None
        レシピのタスクが空のときに使うタスク (問題の設定のタスク)

    Returns
    ----------
    found: list[dict[str, str]]
        column (列), rule (決まりの文), guess (目的変数をその列から作った
        と推す文. 手順で作ったと分かるときは空), message (学習に使うと
        まずい理由と, すること) の並び (表の列の順)
    """
    # 分類で, 先へずらさないこと. 目的変数を手順で作るなら元の列
    target = recipe.get("target")
    steps = recipe.get("steps") or []
    if effective_task(recipe, task) != "classification" or not isinstance(
        target, str
    ) or any(step.get("op") == "lead" for step in steps):
        return []
    made = made_from(frame, target, steps)
    if made or target not in frame.columns:
        return made

    # 連番の列は, 並べ替える前の行の順で除く. 大きな表は無作為に選んだ行で
    classes = int(frame[target].nunique())
    names = [name for name in frame.columns
             if str(name) != target and not is_sequence(frame[name], classes)]
    if len(frame) > DECISIVE_SAMPLE:
        frame = frame.sample(n=DECISIVE_SAMPLE, random_state=0)
    labels = frame[target]

    # 列ごとに
    found = []
    for name in names:
        column = str(name)
        rule = decisive_rule(frame[name], labels)
        if rule is None:
            continue
        text = rule_text(column, target, rule)
        found.append({
            "column": column, "rule": text,
            "guess": f"{target} は {column} から作った列かもしれません。",
            "message": reason_text(
                column, target, text, by_value="groups" in rule
            ),
        })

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
                           f"{found['guess']}予測するときに {column} の値が分からないなら、"
                           "学習に使っても実際の予測には使えません。分かる"
                           "なら、モデルを使わなくても、この条件で答えが"
                           "出ます。どちらの場合も、問題で予測の時点で"
                           "分からない列にしてください。",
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
    found = {
        "level": "warning", "id": "information.known",
        "message": f"{names} は「{before}」が予測しない列です。推論で段を"
                   f"つなぐと、「{part}」の段に入る {names} は、推論する"
                   "ファイルの値そのままになります。学習で使った "
                   f"{names} とは意味が違うので、段をつないで使うなら、"
                   f"レシピで {names} を削除してください。",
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

