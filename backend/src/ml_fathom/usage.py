"""
学習に使う列の確認

目的変数を決める列 (rain が 1 以上なら umbrella が 1, plan が premium なら
churned が yes のように, 1 つの列の値で目的変数が決まる列) と, 問題の列の
使い方とレシピの食い違いを求める. 問題の設定とレシピの食い違いのうち,
ML-Quest の apply_recipe が返さないもの (分かる列をレシピで削除している,
前の段が予測しない列を後ろの段で使う) をここで足す
"""
from typing import Any, Optional

import ml_eda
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

# 文字列とカテゴリの列で調べる値の種類の上限 (行の数に対する割合. 1 つの
# 値に平均 5 行以上. 名前のような細かい列が偶然そろうのを外すため)
DECISIVE_VALUES = 0.2

# 決まりの文で, 値とクラスの組を並べて書く値の種類の上限
DECISIVE_LISTED = 4

# 値の種類がこれより多い列は, 同じ値の行ごとに決まると書く (顧客の ID の
# ような列は, 答えから作った列でなく, 同じ値の行が同じ答えを持つため)
DECISIVE_GROUPED = 20

# 値ごとに行を数えた中央値の上限. これ以下の列だけ, 同じ値の行ごとに決まる
# と書く (答えから作った理由コードのように, 種類が多くても 1 つの値に行の
# 多い列は, 答えから作った列とみなす)
DECISIVE_GROUP_ROWS = 20

# 欠損を 1 つの値として数えるときの値 (画面の文では「欠損」と書く)
MISSING = "\x00missing"

# 調べる行の上限 (大きな表は無作為に選んだ行で調べる)
DECISIVE_SAMPLE = 200_000

# 連番とみなす, 値の異なる割合と, 差がそろう割合の下限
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


def date_strings(values: pd.Series) -> bool:
    """
    日時として読める文字列の列かを返す関数

    日付を文字列のまま持つ列は, 日ごとに決まる目的変数で当たって見えるので,
    日時の列と同じく調べない. 設定 (time_column, kind) を渡さずに読み込むと
    日時の型になる列を, 読み込みと同じ決まり (ml_eda.readable_as_datetime)
    で見分ける. 時刻だけの列 (12:30 など) も, 読み込みと同じく日時とみなす.
    設定を渡さずに読んだ表では, そうした列は既に日時の型なので呼ばない
    (decisive_columns の dated)

    Parameters
    ----------
    values: pd.Series
        列 (文字列かカテゴリ)

    Returns
    ----------
    dates: bool
        設定を渡さずに読み込めば日時の型になる列なら True
    """
    # 大きな列は ML-EDA が標本で判定する
    dates = bool(ml_eda.readable_as_datetime(values))

    return dates


def labeled(values: pd.Series, labels: pd.Series) -> pd.DataFrame:
    """
    目的変数に値がある行で, 列の値と目的変数を並べた表を作る関数

    Parameters
    ----------
    values: pd.Series
        列 (欠損はそのまま残す)
    labels: pd.Series
        目的変数

    Returns
    ----------
    pair: pd.DataFrame
        x (列の値) と y (クラスの文字列) の表
    """
    # 目的変数の欠損は文字列にすると nan などになるので, 元の値で除く
    pair = pd.DataFrame({"x": values, "y": labels.astype(str)})
    pair = pair[labels.notna() & ~pair["y"].isin(["nan", "None", "<NA>"])]

    return pair


def enough(pair: pd.DataFrame) -> bool:
    """
    行とクラスの数が, 調べられる範囲かを返す関数

    Parameters
    ----------
    pair: pd.DataFrame
        labeled の結果 (の一部)

    Returns
    ----------
    checked: bool
        30 行以上で, クラスが 2 個から 20 個なら True (少ないと偶然そろう
        ため)
    """
    classes = pair["y"].nunique()
    checked = len(pair) >= DECISIVE_ROWS and (
        2 <= classes <= DECISIVE_CLASSES
    )

    return checked


def majority(pair: pd.DataFrame) -> tuple[pd.Series, int]:
    """
    値ごとに一番多いクラスと, それに一致しない行の数を求める関数

    Parameters
    ----------
    pair: pd.DataFrame
        labeled の結果 (欠損の無い行)

    Returns
    ----------
    found: tuple[pd.Series, int]
        値ごとのクラス (値の順) と, 一致しない行の数
    """
    counts = pair.groupby(["x", "y"]).size().unstack(fill_value=0)
    major = counts.idxmax(axis=1).astype(str)
    misses = int((counts.sum(axis=1) - counts.max(axis=1)).sum())

    return major, misses


def within_slack(pair: pd.DataFrame, misses: int) -> bool:
    """
    一致しない行が上限に収まるかを返す関数

    Parameters
    ----------
    pair: pd.DataFrame
        調べた行
    misses: int
        一致しない行の数

    Returns
    ----------
    within: bool
        全体の 0.2% 以下で, 最も少ないクラスの行数の 5% 以下なら True
    """
    smallest = int(pair["y"].value_counts().min())
    within = misses <= min(
        DECISIVE_SLACK * len(pair), DECISIVE_MINORITY * smallest
    )

    return within


def with_and_without(
    pair: pd.DataFrame, absent: pd.Series
) -> list[tuple[pd.DataFrame, int]]:
    """
    欠損を 1 つの値として数える表と, 欠損の行を除いた表を返す関数

    Parameters
    ----------
    pair: pd.DataFrame
        labeled の結果
    absent: pd.Series
        列が欠損の行の印

    Returns
    ----------
    tries: list[tuple[pd.DataFrame, int]]
        調べる表と, 除いた行の数の並び (先に欠損を含む表. 欠損が無ければ
        1 つだけ)
    """
    tries = [(pair, 0)]
    if bool(absent.any()):
        tries.append((pair[~absent], int(absent.sum())))

    return tries


def value_rule(
    values: pd.Series, labels: pd.Series
) -> Optional[dict[str, Any]]:
    """
    1 つの文字列かカテゴリの列の値ごとに, 分類の目的変数が決まるかを調べる
    関数

    値ごとに一番多いクラスを, その値のクラスとする. 全てのクラスがどれかの
    値のクラスになり, 一致しない行がわずかなら, 決まるとする. 値の種類が
    行の数の 1/5 より多い列は調べない. 欠損を 1 つの値として数えて調べ,
    決まらなければ欠損の行を除いて調べる (欠損の有無で答えが決まる列と,
    欠損の多い列の両方を拾うため)

    Parameters
    ----------
    values: pd.Series
        列 (文字列かカテゴリ)
    labels: pd.Series
        目的変数

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        rows (調べた行の数), misses (一致しない行の数), dropped (除いた
        欠損の行の数), groups (クラスごとの値の並び. label, values. 行の
        多いクラスの順. 欠損は MISSING), grouped (値の種類が多く, 1 つの値
        あたりの行が少なく, 同じ値の行ごとに決まるなら True). 決まらない場合と, 調べない場合は None
    """
    # 欠損は 1 つの値に
    text = values.astype(object).where(values.notna(), MISSING).astype(str)
    pair = labeled(text, labels)
    for part, dropped in with_and_without(pair, pair["x"] == MISSING):
        # 行とクラスの数, 値の種類
        if not enough(part) or (
            part["x"].nunique() > DECISIVE_VALUES * len(part)
        ):
            continue

        # 値ごとの多いクラスが, 全てのクラスに行き渡ること
        major, misses = majority(part)
        if not within_slack(part, misses) or (
            set(major) != set(part["y"].unique())
        ):
            continue

        # クラスごとの値 (行の多い値の順)
        rows = part["x"].value_counts()
        groups = [
            {"label": str(label), "values": sorted(
                (str(value) for value in major.index[major == label]),
                key=lambda value: -int(rows[value]),
            )}
            for label in part["y"].value_counts().index
        ]
        kinds = rows[rows.index != MISSING]
        grouped = len(kinds) > DECISIVE_GROUPED and (
            float(kinds.median()) <= DECISIVE_GROUP_ROWS
        )
        rule = {"rows": len(part), "misses": misses, "dropped": dropped,
                "groups": groups, "grouped": grouped}
        return rule

    return None


def range_rule(
    values: pd.Series, labels: pd.Series
) -> Optional[dict[str, Any]]:
    """
    1 つの数の列の値の範囲で, 分類の目的変数が決まるかを調べる関数

    列の値で並べ, その値の行で一番多いクラスを, その値のクラスとする. 隣り
    合う同じクラスの値をまとめた範囲が, クラスの数の 2 倍までに収まり,
    全てのクラスが現れ, 一致しない行がわずかなら, 決まるとする. 欠損の行は
    1 つのまとまりとして数えて調べ, 決まらなければ除いて調べる

    Parameters
    ----------
    values: pd.Series
        列 (数か真偽値)
    labels: pd.Series
        目的変数

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        rows (調べた行の数), misses (一致しない行の数), dropped (除いた
        欠損の行の数), runs (値の範囲の並び. low, high, label), missing
        (欠損の行のクラス. 欠損を数えないなら None). 決まらない場合と,
        行が少ない場合は None
    """
    pair = labeled(values.astype(float), labels)
    for part, dropped in with_and_without(pair, pair["x"].isna()):
        # 値のある行は値ごとに多いクラスを, 欠損の行はまとめて多いクラスを
        # 求める
        present = part[part["x"].notna()]
        if not enough(part) or present.empty:
            continue
        major, misses = majority(present)
        absent = part.loc[part["x"].isna(), "y"].value_counts()
        missing = None if absent.empty else str(absent.index[0])
        misses += int(absent.sum() - absent.max()) if missing else 0
        if not within_slack(part, misses):
            continue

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
        found = {run["label"] for run in runs} | (
            {missing} if missing else set()
        )
        if len(runs) > 2 * part["y"].nunique() or found != set(
            part["y"].unique()
        ):
            continue
        rule = {"rows": len(part), "misses": misses, "dropped": dropped,
                "runs": runs, "missing": missing}
        return rule

    return None


def decisive_rule(
    values: pd.Series, labels: pd.Series, dated: bool = False
) -> Optional[dict[str, Any]]:
    """
    1 つの列の値で, 分類の目的変数が決まるかを調べる関数

    数の列は range_rule で値の範囲ごとに, 文字列とカテゴリの列は
    value_rule で値ごとに調べる. 日時の列と, 日時として読める文字列の列は
    調べない (日ごとに決まる目的変数で当たって見えるため)

    Parameters
    ----------
    values: pd.Series
        列
    labels: pd.Series
        目的変数
    dated: bool = False
        読み込みが日時の列を既に日時の型にした表なら True (文字列の列を
        日時として読めるかを調べない)

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        range_rule か value_rule の結果. 決まらない場合, 日時の列の場合と,
        行が少ない場合は None
    """
    # 日時の列は調べない
    if pd.api.types.is_datetime64_any_dtype(values) or (
        pd.api.types.is_timedelta64_dtype(values)
    ):
        return None
    if pd.api.types.is_numeric_dtype(values) or (
        pd.api.types.is_bool_dtype(values)
    ):
        return range_rule(values, labels)
    if not dated and date_strings(values):
        return None
    rule = value_rule(values, labels)

    return rule


def is_sequence(values: pd.Series) -> bool:
    """
    行番号や ID のような, 整数の連番の列かを返す関数

    目的変数で並べた表では, 行番号の列も値の範囲で目的変数が決まって
    見えるので, 目的変数を決める列から外す. 値がほぼ全て異なり, 小さい
    順に並べた値の差がほぼ全て同じなら連番とする. 行の順は見ないので,
    表の並べ方で結果は変わらない. 値の種類が多い整数の列でも,
    差がそろわなければ連番としない. 同じ値の行が多い列 (年など) も
    連番としない. そのため, 欠けが 5% を超える ID, 間隔のそろわない
    整数 (時刻など), 年は, 目的変数の順に並んだ表では目的変数を決める
    列に出ることがある. 見逃すよりは出す方を選ぶ. 出た列を除くかどうかは,
    ユーザーが画面で判断できるため

    Parameters
    ----------
    values: pd.Series
        元の表の列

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

    # 値がほぼ全て異なり, 並べた値の差がほぼ全て一番多い差と同じ
    unique = numbers.drop_duplicates().sort_values()
    if len(unique) < SEQUENCE_UNIQUE * len(numbers):
        return False
    # 一番多い差が複数あれば mode は小さい順に返すので, 一番小さい差.
    # どれも半分以下の割合なので, どれを選んでも連番にはならない
    steps = unique.diff().dropna()
    sequence = bool(
        (steps == steps.mode().iloc[0]).mean() >= SEQUENCE_UNIQUE
    )

    return sequence


def rule_kind(rule: dict[str, Any]) -> str:
    """
    決まりの種類を返す関数

    Parameters
    ----------
    rule: dict[str, Any]
        decisive_rule の結果

    Returns
    ----------
    kind: str
        range (数の列の値の範囲), value (文字列とカテゴリの列の値ごと),
        group (値の種類が多く, 同じ値の行ごとに決まる) のどれか
    """
    if "runs" in rule:
        return "range"
    kind = "group" if rule.get("grouped") else "value"

    return kind


def value_text(column: str, target: str, rule: dict[str, Any]) -> str:
    """
    文字列とカテゴリの列の決まりを, 画面の文にする関数

    Parameters
    ----------
    column: str
        列
    target: str
        目的変数
    rule: dict[str, Any]
        value_rule の結果

    Returns
    ----------
    text: str
        決まりの文 (一致する行の数は含まない)
    """
    # 値の種類が多ければ同じ値の行ごと, 少なければ値とクラスを並べる
    pairs = [(value, group["label"]) for group in rule["groups"]
             for value in group["values"]]
    if rule.get("grouped"):
        return f"{column} が同じ行は、{target} も同じです。"
    if len(pairs) <= DECISIVE_LISTED:
        said = [
            ("欠損" if value == MISSING else f" {value} ", label)
            for value, label in pairs
        ]
        (when, label), *rest = said
        text = f"{column} が{when}なら {target} は {label}" + "".join(
            f"、{when.strip()} なら {label}" for when, label in rest
        ) + " です。"
        return text.replace("、欠損 なら", "、欠損なら")
    text = f"{column} の値ごとに、{target} の値が 1 つに決まります。"
    missing = next((label for value, label in pairs if value == MISSING),
                   None)
    if missing is not None:
        text += f"{column} が欠損なら {target} は {missing} です。"

    return text


def range_text(column: str, target: str, rule: dict[str, Any]) -> str:
    """
    数の列の決まりを, 画面の文にする関数

    Parameters
    ----------
    column: str
        列
    target: str
        目的変数
    rule: dict[str, Any]
        range_rule の結果

    Returns
    ----------
    text: str
        決まりの文 (一致する行の数は含まない)
    """
    # 範囲が 2 つなら境目の値で. 値があるかどうかで決まるなら, そう書く.
    # 他は範囲ごとと書く
    runs, missing = rule["runs"], rule.get("missing")
    absent = f"、欠損なら {missing}" if missing else ""
    if len(runs) == 2:
        low, high = runs
        text = (
            f"{column} が {number_text(high['low'])} 以上なら {target} は "
            f"{high['label']}、{number_text(low['high'])} 以下なら "
            f"{low['label']}{absent} です。"
        )
    elif len(runs) == 1 and missing:
        text = (
            f"{column} に値があれば {target} は {runs[0]['label']}"
            f"{absent} です。"
        )
    else:
        text = f"{column} の値の範囲ごとに、{target} の値が 1 つに決まります。"
        if missing:
            text += f"{column} が欠損なら {target} は {missing} です。"

    return text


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
        決まりと, 一致する行の数の文. 欠損の行を除いて調べたなら, 除いた
        ことが分かる数え方にする
    """
    # 決まり
    if rule_kind(rule) == "range":
        text = range_text(column, target, rule)
    else:
        text = value_text(column, target, rule)

    # 一致する行の数
    rows, misses = rule["rows"], rule["misses"]
    counted = (f"{column} が欠損の行を除いた {rows:,} 行"
               if rule.get("dropped") else f"{rows:,} 行")
    text += (
        f"{counted}の全てで一致します。" if misses == 0
        else f"{counted}のうち {rows - misses:,} 行で一致します。"
    )

    return text


def reason_text(
    column: str, target: str, rule: str, kind: str = "range"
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
    kind: str = "range"
        rule_kind の結果

    Returns
    ----------
    message: str
        決まり, 理由, することの文
    """
    # 値ごとと同じ値の行ごとに決まる列は削除するしかないので, 分かる場合に
    # 対応表で足りることと, 戻る先 (問題の設定) を示す
    # 同じ値の行ごとに決まる列は, 行が分かれないグループの分割も示す (列を
    # 削除しても, 同じ値の行ごとに同じ値の列が残れば漏れるため)
    if kind == "group":
        message = (
            f"{rule}同じ {column} の行が学習用と検証用に分かれると、答えが"
            "漏れます。検証では良く当たって見えても、表に無い "
            f"{column} の予測には使えません。「目的と分割」のグループの列を"
            f" {column} にすると、同じ {column} の行が分かれなくなります。"
            f"そのうえで、学習に使う列から {column} を削除してください。"
            f"予測する {column} が全て表にあるなら機械学習は要らず、"
            f"{column} と {target} の対応表で答えが出ます。その場合は問題の"
            "設定に戻り、機械学習を使うかを見直してください。"
        )
    elif kind == "value":
        message = (
            f"{rule}{target} は {column} から作った列かもしれません。予測"
            f"するときに {column} の値がまだ分からないなら、学習に使う列"
            f"から {column} を削除してください。学習に使うと、検証では良く"
            "当たって見えても実際には使えません。分かるなら機械学習は要らず"
            f"、{column} と {target} の対応表で答えが出ます。その場合は問題"
            "の設定に戻り、機械学習を使うかを見直してください。"
        )
    else:
        message = (
            f"{rule}{target} は {column} から作った列かもしれません。予測"
            f"するときに {column} の値がまだ分からないなら、学習に使うと"
            "検証では良く当たって見えても、実際の予測には使えません。分かる"
            "なら、モデルを使わなくても、この条件で答えが出ます。どちらの"
            f"場合も、学習に使う列から {column} を削除してください。"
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
                      "message": message, "kind": "made"})

    return found


def touches_target(step: dict[str, Any], target: str) -> bool:
    """
    手順が目的変数の値を変えうるかを返す関数

    ML-EDA の手順のうち, 列の並び (columns) を持ち, 行でなく値を変える
    手順で, columns に目的変数を名前で書いたものが当たる (cast, impute
    など). columns が auto か省略なら, ML-EDA は目的変数を選ばないので
    当たらない. 行を落とす手順, 過去の値の手順 (lag. 目的変数は読むだけ),
    条件の手順, 先へずらす手順は当たらない

    Parameters
    ----------
    step: dict[str, Any]
        レシピの手順
    target: str
        目的変数

    Returns
    ----------
    touched: bool
        目的変数の値を変えうるなら True
    """
    # 値を変え, 列の並びを持つ手順だけ
    op = step.get("op")
    known = ml_eda.STEPS.get(str(op))
    if known is None or known.changes_rows or op in ("lag", "condition") or (
        "columns" not in known.params
    ):
        return False

    # 名前で書いた列の並び (auto と省略は目的変数を除く)
    columns = step.get("columns")
    if columns in (None, "auto"):
        return False
    names = [columns] if isinstance(columns, str) else list(columns)
    touched = target in names

    return touched


def rewritten_target(
    frame: pd.DataFrame, target: str, steps: list[dict[str, Any]]
) -> pd.Series:
    """
    条件の手順 (condition) で書き換えた後の目的変数を返す関数

    目的変数の列だけに, 目的変数を書き換える条件の手順 (name が無いか
    目的変数) を順にかける. 表を読み直さず, 他の手順はかけない. 書き換える
    手順より前に目的変数の値を変えうる手順 (touches_target) があれば,
    書き換えない

    Parameters
    ----------
    frame: pd.DataFrame
        元の表 (target の列を持つ)
    target: str
        目的変数
    steps: list[dict[str, Any]]
        レシピの手順

    Returns
    ----------
    labels: pd.Series
        書き換えた後の目的変数. 書き換える手順が無いとき, その前に目的変数の
        値を変えうる手順があるとき, 手順をかけられないときは元の表の
        目的変数
    """
    # 目的変数を書き換える条件の手順 (name が無いか目的変数) の位置
    places = [
        index for index, step in enumerate(steps)
        if step.get("op") == "condition" and step.get("column") == target
        and step.get("name") in (None, "", target)
    ]
    labels: pd.Series = frame[target]
    if not places:
        return labels

    # 書き換える前に目的変数の値が変わると, 元の列にかけた結果は前処理と
    # 合わない. そのときは元の目的変数のまま
    if any(touches_target(step, target) for step in steps[:places[-1]]):
        return labels

    # 目的変数の列だけの表にかける. かけられないときは元の目的変数のまま
    # 返す. 前処理のエラーはデータの画面の前処理の欄に出る
    part = frame[[target]]
    condition = ml_eda.STEPS["condition"]
    try:
        for index in places:
            params = {key: value for key, value in steps[index].items()
                      if key not in ("op", "state")}
            part = condition.apply(part, params, {})
    except (ValueError, TypeError, KeyError):
        return labels
    labels = part[target]

    return labels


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
    frame: pd.DataFrame, recipe: dict[str, Any], task: Optional[str] = None,
    dated: bool = False
) -> list[dict[str, str]]:
    """
    元の表で, 分類の目的変数を決める列を求める関数

    タスクが分類で, 目的変数を先へずらさないレシピだけを調べる (先へ
    ずらすと, 同じ行の値は答えにならないため). レシピのタスクを決めて
    いない (空か none) なら task を使い, それも無ければ調べない. 行番号や
    ID のような整数の連番の列は除く. 目的変数を条件の手順で別の列から
    作るなら, その列を返す. 目的変数を条件の手順で書き換えるなら,
    書き換えた後の目的変数で調べる

    Parameters
    ----------
    frame: pd.DataFrame
        元の表
    recipe: dict[str, Any]
        レシピ (target, task, steps を見る)
    task: Optional[str] = None
        レシピのタスクが空のときに使うタスク (問題の設定のタスク)
    dated: bool = False
        読み込みが日時の列を既に日時の型にした表なら True (decisive_rule
        の dated)

    Returns
    ----------
    found: list[dict[str, str]]
        column (列), rule (決まりの文), guess (目的変数をその列から作った
        と推す文. 手順で作ったと分かるときと, 同じ値の行ごとに決まるときは
        空), message (学習に使うとまずい理由と, すること), kind (決まりの
        種類. rule_kind の結果か, 手順で作ったなら made) の並び (表の列の
        順)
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

    # 目的変数を書き換える条件の手順があれば, 書き換えた後の目的変数で
    labels = rewritten_target(frame, target, steps)

    # 連番の列は, 選ぶ前の全ての行で除く. 大きな表は無作為に選んだ行で
    names = [name for name in frame.columns
             if str(name) != target and not is_sequence(frame[name])]
    if len(frame) > DECISIVE_SAMPLE:
        # 行の名前が重なる表でも, 表と目的変数で同じ行を選ぶため位置で
        picked = pd.Series(range(len(frame))).sample(
            n=DECISIVE_SAMPLE, random_state=0
        ).to_numpy()
        frame = frame.iloc[picked]
        labels = labels.iloc[picked]

    # 列ごとに
    found = []
    for name in names:
        column = str(name)
        rule = decisive_rule(frame[name], labels, dated)
        if rule is None:
            continue
        text = rule_text(column, target, rule)
        kind = rule_kind(rule)
        found.append({
            "column": column, "rule": text,
            "guess": "" if kind == "group"
            else f"{target} は {column} から作った列かもしれません。",
            "message": reason_text(column, target, text, kind),
            "kind": kind,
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

