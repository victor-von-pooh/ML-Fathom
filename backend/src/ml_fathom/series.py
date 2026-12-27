import copy
from itertools import combinations
from typing import Any, NamedTuple, Optional

import ml_eda
import numpy as np
import pandas as pd

# 前後の行の値を読む手順 (過去の値の列と, 正解を先へずらす手順)
SERIES_STEPS = ("lag", "lead")

# 系列と時刻が同じなのに値の違う行が, この割合以上あれば止める (二重に記録
# した行が少し混ざるだけの表は止めない)
OVERLAP_SHARE = 0.05

# 候補の列は, 時刻と系列の組のこの割合以上が埋まっているものだけ (行の番号や
# 注文ごとの顧客のように, たまにしか現れない値は系列とみなさない)
FILLED_SHARE = 0.5

# 候補を探すときに見る時刻の数, 組み合わせを試す列の数, 一緒に分ける列の数,
# 出す候補の数の上限
CHECKED_TIMES = 200
CHECKED_COLUMNS = 8
MAX_TOGETHER = 3
MAX_CHOICES = 3


class Overlap(NamedTuple):
    """
    系列と時刻が同じなのに, 値の違う行がある手順

    Attributes
    ----------
    time: str
        時刻の列
    timed: bool
        時刻でずらす手順か (行でずらす手順なら偽)
    by: list[str]
        手順に書いた系列を分ける列
    names: list[str]
        ずらす列
    wrong: int
        値の違う行の数
    total: int
        時刻の分かる行の数
    splits: list[list[str]]
        足すと重ならなくなる列 (2 つ以上なら一緒に使う) の候補
    """

    time: str
    timed: bool
    by: list[str]
    names: list[str]
    wrong: int
    total: int
    splits: list[list[str]]


def as_names(value: Any) -> list[str]:
    """
    手順の引数の列を, 名前の並びにする関数

    Parameters
    ----------
    value: Any
        列の名前か, 名前の並び

    Returns
    ----------
    names: list[str]
        名前の並び (書いていなければ空)
    """
    values = [value] if isinstance(value, str) else (value or [])
    names = [str(name) for name in values]

    return names


def shifted_names(spec: dict[str, Any], recipe: dict[str, Any]) -> list[str]:
    """
    手順がずらす列を返す関数

    Parameters
    ----------
    spec: dict[str, Any]
        手順
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    names: list[str]
        ずらす列 (正解を先へずらす手順と, 列を書かない過去の値の手順では
        正解の列. 列を書かない手順は正解の列も選ぶため)
    """
    columns = spec.get("columns")
    if spec["op"] == "lag" and columns not in (None, "auto"):
        return as_names(columns)
    names = as_names(recipe.get("targets") or recipe.get("target"))

    return names


def frame_before(
    data: ml_eda.Data, recipe: dict[str, Any], place: int
) -> pd.DataFrame:
    """
    手順をかける直前の表を, それより前に削除した列を残して返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    recipe: dict[str, Any]
        ml_eda.load_recipe が返したレシピ
    place: int
        手順の位置

    Returns
    ----------
    frame: pd.DataFrame
        直前の表 (分割した表をつないだもの. 行の番号は 0 から)

    Raises
    ----------
    ValueError
        前の手順か分割が失敗した場合
    """
    # 系列を分ける列は, 学習に使わない列として先に削除されていることが多い.
    # 欠損のある列は, 残すと欠損のある行の削除で消える行が変わるので削除する
    steps = []
    for step in copy.deepcopy(recipe["steps"][:place]):
        if step["op"] == "drop_columns":
            step["columns"] = [
                name for name in as_names(step.get("columns"))
                if name in data.frame and data.frame[name].isna().any()
            ]
            if not step["columns"]:
                continue
        steps.append(step)
    prepared = ml_eda.prepare(
        data, {**recipe, "steps": steps}, read_items=False
    )
    frame: pd.DataFrame = pd.concat(
        list(prepared.frames.values()), ignore_index=True
    )

    return frame


def count_overlaps(
    frame: pd.DataFrame, by: list[str], times: pd.Series, names: list[str]
) -> int:
    """
    系列と時刻が同じなのに, 値の違う行を数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    by: list[str]
        系列を分ける列
    times: pd.Series
        行ごとの時刻 (行は frame と同じ)
    names: list[str]
        値を比べる列

    Returns
    ----------
    count: int
        行の数 (同じ値だけが並ぶ所は, どの行を使っても同じなので数えない.
        欠損も比べない)
    """
    keys = pd.DataFrame({
        "time": times,
        **{f"by{at}": frame[name] for at, name in enumerate(by)}
    })
    group = keys.groupby(list(keys.columns), dropna=False).ngroup()
    wrong = np.zeros(len(frame), dtype=bool)
    for name in names:
        codes = pd.Series(
            pd.factorize(frame[name])[0], index=frame.index
        ).astype(float)
        spread = codes.where(codes >= 0).groupby(group)
        wrong |= (
            spread.transform("max") > spread.transform("min")
        ).to_numpy()
    count = int((wrong & times.notna().to_numpy()).sum())

    return count


def splits_rows(
    frame: pd.DataFrame, by: list[str], times: pd.Series, names: list[str],
    added: list[str]
) -> bool:
    """
    列を足して系列を分けると, 同じ時刻の行が重ならなくなるかを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    by: list[str]
        手順に書いた系列を分ける列
    times: pd.Series
        行ごとの時刻
    names: list[str]
        値を比べる列
    added: list[str]
        足す列

    Returns
    ----------
    splits: bool
        重なりが OVERLAP_SHARE より少なく, 時刻と系列の組の FILLED_SHARE
        以上が埋まっていれば True
    """
    # 組の埋まり方 (軽いので先)
    known = times.notna()
    keys = frame.loc[known, [*by, *added]].astype(str)
    series = len(keys.drop_duplicates())
    pairs = len(keys.assign(__time__=times[known]).drop_duplicates())
    if series < 2 or pairs < FILLED_SHARE * series * times.nunique():
        return False
    count = count_overlaps(frame, [*by, *added], times, names)
    splits = count < OVERLAP_SHARE * int(known.sum())

    return splits


def find_splits(
    frame: pd.DataFrame, by: list[str], times: pd.Series, names: list[str],
    taken: set[str]
) -> list[list[str]]:
    """
    足すと同じ時刻の行が重ならなくなる列の候補を探す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    by: list[str]
        手順に書いた系列を分ける列
    times: pd.Series
        行ごとの時刻
    names: list[str]
        値を比べる列
    taken: set[str]
        候補にしない列 (時刻と正解の列)

    Returns
    ----------
    splits: list[list[str]]
        候補 (1 つの列で分けられればその列. 無ければ, 店と品のような
        組み合わせ. どちらも無ければ空)
    """
    # 時刻が多い表は, 全体から同じ間隔で選んだ時刻の行だけで
    unique = np.sort(times.dropna().unique())
    if len(unique) > CHECKED_TIMES:
        at = np.linspace(0, len(unique) - 1, CHECKED_TIMES).astype(int)
        chosen = times.isin(unique[at])
        frame, times = frame[chosen], times[chosen]

    # 小数, 日時, 真偽値の列は系列の名前ではない
    pool = []
    for column in frame.columns:
        values = frame[column]
        if column in (*by, *names) or column in taken or (
            pd.api.types.is_float_dtype(values)
            or pd.api.types.is_datetime64_any_dtype(values)
            or pd.api.types.is_bool_dtype(values)
        ):
            continue
        pool.append(str(column))

    # 文字の列だけを先に試す (その日の順位のような整数の列でも, 同じ時刻の行を
    # 分けられてしまうため). 分けられなければ, 店の番号のような整数の列も
    words = [name for name in pool
             if not pd.api.types.is_numeric_dtype(frame[name])]
    for tried in (words, [*words, *(n for n in pool if n not in words)]):
        for size in range(1, MAX_TOGETHER + 1):
            group = tried if size == 1 else tried[:CHECKED_COLUMNS]
            splits = [
                list(added) for added in combinations(group, size)
                if splits_rows(frame, by, times, names, list(added))
            ]
            if splits:
                return splits[:MAX_CHOICES]

    return []


def find_overlap(
    data: ml_eda.Data, recipe: dict[str, Any]
) -> Optional[Overlap]:
    """
    別の系列の値を読んでしまう手順を探す関数

    ML-EDA は, 系列と時刻が同じ行が 2 つ以上あると後の行の値を使う. 店ごとの
    日ごとの売上で系列を分けないと, どの店の行にも最後の店の値が入る

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    overlap: Optional[Overlap]
        最初に見つけた手順. 無ければ None. 行でずらす手順は, 日付と時刻を
        別の列に持つ表のように正しいこともあるので, 分けられる列が見つかる
        ときだけ

    Raises
    ----------
    ValueError, KeyError, TypeError, AttributeError
        レシピの形のエラーと, 前の手順か分割が失敗した場合
    """
    loaded = ml_eda.load_recipe(recipe)
    steps = loaded["steps"]
    places = [at for at, step in enumerate(steps)
              if step["op"] in SERIES_STEPS]
    if data.kind not in ("table", "timeseries") or not places:
        return None
    targets = as_names(loaded.get("targets") or loaded.get("target"))
    for place in places:
        spec = steps[place]
        time = spec.get("time") or data.roles.get("time") or (
            loaded["split"].get("time")
        )
        if not time:
            continue
        frame = frame_before(data, loaded, place)
        times = pd.to_datetime(frame[time], errors="coerce", format="mixed")
        by, names = as_names(spec.get("by")), shifted_names(spec, loaded)
        count = count_overlaps(frame, by, times, names)
        total = int(times.notna().sum())
        if count < max(OVERLAP_SHARE * total, 1):
            continue
        splits = find_splits(
            frame, by, times, names, {str(time), *targets}
        )
        if spec.get("time") or splits:
            return Overlap(
                str(time), bool(spec.get("time")), by, names, count, total,
                splits
            )

    return None


def split_series(recipe: dict[str, Any], by: list[str]) -> dict[str, Any]:
    """
    過去の値と正解の手順を, 系列ごとにずらすように直す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ (変えない)
    by: list[str]
        系列を分ける列

    Returns
    ----------
    split: dict[str, Any]
        直したレシピ. 系列を分ける列を先に削除していれば, ずらした後に
        削除する (学習に使わない列のままにするため)
    """
    split = copy.deepcopy(recipe)
    steps = split.get("steps") or []
    last = max(at for at, step in enumerate(steps)
               if step.get("op") in SERIES_STEPS)
    made: list[dict[str, Any]] = []
    later: list[str] = []
    for at, step in enumerate(steps):
        if step.get("op") in SERIES_STEPS:
            step["by"] = list(by)
        elif at < last and step.get("op") == "drop_columns":
            names = as_names(step.get("columns"))
            later += [name for name in names if name in by]
            step["columns"] = [name for name in names if name not in by]
            if not step["columns"]:
                continue
        made.append(step)
        if at == last and later:
            made.append({"op": "drop_columns", "columns": later})
    split["steps"] = made

    return split


def series_text(overlap: Overlap, answered: list[str]) -> str:
    """
    系列を分けないと起きることと, 次にすることの文を作る関数

    Parameters
    ----------
    overlap: Overlap
        find_overlap の結果
    answered: list[str]
        問題で答えた系列を分ける列

    Returns
    ----------
    text: str
        文
    """
    # 重なる行と, 起きること (行でずらす手順は, 日付と時刻を別の列に持つ表の
    # ように, 分けなくても正しいことがある)
    keys = " と ".join([overlap.time, *overlap.by])
    names = "、".join(overlap.names)
    text = (
        f"{keys} が同じで {names} の値が違う行が、{overlap.total:,} 行のうち "
        f"{overlap.wrong:,} 行あります。"
    )
    if overlap.timed or answered:
        text += (
            "このまま書き出すと、過去の値や正解に、別の系列 (店ごとの表なら"
            "別の店) の値が入ります。"
        )
    else:
        text += (
            "過去の値と正解は行の並びの順にずらすので、店ごとの表のように複数の"
            "系列が並んでいると、別の系列の値が入ります。1 日の中の時刻の順に"
            "並んだ表のように、1 つの系列だけなら、このままで構いません。"
        )

    # 分ける列
    if answered:
        text += (
            f"問題では {' と '.join(answered)} で分けると答えていますが、手順に"
            "入っていません。"
        )
    elif overlap.splits:
        by = " と ".join([*overlap.by, *overlap.splits[0]])
        text += f"{by} で分けると重ならなくなります。"
    else:
        text += (
            f"「{ml_eda.STEP_NAMES['lag']}」と「{ml_eda.STEP_NAMES['lead']}」"
            "の手順の「系列を分ける列」に列を書くか、"
            f"「{ml_eda.STEP_NAMES['aggregate_rows']}」の手順で {keys} ごとに "
            "1 行にまとめてください。"
        )

    return text


def series_question(
    data: ml_eda.Data, recipe: dict[str, Any], answered: list[str]
) -> Optional[dict[str, Any]]:
    """
    別の系列の値を読んでしまうレシピで, どの列で系列を分けるかを聞く問いを
    作る関数

    ML-EDA の手順が同じ条件で断るようになったら, 見分け方 (find_overlap) は
    ML-EDA のものに替えられる

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    recipe: dict[str, Any]
        レシピ
    answered: list[str]
        問題で答えた系列を分ける列 (問題から始めていないか, 答えていなければ
        空)

    Returns
    ----------
    question: Optional[dict[str, Any]]
        time (時刻の列), refused (書き出しを止めるか), message (文), choices
        (by は分ける列, recipe は直したレシピ. 勧める順). 聞くことが無いか,
        レシピの別の誤りで調べられなければ None
    """
    errors = (ValueError, KeyError, TypeError, AttributeError)
    try:
        overlap = find_overlap(data, recipe)
    except errors:
        return None
    if overlap is None:
        return None

    # 問題の答えを先に. 直したレシピで本当に重ならなくなるものだけ
    known = {str(name) for name in data.frame.columns}
    given = answered if set(answered) <= known else []
    wanted = [given] if given else []
    wanted += [[*overlap.by, *added] for added in overlap.splits
               if {*overlap.by, *added} != set(given)]
    choices = []
    for by in wanted:
        fixed = split_series(recipe, by)
        try:
            left = find_overlap(data, fixed)
        except errors:
            continue
        if left is None:
            choices.append({"by": by, "recipe": fixed})
    solved = [choice["by"] for choice in choices]
    overlap = overlap._replace(
        splits=[added for added in overlap.splits
                if [*overlap.by, *added] in solved]
    )
    told = given if given in solved else []
    question = {
        "time": overlap.time,
        # 行でずらす手順は正しいこともあるので, 問題で分けると答えたときだけ
        "refused": overlap.timed or bool(told),
        "message": series_text(overlap, told),
        "choices": choices,
    }

    return question


def series_refusal(question: dict[str, Any]) -> str:
    """
    系列を分けていないレシピの書き出しを断る理由を返す関数

    Parameters
    ----------
    question: dict[str, Any]
        series_question の結果

    Returns
    ----------
    message: str
        理由と, 決める所の案内
    """
    message = str(question["message"])
    if question["choices"]:
        message += "「決めてほしいこと」で、どの列で分けるかを選んでください。"

    return message
