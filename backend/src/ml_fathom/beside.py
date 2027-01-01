"""
画像や音声と一緒に置いた表 (metadata.csv) の列を, 学習の入力データに足せるかの分析

ML-EDA は, この表の値を全て文字のまま読むので, 画像や音声の分析では, 数の列も種類の列
に見える. ここでは, 数と日時を読み直した表を作り, 表のデータと同じ分析 (ml_eda.profile)
にかけて, 列の型, 欠けた値, 正解の漏れを同じ決まりで求める
"""
import re
from typing import Any, Optional

import ml_eda
import numpy as np
import pandas as pd

# 表の列を足せるデータの種類
BESIDE_KINDS = ("image", "audio")

# 列の使い方 (数, 種類, 文)
NUMBER = "number"
CATEGORY = "category"
TEXT = "text"

# 種類の列を文としても使えるようにする, 値の種類の数の下限. 画面の下書きが, 1 つず
# つ列に分ける (ワンホット) のをやめて番号にする数と同じ
MANY_VALUES = 20

# 文の区切り方を比べる見本の件数 (列ごとに比べるので, 文のデータの分析より減らす)
TEXT_SAMPLE = 1000

# 数を書いた値の割合がこれより大きい列だけ, 数として読めない値があると知らせる
MOSTLY_NUMBERS = 0.5

# 桁を区切るカンマか, 前後の記号か単位を取ると, 数になる値 (1,290 や <100 や 1290Hz).
# 2026-01-31 や 12:30 のように, 間に記号のある値は除く
WRITTEN_NUMBER = re.compile(
    r"^\s*(?:[^\w.+-]|約)*[+-]?(?P<digits>\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"\s*(?P<unit>[^\d\s.,]\D{0,9})?$"
)

# 数だけの値もカンマも無い列を数の列と見なす, 単位の種類の数の上限 (001A のように,
# 番号に文字を付けた列と分ける)
FEW_UNITS = 3

# 桁をそろえた番号 (001A). 数に直すと, 先頭の 0 が消えて別の番号になる
PADDED_NUMBER = re.compile(r"\s*0\d")

# ML-EDA の気付きの種類ごとの, 列を選ぶ前に読む文. ML-EDA の文は, もう学習に入っている
# 列を削除するかを尋ねる文なので, 足すかを決める文に替える
ADVICE = {
    "target_leak":
        "{name} は、正解の {target} とほとんど同じ情報です。予測するときに手に入る"
        "値かを確かめてください。答えから作った列なら、足さないでください。",
    "id_like":
        "{name} は、1 件ごとに違う値です。番号や名前なら、学習に使っても、値を覚える"
        "だけで役に立ちません。",
    "high_missing": "{name} は、{missing} が欠けています。",
}

# 初めの手順を決める気付き (対数を取るか, 表記のゆれをそろえるか)
DRAFTING = ("skewed", "mixed_forms")

# 全て違う短い文字の列の文 (番号か, 短い文かは, 値の意味を知る人にしか分からない)
DISTINCT_TEXT = (
    "{name} は、1 件ごとに違う文字です。感想のような文なら、このまま足せます。番号や"
    "名前なら、学習に使っても、値を覚えるだけで役に立ちません。"
)


def placed_columns(data: ml_eda.Data) -> list[str]:
    """
    画像や音声と一緒に置いた表から来た列の名前を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    names: list[str]
        列の名前 (画像でも音声でもないデータと, 表の無いデータでは空). 組の相手の
        ファイルを指す列は, 画面の別の欄で選ぶので含めない
    """
    if data.kind not in BESIDE_KINDS:
        return []
    source = data.source if isinstance(data.source, dict) else {}
    record = source.get("metadata") or {}
    paired = {
        item.get("column") for key in ("paired_files", "paired_arrays")
        for item in source.get(key) or []
    }
    names = [
        str(name) for name in record.get("columns") or []
        if name in data.frame.columns and name not in paired
    ]

    return names


def read_values(
    name: str, values: pd.Series
) -> tuple[pd.Series, Optional[dict[str, Any]], Optional[str]]:
    """
    文字で読んだ列の, 数か日時としての値と, その型にする手順を返す関数

    Parameters
    ----------
    name: str
        列の名前
    values: pd.Series
        列

    Returns
    ----------
    result: tuple[pd.Series, Optional[dict[str, Any]], Optional[str]]
        読み直した列, 型を変える ML-EDA の手順 (要らなければ None), 選べない理由
        の文 (選べるなら None)
    """
    known = values.dropna()
    if known.empty or not pd.api.types.is_string_dtype(known):
        return values, None, None

    # 全ての値が数に読める列だけを数にする (読めない値を欠損にすると, 書いてあった値が
    # 黙って消える)
    numbers = pd.to_numeric(known, errors="coerce").astype(float)
    if np.isfinite(numbers).all():
        step = {"op": "cast", "columns": [name], "to": "float"}
        return numbers.reindex(values.index), step, None

    # 日時は, 読み方が 1 つに決まるときだけ (3 月 4 日と 4 月 3 日を取り違えない)
    if not ml_eda.readable_as_datetime(known):
        return values, None, None
    found = ml_eda.find_time_format(known)
    if found is None or {"unread", "either", "offsets"} & set(found):
        reason = (
            "日時の読み方が 1 つに決まらないので、足せません。表の値を 2026-01-31 "
            "のような書き方にそろえて、読み込み直してください。"
        )
        return values, None, reason
    form = found["format"]
    times = pd.to_datetime(values, format=form, errors="coerce")
    step = {"op": "cast", "columns": [name], "to": "datetime", "format": form}

    return times, step, None


def column_uses(kind: str, values: pd.Series) -> list[str]:
    """
    列の使い方の候補を, 初めに選ぶものから順に返す関数

    Parameters
    ----------
    kind: str
        ML-EDA が分析した列の型
    values: pd.Series
        数と日時を読み直した列

    Returns
    ----------
    uses: list[str]
        NUMBER, CATEGORY, TEXT の並び (数でも文字でもない値の列では空)
    """
    if kind == "other":
        return []
    if not pd.api.types.is_string_dtype(values.dropna()):
        # 値の種類の少ない整数は, 段階か, 番号で書いた種類か分からない
        uses = [NUMBER, CATEGORY] if kind == "categorical" else [NUMBER]
    elif kind in ("text", "id"):
        uses = [TEXT]
    elif values.nunique() > MANY_VALUES:
        uses = [CATEGORY, TEXT]
    else:
        uses = [CATEGORY]

    return uses


def unread_numbers(known: pd.Series) -> pd.Series:
    """
    数の列に見える列の, 数として読めない値を返す関数

    Parameters
    ----------
    known: pd.Series
        文字の列 (欠けた値を除いたもの)

    Returns
    ----------
    unread: pd.Series
        数として読めない値 (数の列に見えなければ空)
    """
    plain = pd.to_numeric(known, errors="coerce").notna()
    unread = known[~plain]
    if known.str.match(PADDED_NUMBER).any():
        return unread.iloc[:0]
    found = unread.str.extract(WRITTEN_NUMBER)
    others = int(found["digits"].isna().sum())
    if others >= MOSTLY_NUMBERS * len(known):
        return unread.iloc[:0]

    # 「1 組」のように単位の付いた値だけの列は, 種類の名前のことが多い. 値の種類が多く,
    # 単位がそろっているときだけ, 数の列と見なす
    sure = plain.any() or found["digits"].str.contains(",").any()
    many = known.nunique() > MANY_VALUES
    if not sure and not (many and found["unit"].nunique() <= FEW_UNITS):
        return unread.iloc[:0]

    return unread


def advice(
    name: str, target: Optional[str], info: dict[str, Any],
    findings: list[dict[str, Any]], values: pd.Series
) -> list[dict[str, str]]:
    """
    列を足すかを決めるときに読む知らせを作る関数

    Parameters
    ----------
    name: str
        列の名前
    target: Optional[str]
        正解の列
    info: dict[str, Any]
        列の分析の結果
    findings: list[dict[str, Any]]
        表全体の気付き
    values: pd.Series
        数と日時を読み直した列

    Returns
    ----------
    notes: list[dict[str, str]]
        code (気付きの種類) と message (画面の文) の並び
    """
    # どの列に何の気付きがあるかは ML-EDA が決める
    words = {"name": name, "target": target,
             "missing": f"{info['missing_ratio']:.0%}"}
    texts = pd.api.types.is_string_dtype(values.dropna())
    unread = unread_numbers(values.dropna()) if texts else values.iloc[:0]
    notes = []
    for item in findings:
        code = item["code"]
        if code not in ADVICE or (item.get("columns") or [None])[0] != name:
            continue
        # 書き直せば数になる列に, 感想のような文なら足せるとは言わない
        if code == "id_like" and len(unread):
            continue
        form = DISTINCT_TEXT if code == "id_like" and texts else ADVICE[code]
        notes.append({"code": code, "message": form.format(**words)})

    # 数でない書き方が混ざった数の列は, 種類の列か文に見える. 値を消すと, 大きな値だけが
    # 抜けるなどして偏るので, 空にするのは値が分からない件だけにする
    if len(unread):
        shown = "、".join(str(value) for value in unread.unique()[:3])
        notes.append({"code": "mixed_numbers", "message": (
            f"{name} には、数として読めない値が {len(unread):,} 件あります "
            f"(例: {shown})。このままでは数として使えません。数として使うには、"
            "カンマや単位を取って、表の値を数だけに書き直してください。値が分からない"
            "件だけは、空にしてください。直したら、データを読み込み直してください。"
            "番号や名前の列なら、直さないでください。学習に使っても、値を覚えるだけで役"
            "に立ちません。"
        )})

    return notes


def beside_columns(
    data: ml_eda.Data, target: Optional[str], answers: list[str]
) -> list[dict[str, Any]]:
    """
    画像や音声と一緒に置いた表の列ごとに, 入力データとしての使い方を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    target: Optional[str]
        正解の列 (決めていなければ None)
    answers: list[str]
        正解を指す, target のほかの列 (正解の音声の列)

    Returns
    ----------
    columns: list[dict[str, Any]]
        列ごとの, name (列の名前), info (表のデータと同じ分析の結果), uses (使い方の候
        補. 初めの値が先), cast (数か日時にする手順. 要らなければ None), text_steps
        (文として使うときの 1 件ごとの前処理), findings (初めの手順を決める, ML-EDA の
        気付き), notes (足す前に読む知らせ), reason (選べない理由. 選べるなら None)
    """
    names = placed_columns(data)
    if not names:
        return []

    # 数と日時を読み直した表を, 表のデータとして分析する. 正解との関連も見るので, 正解
    # の列も入れる
    read = {name: read_values(name, data.frame[name]) for name in names}
    frame = pd.DataFrame({name: found[0] for name, found in read.items()})
    answer = target if target in data.frame.columns else None
    if answer is not None and answer not in frame:
        frame[answer] = data.frame[answer]
    analysis = ml_eda.profile(
        ml_eda.Data(kind="table", frame=frame), target=answer
    )
    columns = []
    for name in names:
        values, cast, reason = read[name]
        # 分析は大きな表を見本で数えるので, 欠けた値は全ての行で数え直す (少しだけ欠けた
        # 列で, 埋める手順を忘れないように)
        missing = int(values.isna().sum())
        info = {**analysis["columns"][name], "missing": missing,
                "missing_ratio": missing / max(1, len(values))}
        uses = column_uses(info["type"], values)
        if name == target or name in answers:
            reason = "正解の列なので、入力データには足せません。"
        elif info["type"] == "empty":
            reason = "値が 1 つも無いので、足せません。"
        elif info["type"] == "constant":
            reason = "どの件も同じ値なので、足しても学習に役立ちません。"
        elif not uses:
            reason = "数でも文字でもない値なので、足せません。"
        columns.append({
            "name": name, "info": info, "uses": [] if reason else uses,
            "cast": cast, "reason": reason,
            "findings": [item for item in analysis["findings"]
                         if item["code"] in DRAFTING
                         and item["columns"][0] == name],
            "text_steps": text_steps(values) if TEXT in uses and (
                reason is None
            ) else [],
            "notes": [] if reason else advice(
                name, answer, info, analysis["findings"], values
            ),
        })

    return columns


def text_steps(values: pd.Series) -> list[dict[str, Any]]:
    """
    文の列を番号の並びにする, 1 件ごとの前処理を返す関数

    Parameters
    ----------
    values: pd.Series
        文の列

    Returns
    ----------
    steps: list[dict[str, Any]]
        ML-EDA が区切り方を比べて勧める手順 (勧めるものが無ければ空)
    """
    texts = [str(value) for value in values.dropna()]
    found = ml_eda.compare_tokenizers(texts, sample=TEXT_SAMPLE)
    steps = [found["recommended"]] if found["recommended"] else []

    return steps
