"""
録音を区間に分ける読み込みの設定に合わせて, レシピの分割を替える

同じ録音の区間はよく似ているので, 1 件ずつ無作為に分けると, 学習に使った録音の別の区
間で確かめることになり, 評価が実際より良く出る. 分ける秒数を入れたら録音ごとの分割に
し, 外したら, 無くなった列を使う分割を戻す
"""
from typing import Any, Optional

from ml_eda import SPLIT_METHOD_NAMES

# 録音を分ける長さの設定の名前 (ML-EDA の OPTION_NAMES の鍵)
SECONDS_OPTION = "split_seconds"

# 録音のまとまりを考えない分け方と, 初めのレシピの分割
LOOSE = ("random", "stratified")
FIRST_SPLIT = {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0}


def parts_changed(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """
    録音を区間に分けるかどうかが変わったかを返す関数

    分ける秒数だけが変わっても, 分割に使う列は同じなので, 変わったとはしない

    Parameters
    ----------
    before: dict[str, Any]
        変える前のデータの登録
    after: dict[str, Any]
        変えた後のデータの登録

    Returns
    ----------
    changed: bool
        変わったか
    """
    old, new = [
        (source.get("options") or {}).get(SECONDS_OPTION) not in (None, "")
        for source in (before, after)
    ]

    return old != new


def split_change(
    before: dict[str, Any], after: dict[str, Any], options: dict[str, Any]
) -> dict[str, Any]:
    """
    分割を替えたことを, 画面に伝える形にする関数

    Parameters
    ----------
    before: dict[str, Any]
        替える前の分割
    after: dict[str, Any]
        替えた後の分割
    options: dict[str, Any]
        読み直した後の読み込みの設定

    Returns
    ----------
    change: dict[str, Any]
        before と after (分割), note (画面の文)
    """
    way = "短い区間に分ける" if options.get(SECONDS_OPTION) not in (
        None, ""
    ) else "区間に分けない"
    change = {"before": before, "after": after, "note": (
        f"録音を{way}読み方に変わったので、分割を{split_text(before)}から"
        f"{split_text(after)}に変えました。"
    )}

    return change


def split_text(split: dict[str, Any]) -> str:
    """
    分割を, 画面の設定の名前で書く関数

    Parameters
    ----------
    split: dict[str, Any]
        レシピの分割

    Returns
    ----------
    text: str
        分割のしかたと, あれば使う列
    """
    method = str(split.get("method"))
    column = split.get("column") or split.get("time")
    text = f"「{SPLIT_METHOD_NAMES.get(method, method)}」" + (
        f" (列 {column}) " if column else ""
    )

    return text


def fitted_split(
    split: dict[str, Any], recommended: Optional[dict[str, Any]],
    columns: list[str]
) -> dict[str, Any]:
    """
    レシピの分割を, 録音を区間に分けるかに合わせる関数

    Parameters
    ----------
    split: dict[str, Any]
        今のレシピの分割
    recommended: Optional[dict[str, Any]]
        分析が勧める分割 (録音を分けていなければ None)
    columns: list[str]
        読み直したデータの列

    Returns
    ----------
    fitted: dict[str, Any]
        録音を分けたときは, まとまりを考えない分割だけを, 勧める分割に替える. 分け
        なくなったときは, 無くなった列を使う分割だけを, 無作為に戻す. 検証用とテス
        ト用の割合と, 正解の無い件の扱いは残す
    """
    kept: dict[str, Any] = {
        key: split[key] for key in ("valid", "test", "seed", "unlabeled")
        if key in split
    }
    used = [split.get(key) for key in ("column", "time")]
    if recommended is not None:
        loose = split.get("method") in LOOSE
        fitted = {**recommended, **kept} if loose else split
    else:
        lost = any(name is not None and name not in columns for name in used)
        fitted = {**FIRST_SPLIT, **kept} if lost else split

    return fitted
