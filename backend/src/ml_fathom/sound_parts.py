"""
録音を区間に分ける読み込みの設定に合わせて, レシピの分割を替える

同じ録音の区間はよく似ているので, 1 件ずつ無作為に分けると, 学習に使った録音の別の区
間で確かめることになり, 評価が実際より良く出る. 分ける秒数を入れたら録音ごとの分割に
し, 外したら, 無くなった列を使う分割を戻す
"""
from typing import Any, Optional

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
        ト用の割合は残す
    """
    kept: dict[str, Any] = {
        key: split[key] for key in ("valid", "test", "seed") if key in split
    }
    used = [split.get(key) for key in ("column", "time")]
    if recommended is not None:
        loose = split.get("method") in LOOSE
        fitted = {**recommended, **kept} if loose else split
    else:
        lost = any(name is not None and name not in columns for name in used)
        fitted = {**FIRST_SPLIT, **kept} if lost else split

    return fitted
