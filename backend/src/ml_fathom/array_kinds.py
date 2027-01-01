"""
数値の配列のフォルダか 1 つの .npz を, 1 件に 2 種類以上の配列がそろう組として読んだ
とき (力, 形, 温度から動いた量を求める計算など) の, 画面に渡す記録と, 読み直して列が
変わったかの確認. 組の分け方は ML-EDA が読み込みの記録 (source の array_kinds) に書く
"""
from typing import Any, Optional

import ml_eda


def kinds_view(data: ml_eda.Data) -> Optional[dict[str, Any]]:
    """
    組として読んだ配列の, 種類の名前と, 種類と件を入れ替える設定を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    view: Optional[dict[str, Any]]
        names (種類の名前) と, swap (種類と件を入れ替えて読む設定. 入れ替えて
        は読めなければ None). 組として読んでいなければ None
    """
    record = (data.source or {}).get("array_kinds")
    if record is None:
        return None
    view = {"names": [str(name) for name in record["names"]],
            "swap": swap_options(record)}

    return view


def swap_options(record: dict[str, Any]) -> Optional[dict[str, str]]:
    """
    種類と件を入れ替えたもう一方の読み方にする, 読み込みの設定を返す関数

    Parameters
    ----------
    record: dict[str, Any]
        読み込みの記録の array_kinds

    Returns
    ----------
    options: Optional[dict[str, str]]
        種類の名前がフォルダとファイルに分かれていれば folders, どちらもファイル
        の名前の中なら input (ML-EDA の気付き array_kinds_swapped が伝える直し
        方と同じ). もう一方の読み方が無ければ None
    """
    rival = record.get("rival")
    if rival is None:
        return None
    before, after = (way == "folder" for way in (record["way"], rival["way"]))
    options = {"input": str(rival["main"])} if before == after else {
        "folders": "pair_folder" if after else "pair_file"
    }

    return options


def kind_columns(data: ml_eda.Data) -> Optional[tuple[Any, ...]]:
    """
    組として読んだ配列の, 入力, 正解, 残りの種類の並びを返す関数

    選び直すと, 書き出す入力データの列が替わる. 保存したレシピを使い続けられるかを,
    読み直す前と後で比べる

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    columns: Optional[tuple[Any, ...]]
        入力の種類, 正解の種類, 残りの種類の列. 組として読んでいなければ None
    """
    source = data.source or {}
    record = source.get("array_kinds")
    if record is None:
        return None
    columns = (record["main"], record["target"], *(
        item["column"] for item in source.get("paired_arrays") or []
    ))

    return columns
