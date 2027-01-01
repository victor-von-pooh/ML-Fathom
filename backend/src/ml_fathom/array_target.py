"""
数値の配列のデータ (1 件が決まった形の配列で, 入力と正解の組) の読み書きと,
問題から始めるときの確認

正解の配列は, 読み込みが入力と同じ件数で組にした配列で, 目的の列の値が指す.
正解の手順は, 正解の配列を入力と同じ並び (チャンネル, 空間の軸...) にそろえる.
データの種類の名前と配列の形は ML-EDA, テンプレートと反映は ML-Quest が
受け持つ
"""
from pathlib import Path
from typing import Any, Literal, Optional

import ml_eda
import numpy as np
from fastapi import HTTPException

from ml_fathom.array_view import array_view

# 正解の配列の手順の名前
ARRAY_STEP = "align_array"

# 格子を粗くする手順の名前
COARSE_STEP = "coarsen_array"

# 配列のどちらの側か
Side = Literal["input", "target"]


def array_kinds() -> tuple[str, ...]:
    """
    正解の配列の手順を書けるデータの種類を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    kinds: tuple[str, ...]
        ML-EDA の describe_target_steps の書ける種類 (数値の配列)
    """
    kinds = tuple(
        str(kind) for step in ml_eda.describe_target_steps()
        if step["op"] == ARRAY_STEP for kind in step["kinds"]
    )

    return kinds


def array_record(data: ml_eda.Data) -> dict[str, Any]:
    """
    数値の配列のデータの, 入力と正解の配列の読み込みの記録を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    record: dict[str, Any]
        ML-EDA が source の arrays に残した input と target の記録 (名前,
        形, チャンネルの軸と名前). 数値の配列でないデータは空の辞書
    """
    # 画面は, ここで受け取った名前で配列を見分ける
    source = data.source if isinstance(data.source, dict) else {}
    found = source.get("arrays")
    record: dict[str, Any] = (
        dict(found) if data.kind == "array" and isinstance(found, dict)
        else {}
    )

    return record


def target_array_column(data: ml_eda.Data) -> Optional[str]:
    """
    データの表の列のうち, 正解の配列を指す列の名前を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    column: Optional[str]
        ML-EDA が正解の配列を指す列と決めた列 (roles の target). 無ければ
        None
    """
    # 正解の配列を選んでいないデータには, 列が無い
    record = array_record(data)
    name = data.roles.get("target") if record.get("target") else None
    column = str(name) if name is not None and name in data.frame else None

    return column


def array_names(data: ml_eda.Data, side: Side) -> list[str]:
    """
    入力か正解の配列のチャンネルの名前を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    side: Side
        入力か正解か

    Returns
    ----------
    names: list[str]
        チャンネルの名前 (読み込みの記録に無ければ空)
    """
    found = array_record(data).get(side)
    names = (
        [str(name) for name in found.get("channels") or []] if found else []
    )

    return names


def array_item(data: ml_eda.Data, index: int, side: Side) -> np.ndarray:
    """
    1 件の入力か正解の配列を読む関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ数値の配列のデータ
    index: int
        行の位置
    side: Side
        入力か正解か

    Returns
    ----------
    item: np.ndarray
        (チャンネル, 空間の軸...) の配列 (元の単位の値)

    Raises
    ----------
    HTTPException
        数値の配列でないか, 正解の配列を選んでいないか, 読めなければ 422
    """
    # 正解は目的の列の値 (y[3] など) で読む
    if data.kind != "array":
        raise HTTPException(422, "数値の配列のデータではありません。")
    column = target_array_column(data)
    reader = data.file_loader
    place: Any = None
    if side == "target":
        if column is None or reader is None:
            raise HTTPException(
                422, "このデータには正解の配列がありません。読み込みの設定の"
                f"「{ml_eda.OPTION_NAMES['target']}」で、正解にする配列を"
                "選んでください。"
            )
        place = data.frame[column].iloc[index]
    try:
        item = (
            reader(place) if side == "target" and reader is not None
            else data.load_item(index)
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        raise HTTPException(
            422, f"配列を読めませんでした: {error}"
        ) from error
    array: np.ndarray = np.asarray(item)

    return array


def array_pairs(
    data: ml_eda.Data, items: list[dict[str, Any]], channel: int,
    picked: Optional[list[int]], steps: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    1 件ごとの前処理の前と後を, 画面で描く辞書の並びにする関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ数値の配列のデータ
    items: list[dict[str, Any]]
        ML-EDA の preview_items の items
    channel: int
        見せるチャンネルの番号
    picked: Optional[list[int]]
        前の配列の切り口 (省略は全て 0)
    steps: list[dict[str, Any]]
        ML-EDA の preview_items の steps

    Returns
    ----------
    pairs: list[dict[str, Any]]
        index, label, shape, before と after (array_view の辞書)

    Raises
    ----------
    ValueError
        チャンネルか切り口が範囲の外の場合
    """
    # 前処理はチャンネルを変えないので, 入力のチャンネルの名前を使う
    names = array_names(data, "input")
    pairs = []
    for item in items:
        before = array_view(item["before"], names, channel, picked)
        pairs.append({
            "index": item["index"],
            "label": item["label"],
            "shape": [int(size) for size in np.shape(item["after"])],
            "before": before,
            "after": array_view(
                item["after"], names, channel,
                same_place(before["slice"], np.shape(item["after"]), steps)
            ),
        })

    return pairs


def same_place(
    picked: Optional[list[int]], shape: tuple[int, ...],
    steps: list[dict[str, Any]]
) -> Optional[list[int]]:
    """
    前の配列の切り口と同じ場所を見せる, 後の配列の切り口を返す関数

    Parameters
    ----------
    picked: Optional[list[int]]
        前の配列の切り口 (空間が 2 次元までなら None)
    shape: tuple[int, ...]
        後の配列の形
    steps: list[dict[str, Any]]
        当てはめた手順

    Returns
    ----------
    place: Optional[list[int]]
        選んだ点を含む, 粗くした格子の点の位置
    """
    cells = next((step["state"]["cells"] for step in steps
                  if step.get("op") == COARSE_STEP), None)
    if picked is None or cells is None:
        return picked

    # 割り切れない軸の終わりは使わないので, 最後の点を見せる
    place = [min(at // cell, size - 1)
             for at, cell, size in zip(picked, cells, shape[1:], strict=False)]

    return place


def check_array_start(
    data: ml_eda.Data, data_path: Path, target: Any
) -> None:
    """
    正解が数値の配列の問題で, 入れたデータが入力と正解の配列を書き出せる
    ものかを確認する関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    data_path: Path
        データの場所
    target: Any
        ML-Quest のレシピの目的の列

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        正解の配列の手順を書けない種類か, 正解の配列を選んでいないか,
        目的の列が正解の配列を指さなければ 422
    """
    # 名前は ML-EDA の KIND_NAMES から引く
    if data.kind not in array_kinds():
        names = "、".join(
            str(ml_eda.KIND_NAMES.get(kind, kind)) for kind in array_kinds()
        )
        raise HTTPException(
            422, f"{data_path.name} は"
            f"{ml_eda.KIND_NAMES.get(data.kind, data.kind)}のデータです。"
            f"正解が数値の配列の問題で使えるのは{names}のデータです。"
            "問題の設定の段階の「手元のデータは」で、入力と正解の配列を"
            "入れた .npz か、inputs と targets のフォルダを入れてください。"
        )
    column = target_array_column(data)
    if column is None:
        choice = (data.source or {}).get("array_choice") or {}
        names = "、".join(str(name) for name in choice.get("candidates") or [])
        hint = f" (選べる配列は {names} です)" if names else ""
        raise HTTPException(
            422, f"{data_path.name} には正解の配列がありません{hint}。"
            f"読み込みの設定の「{ml_eda.OPTION_NAMES['target']}」で、正解に"
            "する配列を選んでください。"
        )
    if target and str(target) != column:
        raise HTTPException(
            422, f"目的変数 {target} は正解の配列を指す列ではありません。"
            f"正解の配列を指す列は {column} です。"
        )


def target_array(model: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    書き出したデータセットのモデルの入力から, 正解の配列の様子を返す関数

    Parameters
    ----------
    model: dict[str, Any]
        ML-EDA の model_inputs の結果

    Returns
    ----------
    array: Optional[dict[str, Any]]
        次のキーの辞書 (正解の配列の手順で書き出していなければ None)

        - column: 正解の配列を指す列
        - shape: 1 件の正解の形
        - channels: チャンネル数
        - input_scale: 入力の標準化の center と scale
        - dtype, input_dtype: 正解と入力の値の型 (複素数の入力は平均を
          引かないので, 画面の説明に要る)
    """
    # 正解の配列の手順で書き出したものだけ
    if model.get("target_kind") != "array":
        return None
    shape = model.get("target_shape")
    outputs = model.get("outputs")
    scale = model.get("input_scale")
    inputs = model.get("inputs") or [{}]
    array = {
        "column": model.get("target"),
        "shape": [int(size) for size in shape]
        if isinstance(shape, list) else None,
        "channels": outputs if isinstance(outputs, int) else None,
        "input_scale": scale if isinstance(scale, dict) else None,
        "dtype": str(model.get("target_dtype") or "float32"),
        "input_dtype": str(inputs[0].get("dtype") or "float32"),
    }

    return array
