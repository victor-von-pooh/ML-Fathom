"""
区間の正解の手順 (レシピの target_steps の segment_frames) で書き出した
データセットの, 区間の正解の様子を返す (docs/DESIGN.md の 10 の節の
「区間の正解の手順」). 正解が時間の区間の問題を, 問題から始めるときの
確かめも受け持つ (docs/DESIGN.md の 11 の節の「正解が時間の区間の問題」)

区間は, 音声のフォルダの区間の表 (segments.csv) を ML-EDA が読んだ列
segments にあり, 正解の手順が決まった秒の刻みごとのクラスの並びにする.
クラス, 刻みの秒, そろえた秒数, 1 件の刻みの数は, どれも ML-EDA の
model_inputs が返す. 雛形と反映は ML-Quest の recipe_from と apply_recipe
が受け持つ
"""
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
from fastapi import HTTPException

# 区間の正解の手順の名前 (ML-EDA の target_steps の 1 つ)
SEGMENT_STEP = "segment_frames"

# 正解の種類が時間の区間の問題の, 正解の種類の値 (ML-Quest の問いの値)
SEGMENTS_KIND = "segments"


def is_segments_problem(problem: dict[str, Any]) -> bool:
    """
    正解が時間の区間の問題 (役割が予測で, 正解の種類が時間の区間) かを
    返す関数

    ML-Quest の is_segments_target と同じ決まり (公開の名前でないので, 公開の
    active_value で見分ける)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    segments: bool
        正解が時間の区間の問題なら True
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外. 作り方は見ない)
    part = ml_quest.PART
    role = ml_quest.active_value(problem, f"{part}.role")
    kind = ml_quest.active_value(problem, f"{part}.target.kind")
    segments = bool(role == "predict" and kind == SEGMENTS_KIND)

    return segments


def segment_kinds() -> tuple[str, ...]:
    """
    区間の正解の手順を書けるデータの種類を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    kinds: tuple[str, ...]
        ML-EDA の describe_target_steps の書ける種類 (音声)
    """
    kinds = tuple(
        str(kind) for step in ml_eda.describe_target_steps()
        if step["op"] == SEGMENT_STEP for kind in step["kinds"]
    )

    return kinds


def check_segments_start(
    data: ml_eda.Data, data_path: Path, target: Any
) -> None:
    """
    正解が時間の区間の問題で, 問題の設定に入れたデータが区間の正解を
    書けるものかを確かめる関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    data_path: Path
        データの場所
    target: Any
        ML-Quest のレシピの目的の列 (決まっていなければ None)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        区間の正解の手順を書けない種類か, 区間の表が無いか, 目的の列が
        データに無ければ 422
    """
    # 名前はデータの種類の名前 (ML-EDA の KIND_NAMES) から引く
    if data.kind not in segment_kinds():
        names = "、".join(
            str(ml_eda.KIND_NAMES.get(kind, kind)) for kind in segment_kinds()
        )
        raise HTTPException(
            422, f"{data_path.name} は"
            f"{ml_eda.KIND_NAMES.get(data.kind, data.kind)}のデータです。"
            f"正解が時間の区間の問題で使えるのは、{names}のデータです。"
            "問題の設定の段階の「手元のデータは」で、区間の表 segments.csv "
            "を置いた音声のフォルダを入れてください。"
        )
    # 区間の列は, 区間の表を読んだときだけ ML-EDA が足す
    columns = [str(name) for name in data.frame.columns]
    if ml_eda.SEGMENTS_COLUMN not in columns:
        raise HTTPException(
            422, f"{data_path.name} に区間の表 segments.csv がありません。"
            "音声のフォルダに、区間の表 (列 file_name, start, end, label) を"
            "置いてください。"
        )
    if target and str(target) not in columns:
        raise HTTPException(
            422, f"区間の列 {target} がデータにありません。"
        )


def target_segments(model: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    書き出したデータセットのモデルの入力から, 区間の正解の様子を返す関数

    Parameters
    ----------
    model: dict[str, Any]
        ML-EDA の model_inputs の結果

    Returns
    ----------
    segments: Optional[dict[str, Any]]
        column (区間の列), classes (区間のクラス. 番号の順), step (刻みの
        秒), seconds (そろえた秒数), frames (1 件の刻みの数). 読めない値は
        None. 区間の正解の手順で書き出していなければ None
    """
    # 区間の正解の手順で書き出したものだけ. 刻みの値は model_inputs の
    # target_segments (書き出した正解の配列の刻みの数と同じ数え方)
    if model.get("target_kind") != "segments":
        return None
    shape = model.get("target_segments") or {}
    segments = {
        "column": model.get("target"),
        "classes": [str(name) for name in model.get("classes") or []],
        "step": shape.get("step"),
        "seconds": shape.get("seconds"),
        "frames": shape.get("frames"),
    }

    return segments
