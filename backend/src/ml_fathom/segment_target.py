"""
区間の正解の手順 (レシピの target_steps の segment_frames) で書き出した
データセットの, 区間の正解の様子を返す (docs/DESIGN.md の 10 の節の
「区間の正解の手順」)

区間は, 音声のフォルダの区間の表 (segments.csv) を ML-EDA が読んだ列
segments にあり, 正解の手順が決まった秒の刻みごとのクラスの並びにする.
クラス, 刻みの秒, そろえた秒数, 1 件の刻みの数は, どれも ML-EDA の
model_inputs が返す
"""
from typing import Any, Optional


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
