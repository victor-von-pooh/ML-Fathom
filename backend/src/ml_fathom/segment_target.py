"""
区間の正解の手順 (レシピの target_steps の segment_frames) で書き出した
データセットの, 区間の正解の様子を返す (docs/DESIGN.md の 10 の節の
「区間の正解の手順」)

区間は, 音声のフォルダの区間の表 (segments.csv) を ML-EDA が読んだ列
segments にあり, 正解の手順が決まった秒の刻みごとのクラスの並びにする.
クラスは ML-EDA の model_inputs が返すが, 刻みの秒とそろえた秒数は返さない
ので, 書き出したレシピの手順の state から読む
"""
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from ml_fathom.places import DIRECTORY_FLAGS

# 区間の正解の手順の名前 (ML-EDA の target_steps の segment_frames)
SEGMENT_STEP = "segment_frames"


def fitted_segment_state(
    path: Path, info: dict[str, Any], parent: Optional[int] = None
) -> dict[str, Any]:
    """
    書き出したデータセットのレシピから, 区間の正解の手順の当てはめた値を
    読む関数

    レシピはデータセットの中のファイルだけを, リンクをたどらずに読む
    (外を指すリンクの先は読まない)

    Parameters
    ----------
    path: Path
        書き出したデータセットの場所
    info: dict[str, Any]
        dataset.yaml の中身 (レシピのファイルの名前 recipe)
    parent: Optional[int] = None
        開いた書き出し先の親の記述子 (渡すと親の中の名前で開き, path の
        途中は使わない)

    Returns
    ----------
    state: dict[str, Any]
        最後の正解の手順が区間の正解の手順なら, その state (classes, step,
        seconds). 読めないか, 区間の正解の手順でなければ空の辞書
    """
    # レシピはデータセットの直下のファイル (ML-EDA は recipe.yaml に書く)
    name = info.get("recipe", "recipe.yaml")
    if not isinstance(name, str) or name in ("", ".", "..") or (
        Path(name).name != name
    ):
        return {}
    try:
        folder = (
            os.open(path, DIRECTORY_FLAGS) if parent is None
            else os.open(path.name, DIRECTORY_FLAGS, dir_fd=parent)
        )
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=folder)
        finally:
            os.close(folder)
        with os.fdopen(fd, "rb") as stream:
            recipe = yaml.safe_load(stream.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}

    # 最後の正解の手順の state
    steps = [
        step for step in (
            recipe.get("target_steps") if isinstance(recipe, dict) else None
        ) or [] if isinstance(step, dict)
    ]
    if not steps or steps[-1].get("op") != SEGMENT_STEP:
        return {}
    state = steps[-1].get("state")

    return state if isinstance(state, dict) else {}


def target_segments(
    model: dict[str, Any], path: Path, info: dict[str, Any],
    parent: Optional[int] = None
) -> Optional[dict[str, Any]]:
    """
    書き出したデータセットのモデルの入力から, 区間の正解の様子を返す関数

    Parameters
    ----------
    model: dict[str, Any]
        ML-EDA の model_inputs の結果
    path: Path
        書き出したデータセットの場所
    info: dict[str, Any]
        dataset.yaml の中身
    parent: Optional[int] = None
        開いた書き出し先の親の記述子 (fitted_segment_state に渡す)

    Returns
    ----------
    segments: Optional[dict[str, Any]]
        column (区間の列), classes (区間のクラス. 番号の順), step (刻みの
        秒), seconds (そろえた秒数), frames (1 件の刻みの数). 読めない値は
        None. 区間の正解の手順で書き出していなければ None
    """
    # 区間の正解の手順で書き出したものだけ
    if model.get("target_kind") != "segments":
        return None

    # 刻みの数は正解の配列の形 (件数, 刻みの数, クラスの数) から
    frames = None
    for split in (info.get("splits") or {}).values():
        shape = split.get("target_shape") if isinstance(split, dict) else None
        if isinstance(shape, list) and len(shape) == 3:
            frames = int(shape[1])
            break
    state = fitted_segment_state(path, info, parent)
    segments = {
        "column": model.get("target"),
        "classes": [str(name) for name in model.get("classes") or []],
        "step": state.get("step"), "seconds": state.get("seconds"),
        "frames": frames,
    }

    return segments
