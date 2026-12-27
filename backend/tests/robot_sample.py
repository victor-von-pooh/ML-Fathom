import json
from pathlib import Path

import av
import numpy as np
import pandas as pd

# 実演の数, 1 本の行の数, 1 秒の行の数, 画像の高さと幅
EPISODES, STEPS, FPS, SIZE = 8, 24, 10, (48, 64)

# 指示の文 (実演ごとに交互)
TASKS = ("赤い箱を右に押す", "赤い箱を左に押す")

# カメラの名前
CAMERAS = ("top", "wrist")


def write_robot_records(root: Path) -> Path:
    """
    ロボットの実演の見本 (LeRobot の v3 の形のフォルダ) を作る関数

    箱を右か左に押す実演. 状態は手先の位置 x, y, 行動は次に動く向き dx, dy

    Parameters
    ----------
    root: Path
        作る場所

    Returns
    ----------
    root: Path
        作った場所
    """
    # 実演ごとに違う所から始めて, 指示の向きに動く
    rng = np.random.default_rng(0)
    rows = []
    for episode in range(EPISODES):
        x, y = rng.uniform(24, 40), rng.uniform(12, 36)
        side = 1 if episode % 2 == 0 else -1
        for step in range(STEPS):
            move = [side * rng.uniform(0.4, 0.8), rng.uniform(-0.3, 0.3)]
            rows.append({
                "observation.state": [x, y], "action": move,
                "timestamp": step / FPS, "frame_index": step,
                "episode_index": episode, "task_index": episode % 2,
            })
            x, y = x + move[0], y + move[1]
    table = pd.DataFrame(rows)
    places = np.array(table["observation.state"].tolist())

    # 行と動画は, どちらも全ての実演を 1 つのファイルにつなぐ
    for part in ("data/chunk-000", "meta/episodes/chunk-000"):
        (root / part).mkdir(parents=True)
    table.to_parquet(root / "data/chunk-000/file-000.parquet", index=False)
    keys = [f"observation.images.{name}" for name in CAMERAS]
    for key, zoom in zip(keys, (1, 2), strict=True):
        write_film(root / f"videos/{key}/chunk-000/file-000.mp4", places, zoom)

    # 実演の一覧, 指示の文と, 形の説明
    pd.DataFrame([{"episode_index": episode, **{
        f"videos/{key}/{field}": value for key in keys
        for field, value in (
            ("chunk_index", 0), ("file_index", 0),
            ("from_timestamp", episode * STEPS / FPS)
        )
    }} for episode in range(EPISODES)]).to_parquet(
        root / "meta/episodes/chunk-000/file-000.parquet", index=False
    )
    pd.DataFrame({"task_index": [0, 1]}, index=list(TASKS)).to_parquet(
        root / "meta/tasks.parquet"
    )
    (root / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": FPS,
        "data_path": "data/chunk-{chunk_index:03d}/"
                     "file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/"
                      "file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {
                "dtype": "float32", "shape": [2], "names": ["x", "y"]
            },
            "action": {
                "dtype": "float32", "shape": [2], "names": ["dx", "dy"]
            },
            **{key: {"dtype": "video", "shape": [*SIZE, 3],
                     "names": ["height", "width", "channels"]}
               for key in keys},
        },
    }), encoding="utf-8")

    return root


def write_film(path: Path, places: np.ndarray, zoom: int) -> None:
    """
    箱の動く動画を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    places: np.ndarray
        コマごとの箱の位置 (コマの数, 2)
    zoom: int
        箱の大きさの倍率

    Returns
    ----------
    None
    """
    height, width = SIZE
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as film:
        stream = film.add_stream("mpeg4", rate=FPS)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        for x, y in places:
            image = np.full((height, width, 3), 235, dtype=np.uint8)
            rows, columns = np.ogrid[:height, :width]
            box = (abs(rows - y) < 5 * zoom) & (abs(columns - x) < 5 * zoom)
            image[box] = (200, 40, 40)
            film.mux(stream.encode(
                av.VideoFrame.from_ndarray(image, format="rgb24")
            ))
        film.mux(stream.encode())
