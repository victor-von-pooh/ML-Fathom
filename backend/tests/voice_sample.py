"""
テストで使う, 表 (metadata.csv) を一緒に置いた音声のフォルダ
"""
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# 音声の件数
COUNT = 40


def voice_table() -> pd.DataFrame:
    """
    音声と一緒に置く, いろいろな種類の列の表を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    table: pd.DataFrame
        正解は「話し方」. ほかの列の中身は, 列の名前のとおり
    """
    generator = np.random.default_rng(0)
    asks = np.arange(COUNT) % 2 == 0
    table = pd.DataFrame({
        "file_name": [f"{number}.wav" for number in range(COUNT)],
        "話し方": np.where(asks, "質問", "平叙"),
        "声の高さ": generator.uniform(100, 400, COUNT).round(1),
        "部屋": generator.choice(["会議室", "廊下", "スタジオ"], COUNT),
        "段階": generator.integers(1, 4, COUNT),
        "感想": [f"声が{number}回目によく聞こえた" for number in range(COUNT)],
        "別名の答え": np.where(asks, "はい", "いいえ"),
        "揺れ": generator.uniform(0, 1, COUNT).round(3),
        "人数": [str(number % 7) for number in range(COUNT)],
        "収録機": "A",
        "備考": "",
        "録音日": [f"2026-01-{1 + number % 28:02d}" for number in range(COUNT)],
        "月日": [f"0{1 + number % 9}/0{1 + number % 7}/2026"
                 for number in range(COUNT)],
    })
    # 欠けた件の並びは, 正解の並びとそろえない (欠けていたかで正解が分かってしまう)
    table["揺れ"] = table["揺れ"].astype(object).where(
        table.index % 4 < 2, ""
    )
    table.loc[3, "人数"] = "不明"

    return table


def write_voices(root: Path, table: Optional[pd.DataFrame] = None) -> Path:
    """
    0.1 秒の音声と, 一緒に置いた表のフォルダを作る関数

    Parameters
    ----------
    root: Path
        作るフォルダ
    table: Optional[pd.DataFrame] = None
        表 (None なら voice_table)

    Returns
    ----------
    root: Path
        音声と metadata.csv のフォルダ
    """
    root.mkdir(parents=True)
    table = voice_table() if table is None else table
    generator = np.random.default_rng(1)
    for name in table["file_name"]:
        with wave.open(str(root / name), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(8000)
            out.writeframes(
                generator.integers(-9000, 9000, 800).astype("<i2").tobytes()
            )
    table.to_csv(root / "metadata.csv", index=False)

    return root
