"""
正解の音声の手順 (レシピの target_steps の align_audio) で書き出した
データセットの, 正解の音声の様子を返す. 正解が音声の問題を問題から始める
ときの確認も受け持つ

正解の音声は, 正解の表 (metadata.csv) の列が指す音声で, ML-EDA が入力の件
から外す
"""
from pathlib import Path
from typing import Any, Optional

import ml_eda
from fastapi import HTTPException

# 正解の音声の手順の名前 (ML-EDA の target_steps の 1 つ)
AUDIO_STEP = "align_audio"


def audio_kinds() -> tuple[str, ...]:
    """
    正解の音声の手順を書けるデータの種類を返す関数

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
        if step["op"] == AUDIO_STEP for kind in step["kinds"]
    )

    return kinds


def audio_record(data: ml_eda.Data) -> dict[str, Any]:
    """
    音声のフォルダの正解の表から読んだ, 正解の音声の記録を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    record: dict[str, Any]
        source の metadata の target_audio の記録 (columns, files,
        missing, missing_examples)
    """
    # 正解の音声の列は, 正解の表を読んだときだけ ML-EDA が見分ける
    source = data.source if isinstance(data.source, dict) else {}
    found = (source.get("metadata") or {}).get("target_audio")
    record: dict[str, Any] = (
        dict(found) if data.kind == "audio" and isinstance(found, dict)
        else {}
    )

    return record


def target_audio_columns(data: ml_eda.Data) -> list[str]:
    """
    正解の表の列のうち, 正解の音声を指す列の名前を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    columns: list[str]
        ML-EDA が正解の音声の列と見分けた列のうち, データにあるもの
    """
    # 画面は列の名前を書かずに, ここで受け取った名前で見分ける
    names = {str(name) for name in data.frame.columns}
    columns = [str(name) for name in audio_record(data).get("columns") or []
               if str(name) in names]

    return columns


def check_audio_start(
    data: ml_eda.Data, data_path: Path, target: Any
) -> None:
    """
    正解が音声の問題で, 入れたデータが正解の音声を書けるものかを確かめる
    関数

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
        正解の音声の手順を書けない種類か, 正解の音声の列が無いか, 目的の
        列が合わなければ 422
    """
    # 名前はデータの種類の名前 (ML-EDA の KIND_NAMES) から引く
    if data.kind not in audio_kinds():
        names = "、".join(
            str(ml_eda.KIND_NAMES.get(kind, kind)) for kind in audio_kinds()
        )
        raise HTTPException(
            422, f"{data_path.name} は"
            f"{ml_eda.KIND_NAMES.get(data.kind, data.kind)}のデータです。"
            f"正解が音声の問題で使えるのは{names}のデータです。"
            "問題の設定の段階の「手元のデータは」で、正解の表 metadata.csv "
            "を置いた音声のフォルダを入れてください。"
        )
    columns = target_audio_columns(data)
    if not columns:
        raise HTTPException(
            422, f"{data_path.name} の正解の表 metadata.csv に、正解の音声を"
            "指す列がありません。列 file_name に入力の音声を、別の列に正解の"
            "音声のフォルダからの場所 (clean/0001.wav など) を書いてください。"
        )
    if target and str(target) not in columns:
        names = "、".join(columns)
        raise HTTPException(
            422, f"目的変数 {target} は正解の音声を指す列ではありません。"
            f"正解の音声を指す列は {names} です。"
        )


def audio_counts(data: ml_eda.Data) -> dict[str, Optional[int]]:
    """
    正解の音声の数と, 見つからない音声を指す行の数を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ

    Returns
    ----------
    counts: dict[str, Optional[int]]
        files (正解の音声の数), missing (見つからない音声を指す行の数)
    """
    record = audio_record(data)
    counts: dict[str, Optional[int]] = {"files": None, "missing": None}
    if not record:
        return counts
    for key in counts:
        value = record.get(key)
        counts[key] = int(value) if isinstance(value, int) else None

    return counts


def target_audio(model: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    書き出したデータセットのモデルの入力から, 正解の音声の様子を返す関数

    Parameters
    ----------
    model: dict[str, Any]
        ML-EDA の model_inputs の結果

    Returns
    ----------
    audio: Optional[dict[str, Any]]
        column (正解の音声の列), channels (チャンネル数), samples (1 件の
        標本の数). 正解の音声の手順で書き出していなければ None
    """
    # 正解の音声の手順で書き出したものだけ (正解は入力と同じ形)
    if model.get("target_kind") != "audio":
        return None
    outputs = model.get("outputs")
    inputs = model.get("inputs") or []
    shape = inputs[0].get("shape") if inputs else None
    samples = shape[-1] if isinstance(shape, list) and shape else None
    audio = {
        "column": model.get("target"),
        "channels": outputs if isinstance(outputs, int) else None,
        "samples": samples if isinstance(samples, int) else None,
    }

    return audio
