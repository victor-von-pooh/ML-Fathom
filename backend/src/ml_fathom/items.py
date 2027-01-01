import base64
import io
import math
import os
import wave
from pathlib import Path
from typing import Any, Optional

import ml_eda
import numpy as np
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from ml_eda import read_image

from ml_fathom.array_view import to_cells
from ml_fathom.unexpected import message_of

# 点群のファイルの中に書いた値の, 組の記録の layout
CLOUD_LAYOUT = "cloud"

# 色で見分ける種類の番号の数の上限
MAX_LABELS = 50

# 点群として返す点の数の上限 (多い場合は間引く)
MAX_POINTS = 50_000

# 前と後を見比べる点群の点の数の上限 (何件も返すので少なく)
PREVIEW_POINTS = 5_000

# 再生と波形に使う音声の長さ (秒. 先頭から. 長い録音で大きな音を送らない
# ように)
AUDIO_SECONDS = 30.0

# 波形の区間の数 (区間ごとに振幅の最小と最大を返す)
WAVEFORM_BINS = 1000

# 中身の手順の前と後で描いて鳴らす音声の長さ (秒. 先頭から. 何件も返す
# ので短く)
PREVIEW_SECONDS = 5.0

# 再生用の WAVE のチャンネルの上限 (多いものは平均して 1 つに)
PLAY_CHANNELS = 2

# 学習済みのモデルの特徴を画像にするときの横 (時間) の列の上限 (何件も返すので
# 間引く)
FEATURE_COLUMNS = 1024


def partner_kind(data: ml_eda.Data, column: str) -> str:
    """
    件と組にしたファイルの種類を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    column: str
        組の相手の場所の列

    Returns
    ----------
    kind: str
        種類 (写真と音の組のように, 件と違うことがある)

    Raises
    ----------
    HTTPException
        組の相手の列でない場合 (ほかの列に書いた場所のファイルを返さないため) は 422
    """
    # 読み込みが組にした列だけを受け付ける
    kinds = {item["column"]: str(item["kind"])
             for item in data.source.get("paired_files") or []}
    if column not in kinds or data.file_loader is None:
        raise HTTPException(422, f"列 {column} は組の相手の列ではありません。")

    return kinds[column]


def read_partner(data: ml_eda.Data, index: int, column: str) -> Any:
    """
    件と組にした画像か音声か点群を読む関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    index: int
        行の位置
    column: str
        組の相手の場所の列

    Returns
    ----------
    item: Any
        画像は画素の配列, 音声は samples と sample_rate の辞書, 点群は points
        などの辞書

    Raises
    ----------
    HTTPException
        組の相手の列でない場合と読めない場合は 422, その件に相手が無い場合は 404
    """
    partner_kind(data, column)
    place = data.frame[column].iloc[index]
    if not isinstance(place, str):
        raise HTTPException(404, f"この件に、組になる {column} はありません。")
    try:
        item = data.file_loader(place)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        # 壊れたファイルや大きすぎる画像など, 読めない理由は様々
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error

    return item


def read_point_values(
    data: ml_eda.Data, index: int, column: str
) -> np.ndarray:
    """
    点群と組にした, 1 点ずつの値 (面の圧力や温度など) を読む関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    index: int
        行の位置
    column: str
        値の配列の場所の列

    Returns
    ----------
    values: np.ndarray
        (点の数, 1 点の値の軸...) の配列 (複素数は大きさ)

    Raises
    ----------
    HTTPException
        点ごとの値の列でない場合と読めない場合は 422, その件に値が無い場合は 404
    """
    # 読み込みが点ごとの値とみなした列だけを受け付ける
    records = {
        item["column"]: item for item in data.source.get("paired_arrays") or []
        if item.get("along")
    }
    if column not in records:
        raise HTTPException(422, f"列 {column} は点ごとの値の列ではありません。")
    place = data.frame[column].iloc[index]
    if not isinstance(place, str):
        raise HTTPException(404, f"この件に、組になる {column} はありません。")

    # 読み込んだ後にリンクに替わっていても, フォルダの外のファイルは返さない
    root = Path(data.source.get("root") or data.source["path"])
    root = (root.parent if root.is_file() else root).resolve()
    # 点群のファイルの中の値は, 場所の後ろに値の名前が付く (shape/000.ply/pressure)
    inside = records[column]["place"] if (
        records[column]["layout"] == CLOUD_LAYOUT
    ) else None
    path = (root / place.removesuffix(f"/{inside}")).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(422, f"{place} は、データのフォルダの外を指しています。")
    try:
        array = np.load(path, allow_pickle=False) if inside is None else (
            ml_eda.read_cloud_values(path, inside)
        )
    except Exception as error:
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error
    values: np.ndarray = np.atleast_1d(
        np.abs(array) if np.iscomplexobj(array) else array
    ).astype(np.float64)

    return values


def number_counts(values: np.ndarray) -> Optional[list[dict[str, int]]]:
    """
    種類の番号とみなせる値の, 番号ごとの点の数を返す関数

    Parameters
    ----------
    values: np.ndarray
        点ごとの数 (数でない値は無いこと)

    Returns
    ----------
    labels: Optional[list[dict[str, int]]]
        label と count (番号の小さい順). 整数でない値があるか, 番号が多すぎて色で見分
        けられなければ None (大きさのある値として色分けする)
    """
    if not values.size or (values != np.round(values)).any():
        return None
    found, counts = np.unique(values, return_counts=True)
    labels = [
        {"label": int(label), "count": int(count)}
        for label, count in zip(found, counts, strict=True)
    ] if len(found) <= MAX_LABELS else None

    return labels


def shade_body(
    cloud: Any, values: np.ndarray, part: Optional[int],
    limit: int = MAX_POINTS
) -> dict[str, Any]:
    """
    点群の点を色分けする値を, 画面で描く点と同じ順に並べる関数

    Parameters
    ----------
    cloud: Any
        点群 (points_body に渡すもの)
    values: np.ndarray
        (点の数, 1 点の値の軸...) の値
    part: Optional[int]
        使う値の番号 (行列の値は行ごとに数える. None なら, 1 点の値が 1 つならその値, 2
        つ以上なら, 二乗の和の平方根)
    limit: int = MAX_POINTS
        返す点の数の上限 (points_body と同じように間引く)

    Returns
    ----------
    body: dict[str, Any]
        values (描く点ごとの値. 数でなければ None), low と high (全ての点の最小と最大.
        数の値が無ければ None), labels (種類の番号とみなせる値なら, 番号ごとの点の数. ほ
        かは None), shape (1 点の値の軸. 1 つの数なら空)

    Raises
    ----------
    HTTPException
        値の数が点の数と違う場合と, 番号が範囲の外の場合は 422
    """
    points = np.asarray(cloud["points"], dtype=np.float32)[:, :3]
    if len(values) != len(points):
        raise HTTPException(
            422, f"値の数 {len(values):,} が、点の数 {len(points):,} と違います。"
        )
    table = values.reshape(len(values), -1)[np.isfinite(points).all(axis=1)]
    parts = table.shape[1]
    if part is not None and not 0 <= part < parts:
        raise HTTPException(422, f"1 点の値は {parts} 個です。")
    chosen = np.linalg.norm(table, axis=1) if part is None and parts > 1 else (
        table[:, part or 0]
    )
    known = chosen[np.isfinite(chosen)]
    step = max(1, math.ceil(len(chosen) / limit))
    ends = [known.min(), known.max()] if len(known) else [np.nan, np.nan]
    low, high = to_cells(np.array(ends))
    # 2 つ以上の値をまとめた大きさは, 整数でも番号ではない
    labels = None if part is None and parts > 1 else number_counts(known)
    body = {"values": to_cells(chosen[::step]), "low": low, "high": high,
            "labels": labels,
            "shape": [*values.shape[1:]] if parts > 1 else []}

    return body


def item_response(
    data: ml_eda.Data, index: int, size: Optional[int] = None,
    column: Optional[str] = None, shade: Optional[str] = None,
    part: Optional[int] = None
) -> Response:
    """
    1 件の中身を画面で見られる形にして返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    index: int
        行の位置
    size: Optional[int] = None
        画像を縮める長い辺の画素数 (None なら元の大きさ)
    column: Optional[str] = None
        組の相手の場所の列 (None なら件そのもの)
    shade: Optional[str] = None
        点群の件に, 色分けに使う値を添えるときの, 点ごとの値の配列の場所の列
    part: Optional[int] = None
        1 点の値が 2 つ以上のときに, 色分けに使う値の番号 (shade_body を参照)

    Returns
    ----------
    response: Response
        画像は PNG, 点群は点と色の JSON (shade があれば shade_body も), 文は JSON, 音
        声は波形の JSON

    Raises
    ----------
    HTTPException
        中身を持たない種類か, 読めない場合と, 読み込んだディレクトリの
        外を指すリンクの場合 (ML-EDA の load_item のエラー) は 422
    """
    # 音声は先頭の決まった長さだけを読む (長い録音で大きな音を送らないため)
    response: Response
    kind = data.kind if column is None else partner_kind(data, column)
    if kind == "audio":
        response = JSONResponse(
            audio_body(data, index, audio_clip(data, index)) if column is None
            else partner_audio(data, index, column)[1]
        )
        response.headers["Cache-Control"] = "private, max-age=60"
        return response

    # 種類ごとに形を変える (外を指すリンクは load_item が理由付きの
    # ValueError にする. 設定 follow_links が true なら読む)
    try:
        item = (data.load_item(index) if column is None
                else read_partner(data, index, column))
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        # 壊れたファイルや大きすぎる画像など, 読めない理由は様々
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error
    if kind == "image":
        response = png_response(item, size)
    elif kind == "pointcloud":
        response = points_response(item) if shade is None else JSONResponse({
            **points_body(item),
            **shade_body(item, read_point_values(data, index, shade), part)
        })
    elif kind == "capture":
        try:
            response = JSONResponse(capture_body(data, index, item))
        except Exception as error:
            raise HTTPException(
                422, message_of(
                    error, "撮影の描画に失敗しました",
                    f"撮影を描けませんでした: {error}"
                )
            ) from error
    else:
        response = JSONResponse({"text": str(item)})
    # 同じ画面で何度も開くので, 少しの間はブラウザにキャッシュさせる
    response.headers["Cache-Control"] = "private, max-age=60"

    return response


def audio_clip(data: ml_eda.Data, index: int) -> dict[str, Any]:
    """
    音声の 1 件の先頭の AUDIO_SECONDS 秒を読む関数

    Parameters
    ----------
    data: ml_eda.Data
        音声のデータ
    index: int
        行の位置

    Returns
    ----------
    audio: dict[str, Any]
        samples ((標本の数, チャンネル) の float32) と sample_rate
        (ML-EDA の load_item に秒を渡した形)

    Raises
    ----------
    HTTPException
        読み込んだディレクトリの外を指すリンクの場合 (ML-EDA の load_item
        のエラー) と, 読めない場合は 422
    """
    # 先頭の秒だけを読む (外を指すリンクの理由はそのまま返す)
    try:
        audio: dict[str, Any] = data.load_item(index, seconds=AUDIO_SECONDS)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        # 壊れたファイルや soundfile の無い形式など, 読めない理由は様々
        raise HTTPException(422, message_of(
            error, "読み込みに失敗しました", f"読めませんでした: {error}"
        )) from error

    return audio


def partner_audio(
    data: ml_eda.Data, index: int, column: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    組の相手の音声の, 先頭の AUDIO_SECONDS 秒と, 画面で描く波形を求める関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだデータ
    index: int
        行の位置
    column: str
        組の相手の場所の列

    Returns
    ----------
    partner: tuple[dict[str, Any], dict[str, Any]]
        audio_clip と同じ形の先頭の音と, audio_body と同じ形の辞書

    Raises
    ----------
    HTTPException
        組の相手の列でないか, 読めない場合は 422, 相手が無い場合は 404
    """
    whole = read_partner(data, index, column)
    rate = int(whole["sample_rate"])
    count = len(whole["samples"])
    clip = {**whole, "samples": whole["samples"][:int(AUDIO_SECONDS * rate)]}
    partner = (clip, {
        **waveform_body(clip["samples"], rate), "duration": count / rate,
        "truncated": count > len(clip["samples"]),
    })

    return partner


def audio_body(
    data: ml_eda.Data, index: int, audio: dict[str, Any]
) -> dict[str, Any]:
    """
    音声の 1 件を, 画面で描く波形の辞書にする関数

    Parameters
    ----------
    data: ml_eda.Data
        音声のデータ
    index: int
        行の位置
    audio: dict[str, Any]
        audio_clip で読んだ先頭の音

    Returns
    ----------
    body: dict[str, Any]
        sample_rate, channels, duration (全体の秒. 分からなければ None),
        seconds (読んだ秒), truncated (先頭だけを読んだか), waveform
        (チャンネルを平均した振幅の, 区間ごとの min と max)
    """
    # 波形は読んだ先頭の音から
    shape = waveform_body(audio["samples"], int(audio["sample_rate"]))
    count = int(np.shape(audio["samples"])[0])

    # 全体の長さは読み込みの表から (欠けは NaN なので自分と等しくない)
    row = data.frame.iloc[index]
    duration = row.get("duration")
    frames = row.get("frames")
    known = duration is not None and duration == duration
    counted = frames is not None and frames == frames
    body = {
        **shape,
        "duration": float(duration) if known else None,
        "truncated": bool(counted and count < int(frames)),
    }

    return body


def waveform_body(samples: Any, rate: int) -> dict[str, Any]:
    """
    音の標本を, 画面で描く波形の辞書にする関数

    Parameters
    ----------
    samples: Any
        (標本の数, チャンネル) か (標本の数,) の値
    rate: int
        標本化の周波数

    Returns
    ----------
    body: dict[str, Any]
        sample_rate, channels, seconds (標本の秒), waveform (チャンネルを
        平均した振幅の, 区間ごとの min と max)
    """
    # チャンネルを平均した振幅 (数でない値は 0)
    values = np.nan_to_num(np.asarray(samples, dtype=np.float32))
    if values.ndim == 1:
        values = values[:, None]
    mono = values.mean(axis=1) if values.size else np.zeros(0, np.float32)
    count = int(len(mono))

    # 区間ごとの最小と最大 (標本が区間より少なければ 1 標本ずつ)
    bins = min(WAVEFORM_BINS, count)
    low: list[float] = []
    high: list[float] = []
    if bins:
        edges = np.linspace(0, count, bins + 1).astype(int)[:-1]
        low = np.minimum.reduceat(mono, edges).round(4).tolist()
        high = np.maximum.reduceat(mono, edges).round(4).tolist()
    body = {
        "sample_rate": rate,
        "channels": int(values.shape[1]),
        "seconds": count / rate if rate else 0.0,
        "waveform": {"min": low, "max": high},
    }

    return body


def audio_view(samples: Any, rate: int) -> dict[str, Any]:
    """
    手順の前か後の音声の 1 件を, 先頭の PREVIEW_SECONDS 秒の波形と
    再生用の WAVE にする関数

    Parameters
    ----------
    samples: Any
        (標本の数, チャンネル) の値
    rate: int
        標本化の周波数

    Returns
    ----------
    view: dict[str, Any]
        sample_rate, channels, duration (全体の秒), seconds (波形と再生の
        秒), truncated, waveform と, src (WAVE の data URL)
    """
    # 何件も返すので, 先頭の短い秒だけを描いて鳴らす
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    count = int(values.shape[0])
    head = values[: max(int(PREVIEW_SECONDS * rate), 0)]
    encoded = base64.b64encode(
        wav_bytes({"samples": head, "sample_rate": rate})
    ).decode("ascii")
    view = {
        **waveform_body(head, rate),
        "duration": count / rate if rate else 0.0,
        "truncated": len(head) < count,
        "src": f"data:audio/wav;base64,{encoded}",
    }

    return view


def wav_bytes(audio: dict[str, Any]) -> bytes:
    """
    音を, ブラウザで鳴らせる 16 bit の PCM の WAVE のバイト列にする関数

    Parameters
    ----------
    audio: dict[str, Any]
        samples ((標本の数, チャンネル) の float32) と sample_rate

    Returns
    ----------
    data: bytes
        WAVE (PLAY_CHANNELS より多いチャンネルは平均して 1 つに. -1 から
        1 の外は端にそろえる)
    """
    # チャンネルをそろえ, 16 bit の整数にする
    samples = np.nan_to_num(np.asarray(audio["samples"], dtype=np.float32))
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.shape[1] > PLAY_CHANNELS:
        samples = samples.mean(axis=1, keepdims=True)
    values = (samples.clip(-1.0, 1.0) * 32767).round().astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(max(int(samples.shape[1]), 1))
        stream.setsampwidth(2)
        stream.setframerate(int(audio["sample_rate"]))
        stream.writeframes(values.tobytes())
    data = buffer.getvalue()

    return data


def audio_response(
    data: ml_eda.Data, index: int, column: Optional[str] = None
) -> Response:
    """
    音声の 1 件の先頭の AUDIO_SECONDS 秒を, 再生用の WAVE で返す関数

    Parameters
    ----------
    data: ml_eda.Data
        音声のデータ
    index: int
        行の位置
    column: Optional[str] = None
        組の相手の場所の列 (None なら件そのもの)

    Returns
    ----------
    response: Response
        16 bit の PCM の WAVE

    Raises
    ----------
    HTTPException
        音声のデータか, 組の相手の音声でない場合と, 読めない場合は 422
    """
    # 先頭だけを読んで WAVE にする
    kind = data.kind if column is None else partner_kind(data, column)
    if kind != "audio":
        raise HTTPException(422, "音声のデータではありません。")
    clip = audio_clip(data, index) if column is None else (
        partner_audio(data, index, column)[0]
    )
    response = Response(wav_bytes(clip), media_type="audio/wav")
    response.headers["Cache-Control"] = "private, max-age=60"

    return response


def capture_body(
    data: ml_eda.Data, index: int, item: dict[str, Any]
) -> dict[str, Any]:
    """
    多視点の撮影の 1 件を, 画面で描く形にする関数

    Parameters
    ----------
    data: ml_eda.Data
        多視点の撮影のデータ
    index: int
        行の位置
    item: dict[str, Any]
        load_item で読んだ撮影の中身

    Returns
    ----------
    body: dict[str, Any]
        frames (番号, 追跡, 画像と深度と信頼度の有無), layout (上から見た
        カメラの配置), intrinsics, point_cloud (点群の有無)
    """
    # 場所はファイルの有無だけを返す (画面は番号で 1 枚ずつ取る)
    distance = data.frame["distance_median"].iloc[index]
    layout = ml_eda.capture_layout(
        item, None if distance != distance else float(distance)
    )
    body = {
        "frames": [
            {"index": number, "tracking": frame.get("tracking"),
             "image": frame.get("image") is not None,
             "depth": (frame.get("raw_depth") or frame.get("depth"))
             is not None,
             "confidence": frame.get("confidence") is not None}
            for number, frame in enumerate(item["frames"])
        ],
        "layout": layout,
        # JSON にできない値 (NaN など) は None
        "intrinsics": {
            key: value if isinstance(value, (int, float))
            and math.isfinite(value) else None
            for key, value in item["intrinsics"].items()
        },
        "point_cloud": item.get("point_cloud") is not None,
    }

    return body


def capture_layer(
    item: dict[str, Any], frame: int, layer: str
) -> np.ndarray:
    """
    多視点の撮影の 1 枚の, 画像か深度か信頼度を配列で読む関数

    Parameters
    ----------
    item: dict[str, Any]
        load_item で読んだ撮影の中身 (場所は撮影のディレクトリの中に限る)
    frame: int
        枚の番号
    layer: str
        image, depth (生の深度. 無ければ穴を埋めた深度), confidence

    Returns
    ----------
    array: np.ndarray
        8 ビット (深度は欠けを除いた 2 % 点から 98 % 点で 0 から 255 に.
        欠けは 0. 信頼度は値のまま)

    Raises
    ----------
    HTTPException
        無い枚か, その枚に無い層は 404
    """
    # 層ごとの場所
    from PIL import Image

    if not 0 <= frame < len(item["frames"]):
        raise HTTPException(404, f"フレーム {frame} が見つかりません。")
    entry = item["frames"][frame]
    place = {
        "image": entry.get("image"),
        "depth": entry.get("raw_depth") or entry.get("depth"),
        "confidence": entry.get("confidence"),
    }.get(layer)
    if not place:
        raise HTTPException(
            404, f"フレーム {frame} の層 {layer} が見つかりません。"
        )
    if layer == "image":
        array: np.ndarray = read_image(Path(place))
        return array
    with Image.open(place) as image:
        values = np.asarray(image, dtype=np.float64)
    if values.ndim == 3:
        # 色の付いた形で保存した深度や信頼度は先頭のチャンネル
        values = values[:, :, 0]

    # 深度は欠け (0) を除いた 2 % 点から 98 % 点で明るさに (遠い数画素で
    # 全体が暗くならないように). 信頼度は 0 から 255 のまま
    if layer == "confidence":
        array = values.clip(0, 255).astype(np.uint8)
        return array
    valid = values[values > 0]
    low, high = (
        np.percentile(valid, [2, 98]) if valid.size else (0.0, 1.0)
    )
    scaled = (values - low) / max(float(high - low), 1e-9) * 255
    array = np.where(values > 0, scaled.clip(0, 255), 0).astype(np.uint8)

    return array


def png_bytes(image: np.ndarray, size: Optional[int] = None) -> bytes:
    """
    画像の配列を PNG のバイト列にする関数 (8 ビットでなければ最小と
    最大で 0 から 255 に)

    Parameters
    ----------
    image: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列
    size: Optional[int] = None
        長い辺がこれより大きければ縮める画素数

    Returns
    ----------
    data: bytes
        PNG
    """
    # Pillow で PNG にする (8 ビットにそろえる)
    from PIL import Image

    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.nan_to_num(array.astype(np.float64))
        low, high = float(array.min()), float(array.max())
        scale = 255.0 / (high - low) if high > low else 1.0
        array = ((array - low) * scale).clip(0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    picture = Image.fromarray(array)
    if size is not None:
        picture.thumbnail((size, size))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    data = buffer.getvalue()

    return data


def png_response(image: np.ndarray, size: Optional[int] = None) -> Response:
    """
    画像の配列を PNG で返す関数

    Parameters
    ----------
    image: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列
    size: Optional[int] = None
        長い辺がこれより大きければ縮める画素数

    Returns
    ----------
    response: Response
        PNG の画像
    """
    # 8 ビットの PNG
    response = Response(png_bytes(image, size), media_type="image/png")

    return response


def points_body(item: Any, limit: int = MAX_POINTS) -> dict[str, Any]:
    """
    点群を, 画面で描く点と色の辞書にする関数

    Parameters
    ----------
    item: Any
        points ((N, 3) の配列) と colors ((N, 3) の 0 から 255, 任意) の
        辞書, または (N, 3) の配列
    limit: int = MAX_POINTS
        返す点の数の上限 (多い場合は等間隔に間引く)

    Returns
    ----------
    body: dict[str, Any]
        points (平らな座標の並び), colors, 元の点の数 (有限でない点も
        数える)
    """
    # 有限でない点 (距離のセンサーの欠け) は JSON にできないので除き,
    # 多い場合は等間隔に間引く
    if not isinstance(item, dict):
        item = {"points": item, "colors": None}
    points = np.asarray(item["points"], dtype=np.float32)[:, :3]
    finite = np.isfinite(points).all(axis=1)
    count = int(len(points))
    points = points[finite]
    step = max(1, math.ceil(len(points) / limit))
    colors = item.get("colors")
    shown = None
    if colors is not None:
        values = np.nan_to_num(np.asarray(colors, dtype=np.float64)[finite])
        # 0 から 1 の色は 0 から 255 に
        if len(values) and values.max() <= 1.0:
            values = values * 255
        shown = values[::step].clip(0, 255).astype(int).ravel().tolist()
    body: dict[str, Any] = {
        "count": count,
        "points": points[::step].round(5).ravel().tolist(),
        "colors": shown,
    }

    return body


def points_response(item: Any) -> Response:
    """
    点群を, 画面で描く点と色の JSON で返す関数

    Parameters
    ----------
    item: Any
        points ((N, 3) の配列) と colors ((N, 3) の 0 から 255, 任意) の辞書

    Returns
    ----------
    response: Response
        points_body の JSON
    """
    # 上限まで間引いた点
    response = JSONResponse(points_body(item))

    return response


def item_view(
    item: Any, kind: str, after: bool = False,
    state: Optional[dict[str, Any]] = None, rate: Optional[int] = None
) -> Any:
    """
    手順の前か後の 1 件を, 画面で見せる形にする関数

    Parameters
    ----------
    item: Any
        画像 (前は (高さ, 幅) か (高さ, 幅, チャンネル) の uint8, 後は
        (チャンネル, 高さ, 幅) の float), 文, 番号の並び, 点群, 音声 (前は
        samples と sample_rate の辞書, 後は (チャンネル, 標本の数) の配列)
    kind: str
        種類
    after: bool = False
        手順の後か
    state: Optional[dict[str, Any]] = None
        語彙の手順の当てはめた値 (番号を語に戻す)
    rate: Optional[int] = None
        音声の後の標本化の周波数 (後の配列は周波数を持たないため)

    Returns
    ----------
    view: Any
        画像は PNG の data URL, 文は文字, 番号の並びは [番号, 語] の並び
        (学習済みのモデルの tokenizer の (2, 長さ) は 0 行目の input_ids の
        番号で, attention_mask が 0 の位置は <pad>),
        点群は点と色の辞書 (見比べ用に 5000 点まで), 音声は先頭の波形と
        再生用の WAVE の data URL
    """
    # 画像の後は (チャンネル, 高さ, 幅) なので並びを戻す. 0 から 1 の値は
    # そのまま 255 倍にし (明るさを変えない), 正規化した値だけ伸ばす
    if kind == "image":
        array = np.asarray(item)
        if after:
            array = np.moveaxis(array, 0, -1).astype(np.float64)
            if array.size and 0.0 <= array.min() and array.max() <= 1.0:
                array = (array * 255).round().astype(np.uint8)
        encoded = base64.b64encode(png_bytes(array, 256)).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    if kind == "pointcloud":
        return points_body(item, PREVIEW_POINTS)
    # 音声の後は (チャンネル, 標本の数) なので並びを戻す
    if kind == "audio":
        if after:
            return audio_view(np.asarray(item).T, int(rate or 0))
        return audio_view(item["samples"], int(item["sample_rate"]))
    if after and kind == "text" and np.ndim(item) == 2:
        return pretrained_view(np.asarray(item))
    if after:
        words = (state or {}).get("vocabulary", [])
        return [
            [int(k), words[int(k)] if 0 <= int(k) < len(words) else "?"]
            for k in np.asarray(item).ravel().tolist()
        ]
    view = str(item)[:2000]

    return view


def pretrained_view(pair: np.ndarray) -> list[list[Any]]:
    """
    学習済みのモデルの tokenizer で番号にした 1 件を, [番号, 見せる語] の並びに
    する関数

    Parameters
    ----------
    pair: np.ndarray
        (2, 長さ) の配列. 0 行目は input_ids, 1 行目は attention_mask

    Returns
    ----------
    view: list[list[Any]]
        input_ids の [番号, 見せる語] の並び. 見せる語は番号の文字で,
        attention_mask が 0 の位置 (パディング) は <pad>
    """
    # 番号からトークンへ戻す関数を ML-EDA が公開していないので, 番号を
    # そのまま見せる (パディングは文の語の並びと同じく <pad>)
    ids = [int(k) for k in pair[0].tolist()]
    mask = [int(k) for k in pair[1].tolist()]
    view = [
        [k, str(k) if mask[at] else "<pad>"] for at, k in enumerate(ids)
    ]

    return view


def is_local_model(model: Any) -> bool:
    """
    学習済みのモデルの名前が, 手元のディレクトリを指すかを返す関数 (見分け方は
    ML-Inference と ML-CreateArchitecture と同じ)

    Parameters
    ----------
    model: Any
        モデルの名前 (Hugging Face の名前かディレクトリ)

    Returns
    ----------
    local: bool
        今あるディレクトリか, 絶対パス, ./ や ../ や ~ で始まるパスなら True
    """
    # パスの形と, 今あるディレクトリ
    local = isinstance(model, str) and (
        model.startswith(("./", "../", "~"))
        or Path(model).is_absolute()
        or os.path.isdir(model)
    )

    return local


def mark_local(inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    model_inputs の入力の並びのうち, 手元のディレクトリの学習済みのモデルを
    持つ入力に local を付ける関数 (手元のモデルはリビジョンを持たないので,
    画面で配布元の更新の注意を出さないため)

    Parameters
    ----------
    inputs: list[dict[str, Any]]
        入力の並び (書き換える)

    Returns
    ----------
    inputs: list[dict[str, Any]]
        同じ並び
    """
    # tokenizer, feature_extractor, image_processor の名前で見分ける
    for entry in inputs:
        source = (entry.get("tokenizer") or entry.get("feature_extractor")
                  or entry.get("image_processor"))
        if isinstance(source, dict) and is_local_model(source.get("model")):
            entry["local"] = True

    return inputs


def features_view(item: Any, state: dict[str, Any]) -> dict[str, Any]:
    """
    学習済みのモデルの特徴の抽出をかけた後の 1 件を, 取り出した特徴として
    画面で見せる形にする関数 (音声ではないので鳴らさない)

    Parameters
    ----------
    item: Any
        手順の後の配列. 注意のマスクを書いた波形は (2, サンプル数), マスクを
        書かない波形は (サンプル数,), 特徴は (行, 列) など
    state: dict[str, Any]
        当てはめた pretrained_feature_extractor の状態 (model, revision,
        sampling_rate, attention_mask)

    Returns
    ----------
    view: dict[str, Any]
        features (model, revision, sampling_rate, local (手元の
        ディレクトリのモデルか)) と, 2 次元の特徴は image
        (灰色の PNG の data URL. 長い軸を横に, 0 行目を下に), 波形は
        waveform (振幅の最大を 1 にそろえたもの. sample_rate, channels,
        seconds, waveform). マスクを書いた波形は valid_seconds (マスクが 1
        の秒) も
    """
    # 使ったモデルと周波数 (どの形でも添える)
    array = np.nan_to_num(np.asarray(item, dtype=np.float32))
    rate = int(state.get("sampling_rate") or 0)
    view: dict[str, Any] = {
        "features": {
            "model": state.get("model"), "revision": state.get("revision"),
            "sampling_rate": rate, "local": is_local_model(state.get("model")),
        },
    }

    # 波形 (マスクを書いたものは 0 行目). 正規化した値は 1 を超えるので,
    # 振幅の最大で割って描く
    mask = bool(state.get("attention_mask")) and array.ndim == 2
    if mask or array.ndim == 1:
        wave = array[0] if mask else array
        peak = float(np.abs(wave).max()) if wave.size else 0.0
        view["waveform"] = waveform_body(
            wave / peak if peak > 0 else wave, rate
        )
        if mask:
            valid = float(array[1].sum())
            view["valid_seconds"] = valid / rate if rate else 0.0
        return view

    # 2 次元の特徴は, 長い軸 (時間) を横に, 0 行目 (低い周波数) を下にし,
    # 横を間引いた画像
    if array.ndim == 2 and array.size:
        if array.shape[0] > array.shape[1]:
            array = array.T
        columns = np.linspace(
            0, array.shape[1] - 1, min(array.shape[1], FEATURE_COLUMNS)
        ).round().astype(int)
        picture = array[::-1, columns]
        encoded = base64.b64encode(png_bytes(picture)).decode("ascii")
        view["image"] = f"data:image/png;base64,{encoded}"

    return view


def audio_rate(steps: list[dict[str, Any]], rate: int) -> int:
    """
    音声の中身の手順をかけた後の標本化の周波数を求める関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        中身の手順
    rate: int
        手順の前の標本化の周波数

    Returns
    ----------
    after: int
        最後の resample の rate (無ければ前の周波数)
    """
    # 周波数を変える手順は resample だけ
    after = next(
        (
            int(spec["rate"]) for spec in reversed(steps)
            if spec.get("op") == "resample"
        ),
        rate,
    )

    return after
