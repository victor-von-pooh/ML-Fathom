import sys
import types
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_eda import audioprep, textunits

from ml_fathom import api
from ml_fathom.app import create_app
from ml_fathom.items import (
    FEATURE_COLUMNS,
    features_view,
    is_local_model,
    mark_local,
)

# テストで使うトークン
TOKEN = "test-token"

# 学習済みのモデルの標本化の周波数
RATE = 16000


class FakeExtractor:
    def __init__(self, name: str = "input_values", mask: bool = True):
        # 入力の名前と, 注意のマスクを使うか
        self.model_input_names = [name, "attention_mask"]
        self.return_attention_mask = mask
        self.sampling_rate = RATE

    def __call__(
        self, samples: np.ndarray, sampling_rate: int, return_tensors: str,
        padding: Optional[str] = None, max_length: Optional[int] = None,
        truncation: Optional[bool] = None,
        return_attention_mask: Optional[bool] = None
    ) -> dict[str, np.ndarray]:
        """
        音声を 3 倍にして決まった長さに埋めるか切る関数 (transformers の
        呼び方をまねる. input_features では (4, 10) を返す)

        Parameters
        ----------
        samples: np.ndarray
            (サンプル数,) のサンプル
        sampling_rate: int
            標本化の周波数
        return_tensors: str
            np だけを受ける
        padding: Optional[str] = None
            max_length か None
        max_length: Optional[int] = None
            埋めるか切るサンプル数
        truncation: Optional[bool] = None
            長い音声を切るか
        return_attention_mask: Optional[bool] = None
            マスクも返すか

        Returns
        ----------
        encoded: dict[str, np.ndarray]
            件数の軸を前に付けた配列
        """
        # 特徴は行ごとに値の違う (4, 10)
        assert samples.ndim == 1 and sampling_rate == RATE
        if self.model_input_names[0] == "input_features":
            rows = np.arange(4, dtype=np.float32)[:, None]
            encoded = {"input_features": np.repeat(rows, 10, axis=1)[None]}
            return encoded
        values = samples * 3
        mask = np.ones(len(values), dtype=np.int32)
        if padding == "max_length" and max_length is not None:
            values = np.pad(
                values[:max_length], (0, max(max_length - len(values), 0))
            )
            mask = (np.arange(max_length) < len(samples)).astype(np.int32)
        encoded = {"input_values": values[None].astype(np.float32)}
        if return_attention_mask:
            encoded["attention_mask"] = mask[None]

        return encoded


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """
    transformers の代わりに偽の feature extractor を読み込ませたアプリの
    クライアントを作る関数 (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    hub: dict[str, Any]
        client (トークンを送るクライアント) と, extractor (読み込ませる
        偽の feature extractor. 差し替えられる)
    """
    # 偽の AutoFeatureExtractor と, 空にした読み込みのキャッシュ (revision
    # はハッシュに固定できたことにする)
    hub: dict[str, Any] = {"extractor": FakeExtractor()}

    def from_pretrained(model: str, **kwargs: Any) -> FakeExtractor:
        extractor: FakeExtractor = hub["extractor"]
        return extractor

    module = types.ModuleType("transformers")
    module.AutoFeatureExtractor = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    module.__version__ = "9.9.9"  # type: ignore
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(audioprep, "EXTRACTOR_CACHE", {})
    monkeypatch.setattr(
        textunits, "pinned_revision", lambda *args: "c" * 40
    )
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    hub["client"] = TestClient(app, headers={"x-fathom-token": TOKEN})

    return hub


def write_sounds(root: Path) -> None:
    """
    2 つのラベルの 8 kHz の短い音声のフォルダを書く関数 (0.25 秒)

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    None
    """
    # クラスごとに 3 件の 16 bit の PCM の WAVE
    for label, pitch in (("cat", 440), ("dog", 220)):
        (root / label).mkdir(parents=True)
        for index in range(3):
            times = np.arange(2000) / 8000
            tone = 0.5 * np.sin(2 * np.pi * pitch * times)
            numbers = np.round(tone * 32767).astype("<i2")
            with wave.open(str(root / label / f"{index}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(8000)
                out.writeframes(numbers.tobytes())


def recipe_of(step: dict[str, Any]) -> dict[str, Any]:
    """
    周波数をそろえてから学習済みのモデルの特徴の抽出をかけるレシピを返す関数

    Parameters
    ----------
    step: dict[str, Any]
        学習済みのモデルの特徴の抽出の手順

    Returns
    ----------
    recipe: dict[str, Any]
        分類のレシピ (分けない)
    """
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "resample", "rate": RATE},
            {"op": "mix_channels", "channels": 1}, step,
        ],
        "split": {"method": "none"},
    }

    return recipe


def test_extractor_preview_and_hints(
    hub: dict[str, Any], tmp_path: Path
) -> None:
    """
    学習済みのモデルの特徴の抽出の後が音声ではなく特徴として出ることと, 書き
    出した後のモデルを組むときの数に使ったモデルの名前と版が渡ることを
    確かめる関数

    Parameters
    ----------
    hub: dict[str, Any]
        クライアントと偽の feature extractor
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("PIL.Image")
    client: TestClient = hub["client"]
    write_sounds(tmp_path / "sounds")
    sid = client.post(
        "/api/sources", json={"path": str(tmp_path / "sounds")}
    ).json()["id"]

    # マスクを書く波形のモデル: 後は (2, サンプル数) で, 鳴らさない. 0 行目の
    # 波形と, パディングでない秒 (0.25 秒) とモデルの名前と版
    step = {
        "op": "pretrained_feature_extractor", "model": "org/wave",
        "seconds": 0.5,
    }
    shown = client.post(f"/api/sources/{sid}/item_preview", json={
        "recipe": recipe_of(step), "count": 2,
    })
    assert shown.status_code == 200, shown.text
    item = shown.json()["items"][0]
    assert item["shape"] == [2, 8000]
    after = item["after"]
    assert "src" not in after
    assert after["features"] == {
        "model": "org/wave", "revision": "c" * 40, "sampling_rate": RATE,
        "local": False,
    }
    assert after["waveform"]["channels"] == 1
    assert after["waveform"]["seconds"] == pytest.approx(0.5)
    assert max(after["waveform"]["waveform"]["max"]) == pytest.approx(1.0)
    assert after["valid_seconds"] == pytest.approx(0.25)
    assert "src" in item["before"]

    # 書き出すと, input_values と attention_mask の行と, 最初の入力の
    # feature_extractor
    exported = client.post(f"/api/sources/{sid}/export", json={
        "recipe": recipe_of(step), "name": "sounds",
    })
    assert exported.status_code == 200, exported.text
    inputs = exported.json()["hints"]["inputs"]
    assert [entry["name"] for entry in inputs] == [
        "input_values", "attention_mask",
    ]
    assert [entry["row"] for entry in inputs] == [0, 1]
    assert inputs[0]["feature_extractor"] == {
        "model": "org/wave", "revision": "c" * 40,
    }
    assert "feature_extractor" not in inputs[1]
    assert "local" not in inputs[0]

    # メルスペクトログラムのような特徴: 画像にし, 入力は 1 つでも名前と版
    hub["extractor"] = FakeExtractor("input_features", mask=False)
    step = {"op": "pretrained_feature_extractor", "model": "org/whisper"}
    shown = client.post(f"/api/sources/{sid}/item_preview", json={
        "recipe": recipe_of(step), "count": 2,
    })
    assert shown.status_code == 200, shown.text
    item = shown.json()["items"][0]
    assert item["shape"] == [4, 10]
    assert item["after"]["image"].startswith("data:image/png;base64,")
    assert "waveform" not in item["after"]
    exported = client.post(f"/api/sources/{sid}/export", json={
        "recipe": recipe_of(step), "name": "mel", "overwrite": True,
    })
    assert exported.status_code == 200, exported.text
    inputs = exported.json()["hints"]["inputs"]
    assert [entry["name"] for entry in inputs] == ["input_features"]
    assert inputs[0]["feature_extractor"]["model"] == "org/whisper"


def test_wave_needs_seconds(hub: dict[str, Any], tmp_path: Path) -> None:
    """
    波形をそのまま受ける学習済みのモデル (wav2vec 2.0 など) で秒数を書かない
    と, 1 件ごとの前処理を試したときに, 「そろえる長さ (秒)」を決める
    よう ML-EDA の文で 422 を返すことを確かめる関数

    Parameters
    ----------
    hub: dict[str, Any]
        クライアントと偽の feature extractor
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # マスクを使わない波形のモデル (wav2vec2-base と同じ)
    client: TestClient = hub["client"]
    hub["extractor"] = FakeExtractor(mask=False)
    write_sounds(tmp_path / "sounds")
    sid = client.post(
        "/api/sources", json={"path": str(tmp_path / "sounds")}
    ).json()["id"]
    step = {"op": "pretrained_feature_extractor", "model": "org/wave"}
    shown = client.post(f"/api/sources/{sid}/item_preview", json={
        "recipe": recipe_of(step), "count": 2,
    })
    assert shown.status_code == 422, shown.text
    detail = shown.json()["detail"]
    assert "波形をそのまま受けるので" in detail
    assert "「そろえる長さ (秒)」" in detail

    # 画面が引数の欄の下に出す説明も, 波形のモデルに秒数が要ることを書く
    info = client.get("/api/info").json()
    extractor = next(item for item in info["item_steps"]
                     if item["op"] == "pretrained_feature_extractor")
    assert "波形をそのまま受けるモデルだけ" in extractor["params"]["seconds"]


def test_features_view() -> None:
    """
    特徴の 1 件の見せ方 (マスクの無い波形, 長い特徴の向きと間引き) を
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pytest.importorskip("PIL.Image")
    import base64
    import io

    from PIL import Image

    # マスクを書かない波形は (サンプル数,) のまま描き, 秒は残さない
    state = {"model": "m", "revision": "main", "sampling_rate": 4}
    view = features_view(np.array([0, 2, -4, 1], np.float32), state)
    assert view["waveform"]["seconds"] == pytest.approx(1.0)
    assert min(view["waveform"]["waveform"]["min"]) == pytest.approx(-1.0)
    assert "valid_seconds" not in view and "image" not in view

    # (時間, 周波数) の特徴は時間を横にし, 横は FEATURE_COLUMNS 列まで. 0 行
    # 目 (低い周波数) は下
    features = np.zeros((FEATURE_COLUMNS * 2, 8), np.float32)
    features[:, 0] = 1.0
    view = features_view(features, state)
    data = base64.b64decode(view["image"].split(",", 1)[1])
    picture = np.asarray(Image.open(io.BytesIO(data)))
    assert picture.shape == (8, FEATURE_COLUMNS)
    assert picture[-1].min() == 255 and picture[0].max() == 0

    # 3 次元以上は名前と版だけ
    view = features_view(np.zeros((2, 3, 4), np.float32), state)
    assert set(view) == {"features"}


def test_local_model(tmp_path: Path) -> None:
    """
    手元のディレクトリのモデルの見分け方 (絶対パス, ./ ../ ~ で始まる
    パス, 今あるディレクトリ) と, 入力への印を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # パスの形か, 今あるディレクトリなら手元
    for model in ("/models/w", "./w", "../w", "~/w", str(tmp_path)):
        assert is_local_model(model)
    assert not is_local_model("openai/whisper-tiny")
    assert not is_local_model(None)

    # 手元のモデルを持つ入力にだけ local
    inputs = mark_local([
        {"name": "input_values",
         "feature_extractor": {"model": "./w", "revision": None}},
        {"name": "attention_mask"},
    ])
    assert inputs[0]["local"] is True and "local" not in inputs[1]
    # 学習済みのモデルの画像の前処理 (画像の説明文) も同じ
    images = mark_local([
        {"name": "pixel_values",
         "image_processor": {"model": "./vit", "revision": None}},
    ])
    assert images[0]["local"] is True


def test_hints_image_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習済みのモデルの画像の前処理で書き出したデータセットの, モデルを組む
    ときの数が image_processor の名前と版を入力に渡すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # ML-EDA の model_inputs が画像の前処理のデータセットに返す形
    source = {"model": "nlpconnect/vit-gpt2-image-captioning",
              "revision": "c" * 40}
    model = {
        "inputs": [{"name": "pixel_values", "shape": [None, 3, 224, 224],
                    "dtype": "float32", "image_processor": source}],
        "outputs": None,
    }
    monkeypatch.setattr(api.ml_eda, "model_inputs", lambda *a, **k: model)
    hints = api.model_hints(tmp_path, {})
    assert hints["inputs"] == [{
        "name": "pixel_values", "shape": [3, 224, 224], "dtype": "float32",
        "image_processor": source,
    }]
    hub = mark_local([
        {"name": "input_ids", "tokenizer": {"model": "org/bert"}}
    ])
    assert "local" not in hub[0]
