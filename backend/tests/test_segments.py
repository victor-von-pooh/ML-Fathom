import wave
from pathlib import Path

import ml_eda
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_fathom.app import create_app
from ml_fathom.segment_target import target_segments

# テストで使うトークン
TOKEN = "test-token"

# 試す音声の標本化の周波数
RATE = 8000


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークンを送るクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-fathom-token": TOKEN})

    return client


def write_wave(path: Path, seconds: float) -> None:
    """
    正弦波の 1 チャンネルの 16 bit の PCM の WAVE を保存する関数

    Parameters
    ----------
    path: Path
        保存する場所
    seconds: float
        長さ (秒)

    Returns
    ----------
    None
    """
    # 440 Hz の正弦波を半分の大きさで
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(int(seconds * RATE)) / RATE
    tone = (0.5 * np.sin(2 * np.pi * 440 * times) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(tone.tobytes())


def write_calls(root: Path) -> Path:
    """
    2 秒の音声 10 個と区間の表を置いたフォルダを作る関数

    区間は全ての音声の speech と, 奇数番目の音声の music. 長さを超える
    区間が 1 行と, 音声の無い行が 1 行ある

    Parameters
    ----------
    root: Path
        作るフォルダ

    Returns
    ----------
    root: Path
        作ったフォルダ
    """
    # 音声と区間の表
    rows = ["file_name,start,end,label"]
    for number in range(10):
        write_wave(root / f"c{number}.wav", 2.0)
        rows.append(f"c{number}.wav,0.1,0.8,speech")
        if number % 2:
            rows.append(f"c{number}.wav,0.5,1.2,music")
    rows.append("c3.wav,1.5,2.4,speech")
    rows.append("gone.wav,0.1,0.2,speech")
    (root / "segments.csv").write_text("\n".join(rows) + "\n")

    return root


def segment_recipe(item_steps: list[dict]) -> dict:
    """
    列 segments を目的変数にし, 刻みの秒 0.1 の区間の正解の手順を置いた
    レシピを作る関数

    Parameters
    ----------
    item_steps: list[dict]
        1 件ごとの前処理

    Returns
    ----------
    recipe: dict
        バージョン 1 のレシピ
    """
    recipe = {
        "format_version": 1, "target": "segments", "task": "none",
        "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
        "item_steps": item_steps,
        "target_steps": [{"op": "segment_frames", "step": 0.1}],
    }

    return recipe


def test_segments_findings(client: TestClient, tmp_path: Path) -> None:
    """
    区間の表のある音声のフォルダを入れると, 列 segments ができ, 分析の
    結果の概要に区間の列の名前が出ることと, 長さを超える区間と音声の無い
    行が気付きに出ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区間の列と 2 つの気付き
    root = write_calls(tmp_path / "calls")
    source = client.post("/api/sources", json={"path": str(root)})
    assert source.status_code == 201, source.text
    sid = source.json()["id"]
    profile = client.get(f"/api/sources/{sid}/profile").json()
    assert "segments" in profile["columns"]
    assert profile["summary"]["segments_column"] == ml_eda.SEGMENTS_COLUMN
    found = {item["code"]: item for item in profile["findings"]}
    assert found["segments_over_length"]["severity"] == "info"
    assert "c3.wav" in found["segments_over_length"]["message"]
    assert found["missing_segment_audio"]["severity"] == "warning"
    assert "gone.wav" in found["missing_segment_audio"]["message"]

    # 区間の表の無いフォルダは, 区間の列の名前を出さない
    other = tmp_path / "plain"
    for number in range(2):
        write_wave(other / f"p{number}.wav", 1.0)
    plain = client.post("/api/sources", json={"path": str(other)}).json()
    profile = client.get(f"/api/sources/{plain['id']}/profile").json()
    assert profile["summary"]["segments_column"] is None

    # 刻みの秒の欄に出す下限は ML-EDA の下限
    steps = {
        item["op"]: item for item in client.get("/api/info").json()[
            "target_steps"
        ]
    }
    assert steps["segment_frames"]["minimums"] == {
        "step": ml_eda.SEGMENT_MIN_STEP
    }
    assert steps["pretrained_tokenizer"]["minimums"] == {}


@pytest.mark.parametrize(("table", "words"), [
    ("file_name,start,end,label\nb0.wav,x,0.3,speech\n", "秒の数でない行"),
    ("file_name,start,end,label\nb0.wav,0.5,0.2,speech\n", "b0.wav"),
    ("file,start,end,label\nb0.wav,0.1,0.2,speech\n", "列 file_name"),
])
def test_unreadable_segments(
    client: TestClient, tmp_path: Path, table: str, words: str
) -> None:
    """
    区間の表に読めない行があると, 何が悪いかを書いた ML-EDA の文が入れる
    ときの 422 にそのまま出ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    table: str
        区間の表の中身
    words: str
        文に入る言葉

    Returns
    ----------
    None
    """
    # 読めない行の文 (画面は入れる欄の下にそのまま出す)
    root = tmp_path / "bad"
    for number in range(3):
        write_wave(root / f"b{number}.wav", 1.0)
    (root / "segments.csv").write_text(table)
    response = client.post("/api/sources", json={"path": str(root)})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "区間の表 segments.csv" in detail and words in detail


def test_export_segments(client: TestClient, tmp_path: Path) -> None:
    """
    区間の正解の手順で書き出すと, モデルを組むときの数に区間のクラス, 刻みの
    秒, そろえた秒数, 刻みの数が出ることと, 長さをそろえる手順が無ければ
    ML-EDA の直し方の文で止まることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 長さをそろえる手順が無いと, 置き方を書いて止まる
    root = write_calls(tmp_path / "calls")
    sid = client.post("/api/sources", json={"path": str(root)}).json()["id"]
    response = client.post(f"/api/sources/{sid}/export", json={
        "recipe": segment_recipe([{"op": "resample", "rate": RATE}]),
        "name": "short",
    })
    assert response.status_code == 422
    assert "長さの統一" in response.json()["detail"]

    # 刻みの秒が下限より細かいと, ML-EDA の直し方の文で止まる
    fine = segment_recipe([
        {"op": "resample", "rate": RATE},
        {"op": "fix_length", "seconds": 2.0},
    ])
    fine["target_steps"] = [{"op": "segment_frames", "step": 0.001}]
    response = client.post(f"/api/sources/{sid}/export", json={
        "recipe": fine, "name": "fine",
    })
    assert response.status_code == 422
    assert f"{ml_eda.SEGMENT_MIN_STEP} 秒以上" in response.json()["detail"]

    # 2 秒にそろえて 0.1 秒で刻むと 20 刻み. クラスは名前の順
    response = client.post(f"/api/sources/{sid}/export", json={
        "recipe": segment_recipe([
            {"op": "resample", "rate": RATE},
            {"op": "fix_length", "seconds": 2.0},
        ]),
        "name": "calls",
    })
    assert response.status_code == 200, response.text
    hints = response.json()["hints"]
    assert hints["outputs"] == 2
    assert hints["target_segments"] == {
        "column": "segments", "classes": ["music", "speech"], "step": 0.1,
        "seconds": 2.0, "frames": 20,
    }
    assert "target_text" not in hints


def test_target_segments_from_model_inputs() -> None:
    """
    区間の正解の様子を ML-EDA の model_inputs の値だけで作ることと, 区間の
    正解の手順で書き出していないものは None にすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 刻みの秒, そろえた秒数, 刻みの数は model_inputs の target_segments
    model = {
        "target_kind": "segments", "target": ml_eda.SEGMENTS_COLUMN,
        "classes": ["speech"],
        "target_segments": {"step": 0.02, "seconds": 3.0, "frames": 150},
    }
    assert target_segments(model) == {
        "column": "segments", "classes": ["speech"], "step": 0.02,
        "seconds": 3.0, "frames": 150,
    }

    # 刻みの値が無ければ値を空にしてクラスだけを出す
    bare = {key: value for key, value in model.items()
            if key != "target_segments"}
    assert target_segments(bare) == {
        "column": "segments", "classes": ["speech"], "step": None,
        "seconds": None, "frames": None,
    }

    # 正解の文の手順で書き出したもの
    assert target_segments({"target_kind": "text"}) is None
