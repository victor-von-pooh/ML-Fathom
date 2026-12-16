"""
登録の前の確認 (/api/check) が, メモリに載らない表と, 1 件ごとの前処理の
上限 (画像の辺, 点の数, 音声の長さ) を超える件について, どの上限かと直し方を
出し, その直し方で直したデータは登録できることを確認するテスト.
問題の設定から始めるときも, 同じ文で断るか通知することを確かめる
"""
import struct
import wave
import zlib
from pathlib import Path
from typing import Any

import ml_quest
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from PIL import Image
from samples import FORECAST_SAMPLE

from ml_fathom import api
from ml_fathom.app import create_app

# テストで使うトークン
TOKEN = "test-token"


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


def check(client: TestClient, path: Path) -> dict[str, Any]:
    """
    登録の前の確認を呼ぶ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        場所

    Returns
    ----------
    body: dict[str, Any]
        確認の結果
    """
    response = client.post("/api/check", json={"path": str(path)})
    assert response.status_code == 200
    body: dict[str, Any] = response.json()

    return body


def register(client: TestClient, path: Path) -> None:
    """
    場所を登録し, 登録できたことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        場所

    Returns
    ----------
    None
    """
    response = client.post("/api/sources", json={"path": str(path)})
    assert response.status_code == 201, response.text


def write_csv(path: Path, rows: int) -> Path:
    """
    数の列が 2 つの CSV を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    rows: int
        行の数

    Returns
    ----------
    path: Path
        書いた場所
    """
    lines = ["a,b", *(f"{index},{index * 2}" for index in range(rows))]
    path.write_text("\n".join(lines) + "\n", "utf-8")

    return path


def write_image(path: Path, width: int, height: int) -> Path:
    """
    1 色の PNG を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    width: int
        幅
    height: int
        高さ

    Returns
    ----------
    path: Path
        書いた場所
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (width, height), 128).save(path)

    return path


def write_wave(path: Path, rate: int, seconds: int) -> Path:
    """
    無音の 16 bit, 1 チャンネルの WAVE を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    rate: int
        標本化の周波数
    seconds: int
        長さ (秒)

    Returns
    ----------
    path: Path
        書いた場所
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"\0\0" * rate * seconds)

    return path


def write_ply(path: Path, points: int, count: int) -> Path:
    """
    ASCII の PLY を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    points: int
        ヘッダーに書く点の数
    count: int
        本文に書く点の数

    Returns
    ----------
    path: Path
        書いた場所
    """
    header = [
        "ply", "format ascii 1.0", f"element vertex {points}",
        "property float x", "property float y", "property float z",
        "end_header",
    ]
    body = [f"{index} {index % 3} {index % 5}" for index in range(count)]
    path.write_text("\n".join(header + body) + "\n", "ascii")

    return path


def test_memory_over(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    メモリの目安がこの PC のメモリを超える表は, 理由と直し方を返して読め
    ないとし, 直し方の大きさにした表は登録できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        メモリの量の差し替え

    Returns
    ----------
    None
    """
    # メモリを 1000 バイトとみなす. 少ない側の目安 (2 倍) が超える表は断る
    monkeypatch.setattr(api, "total_memory", lambda: 1000)
    large = write_csv(tmp_path / "large.csv", 120)
    size = large.stat().st_size
    assert size * api.MEMORY_FACTORS[0] > 1000
    body = check(client, large)
    assert body["readable"] is False and body["loader"] is None
    assert body["seconds"] is None and body["notes"] == []
    assert body["reason"] == (
        f"large.csv は {size} B あり、読むのにメモリを "
        f"{api.bytes_text(size * 2)}〜{api.bytes_text(size * 4)} ほど"
        "使います。この PC のメモリ (1000 B) に載らない"
        "ので読めません。使う列だけを残すか、行を分けて、1 つのファイルを "
        "250 B 以下にしてから選び直してください。pandas なら、read_csv の "
        "usecols で使う列を選び、chunksize で行を分けて読んで、to_csv で"
        "書き出せます。"
    )

    # 直し方のとおり 250 B 以下に分けた表は読めて, 登録できる
    small = write_csv(tmp_path / "small.csv", 20)
    assert small.stat().st_size <= 250
    body = check(client, small)
    assert body["readable"] is True and body["reason"] is None
    register(client, small)

    # メモリの量が分からなければ断らない
    monkeypatch.setattr(api, "total_memory", lambda: None)
    assert check(client, large)["readable"] is True


def test_memory_text() -> None:
    """
    メモリの量と大きさの言い方を確かめる関数

    Returns
    ----------
    None
    """
    total = api.total_memory()
    assert total is None or total > 0
    assert api.bytes_text(16 * 1024 ** 3) == "16.0 GB"
    assert api.bytes_text(1536 * 1024) == "1.5 MB"
    assert api.bytes_text(999) == "999 B"
    assert api.number_text(1_000_000) == "100 万"
    assert api.number_text(1_000_001) == "1000001"
    assert api.with_unit(1_000_000, "点") == "100 万点"
    assert api.with_unit(4096, "画素") == "4096 画素"


def test_image_over(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    辺が 4096 画素を超える画像を含むフォルダに, どの上限かと直し方を出し,
    縮めた画像のフォルダは通知なしで登録できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        調べる数の差し替え

    Returns
    ----------
    None
    """
    # 1 枚だけ超えるなら名前と大きさを出す
    photos = tmp_path / "photos"
    write_image(photos / "a" / "big.png", 4097, 2)
    write_image(photos / "a" / "small.png", 8, 8)
    write_image(photos / "b" / "other.png", 8, 8)
    body = check(client, photos)
    assert body["readable"] is True
    assert body["notes"] == [
        "big.png は辺が 4096 画素を超えています (4097×2 画素)。1 件ごとの"
        "前処理で扱える辺は 4096 画素までです。macOS のプレビューや GIMP "
        "などで、辺を 4096 画素以下に縮めるか切り分けてから選び直して"
        "ください。"
    ]

    # 2 枚なら数と例. 全部を見ていなければ, 調べた数を添える
    write_image(photos / "b" / "tall.png", 2, 5000)
    notes = check(client, photos)["notes"]
    assert len(notes) == 1
    assert notes[0].startswith("画像 2 枚は辺が 4096 画素を超えています (例: ")
    monkeypatch.setattr(api, "LIMIT_FILES", 1)
    photo = tmp_path / "one"
    write_image(photo / "a" / "big.png", 4097, 2)
    write_image(photo / "b" / "big.png", 4097, 2)
    notes = check(client, photo)["notes"]
    assert notes[0].startswith(
        "先頭の 1 枚だけを調べて、そのうち 1 枚は辺が 4096 画素を超えて"
        "います (例: big.png は 4097×2 画素)。ほかの画像は調べていません。"
        "1 件ごとの前処理で扱える辺は 4096 画素までです。"
    )

    # 直し方のとおり 4096 画素に縮めると, 通知は出ずに登録できる
    for path in (photos / "a" / "big.png", photos / "b" / "tall.png"):
        write_image(path, 16, 16)
    body = check(client, photos)
    assert body["readable"] is True and body["notes"] == []
    register(client, photos)


def write_png_header(path: Path, width: int, height: int) -> Path:
    """
    ヘッダー (IHDR) だけの PNG を書く関数

    画素を持たないので, 大きな幅と高さでもファイルは小さい

    Parameters
    ----------
    path: Path
        書く場所
    width: int
        幅
    height: int
        高さ

    Returns
    ----------
    path: Path
        書いた場所
    """
    def chunk(name: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(name + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + name + data + struct.pack(
            ">I", crc
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")
    )

    return path


def test_huge_image(client: TestClient, tmp_path: Path) -> None:
    """
    Pillow が開かない画素の多すぎる画像も, 辺の上限を超えた件として
    画素の数を添えて出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 30000×30000 (9 億画素) は Pillow の画素の数の上限を超える
    huge = write_png_header(tmp_path / "huge" / "a" / "huge.png", 30000, 30000)
    notes = check(client, huge.parent.parent)["notes"]
    assert notes == [
        "huge.png は辺が 4096 画素を超えています (約 9.0 億画素)。1 件ごとの"
        "前処理で扱える辺は 4096 画素までです。macOS のプレビューや GIMP "
        "などで、辺を 4096 画素以下に縮めるか切り分けてから選び直して"
        "ください。"
    ]
    assert api.huge_text(float("inf")) == "画素がとても多い画像"


def test_points_over(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    点が 100 万点を超える点群に, どの上限かと直し方を出し, 間引いた点群は
    通知なしで登録できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限の差し替え

    Returns
    ----------
    None
    """
    # PLY はヘッダーの点の数で比べる
    cloud = write_ply(tmp_path / "scan.ply", 2_000_000, 10)
    body = check(client, cloud)
    assert body["readable"] is True
    assert body["notes"] == [
        "scan.ply は点が 100 万点を超えています (200 万点)。1 件ごとの"
        "前処理で扱える点は 100 万点までです。CloudCompare などで、100 万点"
        "以下に間引くか範囲ごとに分けてから選び直してください。"
    ]

    # 直し方のとおり間引くと, 通知は出ずに登録できる
    write_ply(cloud, 10, 10)
    body = check(client, cloud)
    assert body["readable"] is True and body["notes"] == []
    register(client, cloud)

    # .xyz は行の数で比べる (上限を小さくして確かめる)
    monkeypatch.setitem(api.STEP_LIMITS, "points", 5)
    rows = tmp_path / "rows.xyz"
    rows.write_text("".join(f"{i} 0 0\n" for i in range(7)), "ascii")
    notes = check(client, rows)["notes"]
    assert notes[0].startswith("rows.xyz は点が 5 点を超えています (7 点)。")


def test_audio_over(client: TestClient, tmp_path: Path) -> None:
    """
    600 秒を超える音声に, どの上限かと直し方を出し, 分けた音声は通知なしで
    登録できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小さいファイルで済むよう, 周波数を低くした長い音声
    sound = write_wave(tmp_path / "long.wav", 100, 601)
    body = check(client, sound)
    assert body["readable"] is True
    assert body["notes"] == [
        "long.wav は長さが 600 秒を超えています (601 秒)。1 件ごとの前処理"
        "で扱える長さは 600 秒までです。Audacity などで 600 秒以下の"
        "ファイルに分けてから選び直してください (ffmpeg なら ffmpeg -i "
        "元.wav -f segment -segment_time 600 分けた_%03d.wav)。"
    ]

    # 直し方のとおり 600 秒以下に分けると, 通知は出ずに登録できる
    write_wave(sound, 100, 600)
    body = check(client, sound)
    assert body["readable"] is True and body["notes"] == []
    register(client, sound)


def test_table_without_limits(client: TestClient, tmp_path: Path) -> None:
    """
    表と, 上限の内に収まる中身には, 上限の通知を出さないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 表は 1 件ごとの前処理が無いので調べない
    table = write_csv(tmp_path / "table.csv", 5)
    assert check(client, table)["notes"] == []
    assert api.item_limit_notes(table, "csv") == []


def forecast_problem(tmp_path: Path) -> tuple[Path, Path]:
    """
    総菜の見本の問題の設定に, 日々の売れた数の表を入れて保存する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    paths: tuple[Path, Path]
        problem.yaml を持つディレクトリと, 入れた表
    """
    # 見本の問題が使う列を持つ, 20 日 × 1 店 × 1 品の表
    rows = [
        {"date": day.strftime("%Y-%m-%d"), "store": 1, "item": 1,
         "sales": 10 + day.day_of_week, "temperature_forecast": 15.0,
         "promo": 0, "customers": 30}
        for day in pd.date_range("2025-01-01", periods=20)
    ]
    data = tmp_path / "sozai.csv"
    pd.DataFrame(rows).to_csv(data, index=False)
    problem = ml_quest.attach_data(example_problem(FORECAST_SAMPLE), data)
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    paths = (path, data)

    return paths


def image_problem(tmp_path: Path, images: Path) -> Path:
    """
    作るものが画像の問題の設定に, 画像のフォルダを入れて保存する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    images: Path
        画像のフォルダ

    Returns
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    """
    # 見本の問題の設定から, 役割と出力だけを画像の生成に変える
    problem = example_problem(FORECAST_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    for key, value in [("role", "generate"), ("unit", "row"),
                       ("output", "image"), ("target.source", "self"),
                       ("target.kind", "image"), ("method", "scratch"),
                       ("what", "似た見本"), ("item", "1 件"),
                       ("baseline", "手で作る"),
                       ("evaluation.metric", "loss"),
                       ("evaluation.link", "見本で確かめる")]:
        problem = ml_quest.answer(problem, f"{ml_quest.PART}.{key}", value)
    problem = ml_quest.attach_data(problem, str(images))
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)

    return path


def test_problem_memory_over(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の設定から始めるときも, メモリに載らない表は読まずに, 登録の前の
    確認と同じ理由と直し方で断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        メモリの量の差し替え

    Returns
    ----------
    None
    """
    # メモリを 1000 バイトとみなすと, 入れた表は載らない
    path, data = forecast_problem(tmp_path)
    monkeypatch.setattr(api, "total_memory", lambda: 1000)
    reason = check(client, data)["reason"]
    assert reason is not None and "この PC のメモリ" in reason

    # 読まずに 422 で断り, 文は登録の前の確認と同じ. 登録もしない
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    assert response.json()["detail"] == reason
    assert client.get("/api/sources").json() == []

    # メモリに載るなら始められる
    monkeypatch.setattr(api, "total_memory", lambda: None)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    assert not any("メモリ" in note for note in response.json()["notes"])


def test_problem_image_over(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定から始めるときも, 1 件ごとの前処理の上限を超える件があれば,
    登録の前の確認と同じ文を通知に足し, 問題のカードにも残すことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 辺が 4097 画素の画像が 1 枚だけ混ざったフォルダ
    images = tmp_path / "images"
    for index in range(3):
        write_image(images / f"{index}.png", 8, 8)
    write_image(images / "big.png", 4097, 2)
    expected = check(client, images)["notes"]
    over = [note for note in expected if note.startswith("big.png は")]
    assert len(over) == 1

    # 始められて, 同じ文が, 返事の notes と登録したデータの problem_notes
    # にある
    path = image_problem(tmp_path, images)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    body = response.json()
    assert over[0] in body["notes"]
    sources = client.get("/api/sources").json()
    source = next(
        item for item in sources if item["id"] == body["source"]["id"]
    )
    assert over[0] in source["problem_notes"]

    # 上限の内に直せば, 上限の通知は出ない
    write_image(images / "big.png", 8, 8)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    assert not any("4096 画素" in note for note in response.json()["notes"])
