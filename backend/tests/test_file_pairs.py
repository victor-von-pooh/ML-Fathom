"""
画像どうし, 音声どうし, 写真と音, 写真と点群のファイルの組を, クラスでなく組とし
て読み直して書き出すことのテスト
"""
import io
import shutil
import wave
from collections.abc import Callable
from pathlib import Path

import ml_eda
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml_fathom.app import create_app
from ml_fathom.items import AUDIO_SECONDS

# テストで使うトークン
TOKEN = "test-token"

# 組の数と, 音声のサンプリング周波数
COUNT = 12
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


def write_pictures(root: Path) -> Path:
    """
    同じ模様の, 暗い画像と明るい画像を, 2 つのフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    root: Path
        書いたフォルダ. 先頭の件は相手が無い
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        pixels = rng.integers(0, 100, (8, 8, 3), dtype=np.uint8)
        for name, more in (("dark", 0), ("sharp", 100)):
            if index == 0 and more:
                continue
            (root / name).mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels + np.uint8(more)).save(
                root / name / f"{index:03}.png"
            )

    return root


def write_sounds(root: Path, seconds: float = 0.1) -> Path:
    """
    混ざった音と, 元の 1 つの音を, 2 つのフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    seconds: float = 0.1
        長さ

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        voice = rng.integers(-9000, 9000, int(RATE * seconds), dtype=np.int16)
        for name, values in (("mix", voice // 2), ("voice", voice)):
            (root / name).mkdir(parents=True, exist_ok=True)
            with wave.open(str(root / name / f"{index:03}.wav"), "wb") as (
                stream
            ):
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(RATE)
                stream.writeframes(values.astype("<i2").tobytes())

    return root


def codes(client: TestClient, sid: str) -> dict[str, str]:
    """
    分析の気付きの文を, コードで引けるようにする関数

    Parameters
    ----------
    client: TestClient
        クライアント
    sid: str
        データの ID

    Returns
    ----------
    found: dict[str, str]
        気付きのコードから文
    """
    profile = client.get(f"/api/sources/{sid}/profile").json()
    found = {item["code"]: item["message"] for item in profile["findings"]}

    return found


def test_read_as_pairs_and_export(
    client: TestClient, tmp_path: Path
) -> None:
    """
    クラスとして登録した画像のフォルダを, 組として読み直し, 手順を足さずに
    書き出せるか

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
    root = write_pictures(tmp_path / "pictures")
    source = client.post("/api/sources", json={"path": str(root)}).json()
    sid = source["id"]
    assert source["target"] == "label"

    assert "クラスとして読みました" in codes(client, sid)["pairable_files"]
    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    assert "materials" not in recipe
    client.put(f"/api/sources/{sid}/recipe", json={"recipe": recipe})

    # 組として読み直すと, クラスの列と前のレシピは無くなる
    changed = client.patch(
        f"/api/sources/{sid}", json={"options": {"folders": "pair"}}
    ).json()
    assert changed["target"] is None
    assert "paired_files" in codes(client, sid)
    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    assert [item["column"] for item in recipe["materials"]] == ["sharp"]
    assert recipe["steps"] == [
        {"op": "filter_rows", "column": "sharp", "compare": "notna"}
    ]
    result = client.post(f"/api/sources/{sid}/export", json={
        "recipe": recipe, "name": "pairs", "overwrite": False
    })
    assert result.status_code == 200, result.text
    dataset = ml_eda.load_dataset(result.json()["path"])
    arrays = dataset.materials("train")
    assert np.allclose(arrays["sharp"] - arrays["x"], 100 / 255, atol=1e-6)


def test_ask_when_folders_look_like_pairs(
    client: TestClient, tmp_path: Path
) -> None:
    """
    同じ名前どうしが似ているフォルダでは, クラスとして読んだことを伝え, クラスと
    決めた後は伝えないか. レシピは, 分け方が変わらなければ残るか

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
    root = write_sounds(tmp_path / "sounds")
    sid = client.post("/api/sources", json={"path": str(root)}).json()["id"]
    assert "クラスとして読みました" in codes(client, sid)["pairable_files"]
    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    client.put(f"/api/sources/{sid}/recipe", json={
        "recipe": {**recipe, "task": "classification"}
    })
    client.patch(
        f"/api/sources/{sid}", json={"options": {"folders": "class"}}
    )
    assert "pairable_files" not in codes(client, sid)
    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    assert recipe["task"] == "classification"


@pytest.mark.parametrize("write", [write_pictures, write_sounds])
def test_other_ways_of_pairs(
    client: TestClient, tmp_path: Path, write: Callable[[Path], Path]
) -> None:
    """
    フォルダごとに種類が違うと決めても組として読めるか. 分け方を変えると, 保存した
    レシピを初めに戻すか. 置き方に合わない分け方は, 理由を返すか

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    write: Callable[[Path], Path]
        画像か音声のフォルダを書く関数

    Returns
    ----------
    None
    """
    base = "/api/sources/" + client.post("/api/sources", json={
        "path": str(write(tmp_path / "data")), "options": {"folders": "pair"}
    }).json()["id"]
    recipe = client.get(f"{base}/recipe").json()
    client.put(f"{base}/recipe", json={"recipe": {
        **recipe, "split": {**recipe["split"], "seed": 7}
    }})
    changed = client.patch(base, json={"options": {"folders": "pair_folder"}})
    assert changed.status_code == 200, changed.text
    assert client.get(f"{base}/recipe").json() == recipe
    rows = client.get(f"{base}/profile").json()["summary"]["rows"]
    assert rows == COUNT
    refused = client.patch(base, json={"options": {"folders": "pair_file"}})
    assert refused.status_code == 422


def test_partner_can_be_seen(client: TestClient, tmp_path: Path) -> None:
    """
    組の相手の画像と音声を, 列の名前で見られるか. 組の相手でない列と, 相手の
    無い件は断るか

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
    options = {"folders": "pair"}
    pictures = client.post("/api/sources", json={
        "path": str(write_pictures(tmp_path / "pictures")), "options": options
    }).json()["id"]
    place = f"/api/sources/{pictures}/items/1"
    first, second = (
        np.asarray(Image.open(io.BytesIO(client.get(place, params=given)
                                         .content)))
        for given in ({}, {"column": "sharp"})
    )
    assert (second == first + 100).all()
    refused = client.get(place, params={"column": "path"})
    assert refused.status_code == 422
    assert "組の相手の列ではありません" in refused.json()["detail"]
    missing = client.get(
        f"/api/sources/{pictures}/items/0", params={"column": "sharp"}
    )
    assert missing.status_code == 404

    # 音声は, 長くても先頭だけを返す
    sounds = client.post("/api/sources", json={
        "path": str(write_sounds(tmp_path / "sounds", AUDIO_SECONDS + 1)),
        "options": options
    }).json()["id"]
    place = f"/api/sources/{sounds}/items/2"
    body = client.get(place, params={"column": "voice"}).json()
    assert body["truncated"] and body["seconds"] == AUDIO_SECONDS
    assert body["duration"] == AUDIO_SECONDS + 1
    audio = client.get(f"{place}/audio", params={"column": "voice"})
    with wave.open(io.BytesIO(audio.content)) as stream:
        assert stream.getnframes() == int(AUDIO_SECONDS * RATE)
    assert client.get(
        f"{place}/audio", params={"column": "path"}
    ).status_code == 422


@pytest.mark.parametrize("main", ["image", "audio"])
def test_partner_of_another_kind_can_be_seen(
    main: str, client: TestClient, tmp_path: Path
) -> None:
    """
    写真と音の組で, 相手を件の種類でなく相手の種類の形で返すか. 画像の相手の音は
    断り, 相手の無い件では無いことを伝えるか

    Parameters
    ----------
    main: str
        1 件ずつのデータにする種類
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip(
        "ml_eda.mixedkinds", reason="種類の違う組を読めない ML-EDA のため"
    )
    root = write_pictures(tmp_path / "pairs")
    # 先頭の音声を消して, 写真だけの件を作る (暗い写真の先頭の件は, 相手が無い)
    write_sounds(root)
    shutil.rmtree(root / "sharp")
    shutil.rmtree(root / "voice")
    (root / "mix" / "000.wav").unlink()
    source = client.post("/api/sources", json={
        "path": str(root), "loader": f"{main}_folder",
        "options": {"folders": "pair"}
    }).json()
    assert source["kind"] == main
    place = f"/api/sources/{source['id']}/items"
    column = {"image": "mix", "audio": "dark"}[main]
    seen = client.get(f"{place}/1", params={"column": column})
    heard = client.get(f"{place}/1/audio", params={"column": column})
    assert seen.status_code == 200, seen.text
    if main == "image":
        assert seen.json()["sample_rate"] == RATE
        assert heard.headers["content-type"] == "audio/wav"
        with wave.open(io.BytesIO(heard.content)) as stream:
            assert stream.getnframes() == int(RATE * 0.1)
        # 相手の無い件は, 中身の代わりに理由を返す
        missing = client.get(f"{place}/0", params={"column": column})
        assert missing.status_code == 404
        # 件そのものは写真のまま
        assert client.get(f"{place}/1").headers["content-type"] == "image/png"
    else:
        with Image.open(io.BytesIO(seen.content)) as picture:
            assert picture.size == (8, 8)
        assert heard.status_code == 422
        assert "音声のデータではありません" in heard.json()["detail"]
        # 件そのものは音声のまま
        assert client.get(f"{place}/1").json()["sample_rate"] == RATE


def test_photo_and_cloud_pairs(client: TestClient, tmp_path: Path) -> None:
    """
    写真と点群の組で, 点群を点の並びの形で返すか. 点の数の違う点群を, 手順を足さ
    ずに書き出せる初めのレシピになるか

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
    kinds = pytest.importorskip(
        "ml_eda.mixedkinds", reason="種類の違う組を読めない ML-EDA のため"
    ).PARTNER_KINDS
    if "pointcloud" not in kinds["image"]:
        pytest.skip("写真と点群の組を読めない ML-EDA のため")
    root = write_pictures(tmp_path / "pairs")
    shutil.rmtree(root / "sharp")
    (root / "scan").mkdir()
    rng = np.random.default_rng(0)
    for index in range(1, COUNT):
        np.savetxt(root / "scan" / f"{index:03}.xyz",
                   rng.random((40 + index, 3)))
    source = client.post("/api/sources", json={
        "path": str(root), "loader": "image_folder",
        "options": {"folders": "pair"}
    }).json()
    sid = source["id"]
    assert source["kind"] == "image"
    place = f"/api/sources/{sid}/items"
    seen = client.get(f"{place}/1", params={"column": "scan"})
    assert seen.status_code == 200, seen.text
    assert seen.json()["count"] == 41
    assert len(seen.json()["points"]) == 41 * 3
    # 件そのものは写真のまま. 相手の無い件は, 中身の代わりに理由を返す
    assert client.get(f"{place}/1").headers["content-type"] == "image/png"
    missing = client.get(f"{place}/0", params={"column": "scan"})
    assert missing.status_code == 404

    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    [material] = recipe["materials"]
    assert (material["kind"], material["column"]) == ("pointcloud", "scan")
    [step] = material["item_steps"]
    assert step["op"] == "sample_points"
    result = client.post(f"/api/sources/{sid}/export", json={
        "recipe": recipe, "name": "clouds", "overwrite": False
    })
    assert result.status_code == 200, result.text
    arrays = ml_eda.load_dataset(result.json()["path"]).materials("train")
    assert arrays["scan"].shape[1:] == (step["points"], 3)


def test_two_photos_and_clouds(client: TestClient, tmp_path: Path) -> None:
    """
    写真どうしの組に点群も並ぶフォルダでは, 点群を読んでいないことを伝え, 種類の違う
    ファイルも足す分け方で読み直すと, 3 つを 1 件にまとめて書き出せるか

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
    every = getattr(ml_eda, "EVERY_WAY", None)
    if every is None:
        pytest.skip("種類の違うファイルも足す分け方の無い ML-EDA のため")
    root = write_pictures(tmp_path / "views")
    (root / "scan").mkdir()
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        np.savetxt(root / "scan" / f"{index:03}.xyz", rng.random((40, 3)))
    sid = client.post("/api/sources", json={
        "path": str(root), "loader": "image_folder",
        "options": {"folders": "pair"}
    }).json()["id"]
    assert ml_eda.EVERY_NAME in codes(client, sid)["unread_partners"]
    changed = client.patch(
        f"/api/sources/{sid}", json={"options": {"folders": every}}
    )
    assert changed.status_code == 200, changed.text
    assert "unread_partners" not in codes(client, sid)
    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    assert {item["column"]: item["kind"] for item in recipe["materials"]} == {
        "sharp": "image", "scan": "pointcloud"
    }
    result = client.post(f"/api/sources/{sid}/export", json={
        "recipe": recipe, "name": "views", "overwrite": False
    })
    assert result.status_code == 200, result.text
    arrays = ml_eda.load_dataset(result.json()["path"]).materials("train")
    assert [arrays[name].shape[1:] for name in ("x", "sharp", "scan")] == [
        (3, 8, 8), (3, 8, 8), (40, 3)
    ]


def test_folder_ways_match_the_screen() -> None:
    """
    画面が選択肢に出す「フォルダの分け方」の値と名前が, ML-EDA と同じか

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画面の選択肢は frontend の LoaderOptions.tsx の FOLDER_CHOICES
    screen = Path(__file__).parents[2] / (
        "frontend/src/features/source/LoaderOptions.tsx"
    )
    text = screen.read_text(encoding="utf-8")
    ways = {**ml_eda.FOLDER_WAYS}
    if hasattr(ml_eda, "EVERY_WAY"):
        # 画像か音声の組に, 種類の違うファイルも足す分け方 (EVERY_CHOICE)
        ways[ml_eda.EVERY_WAY] = ml_eda.EVERY_NAME
    for value, name in ways.items():
        assert f"['{value}', '{name}']" in text
