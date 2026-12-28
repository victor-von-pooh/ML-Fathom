from pathlib import Path
from typing import Any

import ml_eda
import pytest
from fastapi.testclient import TestClient
from robot_sample import CAMERAS, EPISODES, STEPS, write_robot_records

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


@pytest.fixture
def source(client: TestClient, tmp_path: Path) -> dict[str, Any]:
    """
    ロボットの実演のフォルダを, 読み込みを選ばずに登録する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    source: dict[str, Any]
        登録したデータ
    """
    root = write_robot_records(tmp_path / "robot")
    response = client.post("/api/sources", json={"path": str(root)})
    assert response.status_code == 201, response.json()
    source: dict[str, Any] = response.json()

    return source


def test_exports_without_choosing(
    client: TestClient, source: dict[str, Any]
) -> None:
    """
    登録しただけで, カメラと状態と指示から行動を出すデータセットを, 実演ごとに
    分けて書き出せることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    source: dict[str, Any]
        登録した実演

    Returns
    ----------
    None
    """
    assert source["loader"] == "lerobot"
    assert source["target"] is None
    base = f"/api/sources/{source['id']}"
    recipe = client.get(f"{base}/recipe").json()
    # カメラは画像でも組の相手ではないので, 下書きは丸ごと初めのレシピに入る
    assert recipe["targets"] == ["action_dx", "action_dy"]
    assert recipe["split"]["method"] == "group"
    assert recipe["item_steps"]

    # 画面は, 登録したデータの目的の列 (無し) を入れて送る
    response = client.post(f"{base}/export", json={
        "recipe": {**recipe, "target": source["target"]}, "name": "robot"
    })
    assert response.status_code == 200, response.json()
    dataset = ml_eda.load_dataset(response.json()["path"])
    assert dataset.info["targets"] == ["action_dx", "action_dy"]
    assert [item["name"] for item in dataset.info["materials"]] == [
        "x", "robot_state", "camera_wrist", "instruction"
    ]

    # 実演は 1 つの分割だけに入る (行の数が実演の長さの倍数)
    rows = [split["rows"] for split in dataset.info["splits"].values()]
    assert sum(rows) == EPISODES * STEPS
    assert all(count % STEPS == 0 for count in rows)

    # 書き出したものは, 読めるデータセットとして一覧に並ぶ
    [listed] = client.get("/api/datasets").json()
    assert listed["form"] == "table"
    assert listed["target_count"] == 2
    assert len(listed["model"]["inputs"]) == 4


@pytest.mark.parametrize("options, kept", [
    # 列が変わらない設定なら, 保存したレシピをそのまま使う
    ({"every": 2}, True),
    ({"episode_end": "drop"}, True),
    # 正解か入力の列が変わる設定なら, 新しい列の下書きから始め直す
    ({"chunk": "4"}, False),
    ({"cameras": CAMERAS[0]}, False),
])
def test_saved_recipe_follows_the_columns(
    client: TestClient, source: dict[str, Any], options: dict[str, Any],
    kept: bool
) -> None:
    """
    保存したレシピを使い続け, 読み込みの設定で列が変わったときだけ下書きに
    戻し, どちらも書き出せることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    source: dict[str, Any]
        登録した実演
    options: dict[str, Any]
        変える読み込みの設定
    kept: bool
        保存したレシピが残るか

    Returns
    ----------
    None
    """
    base = f"/api/sources/{source['id']}"
    recipe = client.get(f"{base}/recipe").json()
    recipe["split"]["valid"] = 0.25
    assert client.put(
        f"{base}/recipe", json={"recipe": recipe}
    ).status_code == 200
    assert client.patch(base, json={"options": options}).status_code == 200

    current = client.get(f"{base}/recipe").json()
    assert (current["split"]["valid"] == 0.25) is kept
    steps = int(options.get("chunk", 1))
    assert len(current["targets"]) == 2 * steps
    assert client.post(f"{base}/export", json={
        "recipe": current, "name": "robot"
    }).status_code == 200


def test_other_data_starts_empty(client: TestClient, tmp_path: Path) -> None:
    """
    実演でも配列でもないデータの初めのレシピは空のままで, 読み込みの設定を
    変えても保存したレシピが残ることを確かめる関数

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
    file = tmp_path / "table.csv"
    file.write_text("a,b\n" + "1,2\n" * 10, encoding="utf-8")
    made = client.post("/api/sources", json={"path": str(file)}).json()
    base = f"/api/sources/{made['id']}"
    recipe = client.get(f"{base}/recipe").json()
    assert (recipe["task"], recipe["steps"]) == ("none", [])
    assert "targets" not in recipe
    client.put(f"{base}/recipe", json={
        "recipe": {**recipe, "target": "b", "task": "regression"}
    })
    client.patch(base, json={"options": {"sep": ","}})
    assert client.get(f"{base}/recipe").json()["task"] == "regression"
