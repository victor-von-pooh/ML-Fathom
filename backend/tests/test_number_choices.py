"""
写真と組にした深度を, 測れなかった所の扱いと縮め方を選んで書き出すことのテスト
"""
import re
from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
from fastapi.testclient import TestClient
from ml_eda.itemprep import NUMBER_CHOICES
from PIL import Image
from test_array import client as client

# 組の数と, 測れなかった画素の割合
COUNT, LOST = 8, 0.3


def write_depths(root: Path) -> Path:
    """
    写真と, 測れなかった所 (0) の散らばった 16 ビットの深度を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    root: Path
        書いたフォルダ. 深度は 1 m から 2 m
    """
    rng = np.random.default_rng(0)
    for name in ("rgb", "depth"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for index in range(COUNT):
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
                        ).save(root / "rgb" / f"{index:03}.png")
        depth = rng.integers(1000, 2000, (16, 16)).astype(np.uint16)
        depth[rng.random((16, 16)) < LOST] = 0
        Image.fromarray(depth).save(root / "depth" / f"{index:03}.png")

    return root


def exported(client: TestClient, sid: str, recipe: dict, name: str) -> Any:
    """
    レシピで書き出し, 学習用の深度の並びを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    sid: str
        データの ID
    recipe: dict
        レシピ
    name: str
        書き出す名前

    Returns
    ----------
    depth: Any
        (件, 1, 高さ, 幅) の配列
    """
    done = client.post(f"/api/sources/{sid}/export", json={
        "recipe": recipe, "name": name, "overwrite": False
    })
    assert done.status_code == 200, done.text
    dataset = ml_eda.load_dataset(done.json()["path"])
    depth = dataset.materials("train")["depth"]

    return depth


def test_depth_is_filled_and_averaged(
    client: TestClient, tmp_path: Path
) -> None:
    """
    画面が書く手順 (入力データだけの, 埋める手順と, 写真と同じ大きさに平均で縮める手順)
    で書き出せるか. 選ばなければ, 測れなかった所が 0 のまま残るか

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
    sid = client.post("/api/sources", json={
        "path": str(write_depths(tmp_path / "views")),
        "options": {"folders": "pair", "input": "rgb"}
    }).json()["id"]
    recipe = client.get(f"/api/sources/{sid}/recipe").json()
    depth, = recipe["materials"]
    raw, = depth["item_steps"]
    assert (raw["op"], depth["align"]) == ("raw_values", True)
    size = {"op": "resize", "width": 4, "height": 4}
    recipe["item_steps"] = [size]
    plain = exported(client, sid, recipe, "plain")
    assert plain.shape[1:] == (1, 4, 4)
    assert (plain == 0).mean() > LOST / 2

    recipe["materials"] = [{**depth, "align": False, "item_steps": [
        {**raw, "fill": "near"}, {**size, "method": "mean"}
    ]}]
    chosen = exported(client, sid, recipe, "chosen")
    assert chosen.shape == plain.shape
    # 埋めて平均したので, 0 が無く, 1 画素を選んだときより値がそろう
    scale = raw.get("scale", 1)
    assert (chosen > 1000 * scale).all() and (chosen < 2000 * scale).all()
    assert chosen.std() < plain[plain > 0].std()


def test_choices_match_the_screen() -> None:
    """
    画面が選択肢に出す引数の値が, ML-EDA と同じ並びか (先頭が既定)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画面の選択肢は frontend の stepChoices.ts の STEP_CHOICES
    text = (Path(__file__).parents[2] / "frontend/src/lib/stepChoices.ts"
            ).read_text(encoding="utf-8")
    shown = {}
    for name, block in re.findall(
        r"(\w+): \{\s+values: \[(.*?)\n      \]", text, re.DOTALL
    ):
        shown[name] = tuple(re.findall(r"\['(\w+)', ", block))
    assert shown == dict(NUMBER_CHOICES.values())
