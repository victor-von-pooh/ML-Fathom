"""
学習用とテスト用に分けて置いたデータを, 初めから置いたとおりに分けることのテスト
"""
from pathlib import Path
from typing import Any

import ml_eda
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_sound_parts import client, write_recordings  # noqa: F401

from ml_fathom import api
from ml_fathom.sound_parts import SECONDS_OPTION

# 列に書いた分け方で分ける分割
GIVEN = {"method": "given", "column": "folder_split"}


# 検証用が無いので, 学習用から取る取り方
PART = {"method": "random", "valid": 0.2, "seed": 0}


@pytest.mark.parametrize("record, kind, column", [
    ({"folder_split": {"column": "folder_split", "counts": {}}},
     "pointcloud", "folder_split"),
    ({"cameras": {"split_column": "split"}}, "image", "split"),
    ({"cameras": {"split_column": None}}, "image", None),
    ({}, "audio", None),
    # 列の値がそのまま入力になる種類は, 画面で聞いてから決める
    ({"folder_split": {"column": "folder_split"}}, "table", None),
])
def test_records_tell_the_split(
    record: dict[str, Any], kind: str, column: Any,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    フォルダの名前か, カメラの位置のファイルの名前から読んだ分け方があれば, その列で分
    ける. 無作為に戻したときのために, 割合も持つ. 検証用を学習用から取れない前のバージョ
    ンの ML-EDA では, 今までどおり無作為に分ける
    """
    if not hasattr(ml_eda, "written_splits"):
        pytest.skip("検証用の無い分け方で学習用から取れない ML-EDA のため")
    sides = ["train", "train", "test"]
    monkeypatch.setattr(api, "load_source", lambda source: ml_eda.Data(
        frame=pd.DataFrame({"part": sides, "folder_split": sides,
                            "split": sides}),
        kind=kind, source=record
    ))
    recipe = api.placed_split({"kind": kind})
    if column is None:
        assert recipe == {}
        return
    assert recipe["split"] == {
        "method": "given", "column": column, "from_train": PART,
        "valid": 0.2, "test": 0.0, "seed": 0
    }
    monkeypatch.delattr(ml_eda, "written_splits")
    assert api.placed_split({"kind": kind}) == {}


def write_placed(root: Path) -> Path:
    """
    train と test のフォルダに分けて録音を置く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    root: Path
        書いたフォルダ (検証用の無い分け方で学習用から取れない ML-EDA では, テストを
        飛ばす)
    """
    write_recordings(root, 4, ("train", "test"))
    if not hasattr(ml_eda, "written_splits"):
        pytest.skip("検証用の無い分け方で学習用から取れない ML-EDA のため")

    return root


def test_first_recipe_splits_as_placed(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    train と test のフォルダに分けた録音の初めのレシピは, フォルダのとおりに分け, 検証用
    だけを学習用から取る. 録音を短い区間に分けて読み直しても, 録音ごとの分割に替えない
    """
    root = write_placed(tmp_path / "songs")
    source = client.post("/api/sources", json={"path": str(root)}).json()
    place = f"/api/sources/{source['id']}"
    recipe = client.get(f"{place}/recipe").json()
    assert {key: recipe["split"][key] for key in GIVEN} == GIVEN
    result = client.post(f"{place}/export", json={
        "recipe": recipe, "name": "songs", "overwrite": False
    })
    assert result.status_code == 200, result.text
    counts = ml_eda.load_dataset(result.json()["path"]).info["splits"]
    assert {name: item["rows"] for name, item in counts.items()} == {
        "train": 3, "valid": 1, "test": 4
    }

    client.put(f"{place}/recipe", json={"recipe": recipe})
    client.patch(place, json={"options": {SECONDS_OPTION: 0.25}})
    again = client.get(f"{place}/recipe").json()
    assert {key: again["split"][key] for key in GIVEN} == GIVEN


def test_saved_split_is_kept(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    保存したレシピの分割は, 分けて置いたフォルダでも, 置いたとおりの分割に替えない. 録
    音を区間に分けたら録音ごとに, 外したら無作為に戻すだけにする
    """
    root = write_placed(tmp_path / "songs")
    source = client.post("/api/sources", json={"path": str(root)}).json()
    place = f"/api/sources/{source['id']}"
    recipe = client.get(f"{place}/recipe").json()
    own = {"method": "random", "valid": 0.25, "test": 0.25, "seed": 3}
    client.put(f"{place}/recipe", json={"recipe": {**recipe, "split": own}})
    assert client.get(f"{place}/recipe").json()["split"] == own

    client.patch(place, json={"options": {SECONDS_OPTION: 0.25}})
    split = client.get(f"{place}/recipe").json()["split"]
    assert split == {**own, "method": "group", "column": "file"}
    client.patch(place, json={"options": {}})
    assert client.get(f"{place}/recipe").json()["split"] == own
