"""
点群と, 1 点ずつの値 (面の圧力や力など) の配列の組を, 値を入力データに入れて書き出すことと,
点を値で色分けするための API のテスト
"""
from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_fathom.app import create_app

pytest.importorskip(
    "ml_eda.pointvalues", reason="点群と点ごとの値の組を読めない ML-EDA のため"
)

# テストで使うトークン
TOKEN = "test-token"

# 組の数と, 学習でそろえる点の数
COUNT, EVEN = 12, 16

# 値の名前から, 1 点の値の形
SHAPES: dict[str, tuple[int, ...]] = {
    "pressure": (), "force": (3,), "stress": (3, 3)
}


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


def write_shapes(root: Path) -> dict[str, list[np.ndarray]]:
    """
    点の数の違う点群と, 点と同じ順の値の配列を, 種類ごとのフォルダに置く関数

    Parameters
    ----------
    root: Path
        置くフォルダ

    Returns
    ----------
    held: dict[str, list[np.ndarray]]
        フォルダの名前から, 件ごとの配列
    """
    rng = np.random.default_rng(0)
    held: dict[str, list[np.ndarray]] = {"shape": []}
    for index in range(COUNT):
        points = rng.uniform(-1, 1, (30 + index, 3)).round(4)
        held["shape"].append(points)
        for name, shape in SHAPES.items():
            held.setdefault(name, []).append(
                rng.uniform(-1, 1, (len(points), *shape)).astype("float32")
            )
    for name, arrays in held.items():
        (root / name).mkdir(parents=True)
        for index, array in enumerate(arrays):
            if name == "shape":
                np.savetxt(root / name / f"{index:03}.xyz", array)
            else:
                np.save(root / name / f"{index:03}.npy", array)

    return held


def add_source(client: TestClient, root: Path) -> str:
    """
    点群のフォルダを登録する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        フォルダ

    Returns
    ----------
    place: str
        登録したデータの API の場所
    """
    source = client.post("/api/sources", json={"path": str(root)}).json()
    assert source["kind"] == "pointcloud"
    place = f"/api/sources/{source['id']}"

    return place


def test_values_are_in_the_first_recipe(
    client: TestClient, tmp_path: Path
) -> None:
    """
    初めのレシピに点ごとの値が全て入り, 点の数をそろえる手順を足すと, 値も同じ点のも
    のだけを書き出す. 値の無い点群のレシピは, 今までどおり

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
    held = write_shapes(tmp_path / "shapes")
    place = add_source(client, tmp_path / "shapes")
    recipe = client.get(f"{place}/recipe").json()
    assert [item["name"] for item in recipe["materials"]] == [*sorted(SHAPES)]
    assert {(item["kind"], item["align"]) for item in recipe["materials"]} == {
        ("array", True)
    }
    recipe["item_steps"] = [{"op": "sample_points", "points": EVEN}]
    result = client.post(f"{place}/export", json={
        "recipe": recipe, "name": "values", "overwrite": False
    })
    assert result.status_code == 200, result.text
    dataset = ml_eda.load_dataset(result.json()["path"])
    values = dataset.materials("train")
    points = values["x"]
    assert values["pressure"].shape == (len(points), EVEN, 1)
    assert values["stress"].shape == (len(points), EVEN, 9)
    places, forces = [np.concatenate(held[name])
                      for name in ("shape", "force")]
    for point, force in zip(points[0], values["force"][0], strict=True):
        found = int(np.abs(places - point).sum(axis=1).argmin())
        assert np.allclose(forces[found], force, atol=1e-5)

    alone = tmp_path / "alone"
    alone.mkdir()
    (tmp_path / "shapes" / "shape").rename(alone / "shape")
    plain = client.get(f"{add_source(client, alone)}/recipe").json()
    assert not plain.get("materials")


def test_points_are_shaded_by_values(
    client: TestClient, tmp_path: Path
) -> None:
    """
    1 件の点群に, 選んだ値を点と同じ順で添えて返す. 1 点の値が 2 つ以上なら, 1 つを
    選ぶか, 二乗の和の平方根を返す. 数でない値は空で返す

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
    root = tmp_path / "shapes"
    held = write_shapes(root)
    place = f"{add_source(client, root)}/items/1"

    def shaded(**params: Any) -> dict[str, Any]:
        found = client.get(place, params=params)
        assert found.status_code == 200, found.text
        return found.json()

    plain = client.get(place).json()
    assert {*plain} == {"count", "points", "colors"}
    one = shaded(shade="pressure")
    assert one["points"] == plain["points"] and one["shape"] == []
    assert np.allclose(one["values"], held["pressure"][1])
    assert np.isclose(one["low"], held["pressure"][1].min())
    assert np.isclose(one["high"], held["pressure"][1].max())
    size = shaded(shade="force")
    assert size["shape"] == [3]
    assert np.allclose(size["values"],
                       np.linalg.norm(held["force"][1], axis=1))
    assert one["labels"] is None and size["labels"] is None
    third = shaded(shade="stress", part=5)
    assert third["shape"] == [3, 3]
    assert np.allclose(third["values"], held["stress"][1][:, 1, 2])

    for params in ({"shade": "path"}, {"shade": "heat"},
                   {"shade": "force", "part": 3}):
        assert client.get(place, params=params).status_code == 422
    broken = held["pressure"][1].copy()
    broken[:2] = np.nan
    np.save(root / "pressure/001.npy", broken)
    np.save(root / "force/001.npy", np.tile([[2, 0, 1]], (len(broken), 1)))
    assert shaded(shade="force", part=0)["labels"] == [
        {"label": 2, "count": len(broken)}
    ]
    again = shaded(shade="pressure")
    assert again["values"][:2] == [None, None]
    assert np.isclose(again["low"], np.nanmin(broken))


@pytest.mark.skipif(
    not hasattr(ml_eda, "read_cloud_values"),
    reason="点群のファイルの中の値を読めない ML-EDA のため"
)
def test_values_inside_the_file_are_shaded(
    client: TestClient, tmp_path: Path
) -> None:
    """
    点群のファイルの中に書いた値も, 初めのレシピに入り, 点を色分けできる. 3 つの列に分
    けて書いた量は 1 つにまとまり, 整数の番号は種類ごとの点の数を返す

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
    names = ("x", "y", "z", "pressure", "part", "ux", "uy", "uz")
    rng = np.random.default_rng(1)
    tables = []
    root = tmp_path / "scans"
    root.mkdir()
    for index in range(COUNT):
        table = rng.uniform(-1, 1, (30 + index, len(names))).round(4)
        table[:, 4] = np.arange(len(table)) % 3 + 1
        tables.append(table)
        head = "\n".join([
            "ply", "format ascii 1.0", f"element vertex {len(table)}",
            *(f"property {'int' if name == 'part' else 'float'} {name}"
              for name in names), "end_header"
        ])
        rows = "\n".join(" ".join(
            str(int(value)) if name == "part" else repr(value)
            for name, value in zip(names, row, strict=True)
        ) for row in table.tolist())
        (root / f"{index:03}.ply").write_text(f"{head}\n{rows}\n")

    place = add_source(client, root)
    recipe = client.get(f"{place}/recipe").json()
    assert [(item["name"], item["align"]) for item in recipe["materials"]] == [
        ("pressure", True), ("part", True), ("u", True)
    ]
    found = {
        name: client.get(f"{place}/items/2", params=params).json()
        for name, params in {
            "pressure": {"shade": "pressure"}, "part": {"shade": "part"},
            "u": {"shade": "u"}, "uy": {"shade": "u", "part": 1}
        }.items()
    }
    table = tables[2]
    assert np.allclose(found["pressure"]["points"], table[:, :3].ravel())
    assert np.allclose(found["pressure"]["values"], table[:, 3])
    assert found["pressure"]["labels"] is None
    assert [item["label"] for item in found["part"]["labels"]] == [1, 2, 3]
    assert sum(item["count"] for item in found["part"]["labels"]) == len(table)
    assert found["u"]["shape"] == [3]
    assert np.allclose(found["u"]["values"],
                       np.linalg.norm(table[:, 5:8], axis=1))
    assert np.allclose(found["uy"]["values"], table[:, 6])


def test_values_outside_the_folder_are_kept(
    client: TestClient, tmp_path: Path
) -> None:
    """
    読み込んだ後に, 値の配列が外を指すリンクに替わるか, 点の数と合わない配列に替わっ
    たら, 中身を返さずに理由を返す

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
    root = tmp_path / "shapes"
    write_shapes(root)
    place = f"{add_source(client, root)}/items/1"
    file = root / "pressure/001.npy"
    outside = tmp_path / "outside.npy"
    np.save(outside, np.zeros(31))
    file.unlink()
    file.symlink_to(outside)
    refused = client.get(place, params={"shade": "pressure"})
    assert refused.status_code == 422
    assert "データのフォルダの外を指しています。" in refused.text
    file.unlink()
    np.save(file, np.zeros(7))
    short = client.get(place, params={"shade": "pressure"})
    assert short.status_code == 422
    assert "値の数 7 が、点の数 31 と違います。" in short.text
