from pathlib import Path

import ml_eda
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient
from ml_eda import GRAPHS_FORMAT_VERSION, ITEM_STEPS
from ml_eda.itemprep import ENTRY_STEPS
from ml_eda.synthetic import write_image_masks, write_shape_captures

from ml_fathom.api import PAIR_STEPS, STEP_LIMITS, check_step_limits
from ml_fathom.app import create_app
from ml_fathom.datasets import dataset_summary, items_model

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


def test_image_masks_export_and_list(
    client: TestClient, tmp_path: Path
) -> None:
    """
    画像と領域の対の書き出しと, バージョン 2 の一覧を確かめる関数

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
    # 合成の見本に, 組にならない領域を 1 つ足す
    sample = write_image_masks(tmp_path / "pairs", count=10)
    (sample["masks"] / "orphan.png").write_bytes(
        (sample["masks"] / "sample_000.png").read_bytes()
    )
    body = {
        "images": str(sample["images"]), "masks": str(sample["masks"]),
        "name": "shapes",
        "classes": {"0": "background", "1": "circle", "2": "square"},
        "split": {"valid": 0.2, "test": 0.0, "seed": 0},
        "origin": {
            "type": "process", "name": "threshold",
            "settings": {"level": 0.5},
        },
    }
    exported = client.post("/api/datasets/image_masks", json=body)
    assert exported.status_code == 200
    result = exported.json()
    assert Path(result["path"], "dataset.yaml").is_file()
    assert result["info"]["format_version"] == 2
    assert any("orphan" in note for note in result["notes"])
    # 注意の目印 (種類と数) は notes と同じ順で, info (dataset.yaml) には無い
    assert [item["message"] for item in result["notices"]] == result["notes"]
    unpaired = [item for item in result["notices"]
                if item["code"] == "unpaired"]
    assert [(item["label"], item["count"]) for item in unpaired] == [
        ("領域", 1)
    ]
    assert "notices" not in result["info"]
    # 書き出しの結果にモデルに要るもの (入力の形と型, 背景を含むクラス)
    model = result["model"]
    assert result["model_error"] is None
    assert model["inputs"][0]["name"] == "image"
    assert model["inputs"][0]["dtype"] == "float32"
    assert model["inputs"][0]["shape"][:2] == [None, 3]
    assert model["target_kind"] == "mask" and model["target"] == "mask"
    assert model["classes"] == ["background", "circle", "square"]
    assert model["outputs"] == 3

    # 同じ名前は置き換えの指定が無ければ 409, 名前のエラーは 422
    assert client.post(
        "/api/datasets/image_masks", json=body
    ).status_code == 409
    assert client.post(
        "/api/datasets/image_masks", json={**body, "overwrite": True}
    ).status_code == 200
    assert client.post(
        "/api/datasets/image_masks", json={**body, "name": "../x"}
    ).status_code == 422

    # 一覧はバージョン 2 として, 役割, 正解, 項目, 分割, 出どころを出す
    datasets = client.get("/api/datasets").json()
    assert len(datasets) == 1
    item = datasets[0]
    assert item["form"] == "items"
    assert item["format_version"] == 2
    assert item["role"] == "predict"
    assert item["target"]["kind"] == "mask"
    assert item["target"]["origin"] == {
        "type": "process", "name": "threshold", "settings": {"level": 0.5},
    }
    entries = {entry["name"]: entry for entry in item["entries"]}
    assert entries["image"]["role"] == "input"
    assert entries["mask"]["units"] == "pixel"
    assert entries["mask"]["convention"]["origin"] == "top_left"
    assert item["items"] == 10
    assert sum(item["splits"].values()) == 10
    assert item["normalization"] is None
    # 一覧にも書き出しの結果と同じモデルに要るもの
    assert item["model"] == model and item["model_error"] is None


def test_image_masks_unlabeled(client: TestClient, tmp_path: Path) -> None:
    """
    正解の無い件を, 既定では除き, keep なら unlabeled の分割に書くことを
    確かめる関数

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
    # 合成の見本に, 領域の無い画像を 1 つ足す
    sample = write_image_masks(tmp_path / "pairs", count=10)
    (sample["images"] / "lonely.png").write_bytes(
        (sample["images"] / "sample_000.png").read_bytes()
    )
    body = {
        "images": str(sample["images"]), "masks": str(sample["masks"]),
        "name": "dropped", "split": {"valid": 0.2, "test": 0.0, "seed": 0},
    }

    # 既定 (除く) は分割に入れず, 注意に書く
    dropped = client.post("/api/datasets/image_masks", json=body)
    assert dropped.status_code == 200, dropped.text
    splits = dropped.json()["info"]["splits"]
    assert "unlabeled" not in splits
    assert any("lonely" in note for note in dropped.json()["notes"])

    # keep なら unlabeled の分割に書く. 正解の付いた件は同じ
    kept = client.post("/api/datasets/image_masks", json={
        **body, "name": "kept",
        "split": {**body["split"], "unlabeled": "keep"},
    })
    assert kept.status_code == 200, kept.text
    info = kept.json()["info"]
    assert info["split"]["unlabeled"] == "keep"
    assert info["splits"]["unlabeled"] == {"items": 1}
    assert {name: value for name, value in info["splits"].items()
            if name != "unlabeled"} == splits

    # drop と keep の他は 422
    wrong = client.post("/api/datasets/image_masks", json={
        **body, "name": "wrong",
        "split": {**body["split"], "unlabeled": "yes"},
    })
    assert wrong.status_code == 422


def test_image_masks_item_steps(
    client: TestClient, tmp_path: Path
) -> None:
    """
    大きさの混ざった画像に中身の手順をかけてバージョン 3 で書き出し, 一覧で
    手順を出すことを確かめる関数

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
    # 画面で選べる手順は, 画像は resize, grayscale, rgb だけ (領域は無し)
    pairs = client.get("/api/info").json()["pair_steps"]
    image = pairs["image_masks"]
    assert list(image) == ["image"]
    assert [step["op"] for step in image["image"]] == [
        "resize", "grayscale", "rgb",
    ]
    assert image["image"][0]["required"] == ["width", "height"]
    # 元の数の縮め方は, ファイルに残す項目では ML-EDA がエラーにするので出さない
    assert list(image["image"][0]["params"]) == ["width", "height"]
    assert image["image"][0]["limits"] == {"width": 4096, "height": 4096}
    assert image["image"][1]["limits"] == {}
    cloud = pairs["capture_clouds"]["cloud"]
    assert [step["op"] for step in cloud] == ["sample_points"]
    assert cloud[0]["limits"] == {"points": 1_000_000}

    # 大きさの混ざった見本を 16 × 20 にそろえる
    sample = write_image_masks(
        tmp_path / "mixed", count=6, sizes=[(24, 32), (30, 18)]
    )
    steps = [{"op": "resize", "width": 20, "height": 16}]
    body = {
        "images": str(sample["images"]), "masks": str(sample["masks"]),
        "name": "resized", "item_steps": {"image": steps},
    }
    response = client.post("/api/datasets/image_masks", json=body)
    assert response.status_code == 200, response.text
    info = response.json()["info"]
    assert info["format_version"] == 3
    assert info["entries"]["image"]["steps"] == steps
    assert info["entries"]["mask"]["steps"] == [
        {"op": "resize_mask", "width": 20, "height": 16},
    ]

    # 領域の手順, ファイルに残せない手順, 上限を超えた大きさは 422
    for wrong in ({"mask": steps}, {"image": [{"op": "normalize"}]},
                  {"image": [{"op": "resize", "width": 0, "height": 4}]},
                  {"image": [{"op": "resize", "width": 4, "height": 4097}]}):
        response = client.post("/api/datasets/image_masks", json={
            **body, "name": "wrong", "item_steps": wrong,
        })
        assert response.status_code == 422, wrong

    # 一覧はバージョン 3 をファイルの組として読み, 項目ごとの手順を出す
    item = client.get("/api/datasets").json()[0]
    assert item["form"] == "items"
    assert item["format_version"] == 3
    entries = {entry["name"]: entry for entry in item["entries"]}
    assert entries["image"]["steps"] == steps
    assert entries["image"]["shape"][:2] == [16, 20]
    assert entries["mask"]["steps"][0]["op"] == "resize_mask"
    # モデルの入力は手順の後の大きさ (チャンネル, 高さ, 幅)
    assert item["model"]["inputs"][0]["shape"] == [None, 3, 16, 20]


def test_image_masks_errors(client: TestClient, tmp_path: Path) -> None:
    """
    画像と領域の対の書き出しのエラーを確かめる関数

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
    # 無いディレクトリ, 知らない出どころ, 知らない分割は 422
    sample = write_image_masks(tmp_path / "pairs", count=4)
    body = {
        "images": str(sample["images"]), "masks": str(sample["masks"]),
        "name": "bad",
    }
    missing = client.post(
        "/api/datasets/image_masks",
        json={**body, "images": str(tmp_path / "none")}
    )
    assert missing.status_code == 422
    # 理由の文は ML-EDA が返す (文は写さず, 理由があることを確かめる)
    assert missing.json()["detail"]
    assert client.post(
        "/api/datasets/image_masks", json={**body, "origin": {"type": "x"}}
    ).status_code == 422
    assert client.post(
        "/api/datasets/image_masks",
        json={**body, "split": {"method": "stratified"}}
    ).status_code == 422

    # 名前の終わりで組にする (a.png と a_mask.png)
    for path in sorted(sample["masks"].iterdir()):
        path.rename(path.with_name(f"{path.stem}_mask.png"))
    assert client.post(
        "/api/datasets/image_masks", json=body
    ).status_code == 422
    suffixed = client.post(
        "/api/datasets/image_masks", json={**body, "mask_suffix": "_mask"}
    )
    assert suffixed.status_code == 200
    assert suffixed.json()["info"]["source"]["mask_suffix"] == "_mask"


def test_capture_clouds_export(client: TestClient, tmp_path: Path) -> None:
    """
    撮影と点群の対の書き出しと, グループと単位を確かめる関数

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
    # 球 2 つと箱 2 つ. 形の種類をグループにする
    sample = write_shape_captures(tmp_path / "shapes", views=4, points=200)
    names = [shape["name"] for shape in sample["shapes"]]
    groups = {name: name.split("_")[0] for name in names}
    body = {
        "captures": str(sample["captures"]), "clouds": str(sample["clouds"]),
        "name": "objects", "groups": groups, "cloud_units": "meter",
        "split": {"valid": 0.5, "test": 0.0, "seed": 0},
        "origin": {"type": "synthetic", "name": "ml_eda.synthetic"},
    }
    assert client.post(
        "/api/datasets/capture_clouds", json={**body, "cloud_units": "inch"}
    ).status_code == 422
    exported = client.post("/api/datasets/capture_clouds", json=body)
    assert exported.status_code == 200
    info = exported.json()["info"]
    # モデルの入力は骨組みの既定の 512 点, 出す点は正解の点群の点の数
    model = exported.json()["model"]
    assert model["inputs"] == [
        {"name": "capture", "shape": [None, 512, 3], "dtype": "float32"}
    ]
    assert model["target_kind"] == "point_cloud"
    assert model["classes"] is None and model["outputs"] == 200
    assert info["split"]["method"] == "group"
    assert info["target"]["kind"] == "point_cloud"
    assert set(info["splits"]) == {"train", "valid"}
    # 元の場所は名前だけ (手元のディレクトリの構成を残さない)
    assert info["source"]["captures"] == "captures"
    assert info["source"]["clouds"] == "clouds"
    assert str(tmp_path) not in str(info["source"])

    # 壊れた点群は 500 でなく 422
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "sphere_a.ply").write_text(
        "ply\nelement vertex 3\nproperty float x\nend_header\n",
        encoding="utf-8"
    )
    response = client.post("/api/datasets/capture_clouds", json={
        **body, "clouds": str(broken), "name": "broken", "groups": None,
    })
    assert response.status_code == 422
    # 読み込みの英語の文は出さず, 固定の文にする (中身はログ)
    assert response.json()["detail"].startswith("書き出しに失敗しました。")

    # 一覧は単位と正規化, 深度の測り方と画素の中心を出し, 元の場所を出さない
    item = client.get("/api/datasets").json()[0]
    assert item["form"] == "items"
    entries = {entry["name"]: entry for entry in item["entries"]}
    assert entries["capture"]["units"] == "meter"
    assert entries["cloud"]["kind"] == "point_cloud"
    assert item["normalization"] == "view_center"
    assert item["items"] == len(names)
    assert item["target"]["origin"]["type"] == "synthetic"
    convention = entries["capture"]["convention"]
    assert convention["depth"] == "z"
    assert convention["pixel_center"] == 0.5
    shown = {key: value for key, value in item.items() if key != "path"}
    assert str(sample["captures"]) not in str(shown)
    assert entries["cloud"]["steps"] is None
    assert item["model"] == model and item["model_error"] is None

    # 点の数の上限を超えると, 読む前に 422
    response = client.post("/api/datasets/capture_clouds", json={
        **body, "name": "huge",
        "item_steps": {"cloud": [{"op": "sample_points",
                                  "points": 1_000_001}]},
    })
    assert response.status_code == 422
    assert "1000000 以下" in response.json()["detail"]

    # 撮影と点群にも中身の手順をかけられる (バージョン 3)
    steps = {
        "capture": [{"op": "resize", "width": 32, "height": 24},
                    {"op": "grayscale"}],
        "cloud": [{"op": "sample_points", "points": 50, "seed": 1}],
    }
    response = client.post("/api/datasets/capture_clouds", json={
        **body, "name": "sampled", "item_steps": steps,
    })
    assert response.status_code == 200, response.text
    sampled = next(item for item in client.get("/api/datasets").json()
                   if item["name"] == "sampled")
    entries = {entry["name"]: entry for entry in sampled["entries"]}
    assert sampled["format_version"] == 3
    assert entries["capture"]["steps"] == steps["capture"]
    assert entries["capture"]["shape"][-2:] == [24, 32]
    assert entries["cloud"]["steps"] == steps["cloud"]
    assert entries["cloud"]["shape"] == [50, 3]
    # 出す点の数は sample_points の後の 50 点 (結果と一覧で同じ)
    assert response.json()["model"]["outputs"] == 50
    assert sampled["model"] == response.json()["model"]


def test_pairs_follow_links(client: TestClient, tmp_path: Path) -> None:
    """
    ファイルの組の書き出しが, 外を指すリンクの先を既定では写さず注意に
    出し, follow_links が真なら写すことを確かめる関数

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
    # 画像と点群を 1 つずつ外に動かし, 元の場所に外を指すリンクを置く
    outside = tmp_path / "shared"
    outside.mkdir()
    masks = write_image_masks(tmp_path / "pairs", count=6)
    image = masks["images"] / "sample_000.png"
    image.rename(outside / image.name)
    image.symlink_to(outside / image.name)
    shapes = write_shape_captures(tmp_path / "shapes", views=4, points=200)
    cloud = sorted(shapes["clouds"].iterdir())[0]
    cloud.rename(outside / cloud.name)
    cloud.symlink_to(outside / cloud.name)
    bodies = {
        "image_masks": {
            "images": str(masks["images"]), "masks": str(masks["masks"]),
            "split": {"valid": 0.0, "test": 0.0, "seed": 0},
        },
        "capture_clouds": {
            "captures": str(shapes["captures"]),
            "clouds": str(shapes["clouds"]),
            "split": {"valid": 0.0, "test": 0.0, "seed": 0},
        },
    }
    counts = {"image_masks": 6, "capture_clouds": len(shapes["shapes"])}
    for form, body in bodies.items():
        # 既定は除いて, 数と例を注意に出す
        skipped = client.post(
            f"/api/datasets/{form}", json={**body, "name": f"{form}_skip"}
        )
        assert skipped.status_code == 200, skipped.text
        result = skipped.json()
        assert result["info"]["splits"]["train"]["items"] == counts[form] - 1
        assert any("外を指すリンク" in note for note in result["notes"])

        # 選べばコピーし, 写したものはデータセットの中の普通のファイル
        followed = client.post(f"/api/datasets/{form}", json={
            **body, "name": f"{form}_follow", "follow_links": True,
        })
        assert followed.status_code == 200, followed.text
        result = followed.json()
        assert result["info"]["splits"]["train"]["items"] == counts[form]
        assert not any("外を指すリンク" in note for note in result["notes"])
        target = Path(result["path"])
        assert target.parent == tmp_path / "home" / "datasets"
        assert not any(path.is_symlink() for path in target.rglob("*"))

    # 真偽でない値は 422
    assert client.post("/api/datasets/image_masks", json={
        **bodies["image_masks"], "name": "wrong", "follow_links": "maybe",
    }).status_code == 422


def test_list_unreadable(client: TestClient, tmp_path: Path) -> None:
    """
    知らないバージョンと壊れたデータセット, 外を指すリンクの dataset.yaml が,
    一覧から消えずに理由を出すことを確かめる関数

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
    # バージョン 1 を書き出し, 知らないバージョン, 壊れたバージョン 2,
    # dataset.yaml の無いものを置く
    rng = np.random.default_rng(0)
    file = tmp_path / "table.csv"
    pd.DataFrame({
        "x": rng.normal(0, 1, 40), "y": rng.choice(["a", "b"], 40),
    }).to_csv(file, index=False)
    sid = client.post("/api/sources", json={"path": str(file)}).json()["id"]
    recipe = {
        "format_version": 1, "target": "y", "task": "classification",
        "steps": [], "split": {"method": "random", "valid": 0.25},
    }
    assert client.post(
        f"/api/sources/{sid}/export", json={"recipe": recipe, "name": "v1"}
    ).status_code == 200
    root = tmp_path / "home" / "datasets"
    (root / "future").mkdir()
    (root / "future" / "dataset.yaml").write_text(
        yaml.safe_dump({
            "format_version": GRAPHS_FORMAT_VERSION + 1,
            "name": "future",
        }),
        encoding="utf-8"
    )
    (root / "broken").mkdir()
    (root / "broken" / "dataset.yaml").write_text(
        yaml.safe_dump({"format_version": 2, "entries": {}}),
        encoding="utf-8"
    )
    (root / "empty").mkdir()
    (root / ".half.writing").mkdir()
    (root / "float").mkdir()
    (root / "float" / "dataset.yaml").write_text(
        "format_version: 1.0\n", encoding="utf-8"
    )
    (root / "listed").mkdir()
    (root / "listed" / "dataset.yaml").write_text(
        "- 1\n- 2\n", encoding="utf-8"
    )
    # 外の dataset.yaml を指すリンク (ML-EDA の load_items と同じく読まない)
    (root / "linked").mkdir()
    (root / "linked" / "dataset.yaml").symlink_to(
        root / "v1" / "dataset.yaml"
    )

    # バージョン 1 は今までどおり, 他は読めないものとして並ぶ
    datasets = {
        item["name"]: item for item in client.get("/api/datasets").json()
    }
    assert set(datasets) == {
        "v1", "future", "broken", "float", "listed", "linked"
    }
    assert datasets["linked"]["form"] == "unreadable"
    assert datasets["linked"]["unknown_version"] is False
    assert "外を指すリンク" in datasets["linked"]["error"]

    # データセットのディレクトリ自体のリンクは信頼する (一覧は同じ場所を
    # 1 つにするので, 1 件を直に読む)
    (tmp_path / "alias").symlink_to(root / "v1")
    alias = dataset_summary(tmp_path / "alias")
    assert alias is not None and alias["form"] == "table"
    assert datasets["float"]["unknown_version"] is True
    assert datasets["listed"]["unknown_version"] is False
    assert "辞書" in datasets["listed"]["error"]
    assert datasets["v1"]["form"] == "table"
    assert datasets["v1"]["format_version"] == 1
    assert datasets["v1"]["splits"] == {"train": 30, "valid": 10}
    assert datasets["future"]["form"] == "unreadable"
    assert datasets["future"]["unknown_version"] is True
    future = GRAPHS_FORMAT_VERSION + 1
    assert f"format_version {future}" in datasets["future"]["error"]
    assert datasets["broken"]["form"] == "unreadable"
    assert datasets["broken"]["unknown_version"] is False
    assert "entries" in datasets["broken"]["error"]

    # 壊れたレシピ (YAML のエラー) も 1 件のエラーにして一覧を止めない
    (root / "v1" / "recipe.yaml").write_text("a: [", encoding="utf-8")
    listed = client.get("/api/datasets")
    assert listed.status_code == 200
    v1 = next(item for item in listed.json() if item["name"] == "v1")
    assert v1["form"] == "unreadable"
    assert v1["unknown_version"] is False


def test_items_model(tmp_path: Path) -> None:
    """
    バージョン 2 とバージョン 3 のモデルに要るものの, 決まらない大きさと,
    求められない組と群分けの表の理由を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 大きさの混ざる画像を手順なしで書き出すと, 高さと幅は決まらない
    sample = write_image_masks(
        tmp_path / "mixed", count=6, sizes=[(24, 32), (30, 18)]
    )
    ml_eda.export_image_masks(
        sample["images"], sample["masks"], tmp_path / "mixed_set"
    )
    model = items_model(tmp_path / "mixed_set", "predict")
    assert model["model_error"] is None
    assert model["model"]["inputs"][0]["shape"] == [None, 3, None, None]

    # ML-EDA の知らない入力と正解の種類の組は, エラーにせず理由を返す
    boxes = tmp_path / "boxes"
    boxes.mkdir()
    (boxes / "dataset.yaml").write_text(yaml.safe_dump({
        "format_version": 2, "role": "predict",
        "entries": {"image": {"role": "input", "kind": "image"},
                    "boxes": {"role": "target", "kind": "boxes"}},
    }), encoding="utf-8")
    model = items_model(boxes, "predict")
    assert model["model"] is None
    assert "boxes" in model["model_error"]

    # 群分けの表は ML-EDA を呼ばずに理由を返す (dataset.yaml が無くても)
    model = items_model(tmp_path / "none", "group")
    assert model["model"] is None
    assert "クラスタリングの表" in model["model_error"]


def test_pair_steps_in_entry_steps() -> None:
    """
    画面で選べる中身の手順 (PAIR_STEPS) が全て, ML-EDA の書き出しがその
    項目の種類に受け付ける手順 (ENTRY_STEPS) にあることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 書き出しの項目の名前から, dataset.yaml の項目の種類
    kinds = {
        ("image_masks", "image"): "image",
        ("capture_clouds", "capture"): "capture",
        ("capture_clouds", "cloud"): "point_cloud",
    }
    listed = {(form, entry) for form, entries in PAIR_STEPS.items()
              for entry in entries}
    assert listed == set(kinds)
    for (form, entry), kind in kinds.items():
        _, ops = PAIR_STEPS[form][entry]
        assert set(ops) <= set(ENTRY_STEPS[kind]), (form, entry)
        assert all(op in ITEM_STEPS for op in ops), (form, entry)


def test_check_step_limits() -> None:
    """
    中身の手順の引数の上限を, バージョン 1 のレシピの並びとファイルの組の
    項目ごとの辞書の両方で確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 上限ちょうどの値と, 形のエラー (ML-EDA が確かめる) は通す
    at_limit = [{"op": "resample", "rate": 192_000},
                {"op": "fix_length", "seconds": 600}]
    check_step_limits(at_limit)
    check_step_limits({"capture": [{"op": "resize", "width": 4096,
                                    "height": 4096}]})
    check_step_limits(None)
    check_step_limits([{"op": "resample", "rate": "many"}, "resize"])

    # 並びは「中身の手順」, 辞書は項目の名前で, 番号と入れた値を出す
    with pytest.raises(HTTPException) as caught:
        check_step_limits([{"op": "mix_channels", "channels": 1},
                           {"op": "normalize"},
                           {"op": "resample", "rate": 200_000}])
    assert caught.value.status_code == 422
    assert caught.value.detail == (
        "1 件ごとの前処理の手順 3 (リサンプリング) の標本化の周波数は "
        "192000 以下にしてください (入れた値は 200000)。"
    )
    with pytest.raises(HTTPException) as caught:
        check_step_limits({"image": [{"op": "resize", "width": 8,
                                      "height": 4097}]})
    assert caught.value.detail == (
        "画像の手順 1 (画像のリサイズ) の高さは 4096 以下にしてください "
        "(入れた値は 4097)。"
    )
    # 項目の名前も ML-EDA の項目の種類の名前 (点群の項目 cloud は point_cloud)
    with pytest.raises(HTTPException) as caught:
        check_step_limits({"cloud": [{"op": "sample_points",
                                      "points": 1_000_001}]})
    assert caught.value.detail == (
        "点群の手順 1 (点の数の統一) の点の数は 1000000 以下にしてください "
        "(入れた値は 1000001)。"
    )
    with pytest.raises(HTTPException) as caught:
        check_step_limits({"capture": [{"op": "resize", "width": 4097,
                                        "height": 8}]})
    assert str(caught.value.detail).startswith("多視点の撮影の手順 1 ")

    # 上限のある引数は, 全てエラーメッセージで日本語の名前にする (名前は
    # ML-EDA の PARAM_NAMES から引く)
    from ml_fathom.api import ENTRY_KINDS, PAIR_STEPS
    assert set(STEP_LIMITS) <= set(ml_eda.PARAM_NAMES)
    # 1 件ごとの前処理の手順の名前は ML-EDA の STEP_NAMES から引く (全て名前を持つ)
    assert set(ITEM_STEPS) <= set(ml_eda.STEP_NAMES)
    # 書き出しの項目は全て項目の種類を持ち, 名前は ML-EDA の ENTRY_KIND_NAMES から引く
    entries = {entry for form in PAIR_STEPS.values() for entry in form}
    assert set(ENTRY_KINDS) == entries
    assert set(ENTRY_KINDS.values()) <= set(ml_eda.ENTRY_KIND_NAMES)

    # 同じ名前の引数はどの手順でも同じ上限
    for name in ("channels", "max_tokens", "length", "seconds", "points"):
        with pytest.raises(HTTPException):
            check_step_limits([{"op": "any", name: STEP_LIMITS[name] + 1}])


def test_info_item_step_limits(client: TestClient) -> None:
    """
    バージョン 1 のレシピの中身の手順の一覧に, 引数の上限を添えることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 上限は STEP_LIMITS のうち, その手順の引数にあるものだけ
    steps = {
        step["op"]: step
        for step in client.get("/api/info").json()["item_steps"]
    }
    assert steps["resize"]["limits"] == {"width": 4096, "height": 4096}
    assert steps["resample"]["limits"] == {"rate": 192_000}
    assert steps["fix_length"]["limits"] == {"seconds": 600}
    assert steps["sample_points"]["limits"] == {"points": 1_000_000}
    assert steps["normalize"]["limits"] == {}
    for step in steps.values():
        assert set(step["limits"]) <= set(step["params"]), step["op"]
        assert all(
            STEP_LIMITS[name] == value
            for name, value in step["limits"].items()
        ), step["op"]
