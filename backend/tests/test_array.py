from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from ml_fathom.app import create_app
from ml_fathom.array_target import (
    array_item,
    array_pairs,
    check_array_start,
    target_array,
    target_array_column,
)
from ml_fathom.array_view import SIDE_LIMIT, array_view, parse_slice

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


def write_arrays(path: Path, **arrays: np.ndarray) -> Path:
    """
    名前を付けた配列を 1 つの .npz に保存する関数

    Parameters
    ----------
    path: Path
        保存する場所
    **arrays: np.ndarray
        名前と配列

    Returns
    ----------
    path: Path
        保存した場所
    """
    # 先頭の軸が件
    np.savez(path, **arrays)

    return path


def two_channel_pair(count: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """
    単位の違う 2 チャンネルの場 (300 K 付近と 0.01 m/s 付近) の組を作る関数

    Parameters
    ----------
    count: int = 6
        件数

    Returns
    ----------
    pair: tuple[np.ndarray, np.ndarray]
        入力と正解 (件, チャンネル, 縦, 横)
    """
    rng = np.random.default_rng(0)
    x = np.stack([
        300 + 20 * rng.normal(size=(count, 8, 8)),
        0.01 * (1 + 0.3 * rng.normal(size=(count, 8, 8))),
    ], axis=1).astype(np.float32)
    y = (x * 0.9).astype(np.float32)

    return x, y


def add_source(
    client: TestClient, path: Path, **options: Any
) -> dict[str, Any]:
    """
    データを登録して登録した記録を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        データの場所
    **options: Any
        読み込みの設定

    Returns
    ----------
    source: dict[str, Any]
        登録したデータ
    """
    response = client.post(
        "/api/sources", json={"path": str(path), "options": options}
    )
    assert response.status_code == 201, response.text
    source: dict[str, Any] = response.json()

    return source


def test_grid_view_gives_shape_values_and_whole_range() -> None:
    # 2 次元の場は, 形, 名前, 値の行, チャンネルの全体の範囲を返す
    field = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    view = array_view(field, ["温度"])
    assert view["form"] == "array"
    assert view["shape"] == [1, 3, 4]
    assert view["channels"] == ["温度"]
    assert view["view"] == "grid"
    assert view["slice"] is None
    assert view["values"] == field[0].tolist()
    assert (view["min"], view["max"]) == (0.0, 11.0)
    assert view["reduced"] is False


def test_line_view_for_one_dimensional_space() -> None:
    # 空間が 1 次元なら線. 値は並び
    wave = np.sin(np.linspace(0, 6, 50, dtype=np.float32))[None, :]
    view = array_view(wave, ["y"])
    assert view["view"] == "line"
    assert len(view["values"]) == 50
    assert view["slice"] is None


def test_channel_picks_that_channel_only() -> None:
    # 単位の違うチャンネルは, 選んだチャンネルの範囲だけを返す
    x, _ = two_channel_pair(1)
    second = array_view(x[0], ["x0", "x1"], channel=1)
    assert second["channels"] == ["x0", "x1"]
    assert second["max"] < 0.1
    first = array_view(x[0], ["x0", "x1"], channel=0)
    assert first["min"] > 100


def test_slice_moves_the_cut_but_not_the_color_range() -> None:
    # 3 次元の空間は切り口を選ぶ. 範囲は全ての切り口から (動かしても同じ)
    volume = np.arange(4 * 3 * 3, dtype=np.float32).reshape(1, 4, 3, 3)
    first = array_view(volume, ["v"], 0, [0])
    last = array_view(volume, ["v"], 0, [3])
    assert first["slice"] == [0]
    assert last["slice"] == [3]
    assert first["values"] != last["values"]
    assert last["values"] == volume[0, 3].tolist()
    assert (first["min"], first["max"]) == (last["min"], last["max"])
    assert (last["min"], last["max"]) == (0.0, 35.0)


def test_four_dimensional_space_needs_two_positions() -> None:
    # 空間が 4 次元なら切り口の位置は 2 つ
    cube = np.zeros((1, 2, 3, 4, 5), dtype=np.float32)
    view = array_view(cube, ["c"], 0, [1, 2])
    assert view["slice"] == [1, 2]
    assert np.shape(view["values"]) == (4, 5)
    with pytest.raises(ValueError, match="切り口の指定は 2 個"):
        array_view(cube, ["c"], 0, [1])


def test_empty_array_is_refused_in_japanese() -> None:
    # 長さ 0 の軸があると間引く幅が 0 になるので, 日本語の文で断る
    # (断らないと range() の英語の例外がそのまま画面に出る)
    for shape in ((1, 0, 4), (1, 3, 0), (0, 3, 4)):
        empty = np.zeros(shape, dtype=np.float32)
        with pytest.raises(ValueError, match="中身の無い配列"):
            array_view(empty, ["x"])


def test_long_sides_are_thinned_with_one_stride() -> None:
    # 長い辺が上限を超えたら, 縦横に同じ幅で間引き, 範囲は間引く前の全体から
    rng = np.random.default_rng(0)
    big = rng.normal(size=(1, 512, 1024)).astype(np.float32)
    big[0, 1, 1] = 1000.0
    view = array_view(big, ["x"])
    assert view["reduced"] is True
    assert np.shape(view["values"]) == (128, 256)
    assert max(np.shape(view["values"])) <= SIDE_LIMIT
    assert view["max"] == 1000.0
    # 間引いた値は元の値の 4 つおき
    assert view["values"][1][1] == pytest.approx(float(big[0, 4, 4]), rel=1e-6)
    long_line = array_view(np.zeros((1, 1000), dtype=np.float32), ["y"])
    assert long_line["reduced"] is True
    assert len(long_line["values"]) == 250


def test_non_finite_values_become_none_and_do_not_set_the_range() -> None:
    # 有限でない値は値の無い位置にし, 範囲に数えない
    field = np.array([[[1.0, np.nan], [np.inf, 3.0]]], dtype=np.float32)
    view = array_view(field, ["x"])
    assert view["values"] == [[1.0, None], [None, 3.0]]
    assert (view["min"], view["max"]) == (1.0, 3.0)
    empty = array_view(np.full((1, 2, 2), np.nan, dtype=np.float32), ["x"])
    assert (empty["min"], empty["max"]) == (None, None)


def test_values_keep_seven_significant_digits() -> None:
    # float32 で意味のある桁だけを送る (JSON を大きくしない)
    field = np.array([[[312.39999, 0.010010353]]], dtype=np.float32)
    assert array_view(field, ["x"])["values"] == [[312.4, 0.01001035]]


def test_bad_channel_and_position_are_refused_with_the_range() -> None:
    field = np.zeros((2, 3, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="チャンネル 2 がありません"):
        array_view(field, ["a", "b"], channel=2)
    with pytest.raises(ValueError, match="軸 1 の位置 3 がありません"):
        array_view(field, ["a", "b"], 0, [3])
    # 名前の数が合わなければ番号にする
    assert array_view(field, ["a"], 0, [0])["channels"] == ["0", "1"]


def test_parse_slice_reads_integers_and_refuses_others() -> None:
    assert parse_slice(None) == []
    assert parse_slice("") == []
    assert parse_slice("3, 0") == [3, 0]
    with pytest.raises(ValueError, match="整数で並べて"):
        parse_slice("a,1")


def test_register_sets_the_target_array_column(
    client: TestClient, tmp_path: Path
) -> None:
    # 配列のデータは, 登録すると正解の配列を指す列が目的の列になる. 正解が
    # 無ければ目的の列は無い
    x, y = two_channel_pair()
    both = add_source(client, write_arrays(tmp_path / "both.npz", x=x, y=y))
    assert both["kind"] == "array"
    assert both["target"] == "target"
    only = add_source(client, write_arrays(tmp_path / "only.npz", x=x))
    assert only["target"] is None


def test_default_recipe_uses_the_recommended_steps(
    client: TestClient, tmp_path: Path
) -> None:
    # 保存したレシピが無い配列のデータは, 分析が勧める前処理を入れたレシピが
    # 既定になる. 正解の配列が無ければ, 正解の手順とタスクが無い
    x, y = two_channel_pair()
    both = add_source(client, write_arrays(tmp_path / "both.npz", x=x, y=y))
    recipe = client.get(f"/api/sources/{both['id']}/recipe").json()
    assert recipe["task"] == "regression"
    assert recipe["target"] == "target"
    assert recipe["item_steps"] == [{"op": "standardize_array"}]
    assert recipe["target_steps"] == [{"op": "align_array"}]
    assert recipe["split"]["method"] == "random"
    only = add_source(client, write_arrays(tmp_path / "only.npz", x=x))
    bare = client.get(f"/api/sources/{only['id']}/recipe").json()
    assert bare["task"] == "none"
    assert bare["item_steps"] == [{"op": "standardize_array"}]
    assert bare.get("target") is None and not bare.get("target_steps")
    # 保存したレシピがあればそのまま返す
    saved = {**recipe, "task": "regression", "item_steps": []}
    client.put(f"/api/sources/{both['id']}/recipe", json={"recipe": saved})
    assert client.get(f"/api/sources/{both['id']}/recipe").json()[
        "item_steps"
    ] == []


def test_item_returns_input_and_target_views(
    client: TestClient, tmp_path: Path
) -> None:
    x, y = two_channel_pair()
    source = add_source(client, write_arrays(tmp_path / "pair.npz", x=x, y=y))
    base = f"/api/sources/{source['id']}/items/2/array"
    got = client.get(base)
    assert got.status_code == 200
    assert got.headers["cache-control"] == "private, max-age=60"
    assert got.json()["values"] == pytest.approx(x[2, 0], rel=1e-6)
    second = client.get(base, params={"side": "target", "channel": 1}).json()
    assert second["channels"] == ["y0", "y1"]
    assert second["values"] == pytest.approx(y[2, 1], rel=1e-6)
    assert second["max"] < 0.1


def test_item_refuses_bad_requests(client: TestClient, tmp_path: Path) -> None:
    x, y = two_channel_pair()
    source = add_source(client, write_arrays(tmp_path / "pair.npz", x=x, y=y))
    base = f"/api/sources/{source['id']}/items"
    assert client.get(f"{base}/99/array").status_code == 404
    bad = client.get(f"{base}/0/array", params={"channel": 5})
    assert bad.status_code == 422
    assert "チャンネル 5 がありません" in bad.json()["detail"]
    odd = client.get(f"{base}/0/array", params={"slice": "x"})
    assert odd.status_code == 422
    # 正解の配列の無いデータでは, 正解を見せない
    only = add_source(client, write_arrays(tmp_path / "only.npz", x=x))
    missing = client.get(
        f"/api/sources/{only['id']}/items/0/array", params={"side": "target"}
    )
    assert missing.status_code == 422
    assert "正解の配列がありません" in missing.json()["detail"]
    # 配列でないデータは使えない
    table = tmp_path / "table.csv"
    table.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    csv = add_source(client, table)
    refused = client.get(f"/api/sources/{csv['id']}/items/0/array")
    assert refused.status_code == 422


def test_changing_the_chosen_arrays_updates_the_target_column(
    client: TestClient, tmp_path: Path
) -> None:
    # 入力と正解の配列を選び直すと, 目的の列も合わせて変わる
    x, y = two_channel_pair()
    path = write_arrays(tmp_path / "many.npz", before=x, after=y, other=y)
    source = add_source(client, path)
    sid = source["id"]
    assert source["target"] == "target"
    profile = client.get(f"/api/sources/{sid}/profile").json()
    assert profile["items"]["candidates"] == ["before", "after", "other"]
    chosen = client.patch(
        f"/api/sources/{sid}",
        json={"options": {"input": "before", "target": "other"}},
    )
    assert chosen.status_code == 200
    assert chosen.json()["target"] == "target"
    shown = client.get(
        f"/api/sources/{sid}/items/0/array", params={"side": "target"}
    ).json()
    assert shown["values"] == pytest.approx(y[0, 0], rel=1e-6)


def test_item_preview_shows_before_and_after_per_channel(
    client: TestClient, tmp_path: Path
) -> None:
    # 標準化の前後を, 選んだチャンネルごとに返す (単位の違う 2 つのチャンネルで,
    # 前は元の単位, 後は標準化した値)
    x, y = two_channel_pair(20)
    source = add_source(client, write_arrays(tmp_path / "pair.npz", x=x, y=y))
    recipe = {
        "format_version": 1, "target": "target", "task": "regression",
        "steps": [], "item_steps": [{"op": "standardize_array"}],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
    }
    url = f"/api/sources/{source['id']}/item_preview"
    for channel, big in ((0, True), (1, False)):
        got = client.post(
            url, json={"recipe": recipe, "count": 2, "channel": channel}
        )
        assert got.status_code == 200, got.text
        item = got.json()["items"][0]
        assert item["shape"] == [2, 8, 8]
        assert item["label"].startswith("y[")
        assert (item["before"]["min"] > 100) is big
        assert -6 < item["after"]["min"] < item["after"]["max"] < 6
    bad = client.post(url, json={"recipe": recipe, "count": 2, "channel": 3})
    assert bad.status_code == 422
    assert "チャンネル 3 がありません" in bad.json()["detail"]


def test_coarse_volume_shows_the_same_place(tmp_path: Path) -> None:
    # 格子を粗くした後は, 選んだ点を含む点の切り口を見せる. 前の番号のままだと,
    # 奥の切り口を選んだときに範囲の外で止まり, 手前でも違う場所を見せる
    volume = np.arange(9.0)[:, None, None] * np.ones((1, 9, 4, 4))
    path = write_arrays(
        tmp_path / "volumes.npz", x=np.stack([volume] * 4),
        y=np.stack([volume] * 4)
    )
    data = ml_eda.load_data(path, "array_file")
    coarse = volume[:, :8].reshape(1, 4, 2, 4, 4).mean(axis=2)
    items = [{"index": 0, "label": "y[0]", "before": volume, "after": coarse}]
    steps = [{"op": "coarsen_array", "cells": [2, 1, 1],
              "state": {"cells": [2, 1, 1], "method": "mean"}}]
    # 5 番目の点は, 粗くした後の 2 番目 (4 と 5 の平均) に入る. 割り切れずに余っ
    # た終わりの点では, 最後の点を見せる
    for picked, place, value in (([5], [2], 4.5), ([8], [3], 6.5)):
        (pair,) = array_pairs(data, items, 0, picked, steps)
        assert pair["shape"] == [1, 4, 4, 4]
        assert pair["before"]["slice"] == picked
        assert pair["before"]["values"][0][0] == picked[0]
        assert pair["after"]["slice"] == place
        assert pair["after"]["values"][0][0] == value

    # 形を変えない手順では, 前と同じ番号のまま
    items[0]["after"] = volume
    (pair,) = array_pairs(data, items, 0, [8], [{"op": "standardize_array"}])
    assert pair["after"]["slice"] == [8]


def test_export_returns_target_array_hints(
    client: TestClient, tmp_path: Path
) -> None:
    # 正解の配列の手順で書き出すと, ヒントに正解の形と入力の標準化の値が付く
    x, y = two_channel_pair(20)
    source = add_source(client, write_arrays(tmp_path / "pair.npz", x=x, y=y))
    recipe = {
        "format_version": 1, "target": "target", "task": "regression",
        "steps": [], "item_steps": [{"op": "standardize_array"}],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
    }
    got = client.post(
        f"/api/sources/{source['id']}/export",
        json={"recipe": recipe, "name": "pair"},
    )
    assert got.status_code == 200, got.text
    hints = got.json()["hints"]
    assert hints["target_array"]["shape"] == [2, 8, 8]
    assert hints["target_array"]["channels"] == 2
    assert hints["target_array"]["column"] == "target"
    scale = hints["target_array"]["input_scale"]
    assert len(scale["center"]) == 2
    assert scale["center"][0] > 100 > scale["center"][1]


def test_target_array_is_none_without_the_array_step() -> None:
    assert target_array({"target_kind": "label"}) is None
    shown = target_array({
        "target_kind": "array", "target": "target", "outputs": 1,
        "target_shape": [1, 4, 4], "input_scale": None,
    })
    assert shown == {
        "column": "target", "shape": [1, 4, 4], "channels": 1,
        "input_scale": None, "dtype": "float32", "input_dtype": "float32",
    }


def test_check_array_start_accepts_arrays_with_a_target(
    tmp_path: Path
) -> None:
    # 問題から始めるときの確認. 正解の配列のある配列のデータは通り, 他は
    # 理由を付けて止める
    x, y = two_channel_pair()
    path = write_arrays(tmp_path / "pair.npz", x=x, y=y)
    data = ml_eda.load_data(path, "array_file")
    assert target_array_column(data) == "target"
    check_array_start(data, path, "target")
    check_array_start(data, path, None)
    with pytest.raises(HTTPException) as odd:
        check_array_start(data, path, "min")
    assert odd.value.status_code == 422
    assert "正解の配列を指す列は target" in odd.value.detail

    only = write_arrays(tmp_path / "only.npz", x=x)
    alone = ml_eda.load_data(only, "array_file")
    with pytest.raises(HTTPException) as missing:
        check_array_start(alone, only, "target")
    assert "正解の配列がありません" in missing.value.detail

    table = tmp_path / "table.csv"
    table.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    plain = ml_eda.load_data(table, "csv")
    with pytest.raises(HTTPException) as wrong:
        check_array_start(plain, table, "b")
    assert "正解が数値の配列の問題で使えるのは" in wrong.value.detail
    assert target_array_column(plain) is None


def test_array_item_reads_by_side(tmp_path: Path) -> None:
    x, y = two_channel_pair()
    path = write_arrays(tmp_path / "pair.npz", x=x, y=y)
    data = ml_eda.load_data(path, "array_file")
    assert np.allclose(array_item(data, 1, "input"), x[1])
    assert np.allclose(array_item(data, 1, "target"), y[1])
