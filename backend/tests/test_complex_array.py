import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_array import add_source, write_arrays
from test_array import client as client

# 標準化して書き出すレシピ
RECIPE: dict[str, Any] = {
    "format_version": 1, "target": "target", "task": "regression",
    "steps": [], "item_steps": [{"op": "standardize_array"}],
    "target_steps": [{"op": "align_array"}],
    "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
}


@pytest.fixture(autouse=True)
def lost_imaginary() -> Iterator[None]:
    """
    虚部を捨てる変換の警告を, エラーにするフィクスチャ

    Parameters
    ----------
    None

    Yields
    ----------
    None
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*discards the imaginary")
        yield


def waves(count: int = 20) -> np.ndarray:
    """
    大きさの違う 2 チャンネルの複素数の波を作る関数

    Parameters
    ----------
    count: int = 20
        件数

    Returns
    ----------
    values: np.ndarray
        (件, チャンネル, 縦, 横) の complex64. 件 1 は, 件 0 と虚部だけが違う
    """
    rng = np.random.default_rng(0)
    shape = (count, 2, 6, 5)
    sizes = np.array([3.0, 0.02])[:, None, None]
    values = sizes * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    values[1] = values[0].real - 2j * values[0].imag

    return values.astype(np.complex64)


def test_imaginary_part_changes_the_picture(
    client: TestClient, tmp_path: Path
) -> None:
    # 虚部だけが違う 2 件で, 大きさの絵も位相の絵も変わる. 形は元の配列の形の
    # ままで, 位相の範囲はどの件も -π から π の一周
    x = waves()
    source = add_source(client, write_arrays(tmp_path / "w.npz", x=x, y=x))
    names = ["x0 の大きさ", "x0 の位相", "x1 の大きさ", "x1 の位相"]
    for channel in range(4):
        own, part = divmod(channel, 2)
        shown = []
        for index in (0, 1):
            view = client.get(
                f"/api/sources/{source['id']}/items/{index}/array",
                params={"channel": channel},
            ).json()
            assert view["channels"] == names
            assert view["shape"] == [2, 6, 5]
            assert view["part"] == ("magnitude", "phase")[part]
            wanted = (np.abs, np.angle)[part](x[index, own])
            assert np.array(view["values"]) == pytest.approx(wanted, rel=1e-5)
            assert (view["min"], view["max"]) == (
                (-np.pi, np.pi) if part
                else (0, pytest.approx(np.abs(x[index, own]).max(), rel=1e-5))
            )
            shown.append(np.array(view["values"]))
        assert not np.allclose(shown[0], shown[1], rtol=0.01, atol=0)
    bad = client.get(
        f"/api/sources/{source['id']}/items/0/array", params={"channel": 4}
    )
    assert bad.status_code == 422
    assert "(0 から 3 まで)" in bad.json()["detail"]


def test_preview_splits_before_and_after(
    client: TestClient, tmp_path: Path
) -> None:
    # 前処理の前と後の両方で, 大きさと位相を選べる. 標準化は大きさだけを変え,
    # 位相は変えない
    x = waves()
    source = add_source(client, write_arrays(tmp_path / "w.npz", x=x, y=x))
    sizes = np.sqrt((np.abs(x) ** 2).mean(axis=(0, 2, 3)))
    for channel in range(4):
        got = client.post(
            f"/api/sources/{source['id']}/item_preview",
            json={"recipe": RECIPE, "count": 1, "channel": channel},
        )
        assert got.status_code == 200, got.text
        item = got.json()["items"][0]
        own, part = divmod(channel, 2)
        before, after = (np.array(item[side]["values"])
                         for side in ("before", "after"))
        assert item["before"]["part"] == item["after"]["part"]
        if part:
            assert after == pytest.approx(before, rel=1e-4, abs=1e-4)
        else:
            # 学習用の件だけで求めるので, 全体の値とは少し違う
            assert after == pytest.approx(before / sizes[own], rel=0.2)


def test_table_and_hints_tell_the_complex_values(
    client: TestClient, tmp_path: Path
) -> None:
    # 値の表には位相の平均とそろい方が付き, 書き出した後の説明には, 複素数の
    # 型と, 平均を引いていない標準化の値が出る
    x = waves()
    x[:, 1] = 0
    source = add_source(
        client, write_arrays(tmp_path / "w.npz", x=x, y=x.real)
    )
    items = client.get(
        f"/api/sources/{source['id']}/profile"
    ).json()["items"]
    assert items["input"]["dtype"] == "complex64"
    assert "dtype" not in items["target"]
    first, second = items["input"]["stats"]
    assert first["min"] >= 0 and 0 <= first["phase_alignment"] <= 1
    assert -np.pi <= first["phase_mean"] <= np.pi
    # 値が全て 0 のチャンネルには位相が無い
    assert (second["phase_mean"], second["phase_alignment"]) == (None, None)
    assert "phase_mean" not in items["target"]["stats"][0]

    got = client.post(
        f"/api/sources/{source['id']}/export",
        json={"recipe": RECIPE, "name": "waves"},
    )
    assert got.status_code == 200, got.text
    hints = got.json()["hints"]
    assert hints["input_dtype"] == "complex64"
    shown = hints["target_array"]
    assert (shown["input_dtype"], shown["dtype"]) == ("complex64", "float32")
    assert shown["input_scale"]["center"] == [0, 0]
    assert shown["input_scale"]["scale"][0] == pytest.approx(
        np.sqrt((np.abs(x[:, 0]) ** 2).mean()), rel=0.2
    )
