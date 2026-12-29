"""
数値の配列のフォルダを, 1 件に 2 種類以上の配列がそろう組として読むとき (力, 形, 温
度から動いた量を求める計算など) のテスト
"""
from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_array import add_source
from test_array import client as client

# 計算の数
RUNS = 6


def write_runs(root: Path, place: str, runs: list[str]) -> Path:
    """
    計算ごとに 4 種類の配列を, 置き方の決まりどおりに書く関数

    左上の値は, 計算の番号と種類の番号の和にする

    Parameters
    ----------
    root: Path
        書くフォルダ
    place: str
        種類 kind と計算 run から場所を作る書き方
    runs: list[str]
        計算の名前

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for number, run in enumerate(runs):
        for order, kind in enumerate(("push", "thick", "warm", "bend")):
            path = root / place.format(kind=kind, run=run)
            path.parent.mkdir(parents=True, exist_ok=True)
            values = np.full((8, 8), number + order, dtype=np.float32)
            values[1:] += np.arange(8) / 8
            np.save(path, values)

    return root


def change(client: TestClient, sid: str, **options: Any) -> dict[str, Any]:
    """
    読み込みの設定を変え, 分析の概要を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    sid: str
        データの ID
    **options: Any
        読み込みの設定

    Returns
    ----------
    summary: dict[str, Any]
        読み直した後の概要
    """
    answer = client.patch(f"/api/sources/{sid}", json={"options": options})
    assert answer.status_code == 200, answer.text
    profile = client.get(f"/api/sources/{sid}/profile").json()
    summary: dict[str, Any] = profile["summary"]

    return summary


@pytest.mark.parametrize("place", [
    "{kind}/{run}.npy", "{run}/{kind}.npy", "{run}_{kind}.npy"
])
def test_kinds_are_exported_together(
    client: TestClient, tmp_path: Path, place: str
) -> None:
    """
    3 つの置き方を組として読み, 正解の種類を選ぶと, 残りの種類も書き出すか

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    place: str
        置き方

    Returns
    ----------
    None
    """
    root = write_runs(tmp_path / "runs", place,
                      [f"{run:04}" for run in range(RUNS)])
    sid = add_source(client, root)["id"]
    base = f"/api/sources/{sid}"
    apart = client.get(f"{base}/profile").json()
    assert apart["summary"]["rows"] == 4 * RUNS
    assert apart["summary"]["array_kinds"] is None
    summary = change(client, sid, folders="pair")
    assert summary["rows"] == RUNS
    assert summary["array_kinds"] == {
        "names": ["bend", "push", "thick", "warm"], "swap": None
    }
    change(client, sid, folders="pair", input="push", target="bend")
    recipe = client.get(f"{base}/recipe").json()
    assert recipe["target"] == "target"
    assert [item["name"] for item in recipe["materials"]] == ["thick", "warm"]
    done = client.post(f"{base}/export", json={
        "recipe": recipe, "name": "runs", "out_dir": str(tmp_path / "out")
    })
    assert done.status_code == 200, done.text
    # 同じ計算の配列どうしが 1 件に並ぶか (種類ごとに, 計算の番号を足した値)
    dataset = ml_eda.load_dataset(done.json()["path"])
    arrays, (_, answer) = dataset.materials("train"), dataset.arrays("train")
    numbers = arrays["thick"][:, 0, 0] - 1
    assert {*numbers.tolist()} < {*range(RUNS)}
    assert np.allclose(arrays["warm"][:, 0, 0], numbers + 2)
    assert np.allclose(np.reshape(answer, (len(numbers), -1))[:, 0],
                       numbers + 3)


@pytest.mark.parametrize("place, wrong, swap", [
    ("{run}/{kind}.npy", {}, {"folders": "pair_file"}),
    ("{kind}/{run}.npy", {}, {"folders": "pair_folder"}),
    ("{kind}_{run}.npy", {}, {"input": "bend"}),
])
def test_swapped_kinds_are_read_again(
    client: TestClient, tmp_path: Path, place: str,
    wrong: dict[str, str], swap: dict[str, str]
) -> None:
    """
    計算の名前も言葉で, 種類と件を取り違えたときに, 返した設定で読み直すと正しく
    読めるか. 気付きの文が伝える直し方とも同じか

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    place: str
        置き方
    wrong: dict[str, str]
        取り違えたまま選んだ設定
    swap: dict[str, str]
        入れ替える設定

    Returns
    ----------
    None
    """
    runs = ["alpha", "bravo", "carol"]
    root = write_runs(tmp_path / "runs", place, runs)
    sid = add_source(client, root)["id"]
    summary = change(client, sid, folders="pair", **wrong)
    assert summary["array_kinds"] == {"names": runs, "swap": swap}
    findings = client.get(f"/api/sources/{sid}/profile").json()["findings"]
    told, = [found for found in findings
             if found["code"] == "array_kinds_swapped"]
    assert told["severity"] == "warning"
    (_, value), = swap.items()
    words = {"pair_file": "ファイル名ごとに", "pair_folder": "フォルダごとに"}
    assert words.get(value, f"「{value}」") in told["message"]
    fixed = change(client, sid, **{"folders": "pair", **swap})
    assert fixed["rows"] == len(runs)
    assert fixed["array_kinds"]["names"] == ["bend", "push", "thick", "warm"]


def test_choosing_other_kinds_starts_the_recipe_again(
    client: TestClient, tmp_path: Path
) -> None:
    """
    組の分け方か, 入力と正解の種類を選び直すと, 列の合わなくなる保存したレシピを消
    し, 同じ読み方のままなら残すか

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
    root = write_runs(tmp_path / "runs", "{kind}/{run}.npy",
                      [f"{run:04}" for run in range(RUNS)])
    sid = add_source(client, root)["id"]
    base = f"/api/sources/{sid}"
    chosen = {"folders": "pair", "input": "push", "target": "bend"}
    change(client, sid, **chosen)

    def saved() -> bool:
        recipe = client.get(f"{base}/recipe").json()
        kept = recipe["split"].get("seed") == 7
        done = client.put(f"{base}/recipe", json={"recipe": {
            **recipe, "split": {**recipe["split"], "seed": 7}
        }})
        assert done.status_code == 200, done.text

        return kept

    assert not saved()
    # 使う配列の変わらない設定だけを変えても, 同じ列のまま
    change(client, sid, **chosen, follow_links=True)
    assert saved()
    change(client, sid, **{**chosen, "target": "warm"})
    assert not saved()
    change(client, sid, **{**chosen, "target": "warm",
                           "folders": "pair_folder"})
    assert not saved()
