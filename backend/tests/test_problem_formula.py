"""
書いた式で組み立てる問題を, 問題から始めて学習のプロジェクトへ書き出すことの
テスト. 目的変数を聞かず, 式で使う値をそのまま書き出すことを確かめる
"""
import importlib
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_fathom.app import create_app
from ml_fathom.formula import CONTENT_NAMES

# テストで使うトークン
TOKEN = "test-token"

# 役割の場所
PART = ml_quest.PART

# 問題の識別子 (ML-Pathfinder が付ける形)
PROBLEM = "0123456789ab"

# 倉庫の場所を決める問題 (データの全ての行を使い, モデルは無い)
WAREHOUSE = {
    "names": "倉庫: 求める 1 x 2, 0..100\n"
             "距離 = sqrt((横 - 倉庫[:, 0:1])^2 + (縦 - 倉庫[:, 1:2])^2 + 1e-6)",
    "terms": "運ぶ距離: mean(量 * 距離)",
    "measures": "平均の距離: sum(量 * 距離) / sum(量)",
}
# 複素数の波を縮めて戻す問題 (モデルで学習する)
WAVES = {
    "names": "実部 = real(array[:, 0])\n虚部 = imag(array[:, 0])\n"
             "E: モデル 実部, 虚部 -> 4\nG: モデル 4 -> 実部 と同じ",
    "terms": "戻す誤差: mse(G(E(実部, 虚部)), 実部)",
    "measures": "波の強さ: mean(実部^2)",
}
# 地区ごとの量をそろえる問題 (カテゴリの列を, 番号にして使う)
DISTRICTS = {
    "names": "倉庫: 求める 1 x 2, 0..100\n"
             "距離 = sqrt((横 - 倉庫[:, 0:1])^2 + (縦 - 倉庫[:, 1:2])^2 + 1e-6)\n"
             "地区の道 = sum_at((量 * 距離)[:, 0], int(地区[:, 0]), 3)",
    "terms": "一番遠い地区: max(地区の道)",
    "measures": "地区の合計: sum(地区の道)",
}
# 円を並べる問題 (式だけで決まり, データを使わない)
CIRCLES = {
    "names": "p: 求める 8 x 2, -3..3", "terms": "近さ: mean(exp(-dist(p)))",
    "measures": "一番近い組 (大きいほど良い): min(dist(p))",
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


def write_stores(path: Path, broken: Optional[str] = None) -> Path:
    """
    店の場所と量の表 (30 行) を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    broken: Optional[str] = None
        1 行目の値を欠けさせる列 (None なら欠けない)

    Returns
    ----------
    path: Path
        書いたファイル (客数は式で使わない列)
    """
    numbers = np.random.default_rng(0).uniform(1, 100, (30, 4)).round(2)
    names = ["横", "縦", "量", "客数"]
    rows = [[str(value) for value in row] for row in numbers]
    if broken is not None:
        rows[0][names.index(broken)] = ""
    path.write_text("\n".join(map(",".join, [names, *rows])), encoding="utf-8")

    return path


def write_districts(path: Path) -> Path:
    """
    店の場所と量に, 地区の名前を付けた表 (30 行) を書く関数

    Parameters
    ----------
    path: Path
        書く場所

    Returns
    ----------
    path: Path
        書いたファイル (店名は式で使わない列)
    """
    head, *rows = write_stores(path).read_text("utf-8").splitlines()
    names = ("東", "西", "北")
    lines = [f"{head},地区,店名", *(
        f"{row},{names[index % 3]},{'甲乙'[index % 2]}店"
        for index, row in enumerate(rows)
    )]
    path.write_text("\n".join(lines), encoding="utf-8")

    return path


def write_waves(path: Path) -> Path:
    """
    1 チャンネルの複素数の波 (40 件, 長さ 16) を .npz に書く関数

    Parameters
    ----------
    path: Path
        書く場所

    Returns
    ----------
    path: Path
        書いたファイル
    """
    speed = np.linspace(-0.4, 0.4, 40)[:, None, None]
    np.savez(path, x=(5 * np.exp(1j * speed * np.arange(16))).astype("c8"))

    return path


def save_formula(
    root: Path, formulas: dict[str, str], source: Optional[Path]
) -> Path:
    """
    問いに上から答えて式で組み立てる問題を作り, 学習のプロジェクトを書き出す
    関数

    Parameters
    ----------
    root: Path
        問題と学習のプロジェクトを置く場所
    formulas: dict[str, str]
        式の 3 つの欄 (names, terms, measures)
    source: Optional[Path]
        入れるデータ (無ければ None)

    Returns
    ----------
    path: Path
        problem.yaml のあるディレクトリ
    """
    path = root / "pathfinder" / "problems" / PROBLEM
    problem = ml_quest.new_problem("formula")
    for key, value in [
        ("issue.kind", "build"), ("issue.pain", "式で書ける課題を解きたい。"),
        ("ml.use", True), (f"{PART}.keeps", ["solution"]),
        (f"{PART}.what", "式の値を小さくする値"), (f"{PART}.role", "compose"),
    ]:
        problem = ml_quest.answer(problem, key, value)
    if source is not None:
        problem = ml_quest.attach_data(
            problem, str(source), copy_to=str(path / "data")
        )
    for key, value in formulas.items():
        problem = ml_quest.answer(problem, f"{PART}.compose.{key}", value)
    for key, value in [(f"{PART}.baseline", "今の解き方"),
                       ("verification.success", "今の解き方より良い")]:
        problem = ml_quest.answer(problem, key, value)
    ml_quest.make_project(problem, root / "project")
    ml_quest.save_problem(
        ml_quest.record_project(problem, root / "project"), path
    )

    return path


def start(client: TestClient, path: Path) -> dict[str, Any]:
    """
    保存した問題から始める関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        problem.yaml のあるディレクトリ

    Returns
    ----------
    started: dict[str, Any]
        始めた結果
    """
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    started: dict[str, Any] = response.json()

    return started


def progress(client: TestClient) -> dict[str, Any]:
    """
    作った問題の, データの分析の段階の進みを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    found: dict[str, Any]
        進み
    """
    response = client.get("/api/progress", params={"problem": PROBLEM})
    assert response.status_code == 200, response.text
    found: dict[str, Any] = response.json()

    return found


def test_table_is_exported_without_target(
    client: TestClient, tmp_path: Path
) -> None:
    """
    式で組み立てる問題は, 目的変数も手順も足さずに書き出せ, 式で使わない列を
    落とし, 段階が済みになる
    """
    source = write_stores(tmp_path / "stores.csv")
    started = start(client, save_formula(tmp_path, WAREHOUSE, source))
    found = started["source"]
    assert found["problem_formula"] is True and found["target"] is None
    assert any("書き出した値の単位" in note for note in started["notes"])
    assert progress(client)["next"]["label"] != "決めてほしいことを決める"

    recipe = client.get(f"/api/sources/{found['id']}/recipe").json()
    assert recipe["task"] == "none" and recipe["split"]["method"] == "none"
    assert recipe["steps"] == [{"op": "drop_columns", "columns": ["客数"]}]

    done = client.post(f"/api/sources/{found['id']}/export_project",
                       json={"recipe": recipe})
    assert done.status_code == 200, done.text
    frame = ml_eda.load_dataset(done.json()["path"]).frames["train"]
    given = ml_eda.load_data(source).frame
    assert list(frame.columns) == ["横", "縦", "量"]
    assert np.allclose(frame.to_numpy(), given[["横", "縦", "量"]].to_numpy())
    assert progress(client)["state"] == "done"


def test_complex_array_keeps_its_values(
    client: TestClient, tmp_path: Path
) -> None:
    """
    複素数の配列を使う式の問題は, 標準化しない元の値のまま書き出す
    """
    source = write_waves(tmp_path / "waves.npz")
    found = start(client, save_formula(tmp_path, WAVES, source))["source"]
    recipe = client.get(f"/api/sources/{found['id']}/recipe").json()
    assert not recipe.get("item_steps")

    done = client.post(f"/api/sources/{found['id']}/export_project",
                       json={"recipe": recipe})
    assert done.status_code == 200, done.text
    values = [np.load(path) for path in Path(done.json()["path"]).rglob("*.npy")
              if np.iscomplexobj(np.load(path, mmap_mode="r"))]
    assert values and all(np.allclose(np.abs(item), 5) for item in values)


def test_problem_without_data_needs_no_analysis(
    client: TestClient, tmp_path: Path
) -> None:
    """
    データを使わない式の問題は, この段階が要らないと伝え, 問題の設定へ戻さない
    """
    path = save_formula(tmp_path, CIRCLES, None)
    found = progress(client)
    assert found["state"] == "skip" and found["back"] is None
    assert "この段階は必要ありません" in found["summary"]
    refused = client.post("/api/problems/start", json={"path": str(path)})
    assert refused.status_code == 422
    assert refused.json()["detail"] == found["summary"]


def test_missing_value_stops_export(
    client: TestClient, tmp_path: Path
) -> None:
    """
    式で使う列に欠けた値が残る間は書き出さず, 無くす手順を選ぶよう伝える.
    標準化で値を変える「学習できる形にする手順」は勧めない
    """
    source = write_stores(tmp_path / "stores.csv", "縦")
    found = start(client, save_formula(tmp_path, WAREHOUSE, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = client.get(f"{base}/recipe").json()
    seen = client.post(f"{base}/preview", json={"recipe": recipe, "upto": 1})
    assert seen.json()["missing_columns"] == ["縦"]
    ahead = progress(client)["next"]
    assert ahead["label"] == "欠けた値を無くす" and "縦" in ahead["detail"]

    refused = client.post(f"{base}/export_project", json={"recipe": recipe})
    assert refused.status_code == 422
    assert "「欠損のある行の削除」か「欠損の補完」" in refused.json()["detail"]
    assert "学習できる形" not in refused.json()["detail"]

    fixed = {**recipe, "steps": [
        *recipe["steps"], {"op": "drop_missing", "columns": ["縦"]}
    ]}
    done = client.post(f"{base}/export_project", json={"recipe": fixed})
    assert done.status_code == 200, done.text


def test_missing_value_of_unused_column_is_allowed(
    client: TestClient, tmp_path: Path
) -> None:
    """
    式で使わない列の欠けた値は, その列を残すレシピでも書き出しを止めない
    """
    source = write_stores(tmp_path / "stores.csv", "客数")
    found = start(client, save_formula(tmp_path, WAREHOUSE, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = {**client.get(f"{base}/recipe").json(), "steps": []}
    seen = client.post(f"{base}/preview", json={"recipe": recipe, "upto": 0})
    assert "客数" in seen.json()["features"]
    assert seen.json()["missing_columns"] == []
    done = client.post(f"{base}/export_project", json={"recipe": recipe})
    assert done.status_code == 200, done.text


def test_category_used_in_formula_needs_encoding(
    client: TestClient, tmp_path: Path
) -> None:
    """
    式で使うカテゴリの列は, 番号にするまで書き出さず, 足す手順を伝える. 式で使わ
    ない文字の列は, 残っていても止めない
    """
    source = write_districts(tmp_path / "stores.csv")
    found = start(client, save_formula(tmp_path, DISTRICTS, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = {**client.get(f"{base}/recipe").json(), "steps": []}
    seen = client.post(f"{base}/preview", json={"recipe": recipe, "upto": 0})
    assert seen.json()["text_columns"] == ["地区"]
    refused = client.post(f"{base}/export_project", json={"recipe": recipe})
    assert refused.status_code == 422
    assert "式で使う列 (地区)" in refused.json()["detail"]
    assert "「ラベルエンコード」" in refused.json()["detail"]
    assert "学習できる形" not in refused.json()["detail"]
    client.put(f"{base}/recipe", json=recipe)
    ahead = progress(client)["next"]
    assert "地区" in ahead["detail"] and "「ラベルエンコード」" in ahead["detail"]

    fixed = {**recipe, "steps": [{"op": "label_encode", "columns": ["地区"]}]}
    done = client.post(f"{base}/export_project", json={"recipe": fixed})
    assert done.status_code == 200, done.text
    frame = ml_eda.load_dataset(done.json()["path"]).frames["train"]
    assert sorted(frame["地区"].unique()) == [0, 1, 2]
    assert set(frame["店名"]) == {"甲店", "乙店"}
    assert progress(client)["state"] == "done"


@pytest.mark.parametrize("formulas, change, expected", [
    (WAREHOUSE, {"steps": [{"op": "standardize", "columns": "auto"}]},
     [{"op": "standardize", "names": ["横", "縦", "量"]}]),
    (WAREHOUSE, {"steps": [{"op": "log", "columns": ["量", "客数"]},
                           {"op": "minmax", "columns": ["客数"]}]},
     [{"op": "log", "names": ["量"]}]),
    (WAVES, {"item_steps": [{"op": "standardize_array"}]},
     [{"op": "standardize_array", "names": ["array"]}]),
])
def test_preview_tells_changed_units(
    client: TestClient, tmp_path: Path, formulas: dict[str, str],
    change: dict[str, Any], expected: list[dict[str, Any]]
) -> None:
    """
    標準化などを自分で足したら, 止めずに, 式で使う値のうち単位の変わる列か
    中身の名前を返す
    """
    source = (write_waves(tmp_path / "waves.npz") if formulas is WAVES
              else write_stores(tmp_path / "stores.csv"))
    found = start(client, save_formula(tmp_path, formulas, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = client.get(f"{base}/recipe").json()
    for body, wanted in [(recipe, []), ({**recipe, **change}, expected)]:
        seen = client.post(f"{base}/preview", json={
            "recipe": body, "upto": len(body.get("steps") or [])
        })
        assert seen.status_code == 200, seen.text
        assert seen.json()["unit_changes"] == wanted
    done = client.post(f"{base}/export_project",
                       json={"recipe": {**recipe, **change}})
    assert done.status_code == 200, done.text


def test_content_names_match_the_formulas() -> None:
    """
    単位の変わる中身の名前が, 式で書く名前と同じ (文は, 番号の並びにするだけ
    なので除く)
    """
    names = importlib.import_module("ml_quest.compose_names").CONTENT_NAMES
    assert {**CONTENT_NAMES, "text": "text"} == names
