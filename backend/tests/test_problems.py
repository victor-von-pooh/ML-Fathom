import dataclasses
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ml_eda
import ml_quest
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from ml_quest.problem import set_value
from samples import CLASSIFICATION_SAMPLE, FORECAST_SAMPLE

from ml_fathom import problems
from ml_fathom.app import create_app
from ml_fathom.store import SourceStore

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


def write_problem(tmp_path: Path) -> Path:
    """
    総菜の見本の問題の設定に, 日々の売れた数の表を入れて保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    """
    # 40 日 × 2 店 × 2 品. 客数は予測の時点で分からない列. 店と品は番号
    # (数値でない列が学習に使う列に残ると書き出さないため)
    rows = [
        {"date": day.strftime("%Y-%m-%d"), "store": store, "item": item,
         "sales": 10 + day.day_of_week, "temperature_forecast": 15.0,
         "promo": 0, "customers": (10 + day.day_of_week) * 3}
        for day in pd.date_range("2025-01-01", periods=40)
        for store in (1, 2) for item in (1, 2)
    ]
    data = tmp_path / "sozai.csv"
    pd.DataFrame(rows).to_csv(data, index=False)
    problem = ml_quest.attach_data(example_problem(FORECAST_SAMPLE), data)
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)

    return path


def current(path: Path) -> str:
    """
    問題の設定のファイルの今の中身のハッシュ値を返す関数

    Parameters
    ----------
    path: Path
        problem.yaml を持つディレクトリ

    Returns
    ----------
    version: str
        中身の sha256 の 16 進
    """
    # 画面が確認で受け取るものと同じ
    version = hashlib.sha256((path / "problem.yaml").read_bytes()).hexdigest()

    return version


def without_drop(recipe: dict[str, Any]) -> dict[str, Any]:
    """
    レシピから列を落とす手順を除く関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    changed: dict[str, Any]
        drop_columns の無いレシピ
    """
    # 分からない列 (客数) を使うレシピにする
    changed = {**recipe, "steps": [
        step for step in recipe["steps"] if step["op"] != "drop_columns"
    ]}

    return changed


def trainable(recipe: dict[str, Any]) -> dict[str, Any]:
    """
    テンプレートのレシピに, 過去の値が足りない始めの行を削除する手順を足す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    changed: dict[str, Any]
        学習に使う列に欠損の残らないレシピ (欠損が残ると書き出さないため)
    """
    changed = {**recipe, "steps": [*recipe["steps"], {"op": "drop_missing"}]}

    return changed


def to_version1(path: Path) -> None:
    """
    保存したバージョン 2 の問題の設定を, バージョン 1 の形に書き直す関数

    バージョン 1 は役割の項目を ml の直下に, 指標を evaluation に持つ.
    今は消した問いの答え (1 件の単位, 理由, 指標と課題のつながり, 手元に
    無いデータ, 確かめ方, 運用) も, 古いファイルにあった形で書き足す

    Parameters
    ----------
    path: Path
        problem.yaml を持つディレクトリ

    Returns
    ----------
    None
    """
    # 役割の 1 つ目を ml の直下へ (バージョン 2 で足した型の答えは除く)
    file = path / "problem.yaml"
    problem = yaml.safe_load(file.read_text(encoding="utf-8"))
    part = problem["ml"].pop("parts")[0]
    for key in ("role", "unit", "output", "method"):
        part.pop(key, None)
    target = part.pop("target")
    problem["evaluation"] = {
        **(problem.get("evaluation") or {}), **part.pop("evaluation"),
    }
    problem["ml"].update(
        part, target=target["column"], predict=part.pop("what"),
        row="店, 日ごとの 1 行", reason="品と日による売れ方の違いが大きい"
    )
    problem["evaluation"]["link"] = "誤差が小さいほど損が減る"
    problem["data"] = {**(problem.get("data") or {}),
                       "missing": ["天気予報の記録"]}
    problem["verification"] = {
        **(problem.get("verification") or {}),
        "method": "both", "backtest": "過去 3 か月", "trial": "1 店で 4 週間",
    }
    problem["operation"] = {
        "review": "月に 1 回", "approver": "本部",
        "stop": "損が悪い月が 2 回続いたら止める",
        "remeasure": "月に 1 回, 前の月の実績で予測誤差を確かめる",
    }
    problem["format_version"] = 1
    file.write_text(
        yaml.safe_dump(problem, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )


def test_start_twice_keeps_both(
    client: TestClient, tmp_path: Path
) -> None:
    """
    同じ問題から 2 回始めると, 前の登録を残して新しく登録し, 一覧は新しい順で
    どちらにも登録した日時と始めた問題が付くことを確かめる関数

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
    path = write_problem(tmp_path)
    first = client.post("/api/problems/start", json={"path": str(path)})
    second = client.post("/api/problems/start", json={"path": str(path)})
    assert first.status_code == second.status_code == 201
    first_id = first.json()["source"]["id"]
    second_id = second.json()["source"]["id"]
    assert first_id != second_id

    # 前の登録のレシピは残る (手で直したレシピを失わないため)
    assert client.get(f"/api/sources/{first_id}/recipe").status_code == 200

    # 一覧は新しい順で, 画面が見分けるための日時と問題の場所がある
    listed = client.get("/api/sources").json()
    assert [source["id"] for source in listed[:2]] == [second_id, first_id]
    assert listed[0]["created_at"] >= listed[1]["created_at"]
    assert listed[0]["problem"] == listed[1]["problem"]


def test_start_from_problem(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定から始めると, データと決めた状態のレシピが入ることを
    確かめる関数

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
    # 目的の列, タスク, 分割, 落とす列, 決める時点で分かる期からの過去の値
    path = write_problem(tmp_path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201
    source = response.json()["source"]
    assert source["target"] == "sales"
    assert source["problem"] == str((path / "problem.yaml").resolve())
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "forecasting"
    assert recipe["split"]["method"] == "time"
    ops = {step["op"]: step for step in recipe["steps"]}
    assert ops["drop_columns"]["columns"] == ["customers"]
    assert ops["lag"]["lags"] == [2]
    assert ops["lag"]["by"] == ["store", "item"]

    # 無い場所と, データを入れていない問題の設定
    assert client.post("/api/problems/start", json={
        "path": str(tmp_path / "none")
    }).status_code == 404
    for broken in ("/tmp/a\x00b", "~nosuchuser0123/problem.yaml",
                   "/" + "a" * 5000):
        assert client.post("/api/problems/start", json={
            "path": broken
        }).status_code == 422
    empty = tmp_path / "empty"
    ml_quest.save_problem(example_problem(FORECAST_SAMPLE), empty)
    response = client.post("/api/problems/start", json={"path": str(empty)})
    assert response.status_code == 422
    assert "データが入っていません" in response.json()["detail"]


def test_problem_recipe(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定から作る既定のレシピが, 始めたときに保存したレシピと同じで,
    比べる既定が無いデータでは None になることを確認する関数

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
    # 始めたときに保存したレシピと同じ
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    saved = client.get(f"{url}/recipe").json()
    response = client.get(f"{url}/problem/recipe")
    assert response.status_code == 200
    assert response.json() == {"recipe": saved}

    # 保存したレシピを変えても, 既定は問題の設定から作り直す
    changed = {**saved, "split": {**saved["split"], "valid": 0.3}}
    assert client.put(
        f"{url}/recipe", json={"recipe": changed}
    ).status_code == 200
    assert client.get(f"{url}/problem/recipe").json() == {"recipe": saved}

    # 問題から始めていないデータと, 消えた問題の設定は None
    plain = client.post("/api/sources", json={
        "path": str(tmp_path / "sozai.csv")
    }).json()
    assert client.get(
        f"/api/sources/{plain['id']}/problem/recipe"
    ).json() == {"recipe": None}
    (path / "problem.yaml").unlink()
    assert client.get(f"{url}/problem/recipe").json() == {"recipe": None}
    assert client.get(
        "/api/sources/nosuch/problem/recipe"
    ).status_code == 404


def test_check_and_write(client: TestClient, tmp_path: Path) -> None:
    """
    食い違いを試しに反映して出し, 選んだ答えとともに反映することを
    確かめる関数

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
    # 客数を使い, 1 期前の値を使うレシピ
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}/problem"
    recipe = without_drop(client.get(
        f"/api/sources/{source['id']}/recipe"
    ).json())
    for step in recipe["steps"]:
        if step["op"] == "lag":
            step["lags"] = [1]
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert [c["column"] for c in checked["choices"]] == ["customers"]
    assert any(
        c["id"] == f"{ml_quest.PART}.available_lag"
        for c in checked["conflicts"]
    )
    assert ml_quest.load_problem(path)["data"].get("recipe") is None

    # 選ばずに反映するとエラー. 落とすと選ぶと, 両方のレシピに入る
    assert client.post(
        f"{url}/write", json={"recipe": recipe, "version": current(path)}
    ).status_code == 409
    written = client.post(f"{url}/write", json={
        "recipe": recipe, "choices": {"customers": "drop"},
        "version": current(path),
    }).json()
    assert "customers をレシピで削除した" in written["changes"]
    saved = ml_quest.load_problem(path)
    drop = next(step for step in saved["data"]["recipe"]["steps"]
                if step["op"] == "drop_columns")
    assert drop["columns"] == ["customers"]
    here = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert here == written["recipe"]

    # 分かる列に移すと選ぶと, 問題の設定の列の使い方が変わる
    client.post(f"{url}/write", json={
        "recipe": recipe, "choices": {"customers": "known"},
        "version": current(path),
    })
    saved = ml_quest.load_problem(path)
    assert "customers" in saved["information"]["known"]
    assert "customers" not in (saved["information"].get("unknown") or [])


def test_forbidden_and_unlinked(client: TestClient, tmp_path: Path) -> None:
    """
    使ってはいけない列を使うレシピは反映できず, 問題の設定から始めて
    いないデータと消えた問題の設定は理由を返すことを確かめる関数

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
    # 販促の列を使ってはいけない列にする (レシピは落としていない)
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    problem = ml_quest.answer(
        ml_quest.load_problem(path), "information.forbidden", ["promo"]
    )
    ml_quest.save_problem(problem, path)
    url = f"/api/sources/{source['id']}/problem"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert any(c["level"] == "error" for c in checked["conflicts"])
    response = client.post(f"{url}/write", json={
        "recipe": recipe, "version": current(path)
    })
    assert response.status_code == 409 and "promo" in response.json()[
        "detail"
    ]

    # 問題の設定から始めていないデータと, 消えた問題の設定
    plain = client.post("/api/sources", json={
        "path": str(tmp_path / "sozai.csv")
    }).json()
    assert client.post(f"/api/sources/{plain['id']}/problem/check", json={
        "recipe": recipe
    }).status_code == 404
    (path / "problem.yaml").unlink()
    assert client.post(f"{url}/check", json={
        "recipe": recipe
    }).status_code == 404


def test_review_cases(client: TestClient, tmp_path: Path) -> None:
    """
    置き換わった問題の設定, 拡張子の無いファイル, 確かめた後の変更, 列を
    使う手順の後で落とすこと, 目的の列の変更を確かめる関数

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
    # 客数の過去の値を使い, 客数は落とすと選ぶ (前処理にかけられる)
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}/problem"
    recipe = without_drop(client.get(
        f"/api/sources/{source['id']}/recipe"
    ).json())
    recipe["steps"].append({"op": "lag", "columns": ["customers"],
                            "lags": [2], "by": ["store", "item"]})
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    written = client.post(f"{url}/write", json={
        "recipe": recipe, "choices": {"customers": "drop"},
        "version": checked["version"],
    })
    assert written.status_code == 200
    preview = client.post(f"/api/sources/{source['id']}/preview", json={
        "recipe": written.json()["recipe"],
        "upto": len(written.json()["recipe"]["steps"]),
    })
    assert preview.status_code == 200

    # 確かめた後に変わった問題の設定には反映しない
    stale = client.post(f"{url}/write", json={
        "recipe": recipe, "choices": {"customers": "drop"},
        "version": checked["version"],
    })
    assert stale.status_code == 409 and "他で変わりました" in stale.json()[
        "detail"
    ]

    # 目的の列を変えると, 前の目的の列をどう扱うかを選ぶ
    other = dict(written.json()["recipe"], target="customers", steps=[
        {"op": "lag", "columns": ["sales"], "lags": [2],
         "by": ["store", "item"]},
    ])
    checked = client.post(f"{url}/check", json={"recipe": other}).json()
    assert "sales" in [c["column"] for c in checked["choices"]]

    # 拡張子の無いファイルと, 問題の設定でない YAML (レシピ)
    plain = tmp_path / "myproblem"
    plain.write_text((path / "problem.yaml").read_text("utf-8"), "utf-8")
    assert client.post("/api/problems/start", json={
        "path": str(plain)
    }).status_code == 422
    (path / "problem.yaml").write_text(yaml.safe_dump(recipe), "utf-8")
    replaced = client.post(f"{url}/check", json={"recipe": recipe})
    assert replaced.status_code == 422


def test_version1_file(client: TestClient, tmp_path: Path) -> None:
    """
    バージョン 1 の問題の設定から始め, 反映するとバージョン 2 で保存することを
    確かめる関数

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
    # バージョン 1 のファイルも, 読んだ後にバージョン 2 に移して始める.
    # 今は消した問いの答えを持っていても開ける
    path = write_problem(tmp_path)
    to_version1(path)
    old = yaml.safe_load((path / "problem.yaml").read_text(encoding="utf-8"))
    assert old["format_version"] == 1
    assert old["ml"]["row"] and old["operation"]
    assert old["verification"]["method"] == "both"
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201
    source = response.json()["source"]
    assert source["target"] == "sales"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["split"]["method"] == "time"

    # 食い違いの場所はバージョン 2 の名前. 反映するとバージョン 2 の
    # ファイルになる
    url = f"/api/sources/{source['id']}/problem"
    changed = without_drop(recipe)
    checked = client.post(f"{url}/check", json={"recipe": changed}).json()
    assert [c["column"] for c in checked["choices"]] == ["customers"]
    written = client.post(f"{url}/write", json={
        "recipe": changed, "choices": {"customers": "drop"},
        "version": current(path),
    })
    assert written.status_code == 200
    raw = yaml.safe_load((path / "problem.yaml").read_text(encoding="utf-8"))
    assert raw["format_version"] == ml_quest.FORMAT_VERSION
    assert raw["ml"]["parts"][0]["target"]["column"] == "sales"
    # 消した問いの答えは, 保存し直すとファイルから消える
    part = raw["ml"]["parts"][0]
    assert "operation" not in raw
    assert {"row", "reason"}.isdisjoint(raw["ml"])
    assert "link" not in raw.get("evaluation", {})
    assert "missing" not in raw.get("data", {})
    assert {"method", "backtest", "trial"}.isdisjoint(raw["verification"])
    assert raw["verification"]["success"]
    assert "item" not in part
    assert "missing" not in part.get("data", {})
    assert "link" not in part.get("evaluation", {})
    saved = ml_quest.load_problem(path)
    assert ml_quest.get_value(saved, "ml.target") == "sales"
    assert saved["data"]["recipe"]["target"] == "sales"


def test_not_column_role(client: TestClient, tmp_path: Path) -> None:
    """
    列の予測, ファイルの組, 画像か表の生成のどれでもない役割の問題の
    設定は, 始めるのと
    反映で理由を返すことを確かめる関数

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
    # 列の予測から始めてから, 正解の種類を決まった構造のファイルに変える
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    problem = ml_quest.answer(
        ml_quest.load_problem(path), f"{ml_quest.PART}.target.kind",
        "structured"
    )
    problem = ml_quest.answer(
        problem, f"{ml_quest.PART}.output", "structured"
    )
    ml_quest.save_problem(problem, path)

    # 始めるのも, 確認と反映も 422 で, 役割と正解の種類を出す
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "predict" in detail and "structured" in detail
    assert "データを登録" in detail
    url = f"/api/sources/{source['id']}/problem"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    checked = client.post(f"{url}/check", json={"recipe": recipe})
    assert checked.status_code == 422
    assert "structured" in checked.json()["detail"]
    assert client.post(f"{url}/write", json={
        "recipe": recipe, "version": current(path)
    }).status_code == 422

    # 役割が生成でも同じ
    problem = ml_quest.answer(
        ml_quest.load_problem(path), f"{ml_quest.PART}.role", "generate"
    )
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    assert "generate" in response.json()["detail"]


def with_project(path: Path, project: Path, dataset: Path) -> None:
    """
    保存した問題の設定に, ML-Quest のプロジェクトの記録を足す関数

    Parameters
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    project: Path
        プロジェクトのディレクトリ
    dataset: Path
        学習のスクリプトがデータセットを読む場所

    Returns
    ----------
    None
    """
    # make_project が書く欄と同じ名前 (project.path, dataset, model_spec)
    problem = ml_quest.load_problem(path / "problem.yaml")
    problem["project"] = {
        "path": str(project), "dataset": str(dataset),
        "model_spec": str(project / "models" / "model.yaml"),
    }
    ml_quest.save_problem(problem, path)


def test_list_problems(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ML-Pathfinder の保存場所の問題の設定を, 始められるかと理由を付けて
    並べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数を変えるツール

    Returns
    ----------
    None
    """
    # 保存場所が無ければ空
    home = tmp_path / "pathfinder"
    monkeypatch.setenv("ML_PATHFINDER_HOME", str(home))
    listed = client.get("/api/problems").json()
    assert listed["problems"] == [] and listed["error"] is None
    assert listed["root"] == str((home / "problems").resolve())

    # データを入れたもの, 入れていないもの, 問題の設定でないもの
    problems = home / "problems"
    ready = write_problem(tmp_path)
    problems.mkdir(parents=True)
    ready.rename(problems / "ready")
    with_project(
        problems / "ready", tmp_path / "proj", tmp_path / "proj" / "data"
    )
    ml_quest.save_problem(
        example_problem(FORECAST_SAMPLE), problems / "empty"
    )
    (problems / "other").mkdir()
    (problems / "other" / "problem.yaml").write_text(
        "format_version: 1\nsteps: []\n", encoding="utf-8"
    )
    (problems / "nofile").mkdir()
    entries = {
        Path(item["path"]).parent.name: item
        for item in client.get("/api/problems").json()["problems"]
    }
    assert set(entries) == {"ready", "empty", "other"}
    assert entries["ready"]["startable"] is True
    assert entries["ready"]["name"] == FORECAST_SAMPLE
    assert entries["ready"]["project"]["dataset"] == str(
        tmp_path / "proj" / "data"
    )
    assert entries["ready"]["updated_at"]
    assert entries["empty"]["startable"] is False
    assert "データが入っていません" in entries["empty"]["reason"]
    assert entries["empty"]["project"] is None
    assert entries["other"]["startable"] is False
    assert "問題のファイルではありません" in entries["other"]["reason"]

    # 一覧の場所からそのまま始められる
    response = client.post(
        "/api/problems/start", json={"path": entries["ready"]["path"]}
    )
    assert response.status_code == 201


def test_export_project(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定のプロジェクトの書き出し先に書き出し, 置き換えは指定した
    場合だけ, データセットでないものは置き換えないことを確かめる関数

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
    # 記録の無い問題の設定では書き出せない
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    recipe = trainable(client.get(f"{url}/recipe").json())
    shown = client.get(f"{url}/project").json()
    assert shown["dataset"] is None and shown["ready"] is False
    assert "データセットの場所が記録されていません" in shown["reason"]
    assert "project." not in shown["reason"]
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe
    }).status_code == 422

    # プロジェクトの中の, まだ無い親の下に書き出す
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "data" / "dataset"
    with_project(path, project, dataset)
    shown = client.get(f"{url}/project").json()
    assert shown == {
        "project": str(project), "dataset": str(dataset),
        "state": "missing", "ready": True, "reason": None,
        "stale": False, "stale_summary": None,
    }
    exported = client.post(f"{url}/export_project", json={"recipe": recipe})
    assert exported.status_code == 200
    assert (dataset / "dataset.yaml").is_file()
    assert exported.json()["hints"]["outputs"] == 1
    shown = client.get(f"{url}/project").json()
    assert shown["state"] == "dataset" and shown["stale"] is False

    # 比べる相手のようなデータセットに効かない答えを替えても古くしない
    changed = ml_quest.answer(
        ml_quest.load_problem(path / "problem.yaml"),
        f"{ml_quest.PART}.baseline", "前の週と同じ"
    )
    ml_quest.save_problem(changed, path)
    assert client.get(f"{url}/project").json()["stale"] is False

    # データセットに効く答え (何期先) を替えると古い旨が出て, 書き出し
    # 直すと消える
    changed = ml_quest.load_problem(path / "problem.yaml")
    changed["ml"]["parts"][0]["horizon"] = 2
    ml_quest.save_problem(changed, path)
    shown = client.get(f"{url}/project").json()
    assert shown["stale"] is True
    assert "上書きして書き出し直して" in shown["stale_summary"]
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    }).status_code == 200
    shown = client.get(f"{url}/project").json()
    assert shown["stale"] is False and shown["stale_summary"] is None

    # 書き出し直した後に, もう一度答えを替えると真に戻る
    again = ml_quest.load_problem(path / "problem.yaml")
    again["ml"]["parts"][0]["horizon"] = 1
    ml_quest.save_problem(again, path)
    assert client.get(f"{url}/project").json()["stale"] is True

    # 判定できないとき (目印が無い, 別の問題の目印, 読めない) は偽
    store = SourceStore(tmp_path / "home")
    key = str(dataset.parent.resolve() / dataset.name)
    version = ml_quest.dataset_answer_version(again)
    data = ml_quest.active_value(again, "data.source")
    store.write_answer(
        key, str(tmp_path / "other" / "problem.yaml"), version, data
    )
    assert client.get(f"{url}/project").json()["stale"] is False
    store.write_answer(key, str(path / "problem.yaml"), None, data)
    assert client.get(f"{url}/project").json()["stale"] is False
    store.write_answer(key, str(path / "problem.yaml"), "0" * 64, data)
    assert client.get(f"{url}/project").json()["stale"] is True
    store.answers_path.unlink()
    store.answers_path.mkdir()
    assert client.get(f"{url}/project").json()["stale"] is False
    store.answers_path.rmdir()
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    }).status_code == 200

    # 上限を超えた中身の手順の引数は書き出す前に 422
    wrong = {**recipe, "item_steps": [{"op": "resample", "rate": 192_001}]}
    refused = client.post(f"{url}/export_project", json={
        "recipe": wrong, "overwrite": True
    })
    assert refused.status_code == 422
    detail = refused.json()["detail"]
    assert "手順 1 (リサンプリング) の標本化の周波数は" in detail

    # 置き換えは指定した場合だけ
    again = client.post(f"{url}/export_project", json={"recipe": recipe})
    assert again.status_code == 409 and "既に" in again.json()["detail"]
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    }).status_code == 200

    # 一覧にプロジェクトのものとして並び, モデルに要るものを持つ
    listed = [
        item for item in client.get("/api/datasets").json()
        if item["path"] == str(dataset)
    ]
    assert len(listed) == 1 and listed[0]["project"] == source["name"]
    model = listed[0]["model"]
    assert model["task"] == "forecasting" and model["outputs"] == 1
    assert model["inputs"][0]["shape"] == [None, listed[0]["features"]]

    # データセットでないものは置き換えない
    other = project / "data" / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x", encoding="utf-8")
    with_project(path, project, other)
    shown = client.get(f"{url}/project").json()
    assert shown["state"] == "occupied" and shown["ready"] is False
    refused = client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    })
    assert refused.status_code == 409
    assert (other / "keep.txt").is_file()

    # シンボリックリンクの先のデータセットも置き換えない
    link = project / "data" / "link"
    link.symlink_to(dataset, target_is_directory=True)
    with_project(path, project, link)
    assert client.get(f"{url}/project").json()["state"] == "occupied"
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    }).status_code == 409
    assert (dataset / "dataset.yaml").is_file()

    # 記録に場所 (project.path) が無ければ書き出さない
    problem = ml_quest.load_problem(path / "problem.yaml")
    problem["project"] = {"dataset": str(dataset)}
    ml_quest.save_problem(problem, path)
    response = client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    })
    assert response.status_code == 422
    assert "学習のプロジェクトの場所が記録されていません" in (
        response.json()["detail"]
    )

    # プロジェクトが無いか, 書き出し先がプロジェクトの外なら書き出さない
    with_project(path, tmp_path / "gone", tmp_path / "gone" / "data")
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe
    }).status_code == 404
    with_project(path, project, tmp_path / "nowhere" / "dataset")
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe
    }).status_code == 422
    assert not (tmp_path / "gone").exists()
    assert not (tmp_path / "nowhere").exists()


def outside_place(kind: str, project: Path, outside: Path) -> Path:
    """
    プロジェクトの外 (かプロジェクトそのもの) を指す書き出し先を作る関数

    Parameters
    ----------
    kind: str
        absolute (外の絶対パス), parent (.. で外), link (外を指す途中の
        リンクの下), target (外を指すリンクそのもの), root (プロジェクトの
        ディレクトリそのもの)
    project: Path
        プロジェクトのディレクトリ
    outside: Path
        プロジェクトの外の, 置き換えられてはいけない書き出し先

    Returns
    ----------
    place: Path
        記録に書く書き出し先 (絶対パス)
    """
    # 途中のリンクと, 書き出し先そのもののリンクは, プロジェクトの中に置く
    if kind == "absolute":
        place = outside
    elif kind == "parent":
        place = project / ".." / outside.parent.name / outside.name
    elif kind == "link":
        (project / "shared").symlink_to(
            outside.parent, target_is_directory=True
        )
        place = project / "shared" / outside.name
    elif kind == "target":
        (project / outside.name).symlink_to(
            outside, target_is_directory=outside.is_dir()
        )
        place = project / outside.name
    else:
        place = project

    return place


# プロジェクトの外を指す書き出し先の種類
OUTSIDE_KINDS = ["absolute", "parent", "link", "target", "root"]


@pytest.mark.parametrize("kind", OUTSIDE_KINDS)
def test_export_project_outside(
    client: TestClient, tmp_path: Path, kind: str
) -> None:
    """
    書き出し先がプロジェクトの外 (絶対パス, .., リンク) かプロジェクト
    そのものなら, 置き換えにチェックを入れても理由付きの 422 で断り, 外の
    データセットを置き換えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    kind: str
        外を指す書き出し先の種類 (outside_place)

    Returns
    ----------
    None
    """
    # 外に, 前に書き出したデータセットの形のディレクトリを置く
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    recipe = trainable(client.get(f"{url}/recipe").json())
    project = tmp_path / "proj"
    project.mkdir()
    outside = tmp_path / "outside" / "dataset"
    outside.mkdir(parents=True)
    (outside / "dataset.yaml").write_text("keep\n", encoding="utf-8")
    with_project(path, project, outside_place(kind, project, outside))

    # 様子にも書き出しにも同じ理由を出し, 外のものは残す
    shown = client.get(f"{url}/project").json()
    assert shown["ready"] is False and shown["state"] is None
    assert "の中にありません" in shown["reason"]
    refused = client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    })
    assert refused.status_code == 422
    assert refused.json()["detail"] == shown["reason"]
    assert (outside / "dataset.yaml").read_text("utf-8") == "keep\n"
    assert sorted(item.name for item in outside.iterdir()) == [
        "dataset.yaml"
    ]


@pytest.mark.parametrize("made", [True, False])
@pytest.mark.parametrize("when, word", [
    ("check", "外を指すように替わった"), ("walk", "シンボリックリンク"),
], ids=["check", "walk"])
def test_export_project_swapped(
    client: TestClient, tmp_path: Path,
    swap_after_check: Callable[[Path, Path, str], None], made: bool
, when: str, word: str
) -> None:
    """
    確認の後に書き出し先の途中が外を指すリンクに替わっても, 理由付きの
    422 で断り, 外にも書きかけにも何も残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    swap_after_check: Callable[[Path, Path, str], None]
        確認の後に途中の場所をリンクに替える差し替え
    when: str
        替える時 (check は確認の後, walk は途中を一段ずつ開く間)
    word: str
        断りの文に入る言葉
    made: bool
        途中のディレクトリが確認のときにあったか

    Returns
    ----------
    None
    """
    # プロジェクトの中の data/dataset に向け, 確認の後に data を替える
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    recipe = trainable(client.get(f"{url}/recipe").json())
    project = tmp_path / "proj"
    (project / "data").mkdir(parents=True) if made else project.mkdir()
    with_project(path, project, project / "data" / "dataset")
    outside = tmp_path / "outside"
    outside.mkdir()
    swap_after_check(project / "data", outside, when)

    # 理由付きで断り, 外にも退けた元の data にも書かない. 替えたリンクは
    # 消さず, 他にディレクトリ (一時ディレクトリなど) も作らない
    refused = client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    })
    assert refused.status_code == 422
    assert word in refused.json()["detail"]
    assert list(outside.iterdir()) == []
    assert (project / "data").is_symlink()
    moved = project / "data.moved"
    expected = ["data", "data.moved"] if made else ["data"]
    assert sorted(item.name for item in project.iterdir()) == expected
    if made:
        assert moved.is_dir() and list(moved.iterdir()) == []


@pytest.mark.parametrize("when", ["frame", "finish", "read"])
def test_export_project_while_writing(
    client: TestClient, tmp_path: Path,
    swap_while_writing: Callable[[Path, Path, str], None],
    monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """
    ML-EDA が書き出している最中か書いた直後に書き出し先の途中が外を指す
    リンクに替わっても, プロジェクトの外に書かず, 外を読まず, 開いた親に
    書いて, 書けた場所を添えて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    swap_while_writing: Callable[[Path, Path, str], None]
        途中の場所をリンクに替える差し替え
    monkeypatch: pytest.MonkeyPatch
        モデルの入力の数の読み込みの記録
    when: str
        替える時 (表を書く時, 入れ替えの直前, 書いた後の読み込みの直前)

    Returns
    ----------
    None
    """
    # 書き出し先 data/dataset の data の差し替え (外には分類の偽物)
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    recipe = trainable(client.get(f"{url}/recipe").json())
    project = tmp_path / "proj"
    (project / "data").mkdir(parents=True)
    with_project(path, project, project / "data" / "dataset")
    outside = tmp_path / "outside"
    (outside / "dataset").mkdir(parents=True)
    fake = {"format_version": 1, "task": "classification",
            "classes": ["a", "b", "c"], "features": [], "splits": {}}
    (outside / "dataset" / "dataset.yaml").write_text(
        yaml.safe_dump(fake), encoding="utf-8"
    )
    swap_while_writing(project / "data", outside, when)
    seen: list[dict[str, Any]] = []
    reading = problems.model_hints

    def record(*args: Any) -> dict[str, Any]:
        found: dict[str, Any] = reading(*args)
        seen.append(found)
        return found

    monkeypatch.setattr(problems, "model_hints", record)

    # 書けた場所 (退けた元の data) を添えた 422 と, 外の書き換えと偽物の
    # 読み込みの無さ (モデルの入力の数は書いたデータセットのもの)
    exported = client.post(f"{url}/export_project", json={"recipe": recipe})
    assert exported.status_code == 422, exported.text
    moved = project / "data.moved"
    detail = exported.json()["detail"]
    assert "替わりました" in detail
    assert str((moved / "dataset").resolve()) in detail
    assert seen and seen[0]["outputs"] == 1
    assert (project / "data").is_symlink()
    assert sorted(item.name for item in outside.iterdir()) == ["dataset"]
    assert [item.name for item in (outside / "dataset").iterdir()] == [
        "dataset.yaml"
    ]
    assert sorted(item.name for item in moved.iterdir()) == ["dataset"]
    assert (moved / "dataset" / "dataset.yaml").is_file()


def test_write_keeps_project(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定に反映しても, プロジェクトの記録が残ることを確かめる関数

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
    # 記録を足してから始め, そのまま反映する
    path = write_problem(tmp_path)
    with_project(path, tmp_path / "proj", tmp_path / "proj" / "data")
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}/problem"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    written = client.post(f"{url}/write", json={
        "recipe": recipe, "version": checked["version"]
    })
    assert written.status_code == 200
    saved = yaml.safe_load((path / "problem.yaml").read_text("utf-8"))
    assert saved["project"]["dataset"] == str(tmp_path / "proj" / "data")


def test_choices_make_export_stale(
    client: TestClient, tmp_path: Path
) -> None:
    """
    選ぶ問いの答え (分かる列に移す) を反映しても目印を残し直さず, 書き出し
    直すまで古いままにすることを確かめる関数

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
    # 落とすと選んで反映し, 書き出して目印を残す
    path = write_problem(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "data" / "dataset"
    with_project(path, project, dataset)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    recipe = trainable(without_drop(client.get(f"{url}/recipe").json()))
    for step in recipe["steps"]:
        if step["op"] == "lag":
            step["lags"] = [1]
    assert client.post(f"{url}/problem/write", json={
        "recipe": recipe, "choices": {"customers": "drop"},
        "version": current(path),
    }).status_code == 200
    assert client.post(
        f"{url}/export_project", json={"recipe": recipe}
    ).status_code == 200
    store = SourceStore(tmp_path / "home")
    key = str(dataset.parent.resolve() / dataset.name)
    file = path / "problem.yaml"
    loaded = ml_quest.load_problem(file)
    first = ml_quest.dataset_answer_version(loaded)
    marked = {
        "problem": str(file), "dataset_answer_version": first,
        "data_source": ml_quest.active_value(loaded, "data.source"),
        "recipe_version": problems.recipe_version(
            store.read_recipe(source["id"])
        ),
        "dataset_stamp": None,
        "load_version": problems.load_version(store.get(source["id"]) or {}),
        "source_id": source["id"],
    }
    assert store.get_answer(key) == marked
    assert client.get(f"{url}/project").json()["stale"] is False

    # 分かる列に移すと答えが変わる. 目印は残し直さないので, 書き出し直す
    # までは古い
    assert client.post(f"{url}/problem/write", json={
        "recipe": recipe, "choices": {"customers": "known"},
        "version": current(path),
    }).status_code == 200
    assert ml_quest.dataset_answer_version(
        ml_quest.load_problem(file)
    ) != first
    assert store.get_answer(key) == marked
    assert client.get(f"{url}/project").json()["stale"] is True

    # 書き出し直すと今の答えの目印になり, 古くなくなる
    assert client.post(f"{url}/export_project", json={
        "recipe": recipe, "overwrite": True
    }).status_code == 200
    stored = store.get_answer(key)
    assert stored is not None and stored["dataset_answer_version"] == (
        ml_quest.dataset_answer_version(ml_quest.load_problem(file))
    )
    assert client.get(f"{url}/project").json()["stale"] is False


def test_answer_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    答えのバージョンの記録が, 別の問題の記録を消さず, バージョンが
    求められなければ消し, 読めないファイルでは他の記録を消さずに書き出しを
    止めないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        バージョンの計算と保存の差し替え

    Returns
    ----------
    None
    """
    store = SourceStore(tmp_path / "home")
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "out"
    problem = {"project": {"path": str(project), "dataset": str(dataset)}}
    key = str(dataset.parent.resolve() / dataset.name)
    other = tmp_path / "other" / "problem.yaml"
    mine = tmp_path / "mine" / "problem.yaml"

    # 前の形の記録 (答えの全体のバージョンだけ) は, 比べる値の無い記録と
    # して読む
    store.answers_path.parent.mkdir(parents=True, exist_ok=True)
    store.answers_path.write_text(json.dumps({key: {
        "problem": str(other), "answer_version": "a" * 64,
    }}), encoding="utf-8")
    assert store.get_answer(key) == {
        "problem": str(other), "dataset_answer_version": None,
        "data_source": None, "recipe_version": None,
        "dataset_stamp": None,
        "load_version": None,
        "source_id": None,
    }

    # 書き出すと, 新しい形の目印で置き換える
    problems.remember_answers(store, problem, mine)
    assert set(json.loads(
        store.answers_path.read_text(encoding="utf-8")
    )[key]) == {
        "problem", "dataset_answer_version", "data_source", "recipe_version",
        "dataset_stamp", "load_version", "source_id",
    }
    found = store.get_answer(key)
    assert found is not None and found["problem"] == str(mine)

    # バージョンが求められない問題は, 前の記録をバージョンの無い記録に
    # 置き換える (書き出したことは残す)
    def broken(_: dict[str, Any]) -> str:
        raise ValueError("バージョン 3")

    monkeypatch.setattr(problems.ml_quest, "dataset_answer_version", broken)
    problems.remember_answers(store, problem, other)
    assert store.get_answer(key) == {
        "problem": str(other), "dataset_answer_version": None,
        "data_source": None, "recipe_version": None,
        "dataset_stamp": None,
        "load_version": None,
        "source_id": None,
    }
    monkeypatch.undo()

    # 読めないファイル (ここではディレクトリ) は上書きせず, 例外も出さない
    ledger = store.answers_path
    ledger.unlink(missing_ok=True)
    ledger.mkdir()
    problems.remember_answers(store, problem, mine)
    assert ledger.is_dir()
    ledger.rmdir()

    # 書き込めなくても例外を出さない
    def refuse(*_: Any, **__: Any) -> bool:
        raise OSError("書けない")

    monkeypatch.setattr(store, "write_answer", refuse)
    problems.remember_answers(store, problem, mine)
    monkeypatch.undo()

    # 壊れたファイルと, 形の違うファイルは .bak に退避して空
    for text in ("{壊れた", "[1]"):
        ledger.write_text(text, "utf-8")
        assert store.read_answers() == {}
        assert ledger.with_suffix(".bak").read_text("utf-8") == text
        assert not ledger.exists()


def test_known_text_column(tmp_path: Path) -> None:
    """
    問題で学習に使ってよい列を文の列 1 つだけにした表は, その列を文として
    読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 迷惑メッセージの表 (目的の列 label, 文の列 text, 数の列 hour)
    words = ["free", "prize", "call", "meeting", "lunch", "today", "win"]
    frame = pd.DataFrame({
        "label": ["spam", "ham"] * 30,
        "text": [" ".join(words[(i + j) % 7] for j in range(i % 5 + 8))
                 + f" message number {i}" for i in range(60)],
        "hour": list(range(60)),
    })
    source = tmp_path / "sms.csv"
    frame.to_csv(source, index=False)
    data = ml_eda.load_data(source)
    problem = ml_quest.answer(
        example_problem(CLASSIFICATION_SAMPLE), "information.columns",
        ["label", "text", "hour"]
    )
    key = "information.known"

    # 文の列 1 つだけなら文として読み, 他の答えでは読まない
    texted = ml_quest.answer(problem, key, ["text"])
    assert problems.known_text_column(texted, data, "label") == "text"
    for known in (["text", "hour"], ["hour"], ["label"]):
        other = ml_quest.answer(problem, key, known)
        assert problems.known_text_column(other, data, "label") is None


@pytest.mark.parametrize("known", ["temperature_forecast", "promo"])
def test_start_with_one_known_column(
    client: TestClient, tmp_path: Path, known: str
) -> None:
    """
    予測の時点で分かる列が 1 つだけの時系列の問題を始めて, 学習のプロジェクトへ
    書き出せることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    known: str
        分かる列 (小数の気温か, 0 と 1 の販促の有無)

    Returns
    ----------
    None
    """
    path = write_problem(tmp_path)
    problem = ml_quest.load_problem(path)
    problem["information"].update(known=[known], unknown=[])
    project = tmp_path / "project"
    project.mkdir()
    problem["project"] = {
        "path": str(project), "dataset": str(project / "dataset")
    }
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]
    assert source["kind"] == "timeseries"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    response = client.post(
        f"/api/sources/{source['id']}/export_project", json={"recipe": recipe}
    )
    assert response.status_code == 200, response.text
    names = [item["name"] for item in response.json()["info"]["features"]]
    assert known in names


def derived_reading(path: Path, value: str) -> None:
    """
    保存した問題の設定で, 作る列の比べる値だけを変える関数

    問題の設定の段階の「読み方を変える」で作る列の値を変えるのと同じ.
    データの場所は変えない

    Parameters
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    value: str
        作る列 busy の比べる値 (売れた数がこの値以上なら 1)

    Returns
    ----------
    None
    """
    # 入れたデータを同じ場所のまま, 読み方だけを替えて読み直す
    problem = ml_quest.load_problem(path / "problem.yaml")
    data = ml_quest.get_value(problem, "data.source")
    derive = [{"name": "busy", "column": "sales", "compare": ">=",
               "value": value}]
    ml_quest.save_problem(
        ml_quest.attach_data(problem, data, options={"derive": derive}), path
    )


def busy_count(client: TestClient, source_id: str) -> int:
    """
    登録したデータの作る列 busy が 1 の行の数を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    source_id: str
        データの ID

    Returns
    ----------
    count: int
        busy が 1 の行の数
    """
    # 表の中身を全て読む
    rows = client.get(
        f"/api/sources/{source_id}/rows", params={"limit": 500}
    ).json()
    names = [column["name"] for column in rows["columns"]]
    index = names.index("busy")
    count = sum(1 for row in rows["rows"] if row[index] == 1)

    return count


def test_reread_changed_reading(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定で読み方を変えると, 食い違いのエラーを出して反映と書き出しを
    断り, 読み直すと新しい読み方になってレシピと画面で変えた設定が残る
    ことを確認する関数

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
    # 売れた数が 12 以上なら busy を 1 にする読み方で始めて, 1 度書き出す
    path = write_problem(tmp_path)
    derived_reading(path, "12")
    project = tmp_path / "proj"
    project.mkdir()
    with_project(path, project, project / "data" / "dataset")
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}
    before = busy_count(client, source["id"])
    recipe = trainable(client.get(f"{url}/recipe").json())
    assert client.put(
        f"{url}/recipe", json={"recipe": recipe}
    ).status_code == 200
    saved = client.get(f"{url}/recipe").json()
    assert client.post(
        f"{url}/export_project", json={"recipe": saved}
    ).status_code == 200

    # 画面で読み込みの設定 (区切り文字) を変えておく
    options = {**source["options"], "sep": ","}
    assert client.patch(url, json={"options": options}).status_code == 200
    check = client.post(f"{url}/problem/check", json={"recipe": saved})
    assert all(
        item["id"] != "data.reading" for item in check.json()["conflicts"]
    )

    # 問題の設定で 14 以上に変えると, 変わった旨と食い違いのエラーが出る
    derived_reading(path, "14")
    assert client.get(f"{url}/problem/reading").json() == {"changed": True}
    check = client.post(
        f"{url}/problem/check", json={"recipe": saved}
    ).json()
    assert check["conflicts"][0] == {
        "level": "error", "id": "data.reading",
        "message": problems.READING_CONFLICT,
    }

    # 前の読み方のデータでは, 問題の設定への反映も書き出しもしない. 書き出し
    # 先の欄は書き出せない理由と, 答えが変わった旨を出す
    written = client.post(f"{url}/problem/write", json={
        "recipe": saved, "choices": {}, "version": check["version"],
    })
    assert written.status_code == 409
    assert problems.READING_CONFLICT in written.json()["detail"]
    refused = client.post(f"{url}/export_project", json={
        "recipe": saved, "overwrite": True
    })
    assert refused.status_code == 422
    assert refused.json()["detail"] == problems.READING_REFUSAL
    shown = client.get(f"{url}/project").json()
    assert shown["ready"] is False
    assert shown["reason"] == problems.READING_REFUSAL
    assert shown["stale"] is True
    assert busy_count(client, source["id"]) == before

    # 読み直すと新しい読み方になり, レシピと画面で変えた設定は残る
    reread = client.post(f"{url}/problem/reread")
    assert reread.status_code == 200
    assert problems.READING_KEPT_DROPPED not in reread.json()["notes"]
    updated = reread.json()["source"]
    assert updated["options"]["derive"][0]["value"] == "14"
    assert updated["options"]["sep"] == ","
    assert updated["options"]["time_column"] == "date"
    # 通知も求め直したので, 画面で変えて残した設定があっても, 通知は今の読み方のもの
    assert updated["problem_load"]["noted"] == {
        "loader": updated["loader"], "options": updated["options"]
    }
    assert updated["problem_load"]["options"] != updated["options"]
    assert updated["target"] == "sales"
    assert busy_count(client, source["id"]) < before
    assert client.get(f"{url}/recipe").json() == saved
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}
    conflicts = client.post(
        f"{url}/problem/check", json={"recipe": saved}
    ).json()["conflicts"]
    assert all(item["id"] != "data.reading" for item in conflicts)
    assert client.get(f"{url}/project").json()["ready"] is True
    exported = client.post(f"{url}/export_project", json={
        "recipe": saved, "overwrite": True
    })
    assert exported.status_code == 200, exported.json()
    assert client.get(f"{url}/project").json()["stale"] is False


def test_reread_without_mark(client: TestClient, tmp_path: Path) -> None:
    """
    始めたときの読み方の記録が無いデータでも, 表に整える設定 (作る列) の
    変更は見つけて読み直せ, 入れ直したデータは読み直さないことを確認する
    関数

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
    # 記録を持たない前のバージョンで始めたデータにする
    path = write_problem(tmp_path)
    derived_reading(path, "12")
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    store = SourceStore(tmp_path / "home")
    items = store.read()
    for item in items:
        item.pop("problem_load", None)
    store.write(items)
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}

    # 作る列の値を変えると見つけ, 読み直すと記録も持つ
    derived_reading(path, "14")
    assert client.get(f"{url}/problem/reading").json() == {"changed": True}
    assert client.post(f"{url}/problem/reread").status_code == 200
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}
    mark = store.get(source["id"])["problem_load"]
    assert mark["options"]["derive"][0]["value"] == "14"
    assert mark["used_loader"] == "csv"

    # 別の場所のデータを入れ直した問題は, 読み方の変更とは扱わない
    moved = tmp_path / "moved.csv"
    moved.write_bytes((tmp_path / "sozai.csv").read_bytes())
    problem = ml_quest.load_problem(path / "problem.yaml")
    ml_quest.save_problem(ml_quest.attach_data(problem, moved), path)
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}
    refused = client.post(f"{url}/problem/reread")
    assert refused.status_code == 409
    assert "この問題から始める" in refused.json()["detail"]

    # 問題から始めていないデータは比べない
    plain = client.post("/api/sources", json={
        "path": str(tmp_path / "sozai.csv")
    }).json()
    assert client.get(
        f"/api/sources/{plain['id']}/problem/reading"
    ).json() == {"changed": False}
    assert client.post(
        f"/api/sources/{plain['id']}/problem/reread"
    ).status_code == 404


def test_problem_not_reread_yet(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定で時刻の列を変え, まだ読み直していない間は, 前の間隔のデータで書き
    出さず, 問題の設定の段階で読み直すよう伝える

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
    # 週ごとの日付の列 week で始める (day は 1 日ごと)
    table = tmp_path / "sales.csv"
    pd.DataFrame({
        "day": pd.date_range("2024-01-01", periods=60),
        "week": pd.date_range("2021-01-04", periods=60, freq="7D"),
        "memo": [index % 5 for index in range(60)],
        "sales": [index * 1.5 for index in range(60)],
    }).to_csv(table, index=False)
    time = "ml.parts.0.time_column"
    problem = ml_quest.attach_data(example_problem("総菜を作る量"), table)
    for key, value in [
        ("information.known", ["memo"]), ("information.unknown", ["day"]),
        ("ml.parts.0.series_by", None), (time, "week"),
    ]:
        problem = ml_quest.answer(problem, key, value)
    path, project = tmp_path / "problem", tmp_path / "proj"
    problem = ml_quest.reread_data(problem)
    ml_quest.save_problem(problem, path)
    project.mkdir()
    with_project(path, project, project / "data" / "dataset")
    started = client.post("/api/problems/start", json={"path": str(path)})
    assert started.status_code == 201, started.json()
    url = f"/api/sources/{started.json()['source']['id']}"
    recipe = trainable(client.get(f"{url}/recipe").json())
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}

    # 時刻の列を day に変えただけでは, 1 日ごとの間隔がまだ決まらない
    problem = ml_quest.answer(
        ml_quest.load_problem(path), "information.unknown", ["week"]
    )
    ml_quest.save_problem(ml_quest.answer(problem, time, "day"), path)
    assert client.get(f"{url}/problem/reading").json() == {"changed": True}
    refused = client.post(f"{url}/export_project", json={"recipe": recipe})
    assert refused.status_code == 422
    assert refused.json()["detail"] == problems.READING_REFUSAL
    refused = client.post(f"{url}/problem/reread")
    assert refused.status_code == 422
    assert "問題の設定の段階で、データを読み直してください。" in (
        refused.json()["detail"]
    )

    # 問題の設定の段階で読み直した後は, この段階でも読み直せる
    problem = ml_quest.reread_data(ml_quest.load_problem(path))
    ml_quest.save_problem(problem, path)
    assert client.get(f"{url}/problem/reading").json() == {"changed": True}
    assert client.post(f"{url}/problem/reread").status_code == 200
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}


def test_reread_failures(client: TestClient, tmp_path: Path) -> None:
    """
    読み直せないときは登録したデータを変えず, 画面で変えた設定を残すと
    読めないときは問題の設定の読み方に戻して通知することを確認する関数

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
    # 作る列の元の列が無い読み方は読めないので, 422 で何も変えない
    path = write_problem(tmp_path)
    derived_reading(path, "12")
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    store = SourceStore(tmp_path / "home")
    kept = store.get(source["id"])
    problem = ml_quest.load_problem(path / "problem.yaml")
    broken = [{"name": "busy", "column": "nothing", "compare": ">=",
               "value": "1"}]
    set_value(problem, "data.options", {"derive": broken})
    ml_quest.save_problem(problem, path)
    assert client.get(f"{url}/problem/reading").json() == {"changed": True}
    refused = client.post(f"{url}/problem/reread")
    assert refused.status_code == 422
    after = store.get(source["id"])
    assert after["options"] == kept["options"]
    assert after["problem_load"] == kept["problem_load"]

    # 画面で区切り文字を変えた表 (列が 1 つになり, 目的の列が無くなる) は,
    # 問題の設定の読み方に戻して読み直し, 戻した旨を通知に出す
    derived_reading(path, "12")
    changed = client.patch(url, json={"options": {"sep": ";"}})
    assert changed.status_code == 200
    assert changed.json()["target"] is None
    derived_reading(path, "14")
    reread = client.post(f"{url}/problem/reread")
    assert reread.status_code == 200
    assert problems.READING_KEPT_DROPPED in reread.json()["notes"]
    updated = reread.json()["source"]
    assert "sep" not in updated["options"]
    assert updated["options"]["derive"][0]["value"] == "14"
    assert updated["target"] == "sales"


def test_reading_text_and_loader(client: TestClient, tmp_path: Path) -> None:
    """
    答えから文として読んだ列は, 読み方の変更と見なさないことを確認する関数.
    問題の設定で読み込みの名前を変えると見つけることも確認する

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
    # 学習に使ってよい列を文の列だけにした迷惑メッセージの表
    words = ["free", "prize", "call", "meeting", "lunch", "today", "win"]
    # (目的の列と行の ID の列は, 見本の問題の答えと同じ名前)
    frame = pd.DataFrame({
        "churned": ["spam", "ham"] * 30,
        "member_id": list(range(60)),
        "text": [" ".join(words[(i + j) % 7] for j in range(i % 5 + 8))
                 + f" message number {i}" for i in range(60)],
        "hour": list(range(60)),
    })
    data = tmp_path / "sms.csv"
    frame.to_csv(data, index=False)
    problem = ml_quest.attach_data(example_problem(CLASSIFICATION_SAMPLE), data)
    problem = ml_quest.answer(problem, "information.known", ["text"])
    path = tmp_path / "sms"
    ml_quest.save_problem(problem, path)
    started = client.post("/api/problems/start", json={"path": str(path)})
    assert started.status_code == 201, started.json()
    source = started.json()["source"]
    assert source["options"]["text_column"] == "text"
    # 答えから決めた文の列は読み方の記録にも写す (画面が変えた項目と数えない)
    assert source["problem_load"]["options"]["text_column"] == "text"
    url = f"/api/sources/{source['id']}"
    assert client.get(f"{url}/problem/reading").json() == {"changed": False}

    # 問題の設定で読み込みの名前を替えると見つける
    saved = ml_quest.load_problem(path / "problem.yaml")
    set_value(saved, "data.loader", "json")
    ml_quest.save_problem(saved, path)
    assert client.get(f"{url}/problem/reading").json() == {"changed": True}


def test_reread_keeps_loader(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画面で変えた読み込みの名前が, 続けて 2 回読み直しても残ることを確認する
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        csv と同じく読む別の名前の読み込みを登録するもの

    Returns
    ----------
    None
    """
    # csv と同じく読み, 推定の候補には出ない読み込み
    loaders = ml_eda.loaders.LOADERS
    monkeypatch.setitem(loaders, "csv_copy", dataclasses.replace(
        loaders["csv"], name="csv_copy", sniff=lambda *args, **kwargs: 0.0
    ))

    # 始めた後に, 画面で読み込みを替える
    path = write_problem(tmp_path)
    derived_reading(path, "12")
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}"
    assert client.patch(
        url, json={"loader": "csv_copy"}
    ).json()["loader"] == "csv_copy"

    # 問題の設定の読み方を 2 回変えて, そのたびに読み直す
    for value in ("14", "16"):
        derived_reading(path, value)
        assert client.get(
            f"{url}/problem/reading"
        ).json() == {"changed": True}
        reread = client.post(f"{url}/problem/reread")
        assert reread.status_code == 200
        updated = reread.json()["source"]
        assert updated["loader"] == "csv_copy"
        assert updated["options"]["derive"][0]["value"] == value
        assert updated["problem_load"]["used_loader"] == "csv"


def test_kept_reading(tmp_path: Path) -> None:
    """
    読み直しで, 画面で変えた設定を残し, 問題の設定が同じ項目を変えたら
    問題の設定の値にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 始めたときは csv で, 作る列の値は 1
    derive = [{"name": "umbrella", "column": "rain", "compare": ">=",
               "value": "1"}]
    mark = {"loader": "csv", "used_loader": "csv",
            "options": {"derive": derive, "time_column": "date"}}
    source = {
        "loader": "csv", "problem_load": mark,
        "options": {"derive": derive, "time_column": "date",
                    "text_column": "memo"},
    }
    new = [{**derive[0], "value": "5"}]
    load = {"path": "/data.csv", "loader": "csv",
            "options": {"derive": new, "time_column": "date"}}

    # 画面で変えていなければ問題の設定のまま (文の列は比べない)
    assert problems.kept_reading(source, load) == (
        "csv", {"derive": new, "time_column": "date"}
    )

    # 画面で足した項目と消した項目は, そのまま残す
    edited = {**source, "options": {"derive": derive, "sep": ";"}}
    assert problems.kept_reading(edited, load) == (
        "csv", {"derive": new, "sep": ";"}
    )

    # 問題の設定も同じ項目を変えたら, 問題の設定の値
    both = {**source, "options": {"derive": derive, "time_column": "day"}}
    moved = {**load, "options": {"derive": new, "time_column": "when"}}
    assert problems.kept_reading(both, moved) == (
        "csv", {"derive": new, "time_column": "when"}
    )

    # 画面で変えた読み込みの名前は, 問題の設定が変えていなければ残す
    other = {**source, "loader": "json"}
    assert problems.kept_reading(other, load)[0] == "json"
    assert problems.kept_reading(
        other, {**load, "loader": "excel"}
    )[0] == "excel"

    # 実際に使った読み込みの記録が無い前の記録では, 問題の設定の読み込みと
    # 比べる
    older = {**other, "problem_load": {
        key: value for key, value in mark.items() if key != "used_loader"
    }}
    assert problems.kept_reading(older, load)[0] == "json"
    assert problems.kept_reading(
        {**older, "loader": "csv"}, load
    )[0] == "csv"

    # 問題の設定に読み込みが無ければ, 推定した読み込みと比べる
    data = tmp_path / "data.csv"
    pd.DataFrame({"rain": [0.0, 3.0]}).to_csv(data, index=False)
    guessed = {**older, "path": str(data), "problem_load": {
        **older["problem_load"], "loader": None,
    }}
    unnamed = {**load, "loader": None}
    assert problems.kept_reading(guessed, unnamed)[0] == "json"
    assert problems.kept_reading(
        {**guessed, "loader": "csv"}, unnamed
    )[0] is None

    # 記録が無ければ問題の設定のまま
    assert problems.kept_reading(
        {"loader": "json", "options": {"sep": ";"}}, load
    ) == ("csv", {"derive": new, "time_column": "date"})


def test_check_differs(client: TestClient, tmp_path: Path) -> None:
    """
    反映すると問題の設定が変わるか (differs) を確かめる関数

    始めたままのレシピと, 反映した後の同じレシピは差にしない. 手順を
    足したレシピは差にする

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
    # 始めたままのレシピは差にしない
    path = write_problem(tmp_path)
    source = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()["source"]
    url = f"/api/sources/{source['id']}/problem"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert checked["differs"] is False
    assert checked["changes"] == [] and checked["choices"] == []

    # 手順を足すと差にし, 反映した後の同じレシピは差にしない
    more = {**recipe, "steps": [*recipe["steps"], {"op": "drop_duplicates"}]}
    checked = client.post(f"{url}/check", json={"recipe": more}).json()
    assert checked["differs"] is True
    written = client.post(f"{url}/write", json={
        "recipe": more, "version": checked["version"]
    })
    assert written.status_code == 200
    checked = client.post(f"{url}/check", json={
        "recipe": written.json()["recipe"]
    }).json()
    assert checked["differs"] is False
