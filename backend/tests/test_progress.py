import os
from pathlib import Path
from typing import Any, Optional

import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem

from ml_fathom.app import create_app
from ml_fathom.store import SourceStore

# テストで使うトークン
TOKEN = "test-token"

# 受け持ちの場所
PART = ml_quest.PART


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを置き場にしたアプリのクライアントを作る関数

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


def place(tmp_path: Path, name: str = "p") -> Path:
    """
    ML-Pathfinder の置き場の, 問題のディレクトリを返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str = "p"
        識別子

    Returns
    ----------
    path: Path
        problems/<識別子>
    """
    path = tmp_path / "pathfinder" / "problems" / name

    return path


def save(
    tmp_path: Path, project: Optional[Path] = None,
    dataset: Optional[Path] = None, data: bool = True, name: str = "p"
) -> Path:
    """
    総菜の見本の問題の設定を置き場に保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project: Optional[Path] = None
        学習のプロジェクト (記録しなければ None)
    dataset: Optional[Path] = None
        記録する書き出し先
    data: bool = True
        データを入れるか
    name: str = "p"
        識別子

    Returns
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    """
    problem = example_problem("総菜の作る量")
    if data:
        frame = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=40).strftime(
                "%Y-%m-%d"
            ),
            "store": "east", "item": "a", "sales": 10,
            "temperature_forecast": 15.0, "promo": 0, "customers": 30,
        })
        raw = tmp_path / "sozai.csv"
        frame.to_csv(raw, index=False)
        problem = ml_quest.attach_data(problem, raw)
    if project is not None:
        problem["project"] = {"path": str(project)}
        if dataset is not None:
            problem["project"]["dataset"] = str(dataset)
    path = place(tmp_path, name)
    ml_quest.save_problem(problem, path)

    return path


def key_of(dataset: Path) -> str:
    """
    書き出し先の答えの版の鍵を返す関数

    Parameters
    ----------
    dataset: Path
        書き出し先

    Returns
    ----------
    key: str
        親を解決した場所に名前を付けたもの
    """
    key = str(dataset.parent.resolve() / dataset.name)

    return key


def written(dataset: Path) -> None:
    """
    書き出したデータセットを置く関数

    Parameters
    ----------
    dataset: Path
        書き出し先

    Returns
    ----------
    None
    """
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text("version: 1\n", encoding="utf-8")


def progress(client: TestClient, name: str = "p") -> dict[str, Any]:
    """
    GET /progress を呼び, 200 の本文を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str = "p"
        識別子

    Returns
    ----------
    body: dict[str, Any]
        state, summary, back
    """
    response = client.get("/api/progress", params={"problem": name})
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    assert set(body) == {"state", "summary", "back"}

    return body


def test_skip(client: TestClient, tmp_path: Path) -> None:
    """
    データの分析が要らない問題が, 他の条件より先に skip になることを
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
    # 機械学習を使わない問題 (データも記録も無い)
    problem = ml_quest.answer(example_problem("総菜の作る量"), "ml.use", False)
    ml_quest.save_problem(problem, place(tmp_path))
    body = progress(client)
    assert body["state"] == "skip" and body["back"] is None
    assert "要りません" in body["summary"]


def test_blocked(client: TestClient, tmp_path: Path) -> None:
    """
    前提が足りない条件で blocked と戻る段階 problem を返すことを確かめる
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
    project = tmp_path / "proj"
    project.mkdir()

    # データが入っていない (記録があっても先に採る)
    save(tmp_path, project, project / "data", data=False)
    body = progress(client)
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert "データが入っていません" in body["summary"]

    # 記録が無い, 場所だけで書き出し先が無い
    save(tmp_path)
    body = progress(client)
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert "project.dataset" in body["summary"]
    save(tmp_path, project)
    assert progress(client)["state"] == "blocked"

    # 学習のプロジェクトが無い
    save(tmp_path, tmp_path / "gone", tmp_path / "gone" / "data")
    body = progress(client)
    assert body["state"] == "blocked" and "見つかりません" in body["summary"]

    # 書き出し先が外を指す
    save(tmp_path, project, tmp_path / "outside")
    body = progress(client)
    assert body["state"] == "blocked" and "ありません" in body["summary"]
    save(tmp_path, project, project / ".." / "outside")
    assert progress(client)["state"] == "blocked"


def test_none_done_stale(client: TestClient, tmp_path: Path) -> None:
    """
    書き出し先の様子と残した答えの版から, none, done, stale を返すことを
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
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "data" / "dataset"
    path = save(tmp_path, project, dataset)
    file = path / "problem.yaml"
    store = SourceStore(tmp_path / "home")

    # まだ無い
    body = progress(client)
    assert body["state"] == "none" and body["back"] is None
    assert "まだ書き出していません" in body["summary"]

    # データセットでない物があれば空ける文
    dataset.parent.mkdir()
    dataset.write_text("x", encoding="utf-8")
    body = progress(client)
    assert body["state"] == "none" and "空けて" in body["summary"]
    dataset.unlink()

    # 印が無い (古い置き場) は done で新しさが分からない
    written(dataset)
    body = progress(client)
    assert body["state"] == "done" and body["back"] is None
    assert "分かりません" in body["summary"]

    # 今の版と同じ
    version = ml_quest.answer_version(ml_quest.load_problem(file))
    store.write_answer(key_of(dataset), str(file), version)
    body = progress(client)
    assert body["state"] == "done" and "分かりません" not in body["summary"]

    # 答えを変えると古い (戻る先は問題の設定)
    problem = ml_quest.load_problem(file)
    problem = ml_quest.answer(problem, f"{PART}.baseline", "前の週と同じ")
    assert ml_quest.answer_version(problem) != version
    ml_quest.save_problem(problem, path)
    body = progress(client)
    assert body["state"] == "stale" and body["back"] == "problem"
    assert "書き出し直して" in body["summary"]

    # 名前だけを変えても古くならない
    problem = ml_quest.load_problem(file)
    problem["name"] = "別の名前"
    ml_quest.save_problem(problem, path)
    store.write_answer(
        key_of(dataset), str(file),
        ml_quest.answer_version(ml_quest.load_problem(file))
    )
    assert progress(client)["state"] == "done"

    # 記録が読めないファイルでも 500 にならず done
    store.answers_path.unlink()
    store.answers_path.mkdir()
    body = progress(client)
    assert body["state"] == "done" and "分かりません" in body["summary"]


def test_single_file(client: TestClient, tmp_path: Path) -> None:
    """
    並べるの問題 (書き出し先がファイル 1 つ) が file を done にし,
    ディレクトリは occupied で none になることを確かめる関数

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
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "member": [f"m{v}" for v in rng.integers(0, 40, 200)],
        "item_id": [f"i{v}" for v in rng.integers(0, 30, 200)],
        "ts": np.arange(200), "qty": rng.integers(0, 3, 200),
    })
    raw = tmp_path / "reactions.csv"
    frame.to_csv(raw, index=False)
    problem = example_problem("総菜の作る量")
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = ml_quest.answer(
        problem, "information.columns", ["member", "item_id", "ts", "qty"]
    )
    for key, value in [("role", "rank"), ("unit", "query"),
                       ("output", "ranking"),
                       ("target.source", "feedback"), ("method", "scratch"),
                       ("what", "会員ごとに勧める品"),
                       ("item", "会員ごとの品の並び"),
                       ("baseline", "人気順"),
                       ("evaluation.metric", "ndcg"),
                       ("evaluation.link", "上位に買う品が来るほど売上が"
                        "増える"),
                       ("rank.user", "member"), ("rank.item", "item_id"),
                       ("rank.time", "ts"), ("rank.reaction", "qty"),
                       ("rank.k", 5)]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)

    # データが入っていない
    path = place(tmp_path)
    ml_quest.save_problem(problem, path)
    assert progress(client)["state"] == "blocked"

    # 入れて, 書き出し先をファイルにする
    problem = ml_quest.attach_data(problem, str(raw))
    project = tmp_path / "proj"
    project.mkdir()
    target = project / "data" / "reactions.csv"
    problem["project"] = {"path": str(project), "dataset": str(target)}
    ml_quest.save_problem(problem, path)
    body = progress(client)
    assert body["state"] == "none" and "ファイル" in body["summary"]
    target.parent.mkdir()
    target.mkdir()
    assert progress(client)["state"] == "none"
    target.rmdir()
    target.write_text("a", encoding="utf-8")
    body = progress(client)
    assert body["state"] == "done" and "ファイル" in body["summary"]

    # 版が違えば古い
    SourceStore(tmp_path / "home").write_answer(
        key_of(target), str(path / "problem.yaml"), "0" * 64
    )
    body = progress(client)
    assert body["state"] == "stale" and body["back"] == "problem"


@pytest.mark.parametrize("name", [
    "none", "..", ".", "a/b", "../p", "a\\b", "%00", "x" * 300,
])
def test_not_found(client: TestClient, tmp_path: Path, name: str) -> None:
    """
    問題が無いか形の違う識別子は 404 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    name: str
        識別子

    Returns
    ----------
    None
    """
    save(tmp_path)
    response = client.get("/api/progress", params={"problem": name})
    assert response.status_code == 404
    assert "見つかりません" in response.json()["detail"]


def test_not_found_kinds(client: TestClient, tmp_path: Path) -> None:
    """
    置き場が無い, 空の識別子, 設定が無いか読めない形のディレクトリは 404,
    壊れたファイルは 422 になり, 500 にならないことを確かめる関数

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
    get = client.get
    assert get("/api/progress", params={"problem": "p"}).status_code == 404
    assert get("/api/progress", params={"problem": ""}).status_code == 404
    assert get("/api/progress").status_code == 422

    # 置き場の外を指すリンクの問題と, ファイルでないもの
    outside = tmp_path / "outside"
    save(tmp_path, name="real")
    (tmp_path / "pathfinder" / "problems" / "real").rename(outside)
    root = tmp_path / "pathfinder" / "problems"
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "empty").mkdir()
    (root / "dir" / "problem.yaml").mkdir(parents=True)
    (root / "loop").mkdir()
    (root / "loop" / "problem.yaml").symlink_to(root / "loop" / "problem.yaml")
    for name in ("link", "empty", "dir", "loop"):
        status = get("/api/progress", params={"problem": name}).status_code
        assert status == 404, name

    # 壊れた YAML と問題でないファイル
    (root / "broken").mkdir()
    (root / "broken" / "problem.yaml").write_text("a: [", encoding="utf-8")
    (root / "other").mkdir()
    (root / "other" / "problem.yaml").write_text("a: 1\n", encoding="utf-8")
    for name in ("broken", "other"):
        status = get("/api/progress", params={"problem": name}).status_code
        assert status == 422, name


def test_unreadable_places(client: TestClient, tmp_path: Path) -> None:
    """
    FIFO, 権限の無い場所, 循環したリンク, 相対と空のパスでも 500 に
    ならないことを確かめる関数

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
    project = tmp_path / "proj"
    project.mkdir()

    # 書き出し先が FIFO か循環したリンク
    fifo = project / "fifo"
    os.mkfifo(fifo)
    save(tmp_path, project, fifo)
    assert progress(client)["state"] == "none"
    loop = project / "loop"
    loop.symlink_to(loop)
    save(tmp_path, project, loop)
    assert progress(client)["state"] in ("none", "blocked")
    link = project / "link"
    link.symlink_to(project / "elsewhere")
    save(tmp_path, project, link)
    assert progress(client)["state"] == "none"

    # 相対と空の記録
    save(tmp_path, project, Path("relative/data"))
    assert progress(client)["state"] == "blocked"
    save(tmp_path, Path("relative"), Path("/abs/data"))
    assert progress(client)["state"] == "blocked"
    problem = ml_quest.load_problem(place(tmp_path) / "problem.yaml")
    problem["project"] = {"path": "", "dataset": ""}
    ml_quest.save_problem(problem, place(tmp_path))
    assert progress(client)["state"] == "blocked"

    # 権限の無いディレクトリの下
    closed = project / "closed"
    closed.mkdir()
    save(tmp_path, project, closed / "data")
    closed.chmod(0)
    try:
        assert progress(client)["state"] in ("none", "blocked")
    finally:
        closed.chmod(0o700)

    # problem.yaml が読めない
    path = place(tmp_path) / "problem.yaml"
    path.chmod(0)
    try:
        if not os.access(path, os.R_OK):
            status = client.get(
                "/api/progress", params={"problem": "p"}
            ).status_code
            assert status == 422
    finally:
        path.chmod(0o600)
