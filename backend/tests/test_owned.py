import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ml_fathom import api, owned
from ml_fathom.app import create_app
from ml_fathom.store import SourceStore

# テストで使うトークン
TOKEN = "test-token"

# 消す問題と, 残す別の問題の識別子
PROBLEM = "0123456789ab"
OTHER = "ba9876543210"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """
    アプリの保存場所を返す関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    home: Path
        一時ディレクトリの下の保存場所
    """
    home = tmp_path / "home"

    return home


@pytest.fixture
def client(home: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    home: Path
        アプリの保存場所

    Returns
    ----------
    client: TestClient
        トークンを送るクライアント
    """
    app = create_app(
        data_dir=home, token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-fathom-token": TOKEN})

    return client


def problem_yaml(pathfinder_home: Path, problem_id: str) -> Path:
    """
    ML-Pathfinder の保存場所に problem.yaml を置く関数

    Parameters
    ----------
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    problem_id: str
        問題の識別子

    Returns
    ----------
    path: Path
        置いた problem.yaml
    """
    path = pathfinder_home / "problems" / problem_id / "problem.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("name: 傘\n", encoding="utf-8")

    return path


def register(
    store: SourceStore, data: Path, problem: Path | None,
    recipe: bool = True
) -> str:
    """
    データを登録し, 問題の場所とレシピを残す関数

    Parameters
    ----------
    store: SourceStore
        アプリの保存場所
    data: Path
        データのファイル
    problem: Path | None
        始めた問題の problem.yaml (手で登録したデータは None)
    recipe: bool = True
        レシピを保存するか

    Returns
    ----------
    source_id: str
        データの ID
    """
    source = store.add(data, data.stem, "csv", "table", {})
    if problem is not None:
        store.update(source["id"], {"problem": str(problem)})
    if recipe:
        store.write_recipe(source["id"], {"steps": []})
    source_id = str(source["id"])

    return source_id


def body(problem_file: Path, problem_id: str = PROBLEM) -> dict[str, Any]:
    """
    数える API と消す API に送る値を作る関数

    Parameters
    ----------
    problem_file: Path
        problem.yaml
    problem_id: str = PROBLEM
        問題の識別子

    Returns
    ----------
    sent: dict[str, Any]
        problem_id, problem_file, projects
    """
    sent = {
        "problem_id": problem_id, "problem_file": str(problem_file),
        "projects": [str(problem_file.parent / "project")],
    }

    return sent


@pytest.fixture
def linked(
    tmp_path: Path, home: Path, pathfinder_home: Path
) -> dict[str, Any]:
    """
    消す問題の登録 2 つ (レシピは 1 つ), 別の問題の登録, 手で登録した
    データ, 書き出したときの目印を置く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    home: Path
        アプリの保存場所
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    linked: dict[str, Any]
        置いた物の場所と ID
    """
    data = tmp_path / "rain.csv"
    data.write_text("a,b\n1,2\n", encoding="utf-8")
    dataset = tmp_path / "project" / "data" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text("version: 1\n", encoding="utf-8")
    problem = problem_yaml(pathfinder_home, PROBLEM)
    other = problem_yaml(pathfinder_home, OTHER)
    store = SourceStore(home)
    ours = [register(store, data, problem),
            register(store, data, problem, recipe=False)]
    theirs = register(store, data, other)
    manual = register(store, data, None)
    store.write_answer(str(dataset), str(problem), "v1", None)
    store.write_answer(str(tmp_path / "other"), str(other), "v1", None)
    linked = {
        "data": data, "dataset": dataset, "problem": problem,
        "ours": ours, "theirs": theirs, "manual": manual, "store": store,
    }

    return linked


EXPECTED = {
    "remove": [
        {"label": "データ", "count": 2},
        {"label": "前処理の手順", "count": 1},
    ],
    "keep": [],
    "busy": None,
}


def test_count_changes_nothing(
    client: TestClient, home: Path, linked: dict[str, Any]
) -> None:
    """
    数える API が, 消す問題の登録とレシピを数え, 何も変えないことを確認
    """
    before = (home / "sources.json").read_text(encoding="utf-8")
    response = client.post("/api/problems/owned", json=body(linked["problem"]))
    assert response.status_code == 200
    assert response.json() == EXPECTED
    assert (home / "sources.json").read_text(encoding="utf-8") == before
    assert len(json.loads(
        (home / "answer_versions.json").read_text(encoding="utf-8")
    )) == 2


def test_delete_matches_count_and_keeps_files(
    client: TestClient, home: Path, linked: dict[str, Any]
) -> None:
    """
    消す API が数えた数だけ消し, 別の問題の物, 手で登録したデータ, 元の
    ファイル, 学習のプロジェクトに書き出したデータセットを残すことを確認
    """
    sent = body(linked["problem"])
    counted = client.post("/api/problems/owned", json=sent).json()
    response = client.post("/api/problems/owned/delete", json=sent)
    assert response.status_code == 200
    assert response.json() == counted
    store: SourceStore = linked["store"]
    ids = {item["id"] for item in store.read()}
    assert ids == {linked["theirs"], linked["manual"]}
    for source_id in linked["ours"]:
        assert not store.recipe_path(source_id).exists()
    assert store.recipe_path(linked["theirs"]).exists()
    assert store.recipe_path(linked["manual"]).exists()
    answers = store.read_answers()
    assert str(linked["dataset"]) not in answers
    assert len(answers) == 1
    # 使う人のファイルと, 学習のプロジェクトの中は消さない
    assert linked["data"].is_file()
    assert (linked["dataset"] / "dataset.yaml").is_file()
    assert linked["problem"].is_file()
    # 2 回目は消す物が無い
    again = client.post("/api/problems/owned/delete", json=sent)
    assert again.json() == {"remove": [], "keep": [], "busy": None}


def test_nothing_linked(client: TestClient, pathfinder_home: Path) -> None:
    """
    何もつながっていない問題では, 空の remove と keep を返すことを確認
    """
    sent = body(problem_yaml(pathfinder_home, PROBLEM))
    for path in ("/api/problems/owned", "/api/problems/owned/delete"):
        response = client.post(path, json=sent)
        assert response.status_code == 200
        assert response.json() == {"remove": [], "keep": [], "busy": None}


def test_finds_by_problem_id(
    tmp_path: Path, client: TestClient, linked: dict[str, Any]
) -> None:
    """
    受け取った problem.yaml の書き方が記録と違っても, 保存場所の中の同じ
    問題の物を引くことを確認
    """
    elsewhere = tmp_path / "elsewhere" / "problem.yaml"
    response = client.post("/api/problems/owned", json=body(elsewhere))
    assert response.json() == EXPECTED


def test_rejects_bad_problem_id(
    client: TestClient, linked: dict[str, Any]
) -> None:
    """
    形の違う識別子は 422 で断り, 何も消さないことを確認
    """
    sent = body(linked["problem"], problem_id="../x")
    response = client.post("/api/problems/owned/delete", json=sent)
    assert response.status_code == 422
    assert len(linked["store"].read()) == 4


def test_removes_kept_answers(
    client: TestClient, linked: dict[str, Any]
) -> None:
    """
    ファイルに書けずにアプリの中に持つ目印も消すことを確認
    """
    # API は /api に mount したアプリが持つ
    app_store: SourceStore = next(
        route.app.state.store for route in client.app.routes
        if getattr(route, "path", "") == "/api"
    )
    key = str(linked["dataset"]) + "-kept"
    app_store.kept_answers[key] = {"problem": str(linked["problem"])}
    client.post("/api/problems/owned/delete", json=body(linked["problem"]))
    assert key not in app_store.kept_answers


def test_count_reports_export_busy(
    client: TestClient, linked: dict[str, Any]
) -> None:
    """
    書き出しの最中は, 数える API が busy に理由を入れて 200 を返すことを
    確認
    """
    api.EXPORT_LOCK.acquire()
    try:
        response = client.post(
            "/api/problems/owned", json=body(linked["problem"])
        )
    finally:
        api.EXPORT_LOCK.release()
    assert response.status_code == 200
    assert response.json() == EXPECTED | {"busy": owned.EXPORT_BUSY}


def test_delete_refuses_during_export(
    client: TestClient, home: Path, linked: dict[str, Any]
) -> None:
    """
    書き出しの最中は, 消す API が待たずに 409 で断り, 一覧, レシピ, 目印を
    残すことを確認
    """
    sources = (home / "sources.json").read_text(encoding="utf-8")
    answers = (home / "answer_versions.json").read_text(encoding="utf-8")
    api.EXPORT_LOCK.acquire()
    try:
        response = client.post(
            "/api/problems/owned/delete", json=body(linked["problem"])
        )
    finally:
        api.EXPORT_LOCK.release()
    assert response.status_code == 409
    assert response.json() == {"detail": owned.EXPORT_BUSY}
    assert (home / "sources.json").read_text(encoding="utf-8") == sources
    assert (
        home / "answer_versions.json"
    ).read_text(encoding="utf-8") == answers
    store: SourceStore = linked["store"]
    assert store.recipe_path(linked["ours"][0]).is_file()
