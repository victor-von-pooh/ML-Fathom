import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from samples import FORECAST_SAMPLE
from starlette.routing import Mount

from ml_fathom import api, problems
from ml_fathom.app import create_app
from ml_fathom.store import SourceStore

# テストで使うトークン
TOKEN = "test-token"

# 役割の場所
PART = ml_quest.PART

# 問題の識別子 (12 桁の 16 進)
NAME = "0123456789ab"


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


def place(tmp_path: Path, name: str = NAME) -> Path:
    """
    ML-Pathfinder の保存場所の, 問題のディレクトリを返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str = NAME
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
    dataset: Optional[Path] = None, data: bool = True, name: str = NAME
) -> Path:
    """
    総菜の見本の問題の設定を保存場所に保存する関数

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
    name: str = NAME
        識別子

    Returns
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    """
    problem = example_problem(FORECAST_SAMPLE)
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
    書き出し先の答えのバージョンの鍵を返す関数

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


def mark(store: SourceStore, dataset: Path, file: Path) -> None:
    """
    書き出し先に, 今の問題の設定で書き出したときの目印を残す関数

    Parameters
    ----------
    store: SourceStore
        アプリの保存場所
    dataset: Path
        書き出し先
    file: Path
        problem.yaml

    Returns
    ----------
    None
    """
    problem = ml_quest.load_problem(file)
    store.write_answer(
        key_of(dataset), str(file), ml_quest.dataset_answer_version(problem),
        problems.data_source(problem)
    )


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


def started(store: SourceStore, file: Path) -> str:
    """
    問題から始めたデータを登録する関数 (問題から始めたときと同じ欄)

    Parameters
    ----------
    store: SourceStore
        登録したデータの保存場所
    file: Path
        problem.yaml

    Returns
    ----------
    source_id: str
        登録したデータの ID
    """
    # 問題に入れたデータの場所 (入れていなければ問題のディレクトリ)
    problem = ml_quest.load_problem(file)
    data = ml_quest.active_value(problem, "data.source")
    source = store.add(Path(data) if isinstance(data, str) else file.parent,
                       "見本", "csv", "table", {})
    created = problem["created_at"]
    store.update(source["id"], {
        "problem": str(file), "problem_created": str(created),
    })
    source_id = str(source["id"])

    return source_id


def progress(client: TestClient, name: str = NAME) -> dict[str, Any]:
    """
    GET /progress を呼び, 200 の本文を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str = NAME
        識別子

    Returns
    ----------
    body: dict[str, Any]
        state, summary, back, next
    """
    response = client.get("/api/progress", params={"problem": name})
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    assert set(body) == {"state", "summary", "back", "next"}
    step = body["next"]
    assert step is None or set(step) == {"label", "detail", "path"}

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
    problem = ml_quest.answer(example_problem(FORECAST_SAMPLE), "ml.use", False)
    ml_quest.save_problem(problem, place(tmp_path))
    body = progress(client)
    assert body["state"] == "skip" and body["back"] is None
    assert body["next"] is None
    assert "必要ありません" in body["summary"]

    # 合うテンプレートの無い問題は, 学習のコードを自分で用意するという理由を出す
    problem = ml_quest.answer(
        example_problem(FORECAST_SAMPLE), "ml.parts.0.role", "own"
    )
    ml_quest.save_problem(problem, place(tmp_path))
    body = progress(client)
    assert body["state"] == "skip" and body["back"] is None
    assert "自分で用意する" in body["summary"]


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
    assert body["next"] is None
    assert "データが入っていません" in body["summary"]

    # 記録が無い, 場所だけで書き出し先が無い
    save(tmp_path)
    body = progress(client)
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert body["summary"].startswith(
        "学習のプロジェクトのデータセットの場所が記録されていません"
    )
    assert "project." not in body["summary"]
    save(tmp_path, project)
    assert progress(client)["state"] == "blocked"

    # 記録の場所が絶対パスでない (設定の鍵の名前は文に出さない)
    save(tmp_path, Path("proj"), Path("proj") / "data")
    body = progress(client)
    assert body["state"] == "blocked" and "絶対パス" in body["summary"]
    assert "project." not in body["summary"]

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
    書き出し先の様子と残した答えのバージョンから, none, done, stale を
    返すことを確かめる関数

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

    # まだ無い (始めていないので段階の頭の「この問題から始める」)
    body = progress(client)
    assert body["state"] == "none" and body["back"] is None
    assert "まだ書き出していません" in body["summary"]
    assert body["next"]["label"] == "この問題から始める"
    assert body["next"]["path"] is None

    # 始めたデータがあれば, そのデータの画面 (② 調整する欄を開く)
    source = started(store, file)
    body = progress(client)
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"
    assert body["next"]["path"] == f"/sources/{source}?tab=recipe"
    assert body["next"]["detail"] == (
        "「保存と書き出し」の欄で書き出すと、学習・評価の段階がこのデータで"
        "学習できます。"
    )

    # 始めた問題の場所を解決できない記録は飛ばす
    broken = store.add(tmp_path, "壊れた記録", "csv", "table", {})
    store.update(broken["id"], {"problem": "\0"})
    assert progress(client)["next"]["path"] == f"/sources/{source}?tab=recipe"
    store.remove(broken["id"])

    # データセットでない物があれば空ける文 (画面の外の操作なので次にすることは
    # 無い)
    dataset.parent.mkdir()
    dataset.write_text("x", encoding="utf-8")
    body = progress(client)
    assert body["state"] == "none" and "空けて" in body["summary"]
    assert body["next"] is None
    dataset.unlink()

    # データセットがあっても, この段階で書き出した目印が無ければ none
    # (問題の設定の段階が置いたものなどは済みにしない)
    written(dataset)
    body = progress(client)
    assert body["state"] == "none" and body["back"] is None
    assert "この段階で書き出した記録がありません" in body["summary"]
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"

    # この問題の目印があり, バージョンを求められなかったときは done で
    # 新しさが分からない
    store.write_answer(key_of(dataset), str(file), None, None)
    body = progress(client)
    assert body["state"] == "done" and body["back"] is None
    assert body["next"] is None
    assert "分かりません" in body["summary"]
    # 済みの文は済んだ言い方にする (「済み」の横に進行中の文を並べないため)
    assert "書き出しました" in body["summary"]

    # 答えの全体のバージョンだけを持つ前の形の目印も, 比べる値が無いので
    # done で新しさが分からない (形が変わっただけで古いと見せない)
    store.answers_path.write_text(json.dumps({key_of(dataset): {
        "problem": str(file), "answer_version": "0" * 64,
    }}), encoding="utf-8")
    body = progress(client)
    assert body["state"] == "done" and "分かりません" in body["summary"]

    # 今の答えとデータで書き出した目印
    mark(store, dataset, file)
    body = progress(client)
    assert body["state"] == "done" and "分かりません" not in body["summary"]
    assert "書き出しました" in body["summary"]

    # 損得の値, 比べる相手, 評価の指標を変えても, データセットは変わらない
    # ので古くならない
    problem = ml_quest.load_problem(file)
    version = ml_quest.answer_version(problem)
    problem["action"]["decision"]["under_cost"] = 300
    problem = ml_quest.answer(problem, f"{PART}.baseline", "前の週と同じ")
    problem = ml_quest.answer(problem, f"{PART}.evaluation.metric", "rmse")
    assert ml_quest.answer_version(problem) != version
    ml_quest.save_problem(problem, path)
    assert progress(client)["state"] == "done"

    # 列の役割を変えると古い (戻る先は問題の設定)
    problem = ml_quest.load_problem(file)
    problem["information"]["known"].remove("promo")
    problem["information"]["unknown"].append("promo")
    ml_quest.save_problem(problem, path)
    body = progress(client)
    assert body["state"] == "stale" and body["back"] == "problem"
    assert body["summary"] == (
        "データセットを書き出した後に、問題の答え (目的変数や列の役割など) "
        "か、問題に入れたデータが変わりました。上書きして書き出し直して"
        "ください。"
    )
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"
    assert body["next"]["path"] == f"/sources/{source}?tab=recipe"
    # 書き出しのボタンは編集中の手順も保存するので, 先に保存させない
    assert body["next"]["detail"] == (
        "書き出した後に問題の答えかデータが変わりました。「学習のプロジェ"
        "クトへ書き出す」で書き出し直します。"
    )

    # 書き出し直すと済みに戻る
    mark(store, dataset, file)
    assert progress(client)["state"] == "done"

    # 問題の設定の段階でデータを入れ替えると, 答えが同じでも古い (中身が
    # 同じ別のファイルで, 答えのバージョンが替わらないことを先に確かめる)
    other = tmp_path / "sozai_next.csv"
    other.write_bytes((tmp_path / "sozai.csv").read_bytes())
    problem = ml_quest.load_problem(file)
    version = ml_quest.dataset_answer_version(problem)
    problem["data"]["source"] = str(other)
    assert ml_quest.dataset_answer_version(problem) == version
    ml_quest.save_problem(problem, path)
    assert progress(client)["state"] == "stale"
    mark(store, dataset, file)

    # 始めたデータが無ければ始め直す
    problem = ml_quest.load_problem(file)
    problem["information"]["unknown"].remove("promo")
    ml_quest.save_problem(problem, path)
    store.remove(source)
    body = progress(client)
    assert body["next"]["label"] == "この問題から始める"
    assert body["next"]["path"] is None

    # 名前だけを変えても古くならない
    mark(store, dataset, file)
    problem = ml_quest.load_problem(file)
    problem["name"] = "別の名前"
    ml_quest.save_problem(problem, path)
    assert progress(client)["state"] == "done"

    # 記録が読めないファイルでも 500 にならず, 書き出したか分からないので
    # none
    store.answers_path.unlink()
    store.answers_path.mkdir()
    body = progress(client)
    assert body["state"] == "none" and "書き出しの記録を読めません" in body["summary"]


def test_single_file(client: TestClient, tmp_path: Path) -> None:
    """
    ランキングの問題 (書き出し先がファイル 1 つ) が, この段階で書き出した
    file だけを done にし, ディレクトリは occupied で none になることを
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
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "member": [f"m{v}" for v in rng.integers(0, 40, 200)],
        "item_id": [f"i{v}" for v in rng.integers(0, 30, 200)],
        "ts": np.arange(200), "qty": rng.integers(0, 3, 200),
    })
    raw = tmp_path / "reactions.csv"
    frame.to_csv(raw, index=False)
    problem = example_problem(FORECAST_SAMPLE)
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
                       ("baseline", "人気順"),
                       ("evaluation.metric", "ndcg"),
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
    assert body["next"]["path"] is None
    source = started(SourceStore(tmp_path / "home"), path / "problem.yaml")
    body = progress(client)
    assert body["next"]["path"] == f"/sources/{source}?tab=export"
    target.parent.mkdir()
    target.mkdir()
    assert progress(client)["state"] == "none"
    target.rmdir()

    # 問題の設定の段階が写したファイルがあるだけでは none (この段階で
    # 書き出していない)
    target.write_text("a", encoding="utf-8")
    body = progress(client)
    assert body["state"] == "none" and "ファイル" in body["summary"]
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"
    assert body["next"]["path"] == f"/sources/{source}?tab=export"

    # この段階で書き出した目印があれば done
    mark(SourceStore(tmp_path / "home"), target, path / "problem.yaml")
    body = progress(client)
    assert body["state"] == "done" and "ファイル" in body["summary"]

    # 書き出したファイルの大きさと更新時刻も残した目印は, ファイルが同じ
    # 間は done のまま
    target.write_text("member,item_id\n1,2\n", encoding="utf-8")
    loaded = ml_quest.load_problem(path / "problem.yaml")
    SourceStore(tmp_path / "home").write_answer(
        key_of(target), str(path / "problem.yaml"),
        ml_quest.dataset_answer_version(loaded),
        problems.data_source(loaded), None, problems.dataset_stamp(target)
    )
    assert progress(client)["state"] == "done"

    # 問題の設定の段階が元の表を写し直すと (元の更新時刻を保つ) 古い. 戻る
    # 段階は無く, この段階で書き出し直す
    copied = target.with_name(".reactions.csv.copying")
    shutil.copy2(raw, copied)
    copied.replace(target)
    body = progress(client)
    assert body["state"] == "stale" and body["back"] is None
    assert "ファイルが変わりました" in body["summary"]
    assert "可能性があります" in body["summary"]
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"
    assert body["next"]["detail"] == (
        "書き出した後に、書き出し先のファイルが変わりました。問題の設定の"
        "段階で書き出し直した可能性があります。書き出し直してください。"
    )
    assert body["next"]["path"] == f"/sources/{source}?tab=export"
    project_state = client.get(f"/api/sources/{source}/project").json()
    assert project_state["stale"] is True
    assert project_state["stale_summary"] == body["summary"]

    # 前の形の目印 (大きさと更新時刻が無い) は比べないので done
    mark(SourceStore(tmp_path / "home"), target, path / "problem.yaml")
    assert progress(client)["state"] == "done"

    # バージョンが違えば古い
    SourceStore(tmp_path / "home").write_answer(
        key_of(target), str(path / "problem.yaml"), "0" * 64,
        str(raw)
    )
    body = progress(client)
    assert body["state"] == "stale" and body["back"] == "problem"
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"
    assert body["next"]["path"] == f"/sources/{source}?tab=export"


def test_done_without_ledger(client: TestClient, tmp_path: Path) -> None:
    """
    書き出しの後に目印のファイルを書けなくても, 進捗が done になることを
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
    written(dataset)
    # 書き出しが使うのは, /api に mount したアプリの保存場所
    inner = next(
        route.app for route in client.app.routes  # type: ignore[attr-defined]
        if isinstance(route, Mount) and route.path == "/api"
    )
    store: SourceStore = inner.state.store

    # 目印のファイルの場所がディレクトリで, 読めず書けない
    store.answers_path.mkdir(parents=True)
    problem = ml_quest.load_problem(file)
    problems.remember_answers(store, problem, file)
    assert store.answers_path.is_dir()
    body = progress(client)
    assert body["state"] == "done" and body["back"] is None
    assert "書き出しました" in body["summary"]

    # 書けるようになれば, 次の書き出しで持っていた目印もファイルへ書く
    store.answers_path.rmdir()
    store.write_answer(str(tmp_path / "other"), str(file), None, None)
    saved = json.loads(store.answers_path.read_text(encoding="utf-8"))
    assert set(saved) == {key_of(dataset), str(tmp_path / "other")}
    assert store.kept_answers == {}
    assert progress(client)["state"] == "done"

    # 書けない書き出し先 A の後に書ける書き出し先 B を書き出すと, A と B の
    # 目印が両方ファイルに入る
    first = str(tmp_path / "first")
    second = str(tmp_path / "second")
    store.answers_path.unlink()
    store.answers_path.mkdir()
    with pytest.raises(OSError):
        store.write_answer(first, str(file), None, None)
    store.answers_path.rmdir()
    store.write_answer(second, str(file), None, None)
    saved = json.loads(store.answers_path.read_text(encoding="utf-8"))
    assert {first, second} <= set(saved)


def test_next_other_problem(client: TestClient, tmp_path: Path) -> None:
    """
    別の問題から始めたデータと, 別の問題に替わった後のデータを次にすることの
    行き先にしないことを確かめる関数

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
    path = save(tmp_path, project, project / "data")
    other = save(tmp_path, project, project / "other", name="ba9876543210")
    store = SourceStore(tmp_path / "home")

    # 別の問題から始めた
    started(store, other / "problem.yaml")
    assert progress(client)["next"]["path"] is None

    # 同じ場所でも, 始めたときと別の問題に替わった
    mine = started(store, path / "problem.yaml")
    store.update(mine, {"problem_created": "2000-01-01T00:00:00"})
    assert progress(client)["next"]["path"] is None

    # 幾つかあれば最も新しく登録した物
    first = started(store, path / "problem.yaml")
    newest = started(store, path / "problem.yaml")
    assert first != newest
    assert progress(client)["next"]["path"] == f"/sources/{newest}?tab=recipe"


def test_next_after_data_replaced(
    client: TestClient, tmp_path: Path
) -> None:
    """
    問題の設定でデータを入れ直した後は, 前のデータから始めたデータを行き先に
    せず, 新しいデータで始め直す案内にすることを確かめる関数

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
    path = save(tmp_path, project, project / "data")
    file = path / "problem.yaml"
    store = SourceStore(tmp_path / "home")

    # 今のデータから始めていれば, そのデータの画面 (肯定)
    first = started(store, file)
    body = progress(client)
    assert body["next"]["path"] == f"/sources/{first}?tab=recipe"

    # 別のファイルを入れ直すと, 前のデータから始めた物は指さず, 始め直す
    other = tmp_path / "sozai_new.csv"
    other.write_bytes((tmp_path / "sozai.csv").read_bytes())
    problem = ml_quest.attach_data(ml_quest.load_problem(file), other)
    ml_quest.save_problem(problem, path)
    body = progress(client)
    assert body["next"] == {
        "label": "この問題から始める",
        "detail": "「この問題から始める」を押すと、問題の設定で入れ直した"
        "データで始め直します。",
        "path": None,
    }

    # 新しいデータから始めると, それを指す
    second = started(store, file)
    assert progress(client)["next"]["path"] == (
        f"/sources/{second}?tab=recipe"
    )

    # 始めたデータが無ければ, 入れ直しの文でなく初めの文 (否定)
    for source in store.read():
        store.remove(source["id"])
    assert progress(client)["next"]["detail"] == (
        "「この問題から始める」を押すと、問題のデータを登録して分析と"
        "前処理を始めます。"
    )


def test_next_text_columns(client: TestClient, tmp_path: Path) -> None:
    """
    学習に使う列に数値でない列か欠損が残る間は, 状態を変えずに次にすることを学習
    できる形にする手順を作る案内にすることを確かめる関数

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

    # 問題から始めたレシピは store と item (文字) を学習に使う列に残す
    response = client.post("/api/problems/start", json={"path": str(file)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]
    body = progress(client)
    assert body["state"] == "none"
    assert body["next"] == {
        "label": "学習できる形にする手順を作る",
        "detail": "store などの数値でない列を、学習できる形にして保存します。",
        "path": f"/sources/{source}?tab=recipe",
    }

    # 前と後の様子の注意と同じ判定 (注意に出る列と同じ)
    recipe = store.read_recipe(source)
    assert recipe is not None
    preview = client.post(
        f"/api/sources/{source}/preview",
        json={"recipe": recipe, "upto": len(recipe["steps"])},
    )
    assert preview.status_code == 200, preview.text
    noted = [note.split(" ")[1] for note in preview.json()["notes"]
             if "数値ではありません" in note]
    assert noted == ["store", "item"]
    assert preview.json()["text_columns"] == ["store", "item"]

    # 書き出しも同じ判定で断り, 段階は none のまま案内を続ける
    refused = client.post(
        f"/api/sources/{source}/export_project", json={"recipe": recipe}
    )
    assert refused.status_code == 422
    assert "数値でない列 (store、item)" in refused.json()["detail"]
    assert not dataset.exists()
    body = progress(client)
    assert body["state"] == "none"
    assert body["next"]["label"] == "学習できる形にする手順を作る"

    # 1 つだけ残れば, その列の名前
    steps = [*recipe["steps"], {"op": "one_hot", "columns": ["store"]}]
    store.write_recipe(source, {**recipe, "steps": steps})
    assert progress(client)["next"]["detail"] == (
        "item が数値でないので、学習できる形にして保存します。"
    )

    # 符号化しても, 過去の値の列に欠損が残れば同じ案内にし, 書き出しも断る
    # (問題から始めたレシピの欠損の行の削除を外す)
    steps = [*[step for step in recipe["steps"]
               if step["op"] != "drop_missing"],
             {"op": "one_hot", "columns": ["store", "item"]}]
    store.write_recipe(source, {**recipe, "steps": steps})
    lag = next(step for step in recipe["steps"] if step["op"] == "lag")
    shifted = f"{lag['columns'][0]}_lag{lag['lags'][0]}"
    assert progress(client)["next"] == {
        "label": "学習できる形にする手順を作る",
        "detail": f"{shifted} に欠損が残っているので、学習できる形にして保存し"
        "ます。",
        "path": f"/sources/{source}?tab=recipe",
    }
    preview = client.post(
        f"/api/sources/{source}/preview",
        json={"recipe": {**recipe, "steps": steps}, "upto": len(steps)},
    )
    assert preview.json()["text_columns"] == []
    assert preview.json()["missing_columns"] == [shifted]
    refused = client.post(
        f"/api/sources/{source}/export_project",
        json={"recipe": {**recipe, "steps": steps}},
    )
    assert refused.status_code == 422
    assert f"学習に使う列 ({shifted}) に欠損が残っている" in (
        refused.json()["detail"]
    )
    assert not dataset.exists()

    # 欠損の行も削除して残らなければ, 書き出す案内に戻る
    steps = [*steps, {"op": "drop_missing"}]
    store.write_recipe(source, {**recipe, "steps": steps})
    assert progress(client)["next"]["label"] == "学習のプロジェクトへ書き出す"

    # 書き出した後も残れば, 状態は done のまま案内する
    store.write_recipe(source, recipe)
    written(dataset)
    mark(store, dataset, file)
    body = progress(client)
    assert body["state"] == "done"
    assert body["next"]["label"] == "学習できる形にする手順を作る"

    # 前処理に失敗するレシピは案内せず, 失敗もキャッシュする (読み直すたびに前処理
    # しない)
    broken = {**recipe, "steps": [{"op": "one_hot", "columns": ["無い列"]}]}
    store.write_recipe(source, broken)
    assert progress(client)["next"] is None
    remembered = list(api.TEXT_CACHE.items.values())
    assert {"names": None, "missing": None, "decisive": None,
            "series": None} in remembered
    store.write_recipe(source, recipe)

    # 中身の配列を使う種類は学習に使う列が無いので, 読まずに空
    assert api.text_features({"kind": "image"}, recipe) == []

    # 読み込んでいないデータは読まない (案内せず, 今までの次にすること)
    for key in list(api.DATA_CACHE.items):
        api.DATA_CACHE.items.pop(key)
    for key in list(api.TEXT_CACHE.items):
        api.TEXT_CACHE.items.pop(key)
    assert progress(client)["next"] is None


def test_next_undecided(client: TestClient, tmp_path: Path) -> None:
    """
    決めてほしいことが残る間は, 書き出しと学習できる形にする手順より先に
    決めることを案内し, 残したまま書き出したデータセットは, 決めた後も書き
    出し直すまで済みにしないことを確認する関数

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
    store = SourceStore(tmp_path / "home")
    file = path / "problem.yaml"
    response = client.post("/api/problems/start", json={"path": str(file)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]
    recipe = store.read_recipe(source)
    assert recipe is not None
    assert progress(client)["next"]["label"] == "学習できる形にする手順を作る"

    # 画面が残っている件を送ると, 学習できる形にする手順より先に案内する
    url = f"/api/sources/{source}/undecided"
    decisions = [{"id": "text:title", "title": "列 title は文です"},
                 {"id": "text:abstract", "title": "列 abstract は文です"}]
    sent = client.put(url, json={"decisions": decisions})
    assert sent.status_code == 200, sent.text
    assert sent.json() == {"undecided": decisions, "changed": True}
    # 同じ件を送り直しても書かず, 変わっていないと返す
    again = client.put(url, json={"decisions": decisions})
    assert again.json()["changed"] is False
    body = progress(client)
    assert body["state"] == "none"
    assert body["next"] == {
        "label": "決めてほしいことを決める",
        "detail": "「列 title は文です」など 2 件が残っています。「決めて"
        "ほしいこと」で決めてから、「学習のプロジェクトへ書き出す」を押して"
        "ください。",
        "path": f"/sources/{source}?tab=recipe",
    }

    # 学習できる形になっても, 残る間は書き出しを勧めない
    steps = [*recipe["steps"], {"op": "one_hot", "columns": ["store", "item"]}]
    trainable = {**recipe, "steps": steps}
    store.write_recipe(source, trainable)
    assert progress(client)["next"]["label"] == "決めてほしいことを決める"

    # 残したまま書き出すと, 済みにせず, 決めてから書き出し直すよう出す
    export = f"/api/sources/{source}/export_project"
    exported = client.post(export, json={"recipe": trainable})
    assert exported.status_code == 200, exported.text
    body = progress(client)
    assert body["state"] == "stale" and body["back"] is None
    assert body["summary"] == (
        "決めてほしいことが 2 件残っています。「決めてほしいこと」で決めて"
        "から、書き出し直してください。"
    )
    assert body["next"]["label"] == "決めてほしいことを決める"

    # 1 件なら「など」を付けない
    client.put(url, json={"decisions": decisions[:1]})
    assert progress(client)["next"]["detail"] == (
        "「列 title は文です」が残っています。「決めてほしいこと」で決めて"
        "から、「学習のプロジェクトへ書き出す」を押してください。"
    )

    # 全て決めても, 書き出したデータセットは決める前のままなので, 書き出し
    # 直すまで済みにしない
    assert client.put(url, json={"decisions": []}).status_code == 200
    body = progress(client)
    assert body["state"] == "stale"
    assert body["summary"] == (
        "決めてほしいことを決める前に書き出したデータセットです。決めた内容で"
        "書き出し直してください。"
    )
    assert body["next"] == {
        "label": "学習のプロジェクトへ書き出す",
        "detail": "決めてほしいことを決める前に書き出しました。「学習のプロ"
        "ジェクトへ書き出す」で書き出し直してください。",
        "path": f"/sources/{source}?tab=recipe",
    }

    # 残りが 0 件で書き出し直すと済みになる (画面が送った残りを記録する)
    exported = client.post(export, json={
        "recipe": trainable, "overwrite": True, "undecided": [],
    })
    assert exported.status_code == 200, exported.text
    body = progress(client)
    assert body["state"] == "done"
    assert body["next"] is None
    assert (store.get(source) or {})["exported_undecided"] == []

    # 無いデータは 404, 壊れた記録は無いものとして扱う
    assert client.put(
        "/api/sources/missing/undecided", json={"decisions": []}
    ).status_code == 404
    store.update(source, {
        "undecided": ["壊れた", {"id": "x"}], "exported_undecided": "壊れた",
    })
    assert progress(client)["state"] == "done"


def test_undecided_saved(client: TestClient, tmp_path: Path) -> None:
    """
    決めてほしいことの残りは画面が最後に送った件を使い, 一度も送っていない
    間は残りが無いものとして扱い, 送った後にレシピか問題の答えが変わっても
    送り直すまでは前の件を出し, データを入れ直すと前のデータの件を使わない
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
    project = tmp_path / "proj"
    project.mkdir()
    path = save(tmp_path, project, project / "data" / "dataset")
    file = path / "problem.yaml"
    store = SourceStore(tmp_path / "home")
    response = client.post("/api/problems/start", json={"path": str(file)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]
    recipe = store.read_recipe(source)
    assert recipe is not None
    # 一度も送っていない間は, 残りが無いものとして扱う
    assert progress(client)["next"]["label"] != "決めてほしいことを決める"
    decisions = [{"id": "text:title", "title": "列 title は文です"},
                 {"id": "text:abstract", "title": "列 abstract は文です"}]
    url = f"/api/sources/{source}/undecided"
    assert client.put(url, json={"decisions": decisions}).status_code == 200
    detail = (
        "「列 title は文です」など 2 件が残っています。「決めてほしいこと」"
        "で決めてから、「学習のプロジェクトへ書き出す」を押してください。"
    )
    assert progress(client)["next"]["detail"] == detail

    # 送った後にレシピを変えても, 画面が送り直すまでは送った時点の件を出す
    # (判定は画面だけにあり, backend は数え直さない)
    steps = [*recipe["steps"], {"op": "one_hot", "columns": ["store", "item"]}]
    saved = client.put(f"/api/sources/{source}/recipe",
                       json={"recipe": {**recipe, "steps": steps}})
    assert saved.status_code == 200, saved.text
    body = progress(client)
    assert body["next"] == {
        "label": "決めてほしいことを決める", "detail": detail,
        "path": f"/sources/{source}?tab=recipe",
    }

    # 問題の答えを変えても, 画面が送り直すまでは送った時点の件を出す
    problem = ml_quest.load_problem(file)
    problem["information"]["known"] = ["store", "item", "promo"]
    ml_quest.save_problem(problem, path)
    assert progress(client)["next"]["detail"] == detail

    # 画面が送り直すと, 次に進捗を読んだときからその件になる
    assert client.put(url, json={"decisions": []}).json()["changed"] is True
    assert progress(client)["next"]["label"] == "学習のプロジェクトへ書き出す"
    assert client.put(url, json={"decisions": decisions}).status_code == 200

    # 問題の設定でデータを入れ直すと, 前のデータに送った件は使わず, 始め
    # 直す案内にする
    other = tmp_path / "sozai_new.csv"
    other.write_bytes((tmp_path / "sozai.csv").read_bytes())
    problem = ml_quest.attach_data(ml_quest.load_problem(file), other)
    ml_quest.save_problem(problem, path)
    body = progress(client)
    assert body["state"] == "none"
    assert body["next"]["label"] == "この問題から始める"


def test_recipe_changed(client: TestClient, tmp_path: Path) -> None:
    """
    書き出した後にレシピを変えて保存すると, 段階と書き出しの欄が古いと出し,
    同じ中身の保存し直しと, 前の形の目印では古くしないことを確認する関数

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
    store = SourceStore(tmp_path / "home")
    file = path / "problem.yaml"
    response = client.post("/api/problems/start", json={"path": str(file)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]
    recipe = store.read_recipe(source)
    assert recipe is not None
    steps = [*recipe["steps"], {"op": "one_hot", "columns": ["store", "item"]}]
    trainable = {**recipe, "steps": steps}
    exported = client.post(f"/api/sources/{source}/export_project", json={
        "recipe": trainable, "undecided": [],
    })
    assert exported.status_code == 200, exported.text
    assert progress(client)["state"] == "done"
    place = f"/api/sources/{source}/project"
    assert client.get(place).json()["stale"] is False

    # 同じ中身を保存し直しても古くしない (保存した時刻を目印に入れない)
    url = f"/api/sources/{source}/recipe"
    assert client.put(url, json={"recipe": trainable}).status_code == 200
    assert progress(client)["state"] == "done"

    # 分け方を変えて保存すると, 書き出し直すまで古い. 直す所はこの段階
    changed = {**trainable, "split": {"method": "random", "test_size": 0.3}}
    assert client.put(url, json={"recipe": changed}).status_code == 200
    summary = (
        "データセットを書き出した後にレシピを変えました。今のレシピで書き出し"
        "直してください。"
    )
    assert progress(client) == {
        "state": "stale", "back": None, "summary": summary,
        "next": {
            "label": "学習のプロジェクトへ書き出す",
            "detail": "書き出した後にレシピを変えました。「学習のプロジェクト"
            "へ書き出す」で書き出し直してください。",
            "path": f"/sources/{source}?tab=recipe",
        },
    }
    body = client.get(place).json()
    assert body["stale"] is True and body["stale_summary"] == summary

    # 元のレシピに戻すと済みに戻る
    assert client.put(url, json={"recipe": trainable}).status_code == 200
    assert progress(client)["state"] == "done"

    # 答えが変わったときは, レシピより先に問題の設定の段階へ戻す
    assert client.put(url, json={"recipe": changed}).status_code == 200
    problem = ml_quest.load_problem(file)
    problem["information"]["known"].remove("promo")
    problem["information"]["unknown"].append("promo")
    ml_quest.save_problem(problem, path)
    body = progress(client)
    assert body["state"] == "stale" and body["back"] == "problem"

    # 書き出し直すと済みに戻る
    exported = client.post(f"/api/sources/{source}/export_project", json={
        "recipe": changed, "overwrite": True, "undecided": [],
    })
    assert exported.status_code == 200, exported.text
    assert progress(client)["state"] == "done"

    # レシピのバージョンを持たない目印 (前の形) は, レシピを比べない
    mark(store, dataset, file)
    assert client.put(url, json={"recipe": trainable}).status_code == 200
    assert progress(client)["state"] == "done"


def test_load_changed(client: TestClient, tmp_path: Path) -> None:
    """
    書き出した後に始めたデータの読み方 (読み込みの設定) を変えると, 段階と
    書き出しの欄が古いと出し, 戻すと済みに戻り, 前の形の目印では比べない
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
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "data" / "dataset"
    path = save(tmp_path, project, dataset)
    store = SourceStore(tmp_path / "home")
    file = path / "problem.yaml"
    response = client.post("/api/problems/start", json={"path": str(file)})
    assert response.status_code == 201, response.text
    started = response.json()["source"]
    source = started["id"]
    recipe = store.read_recipe(source)
    assert recipe is not None
    steps = [*recipe["steps"], {"op": "one_hot", "columns": ["store", "item"]}]
    exported = client.post(f"/api/sources/{source}/export_project", json={
        "recipe": {**recipe, "steps": steps}, "undecided": [],
    })
    assert exported.status_code == 200, exported.text
    assert progress(client)["state"] == "done"
    place = f"/api/sources/{source}/project"

    # 読み込みの設定を変えると, 書き出し直すまで古い. 直す所はこの段階
    before = started["options"]
    changed = {**before, "sep": ","}
    patched = client.patch(f"/api/sources/{source}", json={"options": changed})
    assert patched.status_code == 200, patched.text
    summary = (
        "データセットを書き出した後にデータの読み方を変えました。今の読み方で"
        "書き出し直してください。"
    )
    assert progress(client) == {
        "state": "stale", "back": None, "summary": summary,
        "next": {
            "label": "学習のプロジェクトへ書き出す",
            "detail": "書き出した後にデータの読み方を変えました。「学習の"
            "プロジェクトへ書き出す」で書き出し直してください。",
            "path": f"/sources/{source}?tab=recipe",
        },
    }
    body = client.get(place).json()
    assert body["stale"] is True and body["stale_summary"] == summary

    # 元の読み方に戻すと済みに戻る
    patched = client.patch(f"/api/sources/{source}", json={"options": before})
    assert patched.status_code == 200, patched.text
    assert progress(client)["state"] == "done"

    # 読み方のバージョンを持たない目印 (前の形) は, 読み方を比べない
    mark(store, dataset, file)
    patched = client.patch(f"/api/sources/{source}", json={"options": changed})
    assert patched.status_code == 200, patched.text
    assert progress(client)["state"] == "done"


def test_load_version() -> None:
    """
    読み方のバージョンが, 設定のキーの順によらず, 読み込みと設定の違いで
    変わることを確認する関数

    Returns
    ----------
    None
    """
    first = {"loader": "csv", "options": {"sep": ";", "encoding": "utf-8"}}
    swapped = {"options": {"encoding": "utf-8", "sep": ";"}, "loader": "csv"}
    assert problems.load_version(first) == problems.load_version(swapped)
    assert problems.load_version(first) != problems.load_version(
        {**first, "loader": "excel"}
    )
    assert problems.load_version(first) != problems.load_version(
        {**first, "options": {"sep": ","}}
    )


def test_compare_exported_source(client: TestClient, tmp_path: Path) -> None:
    """
    同じ問題から 2 回始めて前の方で書き出したときは, 書き出したデータの
    読み方とレシピと比べ, 後から始めた方とは比べないことを確認する関数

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
    store = SourceStore(tmp_path / "home")
    file = path / "problem.yaml"
    starts = [
        client.post("/api/problems/start", json={"path": str(file)})
        for _ in range(2)
    ]
    assert all(start.status_code == 201 for start in starts)
    older, newer = (start.json()["source"] for start in starts)
    assert older["id"] != newer["id"]
    recipe = store.read_recipe(older["id"])
    assert recipe is not None
    steps = [*recipe["steps"], {"op": "one_hot", "columns": ["store", "item"]}]
    exported = client.post(
        f"/api/sources/{older['id']}/export_project",
        json={"recipe": {**recipe, "steps": steps}, "undecided": []},
    )
    assert exported.status_code == 200, exported.text
    assert progress(client)["state"] == "done"

    # 後から始めた方の読み方を変えても, 書き出したデータセットは古くない
    changed = {**newer["options"], "sep": ","}
    assert client.patch(
        f"/api/sources/{newer['id']}", json={"options": changed}
    ).status_code == 200
    assert client.get(
        f"/api/sources/{older['id']}/project"
    ).json()["stale"] is False

    # 書き出した方の読み方を変えると古い. 次にすることは書き出した方を指す
    changed = {**older["options"], "sep": ","}
    assert client.patch(
        f"/api/sources/{older['id']}", json={"options": changed}
    ).status_code == 200
    assert client.get(
        f"/api/sources/{older['id']}/project"
    ).json()["stale"] is True
    body = progress(client)
    assert body["state"] == "stale", body
    assert body["next"]["path"] == f"/sources/{older['id']}?tab=recipe", body

    # 書き出した方の登録を外すと, 済みにせず最も新しく始めた方と比べる
    # (後から始めた方も読み方を変えてあるので古い)
    assert client.delete(f"/api/sources/{older['id']}").status_code == 204
    body = progress(client)
    assert body["state"] == "stale"
    assert body["next"]["path"] == f"/sources/{newer['id']}?tab=recipe"

    # 書き出したデータの ID を持たない前の形の目印も, 最も新しく始めた方と
    # 比べる (レシピのバージョンだけを持つ目印で, 後から始めた方のレシピ
    # は違う)
    problem = ml_quest.load_problem(file)
    store.write_answer(
        key_of(dataset), str(file), ml_quest.dataset_answer_version(problem),
        problems.data_source(problem),
        problems.recipe_version({**recipe, "steps": steps}),
    )
    newest = store.read_recipe(newer["id"])
    assert newest is not None and problems.recipe_version(newest) != (
        problems.recipe_version({**recipe, "steps": steps})
    )
    body = progress(client)
    assert body["state"] == "stale"
    assert body["next"]["path"] == f"/sources/{newer['id']}?tab=recipe"


def test_text_unexpected_error(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数値でない列を調べるときの想定外のエラーで, 進みの応答を落とさないこと
    を確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        前処理を差し替える

    Returns
    ----------
    None
    """
    project = tmp_path / "proj"
    project.mkdir()
    file = save(tmp_path, project, project / "data" / "dataset")
    response = client.post(
        "/api/problems/start", json={"path": str(file / "problem.yaml")}
    )
    assert response.status_code == 201, response.text
    for key in list(api.TEXT_CACHE.items):
        api.TEXT_CACHE.items.pop(key)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("想定外")

    monkeypatch.setattr(api.ml_eda, "prepare", broken)
    body = progress(client)
    assert body["state"] == "none"
    assert body["next"]["label"] == "学習のプロジェクトへ書き出す"


@pytest.mark.parametrize("name", [
    "none", "..", ".", "a/b", "../p", "a\\b", "%00", "x" * 300,
    "0123456789AB", "0123456789a", "0123456789abc",
])
def test_not_found(client: TestClient, tmp_path: Path, name: str) -> None:
    """
    問題が無いか 12 桁の 16 進でない識別子は 404 になることを確かめる関数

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
    save(tmp_path, name="0123456789A")
    response = client.get("/api/progress", params={"problem": name})
    assert response.status_code == 404
    assert "見つかりません" in response.json()["detail"]


def test_not_found_kinds(client: TestClient, tmp_path: Path) -> None:
    """
    保存場所が無い, 空の識別子, 設定が無いか読めない形のディレクトリ, 外を指す
    リンクは 404, 壊れたファイルは 422 になり, 500 にならないことを確かめる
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
    get = client.get
    assert get("/api/progress", params={"problem": NAME}).status_code == 404
    assert get("/api/progress", params={"problem": ""}).status_code == 404
    assert get("/api/progress").status_code == 422

    # 保存場所の外の問題を指すディレクトリのリンクと problem.yaml のリンク
    outside = tmp_path / "outside"
    save(tmp_path, name="aaaaaaaaaaaa")
    root = tmp_path / "pathfinder" / "problems"
    (root / "aaaaaaaaaaaa").rename(outside)
    (root / "bbbbbbbbbbbb").symlink_to(outside, target_is_directory=True)
    (root / "cccccccccccc").mkdir()
    (root / "cccccccccccc" / "problem.yaml").symlink_to(
        outside / "problem.yaml"
    )
    (root / "dddddddddddd").mkdir()
    (root / "eeeeeeeeeeee" / "problem.yaml").mkdir(parents=True)
    (root / "ffffffffffff").mkdir()
    (root / "ffffffffffff" / "problem.yaml").symlink_to(
        root / "ffffffffffff" / "problem.yaml"
    )
    for name in ("b", "c", "d", "e", "f"):
        status = get(
            "/api/progress", params={"problem": name * 12}
        ).status_code
        assert status == 404, name

    # 壊れた YAML と問題でないファイル
    (root / "111111111111").mkdir()
    (root / "111111111111" / "problem.yaml").write_text(
        "a: [", encoding="utf-8"
    )
    (root / "222222222222").mkdir()
    (root / "222222222222" / "problem.yaml").write_text(
        "a: 1\n", encoding="utf-8"
    )
    for name in ("1", "2"):
        status = get(
            "/api/progress", params={"problem": name * 12}
        ).status_code
        assert status == 422, name


def test_unreadable_problem_place(client: TestClient, tmp_path: Path) -> None:
    """
    保存場所の識別子が循環したリンクか, 調べる途中の OSError と
    RuntimeError は 404 にせず固定の文の 422 になることを確かめる関数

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
    save(tmp_path)
    root = tmp_path / "pathfinder" / "problems"
    absent = client.get("/api/progress", params={"problem": "8" * 12})
    assert absent.status_code == 404
    loop = root / "999999999999"
    loop.symlink_to(loop)
    response = client.get("/api/progress", params={"problem": "9" * 12})
    assert response.status_code == 422
    assert "調べられません" in response.json()["detail"]
    assert str(loop) not in response.text

    # 権限の無い場所は is_file の OSError, 循環の古いバージョンは RuntimeError
    for error in (PermissionError("secret"), RuntimeError("secret")):
        def fail(*_: Any, error: Exception = error, **__: Any) -> Any:
            raise error

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Path, "is_file", fail)
            response = client.get("/api/progress", params={"problem": NAME})
        assert response.status_code == 422
        assert "secret" not in response.text


def test_unreadable_places(client: TestClient, tmp_path: Path) -> None:
    """
    FIFO, 循環したリンク, 相対と空のパスで 500 にならず, 読めない場所は
    422 になることを確かめる関数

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

    # 書き出し先が FIFO か, 先の無いリンク
    fifo = project / "fifo"
    os.mkfifo(fifo)
    save(tmp_path, project, fifo)
    assert progress(client)["state"] == "none"
    link = project / "link"
    link.symlink_to(project / "elsewhere")
    save(tmp_path, project, link)
    assert progress(client)["state"] == "none"

    # 循環したリンクは Python のバージョンによらず 422 (文に場所を出さない)
    loop = project / "loop"
    loop.symlink_to(loop)
    save(tmp_path, project, loop)
    response = client.get("/api/progress", params={"problem": NAME})
    assert response.status_code == 422
    assert str(loop) not in response.json()["detail"]

    def circular(*_: Any, **__: Any) -> Any:
        raise RuntimeError(f"Symlink loop from {loop}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(problems, "project_place", circular)
        response = client.get("/api/progress", params={"problem": NAME})
    assert response.status_code == 422
    assert str(loop) not in response.json()["detail"]

    # 相対と空の記録
    save(tmp_path, project, Path("relative/data"))
    assert progress(client)["state"] == "blocked"
    save(tmp_path, Path("relative"), Path("/abs/data"))
    assert progress(client)["state"] == "blocked"
    problem = ml_quest.load_problem(place(tmp_path) / "problem.yaml")
    problem["project"] = {"path": "", "dataset": ""}
    ml_quest.save_problem(problem, place(tmp_path))
    assert progress(client)["state"] == "blocked"


@pytest.mark.skipif(os.geteuid() == 0, reason="root は権限で止まらない")
def test_permission(client: TestClient, tmp_path: Path) -> None:
    """
    権限の無い場所の下の書き出し先と, 読めない problem.yaml が 422 に
    なることを確かめる関数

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
    closed = project / "closed"
    closed.mkdir()
    path = save(tmp_path, project, closed / "data") / "problem.yaml"
    get = client.get
    closed.chmod(0)
    try:
        status = get("/api/progress", params={"problem": NAME}).status_code
    finally:
        closed.chmod(0o700)
    assert status == 422
    path.chmod(0)
    try:
        status = get("/api/progress", params={"problem": NAME}).status_code
    finally:
        path.chmod(0o600)
    assert status == 422


def test_answer_of_other_problem(client: TestClient, tmp_path: Path) -> None:
    """
    別の問題の目印は書き出していない none になり, 壊れた目印のファイルを読む
    だけでは退避しないことを確かめる関数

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
    dataset = project / "data"
    save(tmp_path, project, dataset)
    written(dataset)
    store = SourceStore(tmp_path / "home")

    # バージョンが違っても, 別の問題の目印とは比べない (この問題では書き
    # 出していないので none)
    store.write_answer(
        key_of(dataset), str(tmp_path / "other"), "0" * 64, None
    )
    body = progress(client)
    assert body["state"] == "none"
    assert "この段階で書き出した記録がありません" in body["summary"]

    # 壊れたファイルは空として扱い, 退避しない
    store.answers_path.write_text("[", encoding="utf-8")
    body = progress(client)
    assert body["state"] == "none"
    assert "この段階で書き出した記録がありません" in body["summary"]
    assert store.answers_path.read_text(encoding="utf-8") == "["
    assert not store.answers_path.with_suffix(".bak").exists()


def test_shape_errors_are_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    形のエラー (KeyError など) とバージョンの計算の失敗を握らず 500
    にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(
        app, headers={"x-fathom-token": TOKEN}, raise_server_exceptions=False
    )
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "data"
    path = save(tmp_path, project, dataset)
    written(dataset)
    # バージョンを求めるのは, この段階で書き出した目印があるときだけ
    SourceStore(tmp_path / "home").write_answer(
        key_of(dataset), str(path / "problem.yaml"), "0" * 64, None
    )

    def broken(_: dict[str, Any]) -> Any:
        raise KeyError("x")

    monkeypatch.setattr(problems.ml_quest, "stage_needs", broken)
    assert client.get(
        "/api/progress", params={"problem": NAME}
    ).status_code == 500
    monkeypatch.undo()
    monkeypatch.setattr(problems.ml_quest, "dataset_answer_version", broken)
    assert client.get(
        "/api/progress", params={"problem": NAME}
    ).status_code == 500


def test_numeric_column() -> None:
    """
    数値でない列の判定が, category 型を中の値の型で決めることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert api.numeric_column(pd.Series([1, 2], dtype="category"))
    assert not api.numeric_column(pd.Series(["a", "b"], dtype="category"))
    assert api.numeric_column(pd.Series([1.0, 2.0]))
    assert not api.numeric_column(pd.Series(["a", "b"]))


def test_loop_link_is_422_in_place_apis(
    client: TestClient, tmp_path: Path
) -> None:
    """
    書き出し先が循環したリンクのとき, 進捗以外の書き出し先の様子の API
    (データの書き出し先, グループ分けの問題) も 500 にならず 422 になり,
    文に場所を出さないことを確かめる関数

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
    loop = project / "loop"
    loop.symlink_to(loop)
    file = save(tmp_path, project, loop) / "problem.yaml"
    source = started(SourceStore(tmp_path / "home"), file)
    response = client.get(f"/api/sources/{source}/project")
    assert response.status_code == 422
    assert str(loop) not in response.json()["detail"]
    response = client.get("/api/progress", params={"problem": NAME})
    assert response.status_code == 422


def test_parts(client: TestClient, tmp_path: Path) -> None:
    """
    段に分けた問題で, 選んだ段から始め, 進みを段ごとに返すことを確かめる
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
    # データを入れた 1 段目と, データの無い 2 段目
    path = save(tmp_path)
    file = path / "problem.yaml"
    chained = ml_quest.add_part(ml_quest.load_problem(file), "判定")
    project = tmp_path / "proj"
    project.mkdir()
    chained["ml"]["parts"][0]["project"] = {
        "path": str(project), "dataset": str(project / "data" / "dataset")
    }
    ml_quest.save_problem(chained, path)
    first = "1 段目"
    header = {"x-ml-part": quote(first)}

    # 段を選ばなければ止めずに段を選ぶよう知らせる
    response = client.get("/api/progress", params={"problem": NAME})
    assert response.status_code == 422 and "段" in response.json()["detail"]

    # 進みは段ごと (1 段目は学習のプロジェクトを書き出し済み). 無い段は 422
    body = client.get("/api/progress", params={
        "problem": NAME, "part": first
    }).json()
    assert body["state"] == "none"
    body = client.get("/api/progress", params={
        "problem": NAME, "part": "判定"
    }).json()
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert client.get("/api/progress", params={
        "problem": NAME, "part": "無い段"
    }).status_code == 422

    # 選んだ段から始めたデータは段を記録し, 他の段の進みには数えない
    started = client.post("/api/problems/start", json={"path": str(file)},
                          headers=header)
    assert started.status_code == 201, started.text
    source = started.json()["source"]
    assert source["problem_part"] == first
    assert client.post("/api/problems/start", json={
        "path": str(file)
    }).status_code == 422
    linked = client.get(f"/api/sources/{source['id']}/project")
    assert linked.status_code == 200, linked.text


def test_set_part(client: TestClient, tmp_path: Path) -> None:
    """
    段を選ぶ前に始めたデータに段を記録し, 記録済みのデータと段の無い
    問題では断ることを確かめる関数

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
    # 段が 1 つの問題から始めたデータは段を記録できない
    path = save(tmp_path)
    file = path / "problem.yaml"
    store = SourceStore(tmp_path / "home")
    single = started(store, file)
    response = client.post(f"/api/sources/{single}/part",
                           json={"part": "判定"})
    assert response.status_code == 422
    assert "段に分けた問題ではありません" in response.json()["detail"]

    # 段に分けた後は, 記録の無いデータに選んだ段を記録する
    chained = ml_quest.add_part(ml_quest.load_problem(file), "判定")
    ml_quest.save_problem(chained, path)
    response = client.post(f"/api/sources/{single}/part",
                           json={"part": "無い段"})
    assert response.status_code == 422
    response = client.post(f"/api/sources/{single}/part",
                           json={"part": "判定"})
    assert response.status_code == 200, response.text
    assert response.json()["problem_part"] == "判定"
    assert store.read()[0]["problem_part"] == "判定"
    # 一覧には, 始めた問題の設定での段の順を添える (画面が「2 段目「判定」」
    # と出すため). 問題の段が変われば読み直し, 段が無くなれば None
    listed = client.get("/api/sources").json()
    assert listed[0]["problem_part_index"] == 1
    renamed = ml_quest.load_problem(file)
    renamed["ml"]["parts"][1]["id"] = "別の段"
    ml_quest.save_problem(renamed, path)
    os.utime(file, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert client.get("/api/sources").json()[0]["problem_part_index"] is None
    ml_quest.save_problem(chained, path)
    os.utime(file, ns=(time.time_ns(), time.time_ns() + 2 * 10**9))
    assert client.get("/api/sources").json()[0]["problem_part_index"] == 1

    # 記録済みの段は替えない
    response = client.post(f"/api/sources/{single}/part",
                           json={"part": "1 段目"})
    assert response.status_code == 409
    item, filled = store.fill(single, "problem_part", "1 段目")
    assert not filled and item is not None
    assert item["problem_part"] == "判定"
    assert store.fill("missing", "problem_part", "判定") == (None, False)

    # 問題から始めていないデータと, 無いデータ
    plain = store.add(tmp_path, "見本", "csv", "table", {})
    views = {item["id"]: item for item in client.get("/api/sources").json()}
    assert views[plain["id"]]["problem_part_index"] is None
    response = client.post(f"/api/sources/{plain['id']}/part",
                           json={"part": "判定"})
    assert response.status_code == 404
    response = client.post("/api/sources/missing/part",
                           json={"part": "判定"})
    assert response.status_code == 404


def test_next_decisive_columns(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習に使う列に目的変数を決める列が残る間は, 次にすることを, 書き出しの
    案内でなく, その列を削除する案内にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        目的変数を決める列が残る様子にするための差し替え

    Returns
    ----------
    None
    """
    project = tmp_path / "proj"
    project.mkdir()
    dataset = project / "data" / "dataset"
    path = save(tmp_path, project, dataset)
    response = client.post(
        "/api/problems/start", json={"path": str(path / "problem.yaml")}
    )
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]

    # 数値でない列より先に, 目的変数を決める列を削除する案内 (書き出しで
    # 断る順と同じ)
    found = {"names": ["store"], "missing": [], "decisive": ["rain"]}
    monkeypatch.setattr(problems, "feature_issues", lambda *args: found)
    assert progress(client)["next"] == {
        "label": "目的変数を決める列を削除する",
        "detail": "rain の値で目的変数が決まるので、この列を削除します。",
        "path": f"/sources/{source}?tab=recipe",
    }
    found["decisive"] = ["rain", "rain_flag"]
    assert progress(client)["next"]["detail"] == (
        "rain などの列の値で目的変数が決まるので、これらの列を削除します。"
    )

    # 目的変数を決める列が無くなれば, 数値でない列の案内に戻る
    found["decisive"] = []
    assert progress(client)["next"]["label"] == "学習できる形にする手順を作る"
