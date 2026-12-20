from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from PIL import Image
from samples import FORECAST_SAMPLE

from ml_fathom import problems
from ml_fathom.app import create_app
from ml_fathom.store import SourceStore

# テストで使うトークン
TOKEN = "test-token"

# 役割の場所
PART = ml_quest.PART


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


def generate_problem(kind: str) -> dict[str, Any]:
    """
    見本の課題から, 生成の役割の問題の設定を作る関数

    Parameters
    ----------
    kind: str
        作るものの正解の種類 (image か table)

    Returns
    ----------
    problem: dict[str, Any]
        生成で正解の種類と出力の形が kind, 指標が loss の問題の設定 (データ
        は入れていない)
    """
    # 1 から 4 と 9, 10 は見本のまま, 役割は作り直し
    problem = example_problem(FORECAST_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    for key, value in [("role", "generate"), ("unit", "row"),
                       ("output", kind), ("target.source", "self"),
                       ("target.kind", kind), ("method", "scratch"),
                       ("what", "似た見本"), ("item", "1 件"),
                       ("baseline", "手で作る"),
                       ("evaluation.metric", "loss"),
                       ("evaluation.link", "見本で確かめる")]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)

    return problem


def holdout(problem: dict[str, Any]) -> dict[str, Any]:
    """
    効果の確認の方法を, 学習に使わないまとまりで確かめる方法に答え直す
    関数 (時刻の無いデータは過去の期間でバックテストできないため)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    problem: dict[str, Any]
        確認の方法とまとまりを答えた問題の設定
    """
    problem = ml_quest.answer(problem, "verification.method", "holdout")
    problem = ml_quest.answer(problem, "verification.holdout",
                              "別の日に撮った写真の集まり")

    return problem


def write_table(root: Path) -> Path:
    """
    ID の列と欠損のある, 数と種類の列の表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    # 決まった乱数. ID の列は作らない列, 年齢の一部は欠損
    rng = np.random.default_rng(0)
    rows = 60
    frame = pd.DataFrame({
        "id": [f"u{index}" for index in range(rows)],
        "age": rng.normal(40, 10, rows).round(1),
        "visits": rng.integers(0, 10, rows),
        "city": rng.choice(["a", "b", "c"], rows),
    })
    frame.loc[:5, "age"] = np.nan
    root.mkdir(parents=True, exist_ok=True)
    path = root / "customers.csv"
    frame.to_csv(path, index=False)

    return path


def write_images(root: Path) -> Path:
    """
    クラスの無い, 大きさの混ざった画像のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <番号>.png のディレクトリ
    """
    # 黒地に白の丸. 1 枚だけ大きさが違う
    path = root / "images"
    path.mkdir(parents=True)
    for index in range(12):
        size = 10 if index == 0 else 8
        image = Image.new("L", (size, size), "black")
        image.putpixel((index % 4 + 2, 3), 255)
        image.save(path / f"{index}.png")

    return path


def saved_problem(
    tmp_path: Path, kind: str, source: Path, place: Optional[Path] = None
) -> tuple[Path, Path]:
    """
    データを入れた生成の問題の設定から ML-Quest でプロジェクトを作り,
    記録とともに保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        作るものの正解の種類
    source: Path
        入れるデータ
    place: Optional[Path] = None
        problem.yaml を置くディレクトリ (省略で一時ディレクトリの problem)

    Returns
    ----------
    paths: tuple[Path, Path]
        problem.yaml を持つディレクトリと, プロジェクトのディレクトリ
    """
    # 骨組みの書き出しと, その記録 (project.dataset は config の
    # data.dataset)
    problem = ml_quest.attach_data(generate_problem(kind), str(source))
    # 時刻の無い画像は, 過去の期間でなく学習に使わないまとまりで確かめる
    if kind == "image":
        problem = holdout(problem)
    project = tmp_path / "project"
    ml_quest.make_project(problem, project)
    problem = ml_quest.record_project(problem, project)
    path = place or tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    paths = (path, project)

    return paths


def config_dataset(project: Path) -> Path:
    """
    骨組みの config の, 学習のスクリプトがデータセットを読む場所を返す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    place: Path
        config の data.dataset (プロジェクトからの場所)
    """
    # 既定の config
    config = yaml.safe_load(
        (project / "configs" / "default" / "train.yaml").read_text("utf-8")
    )
    place = project / config["data"]["dataset"]

    return place


def test_generate_table(client: TestClient, tmp_path: Path) -> None:
    """
    作るものが表の問題の設定から, 目的の列の無いレシピで始めて反映,
    表の生成の骨組みが読む形でプロジェクトに書き出すことを確かめる関数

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
    # 始められるものとして並び, 目的の列の無い task: none のレシピで始まる
    # (進みを読むため, ML-Pathfinder の保存場所に置く)
    problem_id = "0123456789ab"
    path, project = saved_problem(
        tmp_path, "table", write_table(tmp_path / "raw"),
        tmp_path / "pathfinder" / "problems" / problem_id
    )
    started = client.post("/api/problems/start", json={"path": str(path)})
    assert started.status_code == 201
    body = started.json()
    assert body["form"] is None and body["source"]["target"] is None
    assert body["source"]["kind"] == "table"
    assert body["source"]["problem_notes"] == body["notes"]
    assert any("「列の削除」" in note for note in body["notes"])
    url = f"/api/sources/{body['source']['id']}"
    recipe = client.get(f"{url}/recipe").json()
    assert recipe["task"] == "none" and recipe.get("target") is None

    # 始めたままのレシピは, 画面が目的の列を null で送っても反映する差にしない
    assert client.post(f"{url}/problem/check", json={
        "recipe": {**recipe, "target": None}
    }).json()["differs"] is False

    # ID の列を落とし欠損を埋めたレシピは, 選ぶ問いもエラーも無い
    recipe["steps"] = [
        {"op": "drop_columns", "columns": ["id"]},
        {"op": "impute", "columns": ["age"], "strategy": "median"},
    ]
    checked = client.post(f"{url}/problem/check", json={"recipe": recipe})
    assert checked.status_code == 200
    result = checked.json()
    assert result["choices"] == [] and result["conflicts"] == []

    # 目的の列を書いたレシピはエラーの食い違いで, 反映しない
    wrong = {**recipe, "target": "city", "task": "classification"}
    conflicts = client.post(
        f"{url}/problem/check", json={"recipe": wrong}
    ).json()["conflicts"]
    assert [item["level"] for item in conflicts] == ["error"]
    assert client.post(f"{url}/problem/write", json={
        "recipe": wrong, "version": result["version"]
    }).status_code == 409

    # 反映するとレシピを問題の設定の data.recipe に持ち, 受け渡せる
    written = client.post(f"{url}/problem/write", json={
        "recipe": recipe, "version": result["version"]
    })
    assert written.status_code == 200
    problem = ml_quest.load_problem(path / "problem.yaml")
    saved = ml_quest.get_value(problem, "data.recipe")
    assert saved["steps"] == recipe["steps"] and saved["task"] == "none"
    assert ml_quest.handoff(problem)["data"]["target"] is None
    assert problem["project"]["path"] == str(project)

    # 文字の列 (city) は骨組みが種類の列として扱うので, 数値でない列の
    # 判定の外 (前と後の様子の text_columns と進みの案内は出ない)
    preview = client.post(f"{url}/preview", json={
        "recipe": recipe, "upto": len(recipe["steps"])
    })
    assert preview.status_code == 200, preview.text
    assert "city" in preview.json()["features"]
    assert preview.json()["text_columns"] == []
    step = client.get(
        "/api/progress", params={"problem": problem_id}
    ).json()["next"]
    assert step["label"] == "学習のプロジェクトへ書き出す"

    # 骨組みの config の場所に, 目的の列と欠損の無い表のデータセット
    # (検証用の分割付き) を, 文字の列を残したまま書き出す
    exported = client.post(f"{url}/export_project", json={"recipe": recipe})
    assert exported.status_code == 200, exported.text
    place = Path(exported.json()["path"])
    assert place == config_dataset(project)
    dataset = ml_eda.load_dataset(place)
    assert dataset.info["kind"] == "table" and dataset.info["task"] == "none"
    assert dataset.target is None and "valid" in dataset.frames
    assert set(dataset.features) == {"age", "visits", "city"}
    for frame in dataset.frames.values():
        assert not frame[list(dataset.features)].isna().any().any()

    # 書き出し先に問題の場所と目印が残り, この段階のレシピの反映では
    # 目印のバージョンは替わらない
    store = SourceStore(tmp_path / "home")
    file = path / "problem.yaml"
    loaded = ml_quest.load_problem(file)
    first = ml_quest.dataset_answer_version(loaded)
    assert store.get_answer(
        str(place.parent.resolve() / place.name)
    ) == {
        "problem": str(file), "dataset_answer_version": first,
        "data_source": ml_quest.active_value(loaded, "data.source"),
        "recipe_version": problems.recipe_version(
            store.read_recipe(body["source"]["id"])
        ),
        "dataset_stamp": None,
        "load_version": problems.load_version(store.get(body["source"]["id"]) or {}),
        "source_id": body["source"]["id"],
    }
    changed = {**recipe, "steps": recipe["steps"][:1]}
    checked = client.post(f"{url}/problem/check", json={"recipe": changed})
    assert client.post(f"{url}/problem/write", json={
        "recipe": changed, "version": checked.json()["version"]
    }).status_code == 200
    second = ml_quest.dataset_answer_version(ml_quest.load_problem(file))
    assert second == first
    assert store.get_answer(
        str(place.parent.resolve() / place.name)
    )["dataset_answer_version"] == first


def test_generate_image(client: TestClient, tmp_path: Path) -> None:
    """
    作るものが画像の問題の設定から, 目的の列の無いレシピと中身の手順で
    始めて反映, 画像の生成の骨組みが読む形でプロジェクトに書き出す
    ことを確かめる関数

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
    # 画像のディレクトリを登録し, ファイルの組の書き出しの画面には移らない
    path, project = saved_problem(
        tmp_path, "image", write_images(tmp_path / "raw")
    )
    started = client.post("/api/problems/start", json={"path": str(path)})
    assert started.status_code == 201
    body = started.json()
    assert body["form"] is None and body["source"]["kind"] == "image"
    assert any("「画像のリサイズ」" in note for note in body["notes"])
    assert client.get(
        "/api/problems/pairs", params={"path": str(path)}
    ).status_code == 422

    # 大きさをそろえる中身の手順を足して反映する
    url = f"/api/sources/{body['source']['id']}"
    recipe = client.get(f"{url}/recipe").json()
    assert recipe["task"] == "none" and recipe.get("target") is None
    recipe["item_steps"] = [{"op": "resize", "width": 8, "height": 8}]
    result = client.post(
        f"{url}/problem/check", json={"recipe": recipe}
    ).json()
    assert result["choices"] == [] and result["conflicts"] == []
    assert client.post(f"{url}/problem/write", json={
        "recipe": recipe, "version": result["version"]
    }).status_code == 200
    problem = ml_quest.load_problem(path / "problem.yaml")
    assert ml_quest.get_value(problem, "data.recipe")["item_steps"] == (
        recipe["item_steps"]
    )

    # 骨組みの config の場所に, 目的の列の無い画像のデータセット
    exported = client.post(f"{url}/export_project", json={"recipe": recipe})
    assert exported.status_code == 200
    place = Path(exported.json()["path"])
    assert place == config_dataset(project)
    info = yaml.safe_load((place / "dataset.yaml").read_text("utf-8"))
    assert info["kind"] == "image" and info["task"] == "none"
    assert info.get("target") is None and "valid" in info["splits"]
    assert info["splits"]["train"]["shape"][1:] == [1, 8, 8]


def test_generate_wrong_data(client: TestClient, tmp_path: Path) -> None:
    """
    作るものの種類に合わないデータを入れた問題の設定は, 登録せずに理由を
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
    # 作るものが表なのに画像のディレクトリ
    problem = ml_quest.attach_data(
        generate_problem("table"), str(write_images(tmp_path))
    )
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "表のデータではありません" in detail
    assert "image_folder" not in detail and "読み込み" not in detail
    assert client.get("/api/sources").json() == []

    # 作るものが画像なのに, ディレクトリでない表のファイル
    table = write_table(tmp_path / "raw")
    problem = ml_quest.attach_data(generate_problem("image"), str(table))
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    assert "画像のデータではありません" in response.json()["detail"]
    assert client.get("/api/sources").json() == []


def test_generate_timeseries_table(
    client: TestClient, tmp_path: Path
) -> None:
    """
    日時の列を持ち時系列として読まれる表も, 作るものが表の問題の設定で
    始められることを確かめる関数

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
    # 日ごとの行 (ML-EDA は日時の列を見つけて timeseries にする)
    rows = 40
    data = tmp_path / "daily.csv"
    pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=rows).strftime(
            "%Y-%m-%d"
        ),
        "sales": np.arange(rows) % 7 + 10,
        "store": ["east", "west"] * (rows // 2),
    }).to_csv(data, index=False)
    path, _ = saved_problem(tmp_path, "table", data)
    started = client.post("/api/problems/start", json={"path": str(path)})
    assert started.status_code == 201
    source = started.json()["source"]
    assert source["kind"] == "timeseries" and source["target"] is None

    # 目的の列の無いレシピのまま, 食い違いなく確かめられる
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "none"
    checked = client.post(
        f"/api/sources/{source['id']}/problem/check", json={"recipe": recipe}
    ).json()
    assert checked["conflicts"] == [] and checked["choices"] == []


def test_other_roles(client: TestClient, tmp_path: Path) -> None:
    """
    方策など他の役割は, 使えない役割が分かる理由で断ることを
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
    # 効果の見積もりの方策
    policy = ml_quest.answer(
        example_problem(FORECAST_SAMPLE), f"{PART}.role", "effect"
    )
    policy = ml_quest.answer(policy, f"{PART}.autonomous", True)
    ml_quest.save_problem(policy, tmp_path / "policy")
    response = client.post(
        "/api/problems/start", json={"path": str(tmp_path / "policy")}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "「効果を見積もる」(effect)" in detail and "方策" in detail
    assert "使えません" in detail and "データを登録" in detail

    # 選べなくなった作り方 (既製のモデルをそのまま) の答えが残った古い
    # ランキングの問題は, ML-Quest の確認の文で作り方を選び直すよう伝える
    # (ML-Quest の answer は断るので答えを直接書く)
    rank = ml_quest.answer(
        example_problem(FORECAST_SAMPLE), f"{PART}.role", "rank"
    )
    rank["ml"]["parts"][0]["method"] = "pretrained"
    ml_quest.save_problem(rank, tmp_path / "rank")
    response = client.post(
        "/api/problems/start", json={"path": str(tmp_path / "rank")}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "問題を渡せません" in detail
    assert "作り方の「既製のモデルをそのまま」は選べなくなりました" in detail
    assert "学習しない" not in detail

    # 生成でも正解の種類が文なら断る
    text = ml_quest.answer(generate_problem("table"), f"{PART}.output", "text")
    text = ml_quest.answer(text, f"{PART}.target.kind", "text")
    ml_quest.save_problem(text, tmp_path / "text")
    response = client.post(
        "/api/problems/start", json={"path": str(tmp_path / "text")}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "「生成する」(generate)" in detail and "「文」(text)" in detail
    assert "まだ扱えません" in detail


def test_start_refusal_without_role_name(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    役割の名前の表にキーが無くても, 断る文をキーのまま作って 422 を返すかの
    テスト

    Parameters
    ----------
    client: TestClient
        API の client
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Quest の役割の名前の表を差し替える道具

    Returns
    ----------
    None
    """
    names = {k: v for k, v in ml_quest.ROLE_NAMES.items() if k != "effect"}
    monkeypatch.setattr(ml_quest, "ROLE_NAMES", names)
    text = ml_quest.answer(generate_problem("table"), f"{PART}.output", "text")
    text = ml_quest.answer(text, f"{PART}.target.kind", "text")
    ml_quest.save_problem(text, tmp_path / "text")
    response = client.post(
        "/api/problems/start", json={"path": str(tmp_path / "text")}
    )
    assert response.status_code == 422
    assert "「effect」の場合" in response.json()["detail"]
