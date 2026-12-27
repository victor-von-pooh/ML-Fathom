"""
正解が数値の配列の問題 (役割が予測で, 正解の種類が数値の配列. 熱の計算の
近似など) を, 問題から始めて確かめ, 学習のプロジェクトへ書き出した正解の
配列を問題のカードに出すことのテスト
"""
from pathlib import Path
from typing import Any

import ml_quest
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem

from ml_fathom.app import create_app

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


def write_fields(path: Path, with_target: bool = True) -> Path:
    """
    初めの場と後の場 (32 件, 1 チャンネル 8×8) を .npz に書く関数

    Parameters
    ----------
    path: Path
        書く場所
    with_target: bool = True
        正解の配列 y も書くか

    Returns
    ----------
    path: Path
        書いたファイル (x が入力, y が正解)
    """
    generator = np.random.default_rng(0)
    x = generator.normal(300, 20, size=(32, 1, 8, 8)).astype("float32")
    arrays = {"x": x, "y": (x * 0.5 + 150).astype("float32")}
    if not with_target:
        del arrays["y"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)

    return path


def array_problem(root: Path, with_target: bool = True) -> dict[str, Any]:
    """
    数値の配列から数値の配列を出す問題の設定を作り, 場のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    with_target: bool = True
        データに正解の配列を持たせるか

    Returns
    ----------
    problem: dict[str, Any]
        データを入れた問題の設定 (正解の種類と出力の形は数値の配列,
        一から学習)
    """
    source = write_fields(root / "fields.npz", with_target)
    problem = example_problem("解約の引き止め")
    for key in ("target.kind", "output"):
        problem = ml_quest.answer(problem, f"{PART}.{key}", "array")
    problem = ml_quest.attach_data(
        problem, str(source), copy_to=str(root / "copies")
    )
    for key, value in [("method", "scratch"), ("target.source", "files"),
                       ("evaluation.metric", "rmse")]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)

    return problem


def start(client: TestClient, tmp_path: Path) -> dict[str, Any]:
    """
    数値の配列の問題を保存して, 問題から始める関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    started: dict[str, Any]
        始めた結果
    """
    path = tmp_path / "problem"
    ml_quest.save_problem(array_problem(tmp_path / "data"), path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    started: dict[str, Any] = response.json()

    return started


def test_start_array_problem(client: TestClient, tmp_path: Path) -> None:
    """
    正解が数値の配列の問題を始めると, ML-Quest のレシピの下書き (入力を
    チャンネルごとに標準化し, 正解の配列をそろえる) をそのまま保存し,
    正解の配列を指す列が目的の列になり, 問題のカードに出ることを確かめる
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
    started = start(client, tmp_path)
    source = started["source"]
    assert source["kind"] == "array"
    assert source["target"] == "target"

    # 保存したレシピは ML-Quest の下書きのまま
    draft = ml_quest.recipe_from(
        ml_quest.load_problem(tmp_path / "problem")
    )["recipe"]
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "regression"
    assert recipe["target"] == "target"
    assert recipe["item_steps"] == draft["item_steps"] == [
        {"op": "standardize_array"}
    ]
    assert recipe["target_steps"] == draft["target_steps"] == [
        {"op": "align_array"}
    ]
    assert any("グループごと" in note for note in started["notes"])

    # 分析の結果に配列の読み方と気付きが出る
    profile = client.get(f"/api/sources/{source['id']}/profile").json()
    assert profile["items"]["input"]["shape"] == [1, 8, 8]
    assert profile["items"]["target"]["shape"] == [1, 8, 8]
    assert profile["items"]["recommended"]["target"] == "target"

    # 始めた直後は食い違いも反映する差も無く, カードに正解の配列の列が出る
    url = f"/api/sources/{source['id']}/problem"
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert checked["conflicts"] == [] and checked["differs"] is False
    assert checked["target_array"] == {"column": "target", "exported": None}
    assert "target_audio" not in checked


def test_array_problem_without_target_array_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    """
    正解の配列の無いデータで保存した問題は, 理由を添えて 422 で断ることを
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
    path = tmp_path / "problem"
    ml_quest.save_problem(
        array_problem(tmp_path / "data", with_target=False), path
    )
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422, response.text
    assert "正解の配列がありません" in response.json()["detail"]


def test_array_card_exported(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のプロジェクトへ書き出した後は, 問題のカードの正解の配列に書き出した
    もの (正解の形と入力の標準化の値) が出ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        学習のプロジェクトの記録を差し替える

    Returns
    ----------
    None
    """
    from ml_fathom import problems

    started = start(client, tmp_path)
    source_id = started["source"]["id"]
    recipe = client.get(f"/api/sources/{source_id}/recipe").json()
    response = client.post(
        f"/api/sources/{source_id}/export",
        json={"recipe": recipe, "name": "fields"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["hints"]["target_array"]["shape"] == [1, 8, 8]
    monkeypatch.setattr(
        problems, "project_record",
        lambda problem: {"path": str(tmp_path), "dataset": result["path"]},
    )
    monkeypatch.setattr(
        problems, "project_place", lambda record: {"state": "dataset"}
    )
    url = f"/api/sources/{source_id}/problem/check"
    card = client.post(url, json={"recipe": recipe}).json()["target_array"]
    assert card["column"] == "target"
    assert card["exported"]["shape"] == [1, 8, 8]
    assert card["exported"]["channels"] == 1
    assert 250 < card["exported"]["input_scale"]["center"][0] < 350


def test_exported_dataset_matches_the_problem_handoff(
    client: TestClient, tmp_path: Path
) -> None:
    """
    問題から始めて書き出したデータセットが, ML-Quest の受け渡し (data.content_kind
    が array, 例のモデル, training.target_kind) と ML-EDA の dataset.yaml の
    arrays と合うことを確かめる関数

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
    import ml_eda
    import yaml

    started = start(client, tmp_path)
    source_id = started["source"]["id"]
    recipe = client.get(f"/api/sources/{source_id}/recipe").json()
    response = client.post(
        f"/api/sources/{source_id}/export",
        json={"recipe": recipe, "name": "fields"},
    )
    assert response.status_code == 200, response.text
    dataset = Path(response.json()["path"])

    # 問題の受け渡しは, データの種類が配列で, 正解も配列
    problem = ml_quest.load_problem(tmp_path / "problem")
    stages = ml_quest.handoff(problem)
    assert stages["data"]["content_kind"] == "array"
    assert stages["data"]["target"] == recipe["target"] == "target"
    assert stages["training"]["target_kind"] == "array"

    # 書き出した dataset.yaml の arrays は, 入力と正解の形を持つ
    info = yaml.safe_load((dataset / "dataset.yaml").read_text("utf-8"))
    assert info["kind"] == "array"
    assert info["target"] == stages["data"]["target"]
    assert info["arrays"]["input"]["shape"] == [1, 8, 8]
    assert info["arrays"]["target"]["shape"] == [1, 8, 8]

    # 書き出した後にモデルの入力から決め直した例は, 受け渡しの例と同じ
    model = ml_eda.model_inputs(dataset)
    assert model["target_kind"] == "array"
    assert model["target_shape"] == [1, 8, 8]
    assert stages["model"]["example"] == "field_to_field_2d"
    assert ml_quest.array_model_example(model) == {
        "example": stages["model"]["example"],
        "input_shape": [1, 8, 8],
        "target_shape": [1, 8, 8],
    }
