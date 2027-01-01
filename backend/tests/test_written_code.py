"""
画像や音声に表の列を足したレシピを問題の設定に反映したときに, 前に書き出し
た学習のコードが古いことを伝えることのテスト
"""
from pathlib import Path
from typing import Any
from urllib.parse import quote

import ml_quest
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import PART, example_problem, find_example
from test_problem_formula import WAREHOUSE, save_formula, write_stores
from voice_sample import write_voices

from ml_fathom.app import create_app
from ml_fathom.written_code import code_materials, code_refusal

# テストで使うトークン
TOKEN = "test-token"

# 学習済みの重みを元に, 音声を種類に分ける見本
VOICE_SAMPLE = find_example("partial", "predict", None, {
    f"{PART}.target.kind": "column", "data.loader": "audio_folder",
})

# 0.1 秒の音声を書き出せる 1 件ごとの前処理
ITEM_STEPS = [{"op": "mix_channels", "channels": 1},
              {"op": "fix_length", "seconds": 0.1}]

# 声の高さの列を足すと入る手順と入力データ
PITCH_STEPS = [
    {"op": "cast", "columns": ["声の高さ"], "to": "float"},
    {"op": "standardize", "columns": ["声の高さ"]},
]
PITCH = {"name": "pitch", "kind": "table", "columns": ["声の高さ"]}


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


@pytest.fixture
def path(tmp_path: Path) -> Path:
    """
    音声の問題を作り, 学習のコードを書き出しておく関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    path: Path
        problem.yaml を持つディレクトリ (コードは隣の project)
    """
    problem = ml_quest.attach_data(
        example_problem(VOICE_SAMPLE), write_voices(tmp_path / "voices")
    )
    problem = ml_quest.answer(problem, f"{PART}.target.column", "話し方")
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    write_code(path)
    ml_quest.save_problem(
        ml_quest.record_project(problem, tmp_path / "project"), path
    )

    return path


def write_code(path: Path) -> str:
    """
    問題の設定の段階と同じ形で, 学習のコードを書き出す関数

    Parameters
    ----------
    path: Path
        problem.yaml を持つディレクトリ

    Returns
    ----------
    code: str
        書き出した train.py
    """
    project = path.parent / "project"
    ml_quest.make_project(
        ml_quest.load_problem(path), project, origin=path, overwrite=True
    )
    code = (project / "train.py").read_text(encoding="utf-8")

    return code


def start(client: TestClient, path: Path) -> tuple[str, dict[str, Any]]:
    """
    問題から始めて, データの URL と, 書き出せるレシピを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        problem.yaml を持つディレクトリ

    Returns
    ----------
    started: tuple[str, dict[str, Any]]
        データの URL と, 列を足す前のレシピ
    """
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    url = f"/api/sources/{response.json()['source']['id']}"
    recipe = client.get(f"{url}/recipe").json()

    return url, {**recipe, "item_steps": ITEM_STEPS}


def with_pitch(recipe: dict[str, Any]) -> dict[str, Any]:
    """
    声の高さの列を入力データに足したレシピを返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    added: dict[str, Any]
        画面で列を足したときと同じ形のレシピ
    """
    added = {**recipe, "steps": [*recipe["steps"], *PITCH_STEPS],
             "materials": [PITCH]}

    return added


def reflect(client: TestClient, url: str, recipe: dict[str, Any]) -> None:
    """
    レシピを問題の設定に反映する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    url: str
        データの URL
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    None
    """
    checked = client.post(f"{url}/problem/check", json={"recipe": recipe})
    assert checked.status_code == 200, checked.text
    assert checked.json()["conflicts"] == []
    written = client.post(f"{url}/problem/write", json={
        "recipe": recipe, "version": checked.json()["version"]
    })
    assert written.status_code == 200, written.text


def test_code_follows_materials(client: TestClient, path: Path) -> None:
    """
    列を足して反映すると学習のコードが古いと分かり, 書き出し直すと新しくな
    り, 入力データを外して反映すると, また古いと分かることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    url, recipe = start(client, path)
    code = client.get(f"{url}/project").json()["code"]
    assert code == {"written": False, "reflected": False}

    # 反映しても, 書き出してあるコードは変わらない
    reflect(client, url, with_pitch(recipe))
    code = client.get(f"{url}/project").json()["code"]
    assert code == {"written": False, "reflected": True}

    # 書き出し直したコードは, 足した入力データを読む
    old = (path.parent / "project" / "train.py").read_text(encoding="utf-8")
    new = write_code(path)
    assert "INPUT_PLACES" not in old and "INPUT_PLACES" in new
    code = client.get(f"{url}/project").json()["code"]
    assert code == {"written": True, "reflected": True}

    # 入力データを外したときも, 合わなくなる
    reflect(client, url, recipe)
    code = client.get(f"{url}/project").json()["code"]
    assert code == {"written": True, "reflected": False}


def test_code_same_for_other_columns(path: Path) -> None:
    """
    入力データがあれば, 列や名前や種類が違っても同じ学習のコードになることを
    確かめる関数

    画面は入力データの有る無しだけで, 書き出し直すかを伝える. 中身で変わるなら,
    伝え漏れになる

    Parameters
    ----------
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    problem = ml_quest.load_problem(path)
    recipe = with_pitch(ml_quest.recipe_from(problem)["recipe"])
    text = {"name": "text", "kind": "text", "column": "感想", "item_steps": [
        {"op": "vocabulary", "length": 8, "unit": "char"}
    ]}
    codes = set()
    for materials in (
        [PITCH], [{**PITCH, "name": "columns", "columns": ["声の高さ",
                                                          "段階"]}],
        [text], [PITCH, text],
    ):
        applied = ml_quest.apply_recipe(
            problem, {**recipe, "materials": materials}
        )["problem"]
        ml_quest.save_problem(applied, path)
        codes.add(write_code(path))
    assert len(codes) == 1


def test_dataset_has_material(client: TestClient, path: Path) -> None:
    """
    列を足して書き出したデータセットの説明に入力データが入り, 足さなければ入らな
    いことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    url, recipe = start(client, path)
    described = []
    for made in (recipe, with_pitch(recipe)):
        response = client.post(f"{url}/export_project", json={
            "recipe": made, "overwrite": True
        })
        assert response.status_code == 200, response.text
        described.append(yaml.safe_load(
            (Path(response.json()["path"]) / "dataset.yaml")
            .read_text(encoding="utf-8")
        ))
    plain, added = described
    assert not plain.get("materials")
    voice, pitch = added["materials"]
    assert voice["kind"] == "audio" and pitch == PITCH

    # 足した入力データのほかは, 件の分け方も正解も同じ
    for key in ("target", "classes", "splits"):
        assert plain[key] == added[key]


def test_plain_recipe_unchanged(client: TestClient, path: Path) -> None:
    """
    列を足さなければ, 食い違いも反映する差も出ず, 始めたときのレシピが
    ML-Quest の下書きのままなことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    url, _ = start(client, path)
    recipe = client.get(f"{url}/recipe").json()
    draft = ml_quest.recipe_from(ml_quest.load_problem(path))["recipe"]
    assert "materials" not in recipe
    assert recipe["steps"] == draft["steps"]
    checked = client.post(f"{url}/problem/check", json={"recipe": recipe})
    assert checked.json()["conflicts"] == []
    assert checked.json()["differs"] is False


def test_code_not_compared(client: TestClient, path: Path) -> None:
    """
    比べられないコードを古いと言わないことを確かめる関数

    書き出していない, 問題の設定のコピーが無いか壊れている, 別の問題から
    書き出した, のどれでも None を返す

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    project = path.parent / "project"
    problem = ml_quest.load_problem(path)
    file = path / "problem.yaml"
    assert code_materials(problem, file, str(project)) is not None
    assert code_materials(problem, file, None) is None
    other = path.parent / "other" / "problem.yaml"
    assert code_materials(problem, other, str(project)) is None

    # 元の問題の場所を書いていない, 前の版が書き出したコピー
    copy = project / "problem.yaml"
    record = yaml.safe_load(copy.read_text(encoding="utf-8"))
    record.pop("origin")
    copy.write_text(yaml.safe_dump(record, allow_unicode=True), "utf-8")
    assert code_materials(problem, file, str(project)) is None
    for broken in ("- 1", "a: [", ""):
        copy.write_text(broken, encoding="utf-8")
        assert code_materials(problem, file, str(project)) is None
    copy.unlink()
    assert code_materials(problem, file, str(project)) is None

    # 比べられなくても, 書き出し先の様子は返す
    url, _ = start(client, path)
    place = client.get(f"{url}/project").json()
    assert "code" not in place and place["ready"] is True


def test_part_of_split_problem(client: TestClient, path: Path) -> None:
    """
    段に分けた問題でも, 自分の段のコードと比べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    chained = ml_quest.add_part(ml_quest.load_problem(path), "判定")
    ml_quest.save_problem(chained, path)
    first = "1 段目"
    ml_quest.make_project(
        chained, path.parent / "project", origin=path, overwrite=True,
        part=first
    )
    response = client.post(
        "/api/problems/start", json={"path": str(path)},
        headers={"x-ml-part": quote(first)}
    )
    assert response.status_code == 201, response.text
    url = f"/api/sources/{response.json()['source']['id']}"
    code = client.get(f"{url}/project").json()["code"]
    assert code == {"written": False, "reflected": False}
    recipe = client.get(f"{url}/recipe").json()
    reflect(client, url, with_pitch({**recipe, "item_steps": ITEM_STEPS}))
    code = client.get(f"{url}/project").json()["code"]
    assert code == {"written": False, "reflected": True}


def test_refused_code_is_warned(client: TestClient, path: Path) -> None:
    """
    入力データを足すと学習のコードを書き出せない問題で, 理由を注意として出し, 反映
    は止めず, 書き出し直すようには伝えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    # 感想の文を書かせる問題 (入力データを 2 つ以上使うコードの無い種類)
    problem = ml_quest.load_problem(path)
    for key, value in ((f"{PART}.method", "scratch"),
                       (f"{PART}.target.kind", "text"),
                       (f"{PART}.target.column", "感想"),
                       (f"{PART}.output", "text"),
                       (f"{PART}.evaluation.metric", "chrf")):
        problem = ml_quest.answer(problem, key, value)
    assert ml_quest.project_error(problem) is None
    ml_quest.save_problem(problem, path)
    url, recipe = start(client, path)
    plain = client.post(
        f"{url}/problem/check", json={"recipe": recipe}
    ).json()
    assert "data.code" not in [item["id"] for item in plain["conflicts"]]

    added = with_pitch(recipe)
    checked = client.post(
        f"{url}/problem/check", json={"recipe": added}
    ).json()
    [found] = [item for item in checked["conflicts"]
               if item["id"] == "data.code"]
    assert found["level"] == "warning"
    assert "学習のコードを書き出せません" in found["message"]
    written = client.post(f"{url}/problem/write", json={
        "recipe": added, "version": checked["version"]
    })
    assert written.status_code == 200, written.text
    assert "code" not in client.get(f"{url}/project").json()


def test_refusal_needs_materials(path: Path) -> None:
    """
    入力データが無くても書き出せない問題では, 入力データのせいにしないことを確かめる関数

    Parameters
    ----------
    path: Path
        問題の設定

    Returns
    ----------
    None
    """
    problem = ml_quest.load_problem(path)
    broken = ml_quest.answer(problem, "ml.use", False)
    assert ml_quest.project_error(broken) is not None
    assert code_refusal(broken, broken) is None
    assert code_refusal(problem, problem) is None
    assert code_refusal(problem, broken) == ml_quest.project_error(broken)


def test_formula_not_compared(tmp_path: Path) -> None:
    """
    式で組み立てる問題では, 使う入力データを式で決めるので, 比べないことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = save_formula(
        tmp_path, WAREHOUSE, write_stores(tmp_path / "stores.csv")
    )
    problem = ml_quest.load_problem(path)
    project = tmp_path / "project"
    ml_quest.make_project(problem, project, origin=path, overwrite=True)
    assert ml_quest.project_error(problem) is None
    assert code_materials(
        problem, path / "problem.yaml", str(project)
    ) is None
