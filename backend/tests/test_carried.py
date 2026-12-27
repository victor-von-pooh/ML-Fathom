import shutil
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import quote

import ml_quest
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest.problem import set_value
from test_problems import write_problem

from ml_fathom.app import create_app
from ml_fathom.carried import lay_recipe
from ml_fathom.store import CARRIED_FILE

# テストで使うトークン
TOKEN = "test-token"

# 前の問題の名前と, 引き継いだことを伝える最初の文
NAME = "前の問題"
CARRIED = "前の問題「前の問題」の手順を引き継ぎました。"

# 時系列の予測の問題の答えから作る下書き
DRAFT: dict[str, Any] = {
    "format_version": 1, "target": "売上", "task": "forecasting",
    "steps": [
        {"op": "lag", "columns": ["売上"], "lags": [1], "by": ["店"]},
        {"op": "lead", "horizon": 7, "by": ["店"]},
        {"op": "drop_missing"},
        {"op": "standardize", "columns": "auto"},
    ],
    "split": {"method": "time", "valid": 0.15, "test": 0.15, "seed": 0},
}


def edited() -> dict[str, Any]:
    """
    下書きのラグ幅を変え, 日時の分解と対数変換を足し, 分割を変えたレシピを返す
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    recipe: dict[str, Any]
        前の問題で保存したレシピ
    """
    recipe = deepcopy(DRAFT)
    recipe["steps"][0]["lags"] = [1, 7, 14]
    recipe["steps"].insert(3, {
        "op": "datetime_parts", "columns": ["日付"], "parts": ["weekday"],
        "drop": False,
    })
    recipe["steps"].insert(4, {"op": "log", "columns": ["客数", "在庫"]})
    recipe["split"]["test"] = 0.2

    return recipe


def test_same_answers_keep_everything() -> None:
    """
    答えもデータも変わらなければ, 保存した手順がそのまま始まりになることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    laid = lay_recipe(NAME, DRAFT, edited(), DRAFT, set())
    assert laid.recipe == edited()
    assert laid.notes == [
        CARRIED,
        "前の問題で変えた手順: ラグと移動平均。",
        "前の問題で足した手順: 日時の分解、対数変換。",
        "前の問題で変えた設定: テスト用の割合。",
    ]


def test_untouched_recipe_says_nothing() -> None:
    """
    前の問題で何も変えていなければ, 新しい下書きのままで何も伝えないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    fresh = deepcopy(DRAFT)
    fresh["steps"][1]["horizon"] = 14
    # 当てはめた値と, 書いていないのと同じ None は, 変えたことに数えない
    saved = deepcopy(DRAFT)
    saved["steps"][3]["state"] = {"means": {"客数": 1.0}}
    saved["id"] = None
    laid = lay_recipe(NAME, DRAFT, saved, fresh, set())
    assert laid.recipe == fresh and laid.notes == []


def test_new_answers_win() -> None:
    """
    答えを変えた所は新しい答えになり, 変えていない所の手直しは残ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 何期先かだけを変えた. ラグ幅の手直しは残る
    fresh = deepcopy(DRAFT)
    fresh["steps"][1]["horizon"] = 14
    laid = lay_recipe(NAME, DRAFT, edited(), fresh, set())
    assert laid.recipe["steps"][1]["horizon"] == 14
    assert laid.recipe["steps"][0]["lags"] == [1, 7, 14]
    assert not [note for note in laid.notes if "今の答えに" in note]

    # 何期前まで分かるかを変えた. 前のラグ幅の 1 は予測の時点で分からない
    fresh = deepcopy(DRAFT)
    fresh["steps"][0]["lags"] = [2]
    laid = lay_recipe(NAME, DRAFT, edited(), fresh, set())
    assert laid.recipe["steps"][0]["lags"] == [2]
    assert [note for note in laid.notes if "今の答えに" in note] == [
        "問題の設定の答えかデータが変わったので、次の項目は前の問題で決めた"
        "ものにせず、今の答えに合わせました: 「ラグと移動平均」のラグ幅。"
    ]
    assert not [note for note in laid.notes if "変えた手順" in note]


def test_hand_made_lags_follow_new_answer() -> None:
    """
    何期前まで分かるかの答えを変えたら, 手で足したラグの手順も, 下書きのラグの手順に
    足した移動平均も, 予測の時点で分からない値を使うものを残さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    fresh = deepcopy(DRAFT)
    fresh["steps"][0]["lags"] = [2]
    added = deepcopy(DRAFT)
    added["steps"].insert(1, {
        "op": "lag", "columns": ["売上"], "lags": [1, 7], "by": ["店"],
    })
    laid = lay_recipe(NAME, DRAFT, added, fresh, set())
    assert laid.recipe == fresh
    assert laid.notes == [
        CARRIED,
        "使う過去の値の範囲が今の答えで変わったので、前の問題で足した次の手順は"
        "引き継いでいません: ラグと移動平均。",
    ]

    # 移動平均は, 始まりを書かなければ 1 期前から計算する. 足した列は残る
    averaged = deepcopy(DRAFT)
    averaged["steps"][0].update(windows=[7], columns=["売上", "客数"])
    laid = lay_recipe(NAME, DRAFT, averaged, fresh, set())
    assert laid.recipe["steps"][0] == {
        **fresh["steps"][0], "columns": ["売上", "客数"]
    }
    assert laid.notes == [
        CARRIED,
        "前の問題で変えた手順: ラグと移動平均。",
        "問題の設定の答えかデータが変わったので、次の項目は前の問題で決めた"
        "ものにせず、今の答えに合わせました: "
        "「ラグと移動平均」の移動平均の幅。",
    ]

    # 何期前まで分かるかが同じなら, 他の答えを変えてもどちらも残る
    other = deepcopy(DRAFT)
    other["steps"][1]["horizon"] = 14
    for saved in (added, averaged):
        laid = lay_recipe(NAME, DRAFT, saved, other, set())
        lags = [
            [step for step in recipe["steps"] if step["op"] == "lag"]
            for recipe in (laid.recipe, saved)
        ]
        assert lags[0] == lags[1]


def test_missing_target_is_refused() -> None:
    """
    目的変数が複数ある問題で, 引き継ぐ目的変数の 1 つでも今のデータに無ければ,
    手順を引き継がずに下書きから始めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    draft = {
        key: value for key, value in DRAFT.items() if key != "target"
    }
    draft["targets"] = ["売上", "客数"]
    saved = {**deepcopy(draft), "targets": ["売上", "客数", "在庫"]}
    laid = lay_recipe(NAME, draft, saved, draft, {"在庫"})
    assert laid.recipe == draft
    assert laid.notes == [
        "前の問題「前の問題」の手順は引き継いでいません。今のデータと答えに"
        "合わないためです。"
    ]
    kept = lay_recipe(NAME, draft, saved, draft, {"別の列"})
    assert kept.recipe["targets"] == ["売上", "客数", "在庫"]


def test_series_answered_later() -> None:
    """
    前の問題で手で書いた系列の列が残り, 次の問題で答えた系列の列とも
    ぶつからないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    draft = deepcopy(DRAFT)
    for step in draft["steps"][:2]:
        step["by"] = []
    # 手で書いて, 答えは空のまま
    laid = lay_recipe(NAME, draft, edited(), draft, set())
    assert [step.get("by") for step in laid.recipe["steps"][:2]] == [
        ["店"], ["店"]
    ]
    # 前の問題では書かずに, 次の問題で答えた
    saved = edited()
    for step in saved["steps"][:2]:
        step["by"] = []
    laid = lay_recipe(NAME, draft, saved, DRAFT, set())
    assert [step.get("by") for step in laid.recipe["steps"][:2]] == [
        ["店"], ["店"]
    ]
    assert not [note for note in laid.notes if "今の答えに" in note]


def test_missing_and_unused_columns() -> None:
    """
    今のデータに無い列と, 学習に使わないことにした列を, 引き継いだ手順から
    外して伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 片方の列が無くなれば列だけを, 両方が無くなれば手順ごと外す
    laid = lay_recipe(NAME, DRAFT, edited(), DRAFT, {"在庫"})
    assert {"op": "log", "columns": ["客数"]} in laid.recipe["steps"]
    assert laid.notes[-1] == (
        "今のデータに無い列を、引き継いだ手順から外しました: 在庫。"
    )
    laid = lay_recipe(NAME, DRAFT, edited(), DRAFT, {"在庫", "客数"})
    assert "log" not in [step["op"] for step in laid.recipe["steps"]]
    assert laid.notes[2] == "前の問題で足した手順: 日時の分解。"
    assert laid.notes[-1] == (
        "対象の列が無くなったので、次の手順は引き継いでいません: 対数変換。"
    )

    # 使わない列にした答えの, 列の削除の手順は下書きと同じ所 (先頭) に入る
    fresh = deepcopy(DRAFT)
    fresh["steps"].insert(0, {"op": "drop_columns", "columns": ["客数"]})
    laid = lay_recipe(NAME, DRAFT, edited(), fresh, set())
    assert laid.recipe["steps"][0] == {
        "op": "drop_columns", "columns": ["客数"]
    }
    assert {"op": "log", "columns": ["在庫"]} in laid.recipe["steps"]
    assert laid.notes[-1] == (
        "学習に使わない列にしたので、引き継いだ手順から外しました: 客数。"
    )


def test_dropped_columns_are_combined() -> None:
    """
    手で足した列の削除と, 新しい答えで増えた列の削除が両方残り, 手で外した
    列の削除は戻らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def dropping(*names: str) -> dict[str, Any]:
        recipe = deepcopy(DRAFT)
        if names:
            recipe["steps"].insert(
                0, {"op": "drop_columns", "columns": list(names)}
            )
        return recipe

    def dropped(base: Any, saved: Any, fresh: Any) -> list[str]:
        laid = lay_recipe(NAME, base, saved, fresh, set())
        return [
            name for step in laid.recipe["steps"]
            if step["op"] == "drop_columns" for name in step["columns"]
        ]

    assert dropped(
        dropping("客数"), dropping("客数", "在庫"), dropping("客数", "天気")
    ) == ["客数", "天気", "在庫"]
    assert dropped(dropping(), dropping("在庫"), dropping("天気")) == [
        "天気", "在庫"
    ]
    assert dropped(dropping("客数"), dropping(), dropping("客数")) == []
    assert dropped(
        dropping("客数"), dropping(), dropping("客数", "天気")
    ) == ["天気"]


def test_removed_step_stays_removed() -> None:
    """
    前の問題で外した手順が戻らず, そのことを伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    saved = deepcopy(DRAFT)
    saved["steps"].pop()
    laid = lay_recipe(NAME, DRAFT, saved, DRAFT, set())
    assert laid.recipe == saved
    assert laid.notes == [CARRIED, "前の問題で外した手順: 標準化。"]


def test_same_kind_twice_is_not_mixed_up() -> None:
    """
    下書きにある手順と同じ種類の手順を前に足しても, 足した手順と見分けること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    saved = deepcopy(DRAFT)
    saved["steps"].insert(0, {"op": "drop_missing", "columns": ["売上"]})
    laid = lay_recipe(NAME, DRAFT, saved, DRAFT, set())
    assert laid.recipe == saved
    assert laid.notes == [
        CARRIED, "前の問題で足した手順: 欠損のある行の削除。"
    ]


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("task", "regression", "問題の種類が前と違うためです。"),
    ("target", "客数", "目的変数が前と違うためです。"),
])
def test_other_problem_is_refused(key: str, value: str, reason: str) -> None:
    """
    問題の種類か目的変数が替わったら引き継がず, 理由を伝えることを確かめる
    関数

    Parameters
    ----------
    key: str
        替える項目
    value: str
        替えた値
    reason: str
        理由の文

    Returns
    ----------
    None
    """
    fresh = {**deepcopy(DRAFT), key: value}
    laid = lay_recipe(NAME, DRAFT, edited(), fresh, set())
    assert laid.recipe == fresh
    assert laid.notes == [
        f"前の問題「{NAME}」の手順は引き継いでいません。{reason}"
    ]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークンを送るクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )

    return TestClient(app, headers={"x-fathom-token": TOKEN})


def start(client: TestClient, path: Path, **options: Any) -> dict[str, Any]:
    """
    問題から始めて, 応答と保存したレシピを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        problem.yaml を持つディレクトリ
    options: Any
        リクエストに足すもの (ヘッダー)

    Returns
    ----------
    started: dict[str, Any]
        応答に, 保存したレシピ (recipe) を足したもの
    """
    response = client.post(
        "/api/problems/start", json={"path": str(path)}, **options
    )
    assert response.status_code == 201, response.text
    started: dict[str, Any] = response.json()
    url = f"/api/sources/{started['source']['id']}/recipe"

    return {**started, "recipe": client.get(url).json()}


def edit_lags(client: TestClient, path: Path, **options: Any) -> None:
    """
    問題から始めて, ラグ幅を 2 と 7 に変えて保存する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        problem.yaml を持つディレクトリ
    options: Any
        リクエストに足すもの (ヘッダー)

    Returns
    ----------
    None
    """
    started = start(client, path, **options)
    recipe = started["recipe"]
    lag_of(recipe)["lags"] = [2, 7]
    saved = client.put(
        f"/api/sources/{started['source']['id']}/recipe",
        json={"recipe": recipe},
    )
    assert saved.status_code == 200, saved.text


def lag_of(recipe: dict[str, Any]) -> dict[str, Any]:
    """
    レシピの過去の値の手順を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        レシピ

    Returns
    ----------
    step: dict[str, Any]
        lag の手順
    """
    step: dict[str, Any] = next(
        step for step in recipe["steps"] if step["op"] == "lag"
    )

    return step


@pytest.fixture
def following(tmp_path: Path) -> Callable[[Path], Path]:
    """
    前の問題の写しから次の問題を作る関数を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    make: Callable[[Path], Path]
        前の問題のディレクトリを受け取り, 名前と作った時刻だけが違う問題を
        隣に作って返す関数
    """
    def make(previous: Path) -> Path:
        path = tmp_path / "next"
        shutil.copytree(previous, path)
        problem = ml_quest.load_problem(path)
        problem["name"] = "次の問題"
        problem["created_at"] = "2026-01-02T00:00:00+09:00"
        ml_quest.save_problem(problem, path)
        return path

    return make


def carry(client: TestClient, path: Path, previous: Path) -> list[Any]:
    """
    前の問題の手順を次の問題の始まりに使うように頼む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        次の問題のディレクトリ
    previous: Path
        前の問題のディレクトリ

    Returns
    ----------
    parts: list[Any]
        手順を写した段の名前
    """
    response = client.post("/api/problems/carry", json={
        "path": str(path / "problem.yaml"),
        "previous": str(previous / "problem.yaml"),
    })
    assert response.status_code == 200, response.text
    parts: list[Any] = response.json()["parts"]

    return parts


def test_carry_to_next_problem(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    ラグ幅の手直しが, 列を足したデータに替えた次の問題の始まりに入り, 前の
    問題を消しても, データを替えて始め直しても残ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    previous = write_problem(tmp_path)
    edit_lags(client, previous)
    path = following(previous)

    # 2 回頼んでも記録は 1 つ
    assert carry(client, path, previous) == [None]
    kept = tmp_path / "home" / CARRIED_FILE
    before = kept.read_text(encoding="utf-8")
    assert carry(client, path, previous) == [None]
    assert kept.read_text(encoding="utf-8") == before
    assert len(yaml.safe_load(before)) == 1

    # 頼んだだけでは始めない. 前の問題を消しても写しは残る
    listed = client.get("/api/sources").json()
    assert {item["problem"] for item in listed} == {
        str((previous / "problem.yaml").resolve())
    }
    shutil.rmtree(previous)

    # 列を足したデータに替えてから始める
    table = pd.read_csv(tmp_path / "sozai.csv")
    table["humidity"] = 50.0
    table.to_csv(tmp_path / "wide.csv", index=False)
    ml_quest.save_problem(ml_quest.attach_data(
        ml_quest.load_problem(path), tmp_path / "wide.csv"
    ), path)
    started = start(client, path)
    assert lag_of(started["recipe"])["lags"] == [2, 7]
    told = [note for note in started["notes"] if "前の問題" in note]
    assert len(told) == 2 and "ラグと移動平均" in told[1]
    assert started["source"]["problem_notes"][-2:] == told
    assert "problem_draft" not in started["source"]

    # 読み直しても伝え続け, もう一度始めても同じ手順になる
    url = f"/api/sources/{started['source']['id']}/problem/reread"
    again = client.post(url).json()
    assert again["notes"][-2:] == told
    assert start(client, path)["recipe"] == started["recipe"]


def test_carry_through_third_problem(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    引き継いだだけで何も変えていない手順も, その次の問題へ続くことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    first = write_problem(tmp_path)
    edit_lags(client, first)
    second = following(first)
    carry(client, second, first)
    start(client, second)
    third = tmp_path / "third"
    shutil.copytree(second, third)
    assert carry(client, third, second) == [None]
    assert lag_of(start(client, third)["recipe"])["lags"] == [2, 7]


def test_answers_changed_after_start(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    分析を始めた後に答えだけを変えた所を, 手で直した所と取り違えないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    # 系列を分ける列を答えずに始め, ラグ幅だけを直してから答える
    previous = write_problem(tmp_path)
    problem = ml_quest.load_problem(previous)
    set_value(problem, "ml.parts.0.series_by", None)
    ml_quest.save_problem(problem, previous)
    edit_lags(client, previous)
    set_value(problem, "ml.parts.0.series_by", ["store", "item"])
    ml_quest.save_problem(problem, previous)

    path = following(previous)
    carry(client, path, previous)
    lag = lag_of(start(client, path)["recipe"])
    assert lag["by"] == ["store", "item"] and lag["lags"] == [2, 7]


def test_nothing_to_carry(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    分析を始めていないか, 何も変えていない問題からは写さず, 次の問題は今まで
    どおりに始まることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    previous = write_problem(tmp_path)
    path = following(previous)
    assert carry(client, path, previous) == []
    expected = start(client, previous)
    assert carry(client, path, previous) == []
    assert not (tmp_path / "home" / CARRIED_FILE).exists()
    started = start(client, path)
    assert started["recipe"] == expected["recipe"]
    assert started["notes"] == expected["notes"]


def test_other_problem_does_not_use_it(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    同じ場所に作り直した別の問題では使わず, 無い問題は断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    previous = write_problem(tmp_path)
    edit_lags(client, previous)
    path = following(previous)
    carry(client, path, previous)
    problem = ml_quest.load_problem(path)
    problem["created_at"] = "2026-01-03T00:00:00+09:00"
    ml_quest.save_problem(problem, path)
    assert lag_of(start(client, path)["recipe"])["lags"] == [2]

    response = client.post("/api/problems/carry", json={
        "path": str(path), "previous": str(tmp_path / "none"),
    })
    assert response.status_code == 404


def test_broken_record_starts_from_draft(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    記録が壊れていれば, 引き継がないことを伝えて下書きから始めることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    previous = write_problem(tmp_path)
    edit_lags(client, previous)
    path = following(previous)
    carry(client, path, previous)
    kept = tmp_path / "home" / CARRIED_FILE
    records = yaml.safe_load(kept.read_text(encoding="utf-8"))
    lag_of(records[0]["recipe"])["op"] = "none"
    kept.write_text(yaml.safe_dump(records, allow_unicode=True))
    started = start(client, path)
    assert lag_of(started["recipe"])["lags"] == [2]
    assert started["notes"][-1].endswith("今のデータと答えに合わないためです。")

    # 記録のファイルごと読めなければ, 記録が無いのと同じ
    kept.write_text("[", encoding="utf-8")
    assert lag_of(start(client, path)["recipe"])["lags"] == [2]


def test_removed_with_problem(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    次の問題を消すと記録も消え, 作りかけで消えた問題の記録は, 次に頼んだとき
    に片付くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    previous = write_problem(tmp_path)
    edit_lags(client, previous)
    path = following(previous)
    kept = tmp_path / "home" / CARRIED_FILE
    carry(client, path, previous)
    removed = client.post("/api/problems/owned/delete", json={
        "problem_id": "0123456789ab",
        "problem_file": str(path / "problem.yaml"),
    })
    assert removed.status_code == 200 and not kept.exists()

    carry(client, path, previous)
    other = tmp_path / "other"
    path.rename(other)
    carry(client, other, previous)
    records = yaml.safe_load(kept.read_text(encoding="utf-8"))
    assert [item["problem"] for item in records] == [
        str((other / "problem.yaml").resolve())
    ]


def test_parts_are_carried_separately(
    client: TestClient, tmp_path: Path, following: Callable[[Path], Path]
) -> None:
    """
    段に分けた問題では, 手順を変えた段だけに引き継ぐことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    following: Callable[[Path], Path]
        次の問題を作る関数

    Returns
    ----------
    None
    """
    previous = write_problem(tmp_path)
    ml_quest.save_problem(
        ml_quest.add_part(ml_quest.load_problem(previous), "判定"), previous
    )
    headers = {"x-ml-part": quote("1 段目")}
    edit_lags(client, previous, headers=headers)
    path = following(previous)
    assert carry(client, path, previous) == ["1 段目"]
    started = start(client, path, headers=headers)
    assert lag_of(started["recipe"])["lags"] == [2, 7]

    # ほかの段の記録は使わない
    kept = tmp_path / "home" / CARRIED_FILE
    records = yaml.safe_load(kept.read_text(encoding="utf-8"))
    records[0]["part"] = "判定"
    kept.write_text(yaml.safe_dump(records, allow_unicode=True))
    started = start(client, path, headers=headers)
    assert lag_of(started["recipe"])["lags"] == [2]
