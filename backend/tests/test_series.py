from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from samples import FORECAST_SAMPLE
from test_progress import NAME, client, place, progress  # noqa: F401

from ml_fathom.series import (
    find_overlap,
    series_question,
    series_text,
    split_series,
)

# 表の日と店
DAYS = pd.date_range("2024-01-01", periods=60)
SHOPS = ["駅前", "本町", "港"]


def shop_table() -> pd.DataFrame:
    """
    3 つの店の日ごとの売上の表を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    frame: pd.DataFrame
        date, shop, rain, promo, sales (店ごとに桁が違い, 日ごとに 1 増える)
    """
    rows = [
        {"date": day, "shop": shop, "rain": (number + place) % 5,
         "promo": number % 2, "sales": 1000 * (place + 1) + number}
        for number, day in enumerate(DAYS)
        for place, shop in enumerate(SHOPS)
    ]
    frame = pd.DataFrame(rows)

    return frame


def load(tmp_path: Path, frame: pd.DataFrame) -> ml_eda.Data:
    """
    表を CSV に書き, date を時刻の列とする時系列として読む関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    frame: pd.DataFrame
        表

    Returns
    ----------
    data: ml_eda.Data
        読み込んだデータ
    """
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    data = ml_eda.load_data(path, time_column="date")

    return data


def recipe_of(
    by: list[str], timed: bool = True, drop: Optional[list[str]] = None
) -> dict[str, Any]:
    """
    1 日前の売上から次の日の売上を当てるレシピを作る関数

    Parameters
    ----------
    by: list[str]
        系列を分ける列
    timed: bool = True
        日付でずらすか (偽なら行の並びでずらす)
    drop: Optional[list[str]] = None
        先に削除する列

    Returns
    ----------
    recipe: dict[str, Any]
        レシピ
    """
    more: dict[str, Any] = {"by": by}
    if timed:
        more.update(time="date", freq="1D")
    steps: list[dict[str, Any]] = [
        {"op": "lag", "columns": ["sales"], "lags": [1], **more},
        {"op": "lead", "horizon": 1, **more},
        {"op": "drop_missing"},
    ]
    if drop:
        steps.insert(0, {"op": "drop_columns", "columns": drop})
    recipe = {
        "target": "sales", "task": "forecasting",
        "split": {"method": "time"}, "steps": steps,
    }

    return recipe


def test_asks_which_column(tmp_path: Path) -> None:
    """
    店ごとの表で店を分けていなければ, 店で分けることを勧めて止め, 勧めた
    レシピではどの行も自分の店の次の日の値が正解になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分けないと, どの店の正解も最後の店の値になる
    data = load(tmp_path, shop_table())
    recipe = recipe_of([], drop=["shop"])
    mixed = ml_eda.prepare(data, recipe).frames["train"]
    assert mixed["sales"].min() >= 3000

    question = series_question(data, recipe, [])
    assert question is not None and question["refused"]
    assert "180 行のうち 180 行" in question["message"]
    assert "shop で分けると重ならなくなります" in question["message"]
    assert [item["by"] for item in question["choices"]] == [["shop"]]

    # 先に削除していた店の列は, ずらした後に削除する (学習に使わないまま)
    fixed = question["choices"][0]["recipe"]
    assert [step["op"] for step in fixed["steps"]] == [
        "lag", "lead", "drop_columns", "drop_missing"
    ]
    assert recipe["steps"][0]["columns"] == ["shop"]
    train = ml_eda.prepare(data, fixed).frames["train"]
    assert "shop" not in train
    assert sorted(train["sales"] // 1000) == sorted(
        [1, 2, 3] * (len(train) // 3)
    )
    assert (train["sales"] - train["sales_lag1"] == 2).all()
    assert series_question(data, fixed, []) is None


def test_asks_two_columns(tmp_path: Path) -> None:
    """
    店と品で分かれる表では 2 つの列を一緒に勧め, 片方だけで分けたレシピと
    片方だけの問題の答えも止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = pd.concat([
        shop_table().assign(item=item, sales=lambda at, more=more: (
            at["sales"] + more
        )) for item, more in (("弁当", 0), ("惣菜", 300))
    ]).sort_values("date", kind="stable")
    data = load(tmp_path, frame)
    for by, answered in (([], []), (["shop"], []), ([], ["shop"])):
        question = series_question(data, recipe_of(by), answered)
        assert question is not None and question["refused"]
        assert question["choices"][0]["by"] == ["shop", "item"]
        assert "shop と item で分けると" in question["message"]
    assert series_question(data, recipe_of(["shop", "item"]), []) is None


def test_prefers_words(tmp_path: Path) -> None:
    """
    その日の順位のような整数の列でも行を分けられるが, 文字の列で分けられれば
    それだけを勧め, 店の番号だけの表では番号を勧めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = shop_table()
    frame.insert(1, "rank", frame.groupby("date").cumcount() + 1)
    question = series_question(load(tmp_path, frame), recipe_of([]), [])
    assert question is not None
    assert [item["by"] for item in question["choices"]] == [["shop"]]
    numbered = shop_table().drop(columns=["rain", "promo"])
    numbered["shop"] = numbered["shop"].map(SHOPS.index)
    question = series_question(load(tmp_path, numbered), recipe_of([]), [])
    assert question is not None
    assert [item["by"] for item in question["choices"]] == [["shop"]]


def test_lets_single_series_pass(tmp_path: Path) -> None:
    """
    1 つの系列の表, 二重に記録した行が少しだけある表, 時刻が同じ行の値が
    全て同じ表, ずらす手順の無いレシピでは聞かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    whole = shop_table()
    alone = whole[whole["shop"] == "港"]
    assert series_question(load(tmp_path, alone), recipe_of([]), []) is None
    assert series_question(
        load(tmp_path, alone), recipe_of([]), ["shop"]
    ) is None
    twice = pd.concat([alone, alone.head(1).assign(sales=0)])
    twice = twice.sort_values("date", kind="stable")
    assert series_question(load(tmp_path, twice), recipe_of([]), []) is None
    same = whole.assign(sales=whole["sales"] % 1000)
    assert series_question(load(tmp_path, same), recipe_of([]), []) is None
    plain = {**recipe_of([]), "steps": [{"op": "drop_missing"}]}
    assert series_question(load(tmp_path, whole), plain, []) is None


def test_only_asks_row_order(tmp_path: Path) -> None:
    """
    行の並びでずらす手順は聞くだけで止めず, 問題で分けると答えていれば
    止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付と時刻を別の列に持つ 1 つの系列は, 行の並びのままで正しい
    data = load(tmp_path, shop_table())
    asked = series_question(data, recipe_of([], timed=False), [])
    assert asked is not None and not asked["refused"]
    assert "1 つの系列だけなら、このままで構いません" in asked["message"]
    answered = series_question(data, recipe_of([], timed=False), ["shop"])
    assert answered is not None and answered["refused"]
    assert "問題では shop で分けると答えています" in answered["message"]


def test_refuses_without_candidates(tmp_path: Path) -> None:
    """
    注文の記録のように分ける列が無い表は, 注文の番号や, たまにしか現れない
    顧客を勧めずに止め, 手順で直す道を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    random = np.random.default_rng(0)
    orders = pd.DataFrame({
        "date": np.repeat(DAYS, 6),
        "order": [f"A{number:04d}" for number in range(360)],
        "customer": [f"C{number}" for number in random.integers(0, 200, 360)],
        "sales": random.integers(1, 1000, 360),
    })
    data = load(tmp_path, orders)
    question = series_question(data, recipe_of([]), [])
    assert question is not None and question["refused"]
    assert question["choices"] == []
    assert "「行の集計」の手順で date ごとに 1 行に" in question["message"]
    # 行の並びでずらすなら, 分けられる列が無ければ聞かない
    assert series_question(data, recipe_of([], timed=False), []) is None


def test_broken_recipe_is_not_asked(tmp_path: Path) -> None:
    """
    別の誤りのあるレシピでは聞かずに, 誤りの文を前処理に任せることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load(tmp_path, shop_table())
    assert series_question(data, recipe_of(["無い列"]), []) is None
    with pytest.raises(ValueError):
        ml_eda.prepare(data, recipe_of(["無い列"]))


def test_split_series_keeps_other_steps(tmp_path: Path) -> None:
    """
    系列ごとに直すとき, 系列でない列の削除と, ずらした後の手順を変えない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    recipe = recipe_of([], drop=["shop", "rain"])
    recipe["steps"].append({"op": "drop_columns", "columns": ["shop"]})
    fixed = split_series(recipe, ["shop"])
    assert [step.get("columns") for step in fixed["steps"]
            if step["op"] == "drop_columns"] == [["rain"], ["shop"], ["shop"]]
    overlap = find_overlap(load(tmp_path, shop_table()), recipe)
    assert overlap is not None
    assert overlap.names == ["sales"] and overlap.wrong == overlap.total
    assert "shop で分けると" in series_text(overlap, [])


def shop_problem(tmp_path: Path, series: list[str]) -> Path:
    """
    3 つの店の表を入れた, 次の日の売上を当てる問題を保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    series: list[str]
        系列を分ける列の答え (空なら答えない)

    Returns
    ----------
    path: Path
        problem.yaml を持つディレクトリ
    """
    data = tmp_path / "shops.csv"
    shop_table().to_csv(data, index=False)
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    problem = ml_quest.attach_data(example_problem(FORECAST_SAMPLE), data)
    part = problem["ml"]["parts"][0]
    part["target"]["column"] = "sales"
    part.update(time_column="date", series_by=series)
    problem["information"].update(
        columns=["date", "shop", "rain", "promo", "sales"],
        known=["rain", "promo"], unknown=[]
    )
    problem["project"] = {
        "path": str(project), "dataset": str(project / "dataset")
    }
    path = place(tmp_path)
    ml_quest.save_problem(problem, path)

    return path


def started(
    client: TestClient, path: Path  # noqa: F811
) -> tuple[str, dict[str, Any]]:
    """
    問題から始め, データの識別子と保存したレシピを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    path: Path
        problem.yaml を持つディレクトリ

    Returns
    ----------
    started: tuple[str, dict[str, Any]]
        データの識別子とレシピ
    """
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]["id"]
    recipe = client.get(f"/api/sources/{source}/recipe").json()

    return source, recipe


def test_stops_before_export(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    系列を分ける列を答えずに始めた問題は, 前と後の様子, 進み, 2 つの書き出しで
    止め, 勧めたレシピなら書き出せて, 問題に反映すると答えが入ることを確かめる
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
    path = shop_problem(tmp_path, [])
    source, recipe = started(client, path)
    base = f"/api/sources/{source}"
    shown = client.post(f"{base}/preview", json={
        "recipe": recipe, "upto": len(recipe["steps"])
    }).json()
    question = shown["series"]
    assert question["refused"] and question["time"] == "date"
    assert [item["by"] for item in question["choices"]] == [["shop"]]
    assert progress(client)["next"]["label"] == "系列を分ける列を決める"
    for url, body in (
        ("export_project", {"recipe": recipe}),
        ("export", {"recipe": recipe, "name": "売上"}),
    ):
        response = client.post(f"{base}/{url}", json=body)
        assert response.status_code == 422, response.text
        assert "どの列で分けるかを選んでください" in response.json()["detail"]
    assert not (tmp_path / "project" / "dataset").exists()

    # 問題との食い違い (起きることの文は「決めてほしいこと」に任せて短く)
    checked = client.post(
        f"{base}/problem/check", json={"recipe": recipe}
    ).json()
    assert [item["level"] for item in checked["conflicts"]] == ["error"]
    assert "系列を分けきれていません" in checked["conflicts"][0]["message"]

    # 勧めたレシピ. 問題で答えていない列は, 反映すると答えに入る
    fixed = question["choices"][0]["recipe"]
    checked = client.post(
        f"{base}/problem/check", json={"recipe": fixed}
    ).json()
    assert checked["conflicts"] == [] and checked["differs"]
    assert "系列を分ける列を shop に反映した" in checked["changes"]
    written = client.post(f"{base}/problem/write", json={
        "recipe": fixed, "version": checked["version"]
    })
    assert written.status_code == 200, written.text
    problem = ml_quest.load_problem(path)
    assert problem["ml"]["parts"][0]["series_by"] == ["shop"]
    response = client.post(f"{base}/export_project", json={"recipe": fixed})
    assert response.status_code == 200, response.text
    train = ml_eda.load_dataset(
        tmp_path / "project" / "dataset"
    ).frames["train"]
    assert train["sales"].min() < 2000


def test_answered_later(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    始めた後に問題で系列を分ける列を答えても, 保存したレシピには入らないので,
    食い違いとして知らせて同じ列を勧め, 違う列で分けたレシピには注意を出す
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
    path = shop_problem(tmp_path, [])
    source, recipe = started(client, path)
    problem = ml_quest.load_problem(path)
    ml_quest.save_problem(
        ml_quest.answer(problem, "ml.parts.0.series_by", ["shop"]), path
    )
    base = f"/api/sources/{source}"
    checked = client.post(
        f"{base}/problem/check", json={"recipe": recipe}
    ).json()
    assert [(item["id"], item["level"]) for item in checked["conflicts"]] == [
        ("ml.parts.0.series_by", "error")
    ]
    assert "問題では shop で系列を分けると答えていますが" in (
        checked["conflicts"][0]["message"]
    )
    shown = client.post(f"{base}/preview", json={
        "recipe": recipe, "upto": len(recipe["steps"])
    }).json()
    fixed = shown["series"]["choices"][0]
    assert fixed["by"] == ["shop"]
    checked = client.post(
        f"{base}/problem/check", json={"recipe": fixed["recipe"]}
    ).json()
    assert checked["conflicts"] == []

    # 値が混ざらない分け方でも, 問題の答えと違えば注意 (今のやり方の損は問題の
    # 答えで求めるため)
    other = split_series(recipe, ["shop", "rain"])
    checked = client.post(
        f"{base}/problem/check", json={"recipe": other}
    ).json()
    told = [item for item in checked["conflicts"]
            if item["id"] == "ml.parts.0.series_by"]
    assert [item["level"] for item in told] == ["warning"]
    assert "問題では shop、レシピでは shop と rain" in told[0]["message"]


def test_carried_by_passes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    問題で答えていなくても, 手順に系列を分ける列が入っていれば止めないことを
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
    source, recipe = started(client, shop_problem(tmp_path, []))
    response = client.post(f"/api/sources/{source}/export_project", json={
        "recipe": split_series(recipe, ["shop"])
    })
    assert response.status_code == 200, response.text
    assert progress(client)["next"] is None
