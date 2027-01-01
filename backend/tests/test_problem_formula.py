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
from ml_fathom.datasets import dataset_summary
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
# 問いと答えの表で, 言語モデルを調整する問題
TALKS = {
    "names": "qa: 文 question に続けて answer\n"
             "policy: 学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8",
    "terms": "正解の答え: ce(policy(qa, qa_mask), qa_labels)",
    "measures": "perplexity: exp(ce(policy(qa, qa_mask), qa_labels))",
}
# 問いと答えの行ごとに, 数の列 weight の重みを付けて調整する問題
WEIGHTED = {
    **TALKS,
    "terms": "重み付き: mean(weight * ce(policy(qa, qa_mask), qa_labels))",
}
# 道のりから, 辺の長さの倍率を求める問題 (大きさの違うグラフを何枚も使う)
ROADS = {
    "names": "k: 求める 1, 0..5",
    "terms": "差: mean((abs(道のり[終点] - 道のり[始点]) - k * 長さ)^2)",
    "measures": "倍率: k",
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


def write_talks(
    path: Path, last: str = "4", weight: Optional[str] = None
) -> Path:
    """
    問いと答えの表 (40 行) を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    last: str = "4"
        最後の行の答え (空なら欠けた値)
    weight: Optional[str] = None
        最後の行の重み (空なら欠けた値, None なら重みの列を書かない)

    Returns
    ----------
    path: Path
        書いたファイル (答えは, 数や欠損に見える文. source は式で使わない列)
    """
    answers = ["None", "1.50", "TRUE", "007"] * 10
    rows = ["question,answer,source"]
    rows += [f"問い {index},{answer},{'甲乙'[index % 2]}"
             for index, answer in enumerate([*answers[:-1], last])]
    if weight is not None:
        weights = ["weight", *map(str, range(1, 40)), weight]
        rows = [f"{row},{value}"
                for row, value in zip(rows, weights, strict=True)]
    path.write_text("\n".join(rows), encoding="utf-8")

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


def write_roads(path: Path, towns: int = 12) -> Path:
    """
    町ごとに大きさの違う道の網を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    towns: int = 12
        町の数 (網の枚数)

    Returns
    ----------
    path: Path
        頂点の表と辺の表のあるフォルダ
    """
    path.mkdir()
    nodes, edges = ["町,交差点,道のり"], ["町,始点,終点,長さ"]
    for town in range(towns):
        for index in range(4 + town % 3):
            nodes.append(f"町{town},{index},{index * 1.5}")
            if index:
                edges.append(f"町{town},{index - 1},{index},1.5")
    (path / "nodes.csv").write_text("\n".join(nodes), encoding="utf-8")
    (path / "edges.csv").write_text("\n".join(edges), encoding="utf-8")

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
    # データに合わせて入る下書きのうち, ここで書かない欄は空にする
    for key, value in {"uses": "", **formulas}.items():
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


@pytest.mark.parametrize("extra", [True, False])
def test_notes_are_told_after_export(
    client: TestClient, tmp_path: Path, extra: bool
) -> None:
    """
    書き出さなかった配列などの注意を, 学習のプロジェクトへの書き出しと名前を付
    けた書き出しの両方の結果で返す. 注意が無ければ空
    """
    source = write_waves(tmp_path / "waves.npz")
    if extra:
        arrays = dict(np.load(source))
        np.savez(source, **arrays, heat=np.zeros((40, 3), "float32"))
    found = start(client, save_formula(tmp_path, WAVES, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = client.get(f"{base}/recipe").json()
    for path, body in (("export_project", {}), ("export", {"name": "waves"})):
        done = client.post(f"{base}/{path}", json={"recipe": recipe, **body})
        assert done.status_code == 200, done.text
        told = done.json()["notes"]
        assert told == done.json()["info"]["notes"]
        assert ["heat" in note for note in told] == [True] * extra


def test_graphs_are_exported(client: TestClient, tmp_path: Path) -> None:
    """
    グラフのデータを使う式の問題も書き出せ, 段階が済みになる. モデルに何を入
    れるかは式で決めるので, 入力の数は返さない
    """
    source = write_roads(tmp_path / "roads")
    found = start(client, save_formula(tmp_path, ROADS, source))["source"]
    recipe = client.get(f"/api/sources/{found['id']}/recipe").json()
    assert recipe["nodes"] == ["道のり"] and recipe["edges"] == ["長さ"]

    done = client.post(f"/api/sources/{found['id']}/export_project",
                       json={"recipe": recipe})
    assert done.status_code == 200, done.text
    assert done.json()["hints"] is None
    assert done.json()["info"]["kind"] == "graph"
    assert progress(client)["state"] == "done"


def test_named_graphs_are_listed(client: TestClient, tmp_path: Path) -> None:
    """
    グラフのデータを名前を付けて書き出せ, 一覧に分割と大きさと列が並ぶ
    """
    source = write_roads(tmp_path / "roads")
    found = start(client, save_formula(tmp_path, ROADS, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = client.get(f"{base}/recipe").json()
    recipe["split"] = {"method": "random", "valid": 0.2, "test": 0.2}
    done = client.post(f"{base}/export",
                       json={"recipe": recipe, "name": "roads"})
    assert done.status_code == 200, done.text
    assert done.json()["hints"] is None

    [listed] = client.get("/api/datasets").json()
    assert listed["form"] == "graph" and listed["unit"] == "graph"
    assert listed["splits"] == {"train": 4, "valid": 4, "test": 4}
    assert listed["nodes"] == [4, 6] and listed["edges"] == [3, 5]
    assert listed["columns"] == {
        "node": ["道のり"], "edge": ["長さ"], "graph": []
    }


def test_undivided_graph_is_listed(tmp_path: Path) -> None:
    """
    分けずに書き出した 1 枚のグラフは, 分割を空にして一覧に並べる
    """
    data = ml_eda.load_data(write_roads(tmp_path / "roads", 1))
    ml_eda.export_dataset(data, {
        "format_version": 1, "unit": "whole", "nodes": ["道のり"],
        "edges": [], "graphs": [], "split": {"method": "none"}
    }, tmp_path / "one")
    listed = dataset_summary(tmp_path / "one")
    assert listed is not None
    assert listed["form"] == "graph" and listed["unit"] == "whole"
    assert listed["splits"] == {}
    assert listed["nodes"] == [4, 4] and listed["edges"] == [3, 3]
    assert listed["columns"]["edge"] == []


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
    assert "その行を削除するか、値を補完する手順" in ahead["detail"]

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
    # 式で使わない列の欠けた値を埋めるよう勧める注意は, どこでも出さない
    named = client.post(f"{base}/export",
                        json={"recipe": recipe, "name": "stores"})
    assert any("客数" in note for note in done.json()["info"]["notes"])
    for shown in (seen, done, named):
        assert shown.json()["notes"] == []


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
    saved = client.put(f"{base}/recipe", json={"recipe": recipe})
    assert saved.status_code == 200, saved.text
    ahead = progress(client)["next"]
    assert "地区" in ahead["detail"] and "「ラベルエンコード」" in ahead["detail"]

    fixed = {**recipe, "steps": [{"op": "label_encode", "columns": ["地区"]}]}
    done = client.post(f"{base}/export_project", json={"recipe": fixed})
    assert done.status_code == 200, done.text
    frame = ml_eda.load_dataset(done.json()["path"]).frames["train"]
    assert sorted(frame["地区"].unique()) == [0, 1, 2]
    assert set(frame["店名"]) == {"甲店", "乙店"}
    assert done.json()["notes"] == []
    assert progress(client)["state"] == "done"


def test_talks_are_exported_as_written(
    client: TestClient, tmp_path: Path
) -> None:
    """
    言語モデルの調整の問いと答えの列は, 数にする手順を足さなくても, 書いてある文
    字のまま書き出せる
    """
    source = write_talks(tmp_path / "talks.csv")
    found = start(client, save_formula(tmp_path, TALKS, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = client.get(f"{base}/recipe").json()
    assert recipe["steps"] == [{"op": "drop_columns", "columns": ["source"]}]
    seen = client.post(f"{base}/preview", json={"recipe": recipe, "upto": 1})
    assert seen.json()["text_columns"] == seen.json()["missing_columns"] == []
    # 数にする手順も, 使う列の削除も勧めない
    assert seen.json()["notes"] == []
    assert client.get(f"{base}/profile").json()["findings"] == []

    done = client.post(f"{base}/export_project", json={"recipe": recipe})
    assert done.status_code == 200, done.text
    assert done.json()["hints"] is None
    frames = ml_eda.load_dataset(done.json()["path"]).frames.values()
    pairs = {(row.question, row.answer) for frame in frames
             for row in frame.itertuples()}
    assert {("問い 0", "None"), ("問い 1", "1.50"), ("問い 3", "007")} < pairs
    assert progress(client)["state"] == "done"
    named = client.post(f"{base}/export",
                        json={"recipe": recipe, "name": "talks"})
    assert named.json()["hints"] is None
    assert named.json()["notes"] == done.json()["notes"] == []


@pytest.mark.parametrize("formulas, weight, missing, others", [
    (TALKS, None, ["answer"], ""),
    (WEIGHTED, "", ["answer", "weight"],
     "weight は、「欠損のある行の削除」か「欠損の補完」の手順を足してください。"),
])
def test_missing_answer_stops_export(
    client: TestClient, tmp_path: Path, formulas: dict[str, str],
    weight: Optional[str], missing: list[str], others: str
) -> None:
    """
    答えの欠けた行があれば, 学習のコードが止まるので書き出さず, 行を削除する手
    順を伝える. 間違った文を学ばせないよう, 補完は数の列だけに勧める
    """
    source = write_talks(tmp_path / "talks.csv", "", weight)
    found = start(client, save_formula(tmp_path, formulas, source))["source"]
    base = f"/api/sources/{found['id']}"
    recipe = client.get(f"{base}/recipe").json()
    seen = client.post(f"{base}/preview",
                       json={"recipe": recipe, "upto": 1}).json()
    assert seen["missing_columns"] == missing
    assert seen["written_columns"] == ["question", "answer"]
    assert progress(client)["next"]["detail"].endswith(
        "欠けた値が残っています。その行を削除する手順を足します。"
    )
    refused = client.post(f"{base}/export_project", json={"recipe": recipe})
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        f"式で使う列 ({'、'.join(missing)}) に欠けた値が残っているので書き出し"
        "ません。answer は、欠けている行を「欠損のある行の削除」の手順で除いて"
        "ください。補完すると、間違った文を学習に使うことになります。" + others
    )

    fixed = {**recipe, "steps": [
        *recipe["steps"], {"op": "drop_missing", "columns": missing}
    ]}
    done = client.post(f"{base}/export_project", json={"recipe": fixed})
    assert done.status_code == 200, done.text


def test_many_missing_answers_are_told(
    client: TestClient, tmp_path: Path
) -> None:
    """
    答えの半分が欠けていれば気付きで伝え, 列の削除や補完でなく, 行の削除を勧める
    """
    source = write_talks(tmp_path / "talks.csv")
    text = source.read_text(encoding="utf-8")
    for answer in ["None", "TRUE"]:
        text = text.replace(f",{answer},", ",,")
    source.write_text(text, encoding="utf-8")
    found = start(client, save_formula(tmp_path, TALKS, source))["source"]
    seen = client.get(f"/api/sources/{found['id']}/profile").json()
    assert [item["message"] for item in seen["findings"]] == [
        "answer は 50% が欠損しています。欠けている行を「欠損のある行の削除」の手"
        "順で除いてください。"
    ]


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
