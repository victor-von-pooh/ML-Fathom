"""
正解が時間の区間の問題 (役割が予測で, 正解の種類が時間の区間) を, 問題から
始めて確かめ, 学習のプロジェクトへ書き出した区間の正解を問題のカードに
出すことのテスト
"""
import wave
from pathlib import Path
from typing import Any

import ml_eda
import ml_quest
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from ml_quest import example_problem
from ml_quest.bridge import is_segments_target
from ml_quest.problem import set_value

from ml_fathom.app import create_app
from ml_fathom.segment_target import check_segments_start, is_segments_problem

# テストで使うトークン
TOKEN = "test-token"

# 役割の場所
PART = ml_quest.PART

# 音声の問題の見本 (既製の重みを元に学ぶ)
AUDIO_SAMPLE = "話した数字の聞き分け (既製の重みを元に学ぶ)"

# 試す音声の標本化の周波数
RATE = 8000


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


def write_talks(root: Path, table: bool = True) -> Path:
    """
    2 秒の音声 12 個と, 区間の表を置いたフォルダを作る関数

    区間は偶数番目の音声の music と, 奇数番目の音声の talk

    Parameters
    ----------
    root: Path
        作るフォルダ
    table: bool = True
        区間の表 segments.csv を置くか

    Returns
    ----------
    root: Path
        作ったフォルダ
    """
    # 440 Hz の正弦波を半分の大きさで
    root.mkdir(parents=True)
    times = np.arange(2 * RATE) / RATE
    tone = (0.5 * np.sin(2 * np.pi * 440 * times) * 32767).astype("<i2")
    rows = ["file_name,start,end,label"]
    for number in range(12):
        with wave.open(str(root / f"t{number}.wav"), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(RATE)
            stream.writeframes(tone.tobytes())
        rows.append(f"t{number}.wav,0.2,0.9,"
                    + ("talk" if number % 2 else "music"))
    if table:
        (root / "segments.csv").write_text("\n".join(rows) + "\n")

    return root


def segments_problem(data: Path, table: bool = True) -> dict[str, Any]:
    """
    音声の見本の問題を, 正解の種類が時間の区間の問題にしてデータを入れる
    関数

    Parameters
    ----------
    data: Path
        入れるデータ
    table: bool = True
        区間の表を置いたデータか (無ければ, 列の確かめを通さずに区間の列を
        書く)

    Returns
    ----------
    problem: dict[str, Any]
        正解の種類と出力が時間の区間で, 区間の列 segments を目的変数に
        した問題の設定
    """
    problem = ml_quest.attach_data(example_problem(AUDIO_SAMPLE), data)
    for key, value in [("target.kind", "segments"), ("output", "segments"),
                       ("evaluation.metric", "segment_error")]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)
    if table:
        problem = ml_quest.answer(problem, f"{PART}.target.column",
                                  "segments")
    else:
        set_value(problem, f"{PART}.target.column", "segments")

    return problem


def start(client: TestClient, tmp_path: Path) -> dict[str, Any]:
    """
    音声と区間の問題を保存して, 問題から始める関数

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
    ml_quest.save_problem(segments_problem(write_talks(tmp_path / "talks")),
                          path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    started: dict[str, Any] = response.json()

    return started


def test_same_rule_as_ml_quest(tmp_path: Path) -> None:
    """
    正解が時間の区間の問題の見分け方が, ML-Quest の is_segments_target と
    同じ答えになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区間の問題, 正解の種類を文にした問題, 役割を生成にした問題, 見本のまま
    segments = segments_problem(write_talks(tmp_path / "talks"))
    text = ml_quest.answer(segments, f"{PART}.target.kind", "text")
    generate = ml_quest.answer(segments, f"{PART}.role", "generate")
    for problem in (segments, text, generate, example_problem(AUDIO_SAMPLE)):
        assert is_segments_problem(problem) == is_segments_target(problem)
    assert is_segments_problem(segments)


def test_start_segments_problem(client: TestClient, tmp_path: Path) -> None:
    """
    正解が時間の区間の問題を始めると, ML-Quest のレシピの下書き (区間を
    刻みにする手順と, 音声をそろえる秒) をそのまま保存し, 問題のカードに
    区間の列が出ることを確かめる関数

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
    # 区間の列を目的変数にした音声として登録する
    started = start(client, tmp_path)
    source = started["source"]
    assert source["kind"] == "audio"
    assert source["target"] == ml_eda.SEGMENTS_COLUMN

    # 保存したレシピは ML-Quest の下書きのまま
    draft = ml_quest.recipe_from(
        ml_quest.load_problem(tmp_path / "problem")
    )["recipe"]
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "none"
    assert recipe["target_steps"] == draft["target_steps"] == [
        {"op": "segment_frames"}
    ]
    assert recipe["item_steps"] == draft["item_steps"]
    last = recipe["item_steps"][-1]
    assert last["op"] == "pretrained_feature_extractor"
    assert last["seconds"] == 10
    # そろえる秒を音声の長さに合わせて変えるよう, 始めたときの通知に出る
    assert any("pretrained_feature_extractor の seconds" in note
               for note in started["notes"])

    # 始めた直後のレシピは, 食い違いも反映する差も無い. 問題のカードに
    # 区間の列が出る (書き出す前なので書き出したものは無い)
    url = f"/api/sources/{source['id']}/problem"
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert checked["conflicts"] == [] and checked["differs"] is False
    assert checked["target_segments"] == {
        "column": "segments", "exported": None
    }
    assert "target_text" not in checked

    # 区間を刻みにする手順を外すと, ML-Quest の注意が出る
    bare = {key: value for key, value in recipe.items()
            if key != "target_steps"}
    checked = client.post(f"{url}/check", json={"recipe": bare}).json()
    assert [item["level"] for item in checked["conflicts"]] == ["warning"]
    assert "segment_frames" in checked["conflicts"][0]["message"]

    # 既定のレシピも同じ下書き (始めた直後に変えた項目と数えない)
    default = client.get(f"{url}/recipe").json()["recipe"]
    assert default["target_steps"] == recipe["target_steps"]
    assert default["item_steps"] == recipe["item_steps"]

    # 区間の問題は正解が文の問題ではない
    listed = client.get("/api/sources").json()
    assert [item["problem_text"] for item in listed] == [False]


def test_segments_refused(client: TestClient, tmp_path: Path) -> None:
    """
    区間の表を置いていない音声のフォルダでは, 理由を添えて 422 で断り,
    音声でないデータは区間の正解を書けないとして断ることを確かめる関数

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
    # 区間の表の無い音声のフォルダ
    folder = write_talks(tmp_path / "plain", table=False)
    path = tmp_path / "problem"
    problem = segments_problem(folder, table=False)
    assert is_segments_problem(problem)
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    assert "区間の表 segments.csv がありません" in response.json()["detail"]

    # 表 (ML-Quest は表のデータの区間の問題を先に断るので, 確かめだけを試す)
    table = tmp_path / "rows.csv"
    table.write_text("a,segments\n1,x\n2,y\n", "utf-8")
    with pytest.raises(HTTPException) as caught:
        check_segments_start(ml_eda.load_data(table), table, "segments")
    assert caught.value.status_code == 422
    assert "正解が時間の区間の問題で使えるのは、音声のデータ" in str(
        caught.value.detail
    )


def test_segments_card_exported(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のプロジェクトへ書き出した後は, 問題のカードの区間の正解に書き
    出したものが出て, 壊れた dataset.yaml では出さずに確認を続けることを
    確かめる関数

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
    # 既製のモデルを読まないよう, 長さの統一で 2 秒にそろえて書き出し, 学習
    # のプロジェクトの書き出し先とする
    from ml_fathom import problems

    started = start(client, tmp_path)
    source_id = started["source"]["id"]
    recipe = client.get(f"/api/sources/{source_id}/recipe").json()
    recipe["item_steps"] = [
        {"op": "resample", "rate": RATE},
        {"op": "fix_length", "seconds": 2.0, "align": "start"},
    ]
    recipe["split"] = {"method": "random", "valid": 0.25, "test": 0.0,
                       "seed": 0}
    response = client.post(
        f"/api/sources/{source_id}/export",
        json={"recipe": recipe, "name": "talks"},
    )
    assert response.status_code == 200, response.text
    exported = response.json()["path"]
    monkeypatch.setattr(
        problems, "project_record",
        lambda problem: {"path": str(tmp_path), "dataset": exported},
    )
    monkeypatch.setattr(
        problems, "project_place", lambda record: {"state": "dataset"}
    )
    url = f"/api/sources/{source_id}/problem/check"
    card = client.post(url, json={"recipe": recipe}).json()["target_segments"]
    assert card == {
        "column": "segments",
        "exported": {"column": "segments", "classes": ["music", "talk"],
                     "step": 0.02, "seconds": 2.0, "frames": 100},
    }

    # 壊れた dataset.yaml では書き出したものを出さない (確認は止めない)
    (Path(exported) / "dataset.yaml").write_text("a: [", "utf-8")
    response = client.post(url, json={"recipe": recipe})
    assert response.status_code == 200, response.text
    assert response.json()["target_segments"]["exported"] is None
