"""
正解が音声の問題 (役割が予測で, 正解の種類が音声. 雑音の除去など) を,
問題から始めて確かめ, 学習のプロジェクトへ書き出した正解の音声を問題の
カードに出すことのテスト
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

from ml_fathom.app import create_app
from ml_fathom.audio_target import check_audio_start

# テストで使うトークン
TOKEN = "test-token"

# 役割の場所
PART = ml_quest.PART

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


def write_sounds(root: Path, missing: int = 0) -> Path:
    """
    雑音の入った音声と雑音の無い正解の音声 12 組と, 正解の表のフォルダを
    作る関数

    Parameters
    ----------
    root: Path
        作るフォルダ
    missing: int = 0
        正解の表で, 置いていない正解の音声を指す行の数

    Returns
    ----------
    root: Path
        noisy/ と clean/ の 0.5 秒の WAV と, metadata.csv (file_name に雑音
        の入った音声, clean に正解の音声のフォルダからの場所) のフォルダ
    """
    # 正解は音の高さを変えた正弦波, 雑音は決まった種の正規分布
    for name in ("noisy", "clean"):
        (root / name).mkdir(parents=True)
    generator = np.random.default_rng(0)
    times = np.arange(RATE // 2) / RATE
    rows = ["file_name,clean"]
    for number in range(12):
        clean = 0.3 * np.sin(2 * np.pi * (200 + 40 * number) * times)
        noisy = clean + 0.1 * generator.standard_normal(times.size)
        for name, values in (("noisy", noisy), ("clean", clean)):
            if name == "clean" and number < missing:
                continue
            with wave.open(str(root / name / f"{number}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(
                    np.round(np.clip(values, -1, 1) * 32767)
                    .astype("<i2").tobytes()
                )
        rows.append(f"noisy/{number}.wav,clean/{number}.wav")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n", "utf-8")

    return root


def audio_problem(data: Path) -> dict[str, Any]:
    """
    正解の種類と出力の形が音声で, 列 clean を正解にした問題の設定を作る
    関数

    Parameters
    ----------
    data: Path
        入れるデータ

    Returns
    ----------
    problem: dict[str, Any]
        一から学ぶ, 指標が SI-SDR の雑音の除去の問題の設定
    """
    columns = [str(name) for name in ml_eda.load_data(data).frame.columns]
    problem = example_problem("解約の引き止め")
    for key, value in [
        ("information.columns", columns),
        (f"{PART}.target.kind", "audio"), (f"{PART}.output", "audio"),
    ]:
        problem = ml_quest.answer(problem, key, value)
    problem = ml_quest.attach_data(problem, data)
    for key, value in [
        (f"{PART}.target.column", "clean"),
        ("information.known", [name for name in columns if name != "clean"]),
        ("information.forbidden", []), (f"{PART}.method", "scratch"),
        (f"{PART}.evaluation.metric", "si_sdr"),
    ]:
        problem = ml_quest.answer(problem, key, value)

    return problem


def start(client: TestClient, tmp_path: Path) -> dict[str, Any]:
    """
    雑音の除去の問題を保存して, 問題から始める関数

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
    ml_quest.save_problem(audio_problem(write_sounds(tmp_path / "sounds")),
                          path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    started: dict[str, Any] = response.json()

    return started


def test_start_audio_problem(client: TestClient, tmp_path: Path) -> None:
    """
    正解が音声の問題を始めると, ML-Quest のレシピの下書き (正解の音声を
    入力にそろえる手順, 正解の音声ごとの分割, 4 秒にそろえる前処理) を
    そのまま保存し, 問題のカードに正解の音声の列と数が出ることを確かめる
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
    # 列 clean を目的変数にした音声として登録する. 正解の音声は入力の件に
    # ならない
    started = start(client, tmp_path)
    source = started["source"]
    assert source["kind"] == "audio"
    assert source["target"] == "clean"

    # 保存したレシピは ML-Quest の下書きのまま
    draft = ml_quest.recipe_from(
        ml_quest.load_problem(tmp_path / "problem")
    )["recipe"]
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "none"
    assert recipe["target_steps"] == draft["target_steps"] == [
        {"op": "align_audio"}
    ]
    assert recipe["item_steps"] == draft["item_steps"]
    assert recipe["item_steps"][-1] == {"op": "fix_length", "seconds": 4}
    assert (recipe["split"]["method"], recipe["split"]["column"]) == (
        "group", "clean"
    )
    # 正解の音声ごとに分けることと, そろえる秒が, 始めたときの通知に出る
    assert any("正解の音声ごとに分けます" in note
               for note in started["notes"])
    assert any("4 秒" in note for note in started["notes"])

    # 分析の結果の概要に正解の音声の列が出て, 気付きに外した数が出る
    profile = client.get(f"/api/sources/{source['id']}/profile").json()
    assert profile["summary"]["target_audio_columns"] == ["clean"]
    assert profile["summary"]["rows"] == 12
    codes = [item["code"] for item in profile["findings"]]
    assert "target_audio_items" in codes

    # 始めた直後のレシピは, 食い違いも反映する差も無い. 問題のカードに
    # 正解の音声の列と数が出る (書き出す前なので書き出したものは無い)
    url = f"/api/sources/{source['id']}/problem"
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert checked["conflicts"] == [] and checked["differs"] is False
    assert checked["target_audio"] == {
        "column": "clean", "files": 12, "missing": 0, "exported": None
    }
    assert "target_text" not in checked
    assert "target_segments" not in checked

    # 正解の音声をそろえる手順を外すと, ML-Quest の注意が出る
    bare = {key: value for key, value in recipe.items()
            if key != "target_steps"}
    checked = client.post(f"{url}/check", json={"recipe": bare}).json()
    assert [item["level"] for item in checked["conflicts"]] == ["warning"]
    assert "align_audio" in checked["conflicts"][0]["message"]

    # 既定のレシピも同じ下書き (始めた直後に変えた項目と数えない)
    default = client.get(f"{url}/recipe").json()["recipe"]
    assert default["target_steps"] == recipe["target_steps"]
    assert default["item_steps"] == recipe["item_steps"]


def test_audio_refused(client: TestClient, tmp_path: Path) -> None:
    """
    正解の音声を指す列の無い音声のフォルダと, 音声でないデータと, 正解の
    音声を指さない目的変数を, 理由を添えて 422 で断ることを確かめる関数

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
    # 正解の表の無い音声のフォルダ (ML-Quest は列を確かめずに入れられる)
    folder = write_sounds(tmp_path / "plain")
    (folder / "metadata.csv").unlink()
    with pytest.raises(HTTPException) as caught:
        check_audio_start(ml_eda.load_data(folder), folder, "clean")
    assert caught.value.status_code == 422
    assert "正解の音声を指す列がありません" in str(caught.value.detail)

    # 表のデータ
    table = tmp_path / "rows.csv"
    table.write_text("a,clean\n1,x\n2,y\n", "utf-8")
    with pytest.raises(HTTPException) as caught:
        check_audio_start(ml_eda.load_data(table), table, "clean")
    assert "正解が音声の問題で使えるのは、音声のデータ" in str(
        caught.value.detail
    )

    # 正解の音声を指さない目的変数
    sounds = write_sounds(tmp_path / "sounds")
    with pytest.raises(HTTPException) as caught:
        check_audio_start(ml_eda.load_data(sounds), sounds, "channels")
    assert "正解の音声を指す列は clean です" in str(caught.value.detail)

    # 正解の表の無いフォルダで保存した問題も, 始めると 422 で断る
    problem = audio_problem(sounds)
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    (sounds / "metadata.csv").unlink()
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422, response.text
    assert "正解の音声を指す列がありません" in response.json()["detail"]


def test_audio_card_exported(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のプロジェクトへ書き出した後は, 問題のカードの正解の音声に書き
    出したもの (チャンネル数と標本の数) が出て, 見つからない音声を指す
    行の数も出ることを確かめる関数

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
    # 始めたレシピのまま書き出し, 学習のプロジェクトの書き出し先とする
    from ml_fathom import problems

    started = start(client, tmp_path)
    source_id = started["source"]["id"]
    recipe = client.get(f"/api/sources/{source_id}/recipe").json()
    response = client.post(
        f"/api/sources/{source_id}/export",
        json={"recipe": recipe, "name": "sounds"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    # 書き出しの結果の手がかりにも正解の音声が出る (16 kHz を 4 秒)
    assert result["hints"]["target_audio"] == {
        "column": "clean", "channels": 1, "samples": 64000
    }
    assert result["hints"]["outputs"] == 1
    monkeypatch.setattr(
        problems, "project_record",
        lambda problem: {"path": str(tmp_path), "dataset": result["path"]},
    )
    monkeypatch.setattr(
        problems, "project_place", lambda record: {"state": "dataset"}
    )
    url = f"/api/sources/{source_id}/problem/check"
    card = client.post(url, json={"recipe": recipe}).json()["target_audio"]
    assert card == {
        "column": "clean", "files": 12, "missing": 0,
        "exported": {"column": "clean", "channels": 1, "samples": 64000},
    }

    # 壊れた dataset.yaml では書き出したものを出さない (確認は止めない)
    (Path(result["path"]) / "dataset.yaml").write_text("a: [", "utf-8")
    response = client.post(url, json={"recipe": recipe})
    assert response.status_code == 200, response.text
    assert response.json()["target_audio"]["exported"] is None


def test_missing_target_audio(client: TestClient, tmp_path: Path) -> None:
    """
    見つからない正解の音声を指す行があれば, 気付きと問題のカードにその
    行の数が出ることを確かめる関数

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
    folder = write_sounds(tmp_path / "sounds", missing=2)
    path = tmp_path / "problem"
    ml_quest.save_problem(audio_problem(folder), path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]
    profile = client.get(f"/api/sources/{source['id']}/profile").json()
    found = [item for item in profile["findings"]
             if item["code"] == "missing_target_audio"]
    assert len(found) == 1 and found[0]["severity"] == "warning"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    url = f"/api/sources/{source['id']}/problem/check"
    card = client.post(url, json={"recipe": recipe}).json()["target_audio"]
    assert (card["files"], card["missing"]) == (10, 2)
