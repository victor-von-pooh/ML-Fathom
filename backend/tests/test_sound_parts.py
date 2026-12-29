"""
長い録音を区間に分ける設定にしたときに, 学習用と検証用の分け方も録音ごとになることの
テスト
"""
import io
import wave
from pathlib import Path

import ml_eda
import ml_quest
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_eda.names import OPTION_NAMES
from test_file_pairs import RATE, client, codes  # noqa: F401
from test_problem_formula import save_formula, start

from ml_fathom.sound_parts import SECONDS_OPTION, fitted_split

# 録音 1 本の秒数
SECONDS = 1.0


def write_recordings(root: Path, count: int, sides: tuple = ("",)) -> Path:
    """
    同じ名前の録音を, フォルダごとに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    count: int
        録音の数
    sides: tuple = ("",)
        フォルダの名前

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for index in range(count):
        values = np.random.default_rng(index).integers(
            -9000, 9000, int(RATE * SECONDS)
        )
        for scale, side in enumerate(sides, 1):
            place = root / side / f"{index:03}.wav"
            place.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(place), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(RATE)
                stream.writeframes((values // scale).astype("<i2").tobytes())

    return root


def test_split_follows_recordings(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    保存したレシピのほかの手順を残したまま, 分割だけを録音ごとにし, 設定を外したら無
    作為に戻す. 書き出すと, 1 本の録音の区間は 1 つの分割に入る
    """
    root = write_recordings(tmp_path / "songs", 5)
    source = client.post("/api/sources", json={"path": str(root)}).json()
    place = f"/api/sources/{source['id']}"
    recipe = client.get(f"{place}/recipe").json()
    assert recipe["split"]["method"] == "random"
    recipe["item_steps"] = [{"op": "mix_channels", "channels": 1}]
    recipe["split"] |= {"valid": 0.4, "seed": 3}
    client.put(f"{place}/recipe", json={"recipe": recipe})
    saved = client.get(f"{place}/recipe").json()

    changed = client.patch(place, json={"options": {SECONDS_OPTION: "0.25"}})
    assert changed.status_code == 200, changed.text
    assert "split_sounds" in codes(client, source["id"])
    recipe = client.get(f"{place}/recipe").json()
    assert recipe["split"] == {
        "method": "group", "column": "file", "valid": 0.4, "test": 0.0,
        "seed": 3
    }
    assert recipe["item_steps"] == saved["item_steps"]
    result = client.post(f"{place}/export", json={
        "recipe": recipe, "name": "parts", "overwrite": False
    })
    assert result.status_code == 200, result.text
    dataset = ml_eda.load_dataset(result.json()["path"])
    assert dataset.materials("train")["x"].shape == (12, 1, int(RATE * 0.25))
    assert dataset.materials("valid")["x"].shape == (8, 1, int(RATE * 0.25))

    # 1 件の音は, その区間だけを聞ける
    whole, part = [
        np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
        for stream in (
            wave.open(str(root / "000.wav")), wave.open(io.BytesIO(
                client.get(f"{place}/items/1/audio").content
            ))
        )
    ]
    assert np.abs(part.astype(int) - whole[RATE // 4:RATE // 2]).max() <= 1

    # 秒数だけを変えても, 分割は替わらない. 外すと, 無くなった列を使わない
    client.patch(place, json={"options": {SECONDS_OPTION: "0.5"}})
    assert client.get(f"{place}/recipe").json()["split"] == recipe["split"]
    client.patch(place, json={"options": {}})
    assert client.get(f"{place}/recipe").json() == saved


def test_split_follows_reading_of_problem(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    問題の設定で区間に分ける読み方に変えて分析に戻ると, 読み直したときに, 保存したレ
    シピの分割も録音ごとになる. 気付きと通知の文と, 実際の分割が食い違わない
    """
    root = write_recordings(tmp_path / "songs", 6, ("mix", "voice"))
    path = save_formula(tmp_path, {
        "names": "D: モデル audio -> voice と同じ",
        "terms": "差: mean(abs(D(audio) - voice))"
    }, root)
    place = f"/api/sources/{start(client, path)['source']['id']}"
    recipe = client.get(f"{place}/recipe").json()
    assert recipe["split"]["method"] == "random"
    recipe["split"]["valid"] = 0.4
    client.put(f"{place}/recipe", json={"recipe": recipe})

    problem = ml_quest.load_problem(path / "problem.yaml")
    whole = dict(problem["data"]["options"])
    for options, method, words in [
        ({**whole, SECONDS_OPTION: 0.25}, "group",
         "録音を短い区間に分ける読み方に変わったので、分割を「無作為」から「グループご"
         "と」 (列 file) に変えました。"),
        ({**whole, SECONDS_OPTION: 0.5}, "group", None),
        (whole, "random",
         "録音を区間に分けない読み方に変わったので、分割を「グループごと」 (列 file) "
         "から「無作為」に変えました。")
    ]:
        problem["data"]["options"] = options
        ml_quest.save_problem(problem, path)
        assert client.get(f"{place}/problem/reading").json()["changed"]
        reread = client.post(f"{place}/problem/reread")
        assert reread.status_code == 200, reread.text
        change = reread.json()["split"]
        assert (change and change["note"]) == words
        split = client.get(f"{place}/recipe").json()["split"]
        assert split["method"] == method and split["valid"] == 0.4
        assert ("file" in split.values()) == (method == "group")


@pytest.mark.parametrize("count, wanted", [
    (3, {"method": "group", "column": "file"}),
    (2, {"method": "time", "time": "frame"})
])
def test_first_recipe_splits_by_recording(
    count: int, wanted: dict, client: TestClient,  # noqa: F811
    tmp_path: Path
) -> None:
    """
    保存していないときの初めのレシピも, 録音ごとに分ける. 録音が 2 本までなら, 時刻の
    後ろを検証用にする. 組の相手は, これまでどおり初めから入れる
    """
    root = write_recordings(tmp_path / "songs", count, ("mix", "voice"))
    source = client.post("/api/sources", json={
        "path": str(root),
        "options": {"folders": "pair", SECONDS_OPTION: 0.25}
    }).json()
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert {key: recipe["split"][key] for key in wanted} == wanted
    assert [item["column"] for item in recipe["materials"]] == ["voice"]


@pytest.mark.parametrize("split, recommended, columns, method", [
    # 使う人が決めたまとめ方と, 分けないと決めた課題
    ({"method": "group", "column": "speaker"}, {"method": "group"},
     ["speaker"], "group"),
    ({"method": "none"}, {"method": "group", "column": "file"}, ["file"],
     "none"),
    # 録音を分けなくしても, 残っている列でのまとめ方は変えない
    ({"method": "group", "column": "speaker"}, None, ["speaker"], "group"),
    ({"method": "time", "time": "frame"}, None, ["path"], "random"),
])
def test_only_unfit_splits_change(
    split: dict, recommended: dict, columns: list, method: str
) -> None:
    """
    合わない分割だけを替える
    """
    fitted = fitted_split(split, recommended, columns)
    assert fitted["method"] == method
    if method != "random":
        assert fitted == split


def test_option_name_is_the_one_of_ml_eda() -> None:
    """
    設定の名前が ML-EDA と同じ
    """
    assert SECONDS_OPTION in OPTION_NAMES
