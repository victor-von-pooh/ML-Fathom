"""
画像や音声と一緒に置いた表 (metadata.csv) の列を, 学習の材料に足せるかを
返すことのテスト
"""
from pathlib import Path
from typing import Any, Optional

import ml_eda
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from voice_sample import COUNT, voice_table, write_voices

from ml_fathom.app import create_app
from ml_fathom.beside import beside_columns, column_uses, read_values

# テストで使うトークン
TOKEN = "test-token"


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


@pytest.fixture(scope="module")
def voices(tmp_path_factory: pytest.TempPathFactory) -> ml_eda.Data:
    """
    表を一緒に置いた音声のデータを読み込む関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    data: ml_eda.Data
        読み込んだデータ (テストの中で書き換えない)
    """
    data = ml_eda.load_data(
        write_voices(tmp_path_factory.mktemp("beside") / "voices")
    )

    return data


@pytest.fixture(scope="module")
def columns(voices: ml_eda.Data) -> dict[str, dict[str, Any]]:
    """
    「話し方」を正解にして, 表の列を分析する関数

    Parameters
    ----------
    voices: ml_eda.Data
        音声のデータ

    Returns
    ----------
    columns: dict[str, dict[str, Any]]
        列の名前ごとの beside_columns の結果
    """
    columns = {
        item["name"]: item for item in beside_columns(voices, "話し方", [])
    }

    return columns


def codes_of(column: dict[str, Any]) -> list[str]:
    """
    列の知らせの種類を返す関数

    Parameters
    ----------
    column: dict[str, Any]
        beside_columns の結果の 1 列

    Returns
    ----------
    codes: list[str]
        知らせの種類
    """
    codes = [note["code"] for note in column["notes"]]

    return codes


def test_columns_listed(columns: dict[str, dict[str, Any]]) -> None:
    """
    表の列だけを表の順に返し, 音声を分析して作った列 (秒数など) と, 音声の
    場所の列を混ぜないことを確かめる関数

    Parameters
    ----------
    columns: dict[str, dict[str, Any]]
        表の列の分析

    Returns
    ----------
    None
    """
    assert list(columns) == [
        name for name in voice_table().columns if name != "file_name"
    ]


@pytest.mark.parametrize(("name", "uses", "to"), [
    ("声の高さ", ["number"], "float"),
    # 値の種類の少ない整数は, 数としても種類としても使える
    ("段階", ["number", "category"], "float"),
    ("揺れ", ["number"], "float"),
    ("部屋", ["category"], None),
    ("感想", ["text"], None),
    ("別名の答え", ["category"], None),
    ("人数", ["category"], None),
    ("録音日", ["number"], "datetime"),
])
def test_column_use(
    columns: dict[str, dict[str, Any]], name: str, uses: list[str],
    to: Optional[str]
) -> None:
    """
    全て文字で読む表の列を, 数, 種類, 文, 日時に見分けて, 要る型の変換を
    添えることを確かめる関数

    Parameters
    ----------
    columns: dict[str, dict[str, Any]]
        表の列の分析
    name: str
        列の名前
    uses: list[str]
        使い方の候補
    to: Optional[str]
        変換した後の型 (変換しなければ None)

    Returns
    ----------
    None
    """
    column = columns[name]
    assert column["reason"] is None
    assert column["uses"] == uses
    assert (column["cast"] or {}).get("to") == to
    if to is not None:
        assert column["cast"]["columns"] == [name]
    # 1 件ごとの前処理は, 文の材料だけにかける
    assert bool(column["text_steps"]) is ("text" in uses)


@pytest.mark.parametrize(("name", "word"), [
    ("話し方", "正解の列"), ("収録機", "同じ値"), ("備考", "1 つも無い"),
    ("月日", "日時の読み方が 1 つに決まらない"),
])
def test_column_refused(
    columns: dict[str, dict[str, Any]], name: str, word: str
) -> None:
    """
    正解の列と, 足しても使えない列は, 理由を添えて選べなくすることを
    確かめる関数

    Parameters
    ----------
    columns: dict[str, dict[str, Any]]
        表の列の分析
    name: str
        列の名前
    word: str
        理由の文に入る言葉

    Returns
    ----------
    None
    """
    column = columns[name]
    assert word in column["reason"]
    assert column["uses"] == [] and column["notes"] == []
    assert column["text_steps"] == []


def test_column_notes(columns: dict[str, dict[str, Any]]) -> None:
    """
    正解とほぼ 1 対 1 の列, 1 件ごとに違う列, 半分が欠けた列, 数でない値の
    混ざった列に, 足す前に読む知らせが付くことを確かめる関数

    Parameters
    ----------
    columns: dict[str, dict[str, Any]]
        表の列の分析

    Returns
    ----------
    None
    """
    assert codes_of(columns["別名の答え"]) == ["target_leak"]
    assert "話し方" in columns["別名の答え"]["notes"][0]["message"]
    assert codes_of(columns["感想"]) == ["id_like"]
    # 文かもしれない列には, 足してよい場合も伝える
    assert "このまま足せます" in columns["感想"]["notes"][0]["message"]
    assert codes_of(columns["揺れ"]) == ["high_missing"]
    assert "50%" in columns["揺れ"]["notes"][0]["message"]
    assert codes_of(columns["人数"]) == ["mixed_numbers"]
    assert "1 件" in columns["人数"]["notes"][0]["message"]
    assert "不明" in columns["人数"]["notes"][0]["message"]
    for name in ("声の高さ", "部屋", "段階"):
        assert columns[name]["notes"] == []


def test_number_id_note() -> None:
    """
    1 件ごとに違う整数の列に, 番号ではないかを尋ねる知らせが付き, 足すこと
    はできることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    data = ml_eda.Data(
        kind="audio",
        frame=pd.DataFrame({
            "番号": [str(1000 + number) for number in range(COUNT)]
        }),
        source={"metadata": {"columns": ["番号"]}}
    )
    [column] = beside_columns(data, None, [])
    assert column["uses"] == ["number"] and column["reason"] is None
    assert codes_of(column) == ["id_like"]
    # 番号に, 感想のような文なら足せるとは言わない
    assert "感想" not in column["notes"][0]["message"]
    assert "値を覚えるだけ" in column["notes"][0]["message"]


def test_leak_follows_target(voices: ml_eda.Data) -> None:
    """
    正解を決めていなければ正解の漏れを知らせず, 別の列を正解にすると, その
    列が選べなくなることを確かめる関数

    Parameters
    ----------
    voices: ml_eda.Data
        音声のデータ

    Returns
    ----------
    None
    """
    found = {item["name"]: item for item in beside_columns(voices, None, [])}
    assert found["話し方"]["reason"] is None
    assert codes_of(found["別名の答え"]) == []

    found = {item["name"]: item
             for item in beside_columns(voices, "別名の答え", ["部屋"])}
    assert "正解の列" in found["別名の答え"]["reason"]
    # 正解の音声を指す列も, 正解
    assert "正解の列" in found["部屋"]["reason"]
    assert codes_of(found["話し方"]) == ["target_leak"]


def test_missing_counted_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    分析が見本で数えた欠けた値を, 全ての行で数え直すことを確かめる関数

    見本に入らなかった 1 件の欠けを見逃すと, 埋める手順の無いレシピになる

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        分析の差し替え

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"高さ": ["1.5", "2.5", "", "4.5"] * 10})
    frame["高さ"] = frame["高さ"].replace("", None)
    data = ml_eda.Data(
        kind="audio", frame=frame, source={"metadata": {"columns": ["高さ"]}}
    )
    whole = ml_eda.profile

    def sampled(data: ml_eda.Data, **options: Any) -> dict[str, Any]:
        """
        欠けた値を見逃した分析の結果を返す関数

        Parameters
        ----------
        data: ml_eda.Data
            データ
        **options: Any
            分析の引数

        Returns
        ----------
        result: dict[str, Any]
            欠けた値を 0 件にした分析の結果
        """
        result: dict[str, Any] = whole(data, **options)
        for info in result["columns"].values():
            info.update(missing=0, missing_ratio=0.0)

        return result

    monkeypatch.setattr(ml_eda, "profile", sampled)
    [column] = beside_columns(data, None, [])
    assert column["info"]["missing"] == 10
    assert column["info"]["missing_ratio"] == 0.25


def test_pair_columns_left_out(voices: ml_eda.Data) -> None:
    """
    組の相手のファイルを指す列は, 画面の別の欄で選ぶので返さないことを確か
    める関数

    Parameters
    ----------
    voices: ml_eda.Data
        音声のデータ

    Returns
    ----------
    None
    """
    data = ml_eda.Data(
        kind="audio", frame=voices.frame,
        source={**voices.source, "paired_files": [{"column": "部屋"}],
                "paired_arrays": [{"column": "感想"}]}
    )
    names = [item["name"] for item in beside_columns(data, None, [])]
    assert "声の高さ" in names
    assert "部屋" not in names and "感想" not in names


@pytest.mark.parametrize("kind", ["table", "text", "pointcloud", "array"])
def test_other_kinds_empty(voices: ml_eda.Data, kind: str) -> None:
    """
    画像でも音声でもないデータでは, 空を返すことを確かめる関数

    Parameters
    ----------
    voices: ml_eda.Data
        音声のデータ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    data = ml_eda.Data(kind=kind, frame=voices.frame, source=voices.source)
    assert beside_columns(data, None, []) == []


def test_read_values_strict() -> None:
    """
    数に読めない値や無限大が混ざった列を, 数にしないことを確かめる関数

    数にすると, 読めない値は書いてあったのに欠けた値になる

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for texts in (["1", "2", "不明"], ["1", "2", "inf"]):
        values = pd.Series(texts)
        read, cast, reason = read_values("値", values)
        assert cast is None and reason is None
        assert read.equals(values)

    # 欠けた値は欠けたまま, 数に読む
    read, cast, _ = read_values("値", pd.Series(["1", None, "3"]))
    assert cast == {"op": "cast", "columns": ["値"], "to": "float"}
    assert read.isna().tolist() == [False, True, False]


def test_many_values_as_text() -> None:
    """
    値の種類が多い種類の列は, 文としても使えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    few = pd.Series([f"店{number % 20}" for number in range(100)])
    many = pd.Series([f"店{number % 21}" for number in range(100)])
    assert column_uses("categorical", few) == ["category"]
    assert column_uses("categorical", many) == ["category", "text"]
    assert column_uses("other", pd.Series([[1], [2]])) == []


def test_drafting_findings() -> None:
    """
    初めの手順を決める気付き (一部だけ大きな値と, 表記のゆれ) を, その列に
    だけ添えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    data = ml_eda.Data(
        kind="image",
        frame=pd.DataFrame({
            "値段": [str(2 ** (number % 20)) for number in range(200)],
            "町": [("Tokyo", "tokyo", "osaka")[number % 3]
                  for number in range(200)],
        }),
        source={"metadata": {"columns": ["値段", "町"]}}
    )
    price, town = beside_columns(data, None, [])
    assert [item["code"] for item in price["findings"]] == ["skewed"]
    assert [item["code"] for item in town["findings"]] == ["mixed_forms"]


def test_steps_run(
    voices: ml_eda.Data, columns: dict[str, dict[str, Any]]
) -> None:
    """
    返した型の変換と 1 件ごとの前処理が, そのまま ML-EDA のレシピとして動く
    ことを確かめる関数

    Parameters
    ----------
    voices: ml_eda.Data
        音声のデータ
    columns: dict[str, dict[str, Any]]
        表の列の分析

    Returns
    ----------
    None
    """
    recipe = {
        "format_version": 1, "target": "話し方", "task": "classification",
        "steps": [columns["声の高さ"]["cast"], columns["録音日"]["cast"],
                  {"op": "datetime_parts", "columns": ["録音日"],
                   "parts": ["month", "day"]}],
        "item_steps": [{"op": "fix_length", "seconds": 0.1}],
        "materials": [
            {"name": "columns", "kind": "table",
             "columns": ["声の高さ", "録音日"]},
            {"name": "text", "kind": "text", "column": "感想",
             "item_steps": columns["感想"]["text_steps"]},
        ],
        "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
    }
    prepared = ml_eda.prepare(voices, recipe)
    train = prepared.frames["train"]
    assert pd.api.types.is_float_dtype(train["声の高さ"])
    assert train["録音日_day"].between(1, 28).all()


def test_beside_api(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    API が列の分析を返し, 同じデータでは覚えた結果を使い, 正解の列を変える
    と分析し直すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        数えるための差し替え

    Returns
    ----------
    None
    """
    root = write_voices(tmp_path / "voices")
    source = client.post("/api/sources", json={"path": str(root)}).json()
    url = f"/api/sources/{source['id']}"
    client.patch(url, json={"target": "話し方"})
    calls: list[Optional[str]] = []

    def counted(
        data: ml_eda.Data, target: Optional[str], answers: list[str]
    ) -> list[dict[str, Any]]:
        """
        正解の列を記録して, 列を分析する関数

        Parameters
        ----------
        data: ml_eda.Data
            データ
        target: Optional[str]
            正解の列
        answers: list[str]
            正解の音声の列

        Returns
        ----------
        found: list[dict[str, Any]]
            beside_columns の結果
        """
        calls.append(target)
        found = beside_columns(data, target, answers)

        return found

    monkeypatch.setattr("ml_fathom.api.beside_columns", counted)
    first = client.get(f"{url}/beside")
    assert first.status_code == 200, first.text
    found = {item["name"]: item for item in first.json()["columns"]}
    assert found["声の高さ"]["uses"] == ["number"]
    assert found["話し方"]["uses"] == []
    assert client.get(f"{url}/beside").json() == first.json()
    assert calls == ["話し方"]

    # 分析の概要に, 画面が表の有る無しを見る列の名前が入る
    summary = client.get(f"{url}/profile").json()["summary"]
    assert "声の高さ" in summary["source"]["metadata"]["columns"]

    changed = client.patch(url, json={"target": "部屋"})
    assert changed.status_code == 200, changed.text
    found = {item["name"]: item
             for item in client.get(f"{url}/beside").json()["columns"]}
    assert calls == ["話し方", "部屋"]
    assert "正解の列" in found["部屋"]["reason"]


def test_beside_api_without_table(
    client: TestClient, tmp_path: Path
) -> None:
    """
    表を置いていない音声では空を, 登録していないデータでは 404 を返すことを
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
    root = write_voices(tmp_path / "voices")
    (root / "metadata.csv").unlink()
    source = client.post("/api/sources", json={"path": str(root)}).json()
    response = client.get(f"/api/sources/{source['id']}/beside")
    assert response.status_code == 200
    assert response.json() == {"columns": []}
    assert client.get("/api/sources/none/beside").status_code == 404
