"""
正解が文の問題 (役割が予測か生成で, 正解の種類が文) を, 問題から始めて
反映し, 正解の文の手順で書き出すことのテスト
"""
import sys
import types
from pathlib import Path
from typing import Any

import ml_quest
import numpy as np
import pandas as pd
import pytest
import soundfile
import yaml
from fastapi.testclient import TestClient
from ml_eda import targetprep, textunits
from ml_quest import example_problem
from ml_quest.problem import set_value
from PIL import Image

from ml_fathom.app import create_app
from ml_fathom.store import SourceStore

# テストで使うトークン
TOKEN = "test-token"

# 役割の場所
PART = ml_quest.PART

# 入力の文の列の問い
TEXT_COLUMN = "information.text_column"

# 音声の問題の見本 (学習済みの重みを元に学ぶ)
AUDIO_SAMPLE = "話した数字の聞き分け (学習済みの重みを元に学ぶ)"


class FakeTokenizer:
    def __init__(self) -> None:
        # 語から番号 (0 は詰め物, 1 は始まり, 2 は終わり, 3 は知らない語)
        self.vocab = {"[PAD]": 0, "<s>": 1, "</s>": 2, "[UNK]": 3,
                      "hello": 4, "world": 5}
        self.vocab.update({str(digit): 10 + digit for digit in range(10)})
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.all_special_ids = [0, 1, 2, 3]
        self.unk_token_id = 3
        self.model_max_length = 64

    def __len__(self) -> int:
        """
        語彙の数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        size: int
            語彙の数
        """
        # 語の表の数
        size = len(self.vocab)

        return size

    def __call__(
        self, text: str | None = None, text_target: str | None = None,
        add_special_tokens: bool = True
    ) -> dict[str, list[int]]:
        """
        文を, 始まりと終わりの番号を付けた番号の並びにする関数

        Parameters
        ----------
        text: str | None = None
            文
        text_target: str | None = None
            正解の側の文 (text の代わりに渡す. 番号の付け方は同じ)
        add_special_tokens: bool = True
            始まりと終わりの番号を付けるか

        Returns
        ----------
        encoded: dict[str, list[int]]
            input_ids
        """
        # 空白で区切り, 知らない語は 3
        words = str(text_target if text is None else text).split()
        ids = [self.vocab.get(word, 3) for word in words]
        encoded = {
            "input_ids": [1, *ids, 2] if add_special_tokens else ids
        }

        return encoded


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """
    transformers の代わりに偽の tokenizer を読み込ませたアプリのクライアン
    トを作る関数 (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    client: TestClient
        トークンを送るクライアント
    """
    # 偽の AutoTokenizer と, 空にした読み込みのキャッシュ (revision はハッ
    # シュに固定できたことにする)
    def from_pretrained(model: str, **kwargs: Any) -> FakeTokenizer:
        return FakeTokenizer()

    module = types.ModuleType("transformers")
    module.__version__ = "9.9.9"  # type: ignore
    module.AutoTokenizer = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(targetprep, "PREFIXED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})
    monkeypatch.setattr(
        textunits, "pinned_revision", lambda *args: "a" * 40
    )
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-fathom-token": TOKEN})

    return client


def write_speech(root: Path, count: int = 12) -> Path:
    """
    短い音声と, 正解の文を書いた metadata.csv のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        作る場所の親
    count: int = 12
        音声の数

    Returns
    ----------
    audio: Path
        音声のディレクトリ
    """
    # 0.1 秒の 16 kHz の無音と, 数字を読んだ文
    audio = root / "speech"
    audio.mkdir(parents=True)
    rows = []
    for number in range(count):
        soundfile.write(
            audio / f"a{number}.wav", np.zeros(1600, dtype="float32"), 16000
        )
        rows.append({"file_name": f"a{number}.wav",
                     "transcription": f"hello {number % 10}"})
    pd.DataFrame(rows).to_csv(audio / "metadata.csv", index=False)

    return audio


def text_problem(data: Path, role: str = "predict") -> dict[str, Any]:
    """
    音声の見本の問題を, 正解の種類が文の問題にしてデータを入れる関数

    Parameters
    ----------
    data: Path
        入れるデータ
    role: str = "predict"
        役割 (predict か generate)

    Returns
    ----------
    problem: dict[str, Any]
        正解の種類と出力が文の問題の設定
    """
    # 正解の種類と出力を文に変え, 文の指標にする. 予測では目的変数を問う
    # ので, 正解の文の列を答える (生成では問わず, データから決める)
    problem = ml_quest.attach_data(example_problem(AUDIO_SAMPLE), data)
    for key, value in [("role", role), ("target.kind", "text"),
                       ("output", "text"), ("evaluation.metric", "chrf")]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)
    if role == "predict":
        problem = ml_quest.answer(
            problem, f"{PART}.target.column", "transcription"
        )

    return problem


def start(client: TestClient, tmp_path: Path) -> tuple[dict[str, Any], Path]:
    """
    音声と正解の文の問題を保存して, 問題から始める関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    started: tuple[dict[str, Any], Path]
        始めた結果と, problem.yaml のディレクトリ
    """
    # 保存して始める
    path = tmp_path / "problem"
    ml_quest.save_problem(text_problem(write_speech(tmp_path)), path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    started = (response.json(), path)

    return started


def version(path: Path) -> str:
    """
    問題の設定のファイルの中身のハッシュ値を返す関数

    Parameters
    ----------
    path: Path
        problem.yaml のディレクトリ

    Returns
    ----------
    digest: str
        sha256 の 16 進
    """
    # 画面が確認で受け取るものと同じ
    import hashlib

    digest = hashlib.sha256((path / "problem.yaml").read_bytes()).hexdigest()

    return digest


def speech_recipe(target_steps: list[dict[str, Any]]) -> dict[str, Any]:
    """
    音声の長さをそろえ, 正解の文を番号にするレシピを作る関数

    Parameters
    ----------
    target_steps: list[dict[str, Any]]
        正解の文の手順

    Returns
    ----------
    recipe: dict[str, Any]
        タスクを決めない, 目的変数が transcription のレシピ
    """
    # 1 チャンネルの 0.1 秒にそろえる
    recipe = {
        "format_version": 1, "task": "none", "target": "transcription",
        "steps": [], "split": {"method": "random", "valid": 0.25,
                               "test": 0.25, "seed": 0},
        "item_steps": [{"op": "mix_channels", "channels": 1},
                       {"op": "fix_length", "seconds": 0.1}],
        "target_steps": target_steps,
    }

    return recipe


@pytest.mark.parametrize("role", ["predict", "generate"])
def test_start_text_problem(
    client: TestClient, tmp_path: Path, role: str
) -> None:
    """
    正解が文の問題を始めると, 正解の文の列を目的変数にし, タスクを決めない
    レシピを保存することを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    role: str
        役割

    Returns
    ----------
    None
    """
    # 予測でも生成でも始められる
    path = tmp_path / "problem"
    ml_quest.save_problem(
        text_problem(write_speech(tmp_path), role), path
    )
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    started = response.json()
    source = started["source"]
    assert source["kind"] == "audio" and source["target"] == "transcription"
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "none" and recipe["target"] == "transcription"
    if role == "predict":
        # 音声から文を出す組は, ML-Quest が勧める例と同じ学習済みのモデルで
        # 正解の文の手順を下書きに入れる
        assert recipe["target_steps"][0]["model"] == "openai/whisper-tiny"
    else:
        # 生成では手順を足すよう伝え, 正解の文の列はデータから決めて通知
        assert not recipe.get("target_steps")
        # テンプレートの「決まっていません」の通知は残さない
        assert any("正解の文の手順" in note for note in started["notes"])
        assert any("transcription" in note for note in started["notes"])
        assert not any("決まっていません" in note
                       for note in started["notes"])

    # 始めた直後のレシピは, 反映する差が無い (反映のボタンを出さない)
    checked = client.post(
        f"/api/sources/{source['id']}/problem/check", json={"recipe": recipe}
    ).json()
    assert checked["differs"] is False

    # 問題の一覧でも始められるものとして並ぶ
    default = client.get(
        f"/api/sources/{source['id']}/problem/recipe"
    ).json()["recipe"]
    assert default["task"] == "none"
    # 既定のレシピも正解の文の列を目的変数にする (始めた直後に変えた項目と
    # 数えない)
    assert default["target"] == "transcription"

    # 一覧のデータに, 正解が文の問題から始めたことが付く (画面が正解の文の
    # 列を分類と推定しないため)
    listed = client.get("/api/sources").json()
    assert [item["problem_text"] for item in listed] == [True]


def test_start_with_errors(client: TestClient, tmp_path: Path) -> None:
    """
    問題の確認にエラーがあっても, 他の役割と同じく通知にして始められる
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
    # 評価の指標を答えていない問題
    problem = text_problem(write_speech(tmp_path))
    problem = ml_quest.answer(problem, f"{PART}.evaluation.metric", None)
    assert any(item["level"] == "error" for item in ml_quest.check(problem))
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    assert any("直すところ" in note for note in response.json()["notes"])


def test_start_without_candidate(client: TestClient, tmp_path: Path) -> None:
    """
    正解の文の列を 1 つに決められなければ, 目的変数を空のまま始めて
    選ぶよう通知することを確かめる関数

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
    # 文の列が 2 つある
    audio = write_speech(tmp_path)
    table = pd.read_csv(audio / "metadata.csv")
    table["speaker"] = [f"s{k % 3}" for k in range(len(table))]
    table.to_csv(audio / "metadata.csv", index=False)
    path = tmp_path / "problem"
    ml_quest.save_problem(text_problem(audio, "generate"), path)
    started = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()
    assert started["source"]["target"] is None
    assert any("正解の文の列が決まっていません" in note
               for note in started["notes"])

    # 確認は正解の文の列が無いエラーを出す
    recipe = client.get(
        f"/api/sources/{started['source']['id']}/recipe"
    ).json()
    checked = client.post(
        f"/api/sources/{started['source']['id']}/problem/check",
        json={"recipe": recipe},
    ).json()
    assert any(item["level"] == "error" and "正解の文の列" in item["message"]
               for item in checked["conflicts"])


def test_table_refused(client: TestClient, tmp_path: Path) -> None:
    """
    表の行から文を出す正解が文の問題は, 理由を添えて 422 で断ることを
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
    # 数の列と文の列の表
    data = tmp_path / "rows.csv"
    pd.DataFrame({
        "x": range(30), "y": [k * 2 for k in range(30)],
        "summary": [f"row {k}" for k in range(30)],
    }).to_csv(data, index=False)
    problem = text_problem(data, "generate")
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "表の行から文を出す課題には使えません" in detail
    # 案内する問いの題は ML-Quest の今の題と同じ
    title = next(item["title"] for item in ml_quest.questions(problem)
                 if item["id"] == TEXT_COLUMN)
    assert f"「{title}」に答えてください" in detail


def test_text_pairs(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定で文の列を文として読む表は, 文として読み, 残る文の列を
    正解の文の列にすることを確かめる関数 (文と文の組)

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
    # 問いと答えの文の組
    data = tmp_path / "pairs.csv"
    pd.DataFrame({
        "question": [f"what is number {k} in the long list of items"
                     for k in range(40)],
        "answer": [f"it is the number {k}" for k in range(40)],
    }).to_csv(data, index=False)
    problem = text_problem(data, "generate")
    set_value(problem, "data.options", {"text_column": "question"})
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]
    assert source["kind"] == "text" and source["target"] == "answer"


def pairs_problem(root: Path) -> dict[str, Any]:
    """
    対訳の表を入れた, 入力の文の列に答えていない翻訳の問題を作る関数

    Parameters
    ----------
    root: Path
        表を書く場所

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定 (目的変数は translation)
    """
    # 原文が 2 つの書き方で並ぶ, 短い文の表
    data = root / "pairs.csv"
    pd.DataFrame({
        "kana": [f"かな{k}" for k in range(30)],
        "kanji": [f"漢字{k}" for k in range(30)],
        "translation": [f"word {k}" for k in range(30)],
    }).to_csv(data, index=False)
    problem = ml_quest.attach_data(example_problem(AUDIO_SAMPLE), data)
    for key, value in [("role", "predict"), ("target.kind", "text"),
                       ("output", "text"), ("evaluation.metric", "chrf"),
                       ("target.column", "translation")]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)

    return problem


def test_table_text_column(client: TestClient, tmp_path: Path) -> None:
    """
    対訳の表の翻訳の問題は, 問題の設定で答えた入力の文の列を文として読んで
    始まり, 答えを変えるか無くすと読み方の変更として見つかり, 読み直すと
    新しい列を読むことを確かめる関数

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
    # 入力の文の列に答えていなければ, その問いを挙げて断る
    problem = pairs_problem(tmp_path)
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    refused = client.post("/api/problems/start", json={"path": str(path)})
    assert refused.status_code == 422
    assert "入力の文の列はどれですか" in refused.json()["detail"]

    # 答えると, その列を文として読んで始まる
    problem = ml_quest.answer(problem, TEXT_COLUMN, "kana")
    ml_quest.save_problem(problem, path)
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]
    assert source["kind"] == "text" and source["target"] == "translation"
    assert source["options"]["text_column"] == "kana"
    url = f"/api/sources/{source['id']}/problem"
    assert client.get(f"{url}/reading").json() == {"changed": False}

    # 答えを変えると見つけ, 読み直すと新しい列を文として読む
    problem = ml_quest.answer(problem, TEXT_COLUMN, "kanji")
    ml_quest.save_problem(problem, path)
    assert client.get(f"{url}/reading").json() == {"changed": True}
    reread = client.post(f"{url}/reread")
    assert reread.status_code == 200, reread.text
    updated = reread.json()["source"]
    assert updated["kind"] == "text" and updated["target"] == "translation"
    assert updated["options"]["text_column"] == "kanji"
    assert client.get(f"{url}/reading").json() == {"changed": False}

    # 答えを消すと見つけ, 読み直しは, 答える問いを挙げて断る
    ml_quest.save_problem(ml_quest.answer(problem, TEXT_COLUMN, None), path)
    assert client.get(f"{url}/reading").json() == {"changed": True}
    refused = client.post(f"{url}/reread")
    assert refused.status_code == 422
    assert "入力の文の列はどれですか" in refused.json()["detail"]

    # 正解の種類を表の列に変え, その問いに答え終えた (入力の文の列を問わな
    # くなった) 場合も見つける
    changed = problem
    for key, value in [
        (f"{PART}.target.kind", "column"), (f"{PART}.output", "class"),
        (f"{PART}.task", "classification"),
        (f"{PART}.evaluation.metric", "accuracy"),
        ("information.known", ["kana", "kanji"]),
    ]:
        changed = ml_quest.answer(changed, key, value)
    ml_quest.save_problem(changed, path)
    assert client.get(f"{url}/reading").json() == {"changed": True}


def test_reading_mark_without_decided(
    client: TestClient, tmp_path: Path
) -> None:
    """
    問題の設定が決めた設定の名前 (decided) の無い, 前に保存した読み方の
    記録でも, 入力の文の列の答えの変更を見つけることを確かめる関数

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
    # 対訳の表の翻訳の問題から始め, 記録を前の形に戻す
    problem = ml_quest.answer(pairs_problem(tmp_path), TEXT_COLUMN, "kana")
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)
    started = client.post("/api/problems/start", json={"path": str(path)})
    source = started.json()["source"]
    mark = dict(source["problem_load"])
    assert mark.pop("decided") == ["text_column"]
    store = SourceStore(tmp_path / "home")
    store.update(source["id"], {"problem_load": mark})
    url = f"/api/sources/{source['id']}/problem/reading"

    # 同じ答えでは変わらず, 答えを変えると見つける
    assert client.get(url).json() == {"changed": False}
    ml_quest.save_problem(ml_quest.answer(problem, TEXT_COLUMN, "kanji"),
                          path)
    assert client.get(url).json() == {"changed": True}


def write_texts(root: Path, count: int = 12) -> tuple[Path, str]:
    """
    1 ファイル 1 文の元の文と, 訳した文を書いた metadata.csv のディレクトリ
    を作る関数 (翻訳)

    Parameters
    ----------
    root: Path
        作る場所の親
    count: int = 12
        文の数

    Returns
    ----------
    made: tuple[Path, str]
        文のディレクトリと, 正解の文の列の名前
    """
    # 日本語の文と, 英語の訳
    folder = root / "ja"
    folder.mkdir(parents=True)
    rows = []
    for number in range(count):
        (folder / f"t{number}.txt").write_text(
            f"これは {number} 番目の文です", encoding="utf-8"
        )
        rows.append({"file_name": f"t{number}.txt",
                     "english": f"hello {number % 10}"})
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)
    made = (folder, "english")

    return made


def write_images(root: Path, count: int = 12) -> tuple[Path, str]:
    """
    小さな画像と, 説明文を書いた metadata.csv のディレクトリを作る関数
    (画像の説明文)

    Parameters
    ----------
    root: Path
        作る場所の親
    count: int = 12
        画像の数

    Returns
    ----------
    made: tuple[Path, str]
        画像のディレクトリと, 正解の文の列の名前
    """
    # 明るさの違う 8 画素四方の画像と, 説明文
    folder = root / "images"
    folder.mkdir(parents=True)
    rows = []
    for number in range(count):
        Image.fromarray(
            np.full((8, 8, 3), number * 10, dtype="uint8")
        ).save(folder / f"i{number}.png")
        rows.append({"file_name": f"i{number}.png",
                     "caption": f"hello world {number % 10}"})
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)
    made = (folder, "caption")

    return made


@pytest.mark.parametrize(("writer", "kind", "item_op", "model"), [
    (write_texts, "text", "pretrained_tokenizer",
     "Helsinki-NLP/opus-mt-ja-en"),
    (write_images, "image", "pretrained_image_processor",
     "nlpconnect/vit-gpt2-image-captioning"),
])
def test_text_and_image_to_text(
    client: TestClient, tmp_path: Path, writer: Any, kind: str,
    item_op: str, model: str
) -> None:
    """
    文のフォルダの翻訳と画像のフォルダの説明文の問題で, 正解の文の列を
    問い, 始めると ML-Quest が勧める例の学習済みのモデルで正解の文の手順と
    1 件ごとの前処理が入ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    writer: Any
        データを作る関数
    kind: str
        読み込んだデータの種類
    item_op: str
        勧める例の 1 件ごとの前処理の手順
    model: str
        勧める例の学習済みのモデル

    Returns
    ----------
    None
    """
    # 予測で正解の種類と出力が文なら, 正解の文の列を問う
    data, column = writer(tmp_path)
    problem = ml_quest.attach_data(example_problem(AUDIO_SAMPLE), data)
    for key, value in [("role", "predict"), ("target.kind", "text"),
                       ("output", "text"), ("evaluation.metric", "chrf")]:
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)
    asked = [question["id"] for question in ml_quest.questions(problem)]
    assert f"{PART}.target.column" in asked
    problem = ml_quest.answer(problem, f"{PART}.target.column", column)
    path = tmp_path / "problem"
    ml_quest.save_problem(problem, path)

    # 始めると, 正解の文の列を目的変数にし, 勧める例の手順を下書きに入れる
    response = client.post("/api/problems/start", json={"path": str(path)})
    assert response.status_code == 201, response.text
    source = response.json()["source"]
    assert source["kind"] == kind and source["target"] == column
    recipe = client.get(f"/api/sources/{source['id']}/recipe").json()
    assert recipe["task"] == "none" and recipe["target"] == column
    assert recipe["target_steps"][0]["model"] == model
    assert recipe["item_steps"][-1] == {"op": item_op, "model": model}
    url = f"/api/sources/{source['id']}/problem/check"
    checked = client.post(url, json={"recipe": recipe}).json()
    assert checked["differs"] is False and checked["conflicts"] == []

    # 正解の文の手順のモデルが 1 件ごとの前処理と違えば注意する
    differ = {**recipe, "target_steps": [
        {"op": "pretrained_tokenizer", "model": "org/other", "length": 8}
    ]}
    checked = client.post(url, json={"recipe": differ}).json()
    assert [item["level"] for item in checked["conflicts"]] == ["warning"]
    assert model in checked["conflicts"][0]["message"]


def test_check_and_write(client: TestClient, tmp_path: Path) -> None:
    """
    正解の文の手順の無いレシピはエラーにし, 組むと反映でき, 反映した
    レシピから始め直せることを確かめる関数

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
    # 手順の無いレシピは, 正解の文の手順が無いエラー
    started, path = start(client, tmp_path)
    url = f"/api/sources/{started['source']['id']}/problem"
    empty = client.post(f"{url}/check", json={
        "recipe": speech_recipe([])
    }).json()
    assert any(item["level"] == "warning" and "pretrained_tokenizer" in
               item["message"] for item in empty["conflicts"])
    assert empty["target_text"] == {
        "column": "transcription", "planned": None, "exported": None
    }

    # 1 件ごとの前処理と違うモデルは注意 (止めない)
    step = {"op": "pretrained_tokenizer", "model": "org/fake", "length": 8}
    differ = speech_recipe([step])
    differ["item_steps"].append(
        {"op": "pretrained_feature_extractor", "model": "org/other"}
    )
    checked = client.post(f"{url}/check", json={"recipe": differ}).json()
    levels = {item["level"] for item in checked["conflicts"]}
    assert levels == {"warning"}
    assert "org/other" in checked["conflicts"][0]["message"]

    # 同じモデルでリビジョンがどちらもハッシュで違えば注意する (ブランチ
    # やタグとは比べられないので注意しない)
    pinned = speech_recipe([{**step, "revision": "b" * 40}])
    pinned["item_steps"].append({"op": "pretrained_feature_extractor",
                                 "model": "org/fake", "revision": "c" * 40})
    checked = client.post(f"{url}/check", json={"recipe": pinned}).json()
    assert [item["level"] for item in checked["conflicts"]] == ["warning"]
    assert f"リビジョン {'b' * 40}" in checked["conflicts"][0]["message"]
    pinned["item_steps"][-1]["revision"] = "main"
    checked = client.post(f"{url}/check", json={"recipe": pinned}).json()
    assert checked["conflicts"] == []

    # タスクを決めたレシピはエラー (正解の文の手順と一緒なら ML-EDA が
    # レシピの形のエラーにする)
    tasked = {**speech_recipe([]), "task": "classification"}
    checked = client.post(f"{url}/check", json={"recipe": tasked}).json()
    assert any("タスクを決めません" in item["message"]
               for item in checked["conflicts"])
    refused = client.post(f"{url}/check", json={
        "recipe": {**speech_recipe([step]), "task": "classification"}
    })
    assert refused.status_code == 422, refused.text
    assert "task: none" in refused.json()["detail"]

    # 組んだレシピは食い違いが無く, 反映できる
    recipe = speech_recipe([step])
    checked = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert checked["conflicts"] == [] and checked["differs"] is True
    assert checked["target_text"]["planned"]["model"] == "org/fake"
    written = client.post(f"{url}/write", json={
        "recipe": recipe, "version": version(path)
    })
    assert written.status_code == 200, written.text
    saved = yaml.safe_load((path / "problem.yaml").read_text("utf-8"))
    assert saved["data"]["recipe"]["target_steps"][0]["model"] == "org/fake"

    # 反映した後は差が無く, 始め直すと反映したレシピになる
    again = client.post(f"{url}/check", json={"recipe": recipe}).json()
    assert again["differs"] is False
    restarted = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()
    recipe_again = client.get(
        f"/api/sources/{restarted['source']['id']}/recipe"
    ).json()
    assert recipe_again["target_steps"][0]["model"] == "org/fake"


def test_info_and_length(client: TestClient, tmp_path: Path) -> None:
    """
    正解の文の手順の一覧と, 正解の文から勧める並びの長さを返すことを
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
    # 一覧は引数の上限付き
    info = client.get("/api/info").json()
    step = info["target_steps"][0]
    assert step["op"] == "pretrained_tokenizer"
    assert "audio" in step["kinds"] and step["limits"]["length"] == 65536

    # 最も長い文は始まり, 2 語, 終わりの 4 トークンなので 8
    started, _ = start(client, tmp_path)
    url = f"/api/sources/{started['source']['id']}/target_length"
    suggested = client.post(url, json={"model": "org/fake"}).json()
    assert suggested == {"count": 12, "longest": 4, "limit": 64, "over": 0,
                         "length": 8}

    # 言語を受け付けない tokenizer と, モデルの名前の無いときは 422
    refused = client.post(url, json={"model": "org/fake",
                                     "language": "japanese"})
    assert refused.status_code == 422, refused.text
    assert "付けられません" in refused.json()["detail"]
    assert client.post(url, json={"model": ""}).status_code == 422


def test_export_target_text(client: TestClient, tmp_path: Path) -> None:
    """
    正解の文の手順で書き出すと, 書き出しの結果に正解の文の列, tokenizer,
    先頭の番号, 長さが出ることを確かめる関数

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
    # 書き出しの結果のモデルを組むときの数
    started, _ = start(client, tmp_path)
    recipe = speech_recipe(
        [{"op": "pretrained_tokenizer", "model": "org/fake", "length": 8}]
    )
    response = client.post(
        f"/api/sources/{started['source']['id']}/export",
        json={"recipe": recipe, "name": "speech"},
    )
    assert response.status_code == 200, response.text
    hints = response.json()["hints"]
    assert hints["target_text"] == {
        "column": "transcription", "model": "org/fake",
        "revision": "a" * 40, "local": False, "length": 8, "prefix": [1],
        "language": None, "task": None, "vocabulary": 16,
    }

    # 上限を超える長さは送る前に 422
    over = speech_recipe(
        [{"op": "pretrained_tokenizer", "model": "org/fake",
          "length": 70000}]
    )
    response = client.post(
        f"/api/sources/{started['source']['id']}/export",
        json={"recipe": over, "name": "over"},
    )
    assert response.status_code == 422
    assert "正解の文の手順 1" in response.json()["detail"]


class CtcTokenizer(FakeTokenizer):
    def __call__(
        self, text: str | None = None, text_target: str | None = None,
        add_special_tokens: bool = True
    ) -> dict[str, list[int]]:
        """
        文を, 特別な番号を付けずに番号の並びにする関数 (CTC の tokenizer
        は始まりと終わりの番号を付けない)

        Parameters
        ----------
        text: str | None = None
            文
        text_target: str | None = None
            正解の側の文
        add_special_tokens: bool = True
            使わない (付ける番号が無い)

        Returns
        ----------
        encoded: dict[str, list[int]]
            input_ids
        """
        # 始まりと終わりの番号を除いた並び
        encoded = super().__call__(text, text_target, False)

        return encoded


def test_export_ctc_target(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定の architectures が ForCTC で終わる学習済みのモデルで正解の文を
    書き出すと, レシピに戻し方 ctc と空白の番号が残り, 先頭の番号が空に
    なることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        transformers の tokenizer と設定を CTC のものにする

    Returns
    ----------
    None
    """
    # CTC の tokenizer と, CTC の頭を持つモデルの設定
    module = sys.modules["transformers"]
    monkeypatch.setattr(module, "AutoTokenizer", types.SimpleNamespace(
        from_pretrained=lambda model, **kwargs: CtcTokenizer()
    ), raising=False)
    monkeypatch.setattr(module, "AutoConfig", types.SimpleNamespace(
        from_pretrained=lambda model, **kwargs: types.SimpleNamespace(
            architectures=["Wav2Vec2ForCTC"]
        )
    ), raising=False)
    started, _ = start(client, tmp_path)
    recipe = speech_recipe(
        [{"op": "pretrained_tokenizer", "model": "org/ctc", "length": 8}]
    )
    response = client.post(
        f"/api/sources/{started['source']['id']}/export",
        json={"recipe": recipe, "name": "ctc"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["hints"]["target_text"]["prefix"] == []
    fitted = yaml.safe_load(
        (Path(response.json()["path"]) / "recipe.yaml").read_text("utf-8")
    )
    state = fitted["target_steps"][-1]["state"]
    assert state["decoding"] == "ctc" and state["blank"] == 0
    assert state["eos"] is None


def test_export_unknown_tokens(client: TestClient, tmp_path: Path) -> None:
    """
    正解の文の多くが学習済みのモデルの語彙に無い文字になると, ML-EDA の直し方
    の文をそのまま 422 で返すことを確かめる関数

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
    # 偽の tokenizer の語彙に無い語だけの正解の文
    audio = write_speech(tmp_path)
    table = pd.read_csv(audio / "metadata.csv")
    table["transcription"] = [f"good morning {k}" for k in range(len(table))]
    table.to_csv(audio / "metadata.csv", index=False)
    path = tmp_path / "problem"
    ml_quest.save_problem(text_problem(audio), path)
    started = client.post(
        "/api/problems/start", json={"path": str(path)}
    ).json()
    recipe = speech_recipe(
        [{"op": "pretrained_tokenizer", "model": "org/fake", "length": 8}]
    )
    response = client.post(
        f"/api/sources/{started['source']['id']}/export",
        json={"recipe": recipe, "name": "unknown"},
    )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "学習済みのモデル org/fake の語彙に無い文字" in detail
    assert "正解の表の文を大文字にそろえてください" in detail


def test_card_exported(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のプロジェクトへ書き出した後は, 問題のカードの正解の文に書き出した
    ものが出て, 壊れた dataset.yaml では出さずに確認を続けることを確かめる
    関数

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
    # 書き出したデータセットを, 学習のプロジェクトの書き出し先とする
    from ml_fathom import problems

    started, _ = start(client, tmp_path)
    source_id = started["source"]["id"]
    recipe = speech_recipe(
        [{"op": "pretrained_tokenizer", "model": "org/fake", "length": 8}]
    )
    exported = client.post(
        f"/api/sources/{source_id}/export",
        json={"recipe": recipe, "name": "speech"},
    ).json()["path"]
    monkeypatch.setattr(
        problems, "project_record",
        lambda problem: {"path": str(tmp_path), "dataset": exported},
    )
    monkeypatch.setattr(
        problems, "project_place", lambda record: {"state": "dataset"}
    )
    url = f"/api/sources/{source_id}/problem/check"
    card = client.post(url, json={"recipe": recipe}).json()["target_text"]
    assert card["exported"]["model"] == "org/fake"
    assert card["exported"]["length"] == 8
    assert card["planned"]["local"] is False

    # 壊れた dataset.yaml では書き出したものを出さない (確認は止めない)
    (Path(exported) / "dataset.yaml").write_text("a: [", "utf-8")
    response = client.post(url, json={"recipe": recipe})
    assert response.status_code == 200, response.text
    assert response.json()["target_text"]["exported"] is None
