import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_eda import textunits

from ml_fathom.app import create_app
from ml_fathom.items import item_view

TOKEN = "test-token"


class FakeTokenizer:
    def __init__(self) -> None:
        # 語から番号 (0 はパディング, 1 は語彙に無い語) と, パディング
        # トークンと長さの上限を保存
        self.vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2}
        self.pad_token = "[PAD]"
        self.model_max_length = 512

    def __call__(
        self, text: str, padding: str, truncation: bool, max_length: int
    ) -> dict[str, list[int]]:
        """
        文を語の番号と attention_mask にする関数 (transformers の呼び方を
        まねる)

        Parameters
        ----------
        text: str
            文
        padding: str
            max_length だけを受ける
        truncation: bool
            True だけを受ける
        max_length: int
            トークン列の長さ

        Returns
        ----------
        encoded: dict[str, list[int]]
            input_ids と attention_mask
        """
        # 先頭に [CLS], 文の語は全て語彙に無い語, 長さで切ってから埋める
        assert padding == "max_length" and truncation
        ids = ([2] + [1] * len(text.split()))[:max_length]
        rest = max_length - len(ids)
        encoded = {
            "input_ids": ids + [0] * rest,
            "attention_mask": [1] * len(ids) + [0] * rest,
        }

        return encoded


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """
    transformers の代わりに偽の tokenizer を読み込ませたアプリの
    クライアントを作る関数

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
    # 偽の AutoTokenizer と, 空にした読み込みのキャッシュ (revision は
    # ハッシュに固定できたことにする. ネットワークは使わない)
    def from_pretrained(model: str, **kwargs: Any) -> FakeTokenizer:
        return FakeTokenizer()

    module = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(
        textunits, "pinned_revision", lambda model, revision: "a" * 40
    )
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-fathom-token": TOKEN})

    return client


def test_pretrained_tokenizer(client: TestClient) -> None:
    """
    学習済みのモデルの tokenizer の文で, 前と後の様子と, モデルを組むときの
    入力ごとの数が出ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    pytest.importorskip("PIL.Image")
    sources = client.post("/api/samples").json()
    text = next(item for item in sources if item["kind"] == "text")
    step = {"op": "pretrained_tokenizer", "model": "org/bert", "length": 6}

    # 後は (2, 長さ) で, input_ids の [番号, 番号の文字] の並び. パディング
    # の位置は <pad>
    shown = client.post(
        f"/api/sources/{text['id']}/item_preview",
        json={"recipe": {
            "target": "label", "task": "classification",
            "item_steps": [step],
        }, "count": 2},
    )
    assert shown.status_code == 200, shown.text
    item = shown.json()["items"][0]
    assert item["shape"] == [2, 6]
    assert len(item["after"]) == 6
    assert item["after"][0] == [2, "2"]
    assert all(
        token in ("1", "<pad>") for _, token in item["after"][1:]
    )

    # 書き出すと, input_ids と attention_mask の入力ごとの形と行
    exported = client.post(f"/api/sources/{text['id']}/export", json={
        "recipe": {
            "target": "label", "task": "classification",
            "item_steps": [step], "split": {"method": "none"},
        },
        "name": "reviews",
    })
    assert exported.status_code == 200, exported.text
    inputs = exported.json()["hints"]["inputs"]
    assert [entry["name"] for entry in inputs] == [
        "input_ids", "attention_mask",
    ]
    assert [entry["shape"] for entry in inputs] == [[6], [6]]
    assert [entry["row"] for entry in inputs] == [0, 1]
    assert inputs[0]["tokenizer"]["model"] == "org/bert"
    assert "vocabulary" not in inputs[0]


def test_pretrained_view() -> None:
    """
    (2, 長さ) の 1 件を, input_ids の番号とパディングの <pad> の並びにする
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # attention_mask が 0 の位置は <pad>
    pair = np.array([[2, 7, 0, 0], [1, 1, 0, 0]], dtype=np.int64)
    assert item_view(pair, "text", True) == [
        [2, "2"], [7, "7"], [0, "<pad>"], [0, "<pad>"],
    ]
