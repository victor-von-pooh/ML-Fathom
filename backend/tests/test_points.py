from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_fathom.app import create_app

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


def write_churn(path: Path, rows: int = 300) -> Path:
    """
    解約の表に似た合成の表を csv で保存する関数

    Parameters
    ----------
    path: Path
        ディレクトリ
    rows: int = 300
        行の数

    Returns
    ----------
    file: Path
        保存した csv (tenure, charges, calls, plan, churn. tenure と calls
        が解約と強く関わる. charges の 2 つが欠け)
    """
    # 解約した人は契約の月数が短く, 問い合わせが多い
    rng = np.random.default_rng(0)
    churned = rng.random(rows) < 0.3
    frame = pd.DataFrame({
        "tenure": np.where(churned, 5, 40) + rng.normal(0, 3, rows),
        "charges": rng.normal(70, 20, rows),
        "calls": np.where(churned, 6, 1) + rng.normal(0, 0.5, rows),
        "plan": rng.choice(["basic", "pro"], rows),
        "churn": np.where(churned, "yes", "no"),
    })
    frame.loc[:1, "charges"] = np.nan
    file = path / "churn.csv"
    frame.to_csv(file, index=False)

    return file


def register(client: TestClient, file: Path, target: str = "") -> str:
    """
    表を登録し, 目的変数を選んでデータの ID を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    file: Path
        表のファイル
    target: str = ""
        目的変数 (空なら選ばない)

    Returns
    ----------
    sid: str
        データの ID
    """
    created = client.post("/api/sources", json={"path": str(file)})
    assert created.status_code == 201
    sid: str = created.json()["id"]
    if target:
        changed = client.patch(f"/api/sources/{sid}", json={"target": target})
        assert changed.status_code == 200

    return sid


def test_scatter_suggests_pair_from_target(
    client: TestClient, tmp_path: Path
) -> None:
    """
    列を省くと, 目的変数と関係の強い 2 つの列を目的変数で色分けした
    散布図を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    sid = register(client, write_churn(tmp_path), target="churn")
    response = client.get(f"/api/sources/{sid}/scatter")
    body = response.json()

    assert response.status_code == 200
    assert {body["suggestion"]["x"], body["suggestion"]["y"]} == {
        "tenure", "calls"
    }
    assert body["suggestion"]["color"] == "churn"
    assert body["scatter"]["color"]["column"] == "churn"
    assert body["scatter"]["used"] == 300


def test_scatter_with_chosen_columns(
    client: TestClient, tmp_path: Path
) -> None:
    """
    選んだ列で散布図を描き, 片方だけの列と数でない列を断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    sid = register(client, write_churn(tmp_path))
    chosen = client.get(
        f"/api/sources/{sid}/scatter",
        params={"x": "tenure", "y": "charges", "color": ""},
    ).json()
    half = client.get(f"/api/sources/{sid}/scatter", params={"x": "tenure"})
    text = client.get(
        f"/api/sources/{sid}/scatter", params={"x": "plan", "y": "tenure"}
    )

    assert chosen["suggestion"] is None
    assert chosen["scatter"]["missing"] == 2
    assert chosen["scatter"]["color"] is None
    assert half.status_code == 422
    assert text.status_code == 422
    assert "数の列ではない" in text.json()["detail"]


def test_projection_colors_by_target(
    client: TestClient, tmp_path: Path
) -> None:
    """
    2 次元の図が目的変数で色分けし, 欠けた行を除いた数を返すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    sid = register(client, write_churn(tmp_path), target="churn")
    response = client.get(f"/api/sources/{sid}/projection")
    body = response.json()

    assert response.status_code == 200
    assert body["columns"] == ["tenure", "charges", "calls"]
    assert body["missing"] == 2
    assert body["color"]["column"] == "churn"
    assert len(body["axes"]) == 2
    assert any("2 行を除きました" in note for note in body["notes"])


def test_projection_needs_numbers(client: TestClient, tmp_path: Path) -> None:
    """
    数の列が足りない表では, 理由を付けて 422 を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    file = tmp_path / "words.csv"
    pd.DataFrame({
        "a": np.arange(40.0), "b": ["x", "y"] * 20
    }).to_csv(file, index=False)
    sid = register(client, file)
    response = client.get(f"/api/sources/{sid}/projection")
    scatter = client.get(f"/api/sources/{sid}/scatter").json()

    assert response.status_code == 422
    assert "2 つ以上" in response.json()["detail"]
    assert scatter["scatter"] is None
    assert scatter["suggestion"]["x"] is None


def test_scatter_reuses_results_per_pair(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ組の散布図は求め直さず, 別の組だけを求めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の関数の差し替え

    Returns
    ----------
    None
    """
    # 求めた回数を数える
    calls = []
    original = ml_eda.describe_scatter

    def counted(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(args[1:3])
        result: dict[str, Any] = original(*args, **kwargs)
        return result

    monkeypatch.setattr(ml_eda, "describe_scatter", counted)
    sid = register(client, write_churn(tmp_path))
    pair = {"x": "tenure", "y": "calls", "color": ""}
    first = client.get(f"/api/sources/{sid}/scatter", params=pair).json()
    again = client.get(f"/api/sources/{sid}/scatter", params=pair).json()
    other = {"x": "calls", "y": "tenure", "color": ""}
    client.get(f"/api/sources/{sid}/scatter", params=other)

    assert first == again
    assert calls == [("tenure", "calls"), ("calls", "tenure")]


def test_scatter_does_not_hide_library_bugs(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ML-EDA の ValueError でない例外を, 入力のエラー (422) にせず想定外の
    エラー (500) にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の関数の差し替え

    Returns
    ----------
    None
    """
    def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise TypeError("壊れた計算")

    monkeypatch.setattr(ml_eda, "describe_scatter", broken)
    sid = register(client, write_churn(tmp_path))

    response = client.get(
        f"/api/sources/{sid}/scatter",
        params={"x": "tenure", "y": "calls", "color": ""},
    )

    assert response.status_code == 500


def test_scatter_for_regression_without_relations(
    client: TestClient, tmp_path: Path
) -> None:
    """
    回帰の目的変数と関係を求められる列が無い表でも, 相関の最も強い組で
    散布図を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 目的変数の値が 2 つしか無い
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 100)
    file = tmp_path / "price.csv"
    pd.DataFrame({
        "a": rng.normal(0, 1, 100), "b": base, "c": base * 2,
        "price": [1.5, 2.5] + [np.nan] * 98,
    }).to_csv(file, index=False)
    sid = register(client, file, target="price")
    body = client.get(f"/api/sources/{sid}/scatter").json()

    assert {body["suggestion"]["x"], body["suggestion"]["y"]} == {"b", "c"}
    assert body["scatter"]["color"] is None
