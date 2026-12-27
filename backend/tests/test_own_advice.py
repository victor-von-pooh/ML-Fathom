"""
まだ扱えない課題を断る文が, 問題の設定で「合う雛形は無い」と答え直せば先へ
進めることを伝えることのテスト
"""
from pathlib import Path
from typing import Any

import ml_quest
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from ml_quest import example_problem

from ml_fathom.app import create_app
from ml_fathom.problems import OWN_ADVICE, OWN_REFUSAL, require_recipe

# 役割の場所
PART = ml_quest.PART


def problem_of(**answers: Any) -> dict[str, Any]:
    """
    見本の問題に, 渡した答えを順に入れた問題の設定を作る関数

    Parameters
    ----------
    **answers: Any
        答え (role, kind は正解の種類, autonomous, collect)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定
    """
    problem = example_problem("解約の引き止め")
    for name, value in answers.items():
        key = "target.kind" if name == "kind" else name
        problem = ml_quest.answer(problem, f"{PART}.{key}", value)

    return problem


def refusal_of(problem: dict[str, Any]) -> str:
    """
    レシピで書き出せない問題を断る文を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    detail: str
        断る文
    """
    with pytest.raises(HTTPException) as caught:
        require_recipe(problem)
    detail = str(caught.value.detail)

    return detail


@pytest.mark.parametrize("answers", [
    {"role": "predict", "kind": "array"},
    {"role": "predict", "kind": "boxes"},
    {"role": "predict", "kind": "point_labels"},
    {"role": "predict", "kind": "position"},
    {"role": "predict", "kind": "structured"},
    {"role": "generate", "kind": "point_cloud"},
    {"role": "generate", "kind": "structured"},
    {"role": "act", "kind": "action"},
    {"role": "effect", "collect": "online"},
])
def test_unsupported_problem_tells_next_step(answers: dict[str, str]) -> None:
    """
    まだ扱えない課題を断る文が, 先へ進める方法を伝え, そのとおりに答え直すと
    データの分析の段階が要らなくなることを確かめる関数

    Parameters
    ----------
    answers: dict[str, str]
        まだ扱えない課題の答え

    Returns
    ----------
    None
    """
    problem = problem_of(**answers)
    detail = refusal_of(problem)
    assert "まだ扱えません" in detail and OWN_ADVICE in detail
    assert "「問題から始める」を使えるのは次の 4 つの場合です。" in detail

    # 文に書いた節, 問い, 答えが, 問題の設定の画面にある
    asked = next(item for item in ml_quest.questions(problem)
                 if item["id"] == f"{PART}.role")
    assert asked["applies"] and f"「{asked['title']}」に" in OWN_ADVICE
    assert f"「{ml_quest.SECTIONS[asked['section']]}」の節" in OWN_ADVICE
    label = next(item["label"] for item in asked["choices"]
                 if item["value"] == "own")
    assert label.startswith("合う雛形は無い (")
    assert "「合う雛形は無い」と" in OWN_ADVICE

    # 答え直した後に残る問いは, 同じ節の 1 つだけ
    own = ml_quest.answer(problem, f"{PART}.role", "own")
    left = [item for item in ml_quest.questions(own) if item["applies"]
            and item["required"] and not item["answered"]]
    assert [item["id"] for item in left] == [f"{PART}.keeps"]
    assert left[0]["section"] == asked["section"]
    own = ml_quest.answer(own, f"{PART}.keeps", ["answers"])
    assert ml_quest.stage_needs(own)["data"]["needed"] is False


@pytest.mark.parametrize("problem", [
    # 方策は別の理由で止まる
    problem_of(role="effect", autonomous=True, collect="online"),
    # ファイルの組の役割は, 書き出しの画面で扱える
    problem_of(role="predict", kind="mask"),
    problem_of(role="predict", kind="point_cloud"),
    # 雛形か正解の種類に答えていない
    ml_quest.answer(ml_quest.new_problem("空"), "ml.use", True),
])
def test_other_refusals_have_no_next_step(problem: dict[str, Any]) -> None:
    """
    まだ扱えないと決まっていない問題と, 別の画面で扱える問題を断る文には,
    雛形を選び直す方法を書かないことを確かめる関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    None
    """
    detail = refusal_of(problem)
    assert "合う雛形は無い" not in detail
    assert "使えません" in detail and "。使えるのは次の" in detail


def test_own_problem_needs_no_data_stage(tmp_path: Path) -> None:
    """
    「合う雛形は無い」と答え直した問題で「問題から始める」と, まだ扱えない
    とは言わず, データの分析の段階が要らないことを伝えるのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    client = TestClient(
        create_app(data_dir=tmp_path / "home", token="t",
                   allowed_hosts=["testserver"]),
        headers={"x-fathom-token": "t"}
    )
    ml_quest.save_problem(problem_of(role="own"), tmp_path / "own")
    response = client.post(
        "/api/problems/start", json={"path": str(tmp_path / "own")}
    )
    assert response.status_code == 422
    assert response.json()["detail"] == OWN_REFUSAL
