"""
段に分けた問題 (ML-Quest) の段の選び

ML-Studio が選んだ段の名前を, 画面は全ての呼び出しのヘッダー (x-ml-part.
URL エンコードした名前) で送る. このモジュールの middleware がそれを
リクエストの間の値にし, 問題の設定を読む所は選んだ段だけを持つ問題の設定
(ML-Quest の part_problem) にして, 段が 1 つの問題と同じに扱う. 問題に
書き戻すときは merge_part で元の問題の設定に戻す
"""
import functools
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

import ml_quest
import yaml
from fastapi import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

# 段の名前を送るヘッダー
PART_HEADER = b"x-ml-part"

# リクエストの間の, 選んだ段の名前 (選んでいなければ None)
CURRENT_PART: ContextVar[Optional[str]] = ContextVar(
    "current_part", default=None
)

# 段に分けた問題を, 段を選ばずに開いたときの文
CHOOSE_PART = (
    "段に分けた問題です。ML-Studio の上部のバーの「段」の欄で段を選んで"
    "から開いてください。"
)


class PartMiddleware:
    """
    ヘッダーの段の名前を, リクエストの間の値にする middleware
    """

    def __init__(self, app: ASGIApp) -> None:
        """
        包むアプリを記録する関数

        Parameters
        ----------
        app: ASGIApp
            包むアプリ

        Returns
        ----------
        None
        """
        # 包むアプリ
        self.app = app

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """
        ヘッダーの段の名前を CURRENT_PART に入れてアプリを呼ぶ関数

        Parameters
        ----------
        scope: Scope
            ASGI の scope
        receive: Receive
            受け取る関数
        send: Send
            送る関数

        Returns
        ----------
        None
        """
        # HTTP だけ. 空の名前は選んでいないものとする
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw = dict(scope.get("headers") or []).get(PART_HEADER)
        name = unquote(raw.decode("latin-1")).strip() if raw else ""
        token = CURRENT_PART.set(name or None)
        try:
            await self.app(scope, receive, send)
        finally:
            CURRENT_PART.reset(token)


def part_names(problem: dict[str, Any]) -> list[Optional[str]]:
    """
    段に分けた問題の段の名前を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    names: list[Optional[str]]
        段の順の名前 (文字でない名前は None. 段が 1 つなら空)
    """
    # 段が 2 つ以上のときだけ
    if not ml_quest.is_chained(problem):
        return []
    names = [
        entry.get("id") if isinstance(entry, dict)
        and isinstance(entry.get("id"), str) else None
        for entry in problem["ml"]["parts"]
    ]

    return names


def part_index(
    problem_path: Optional[str], part: Optional[str]
) -> Optional[int]:
    """
    始めた問題の設定での, 段の順を返す関数

    データの一覧に「2 段目「傘」」のように段の順を添えるため (記録に残す
    のは段の名前だけ)

    Parameters
    ----------
    problem_path: Optional[str]
        始めた問題の problem.yaml の場所
    part: Optional[str]
        記録した段の名前

    Returns
    ----------
    index: Optional[int]
        段の順 (0 から). 段の記録が無いか, 問題が読めないか, 段が無く
        なっていれば None
    """
    if not problem_path or not part:
        return None
    path = Path(problem_path)
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None
    names = cached_part_names(str(path), stamp)
    index = names.index(part) if part in names else None

    return index


@functools.lru_cache(maxsize=64)
def cached_part_names(path: str, stamp: int) -> tuple[Optional[str], ...]:
    """
    problem.yaml の段の名前を, ファイルの更新の時刻ごとに覚えて返す関数

    一覧の行ごとに同じ問題を読み直さないため

    Parameters
    ----------
    path: str
        problem.yaml の場所
    stamp: int
        ファイルの更新の時刻 (ナノ秒. 変わったら読み直す)

    Returns
    ----------
    names: tuple[Optional[str], ...]
        段の順の名前 (読めないか段が 1 つなら空)
    """
    try:
        problem = ml_quest.load_problem(Path(path))
        names = tuple(part_names(problem))
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        return ()

    return names


def scoped(problem: dict[str, Any], part: Optional[str]) -> dict[str, Any]:
    """
    段に分けた問題から, 選んだ段だけを持つ問題の設定を返す関数

    段が 1 つの問題はそのまま返す (段の名前は見ない)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    part: Optional[str]
        段の名前

    Returns
    ----------
    projected: dict[str, Any]
        段が 1 つの問題の設定

    Raises
    ----------
    HTTPException
        段に分けた問題で段を選んでいないか, 無い段の場合は 422
    """
    # 段が 1 つなら今までと同じ
    names = part_names(problem)
    if not names:
        return problem
    if part is None:
        raise HTTPException(422, CHOOSE_PART)
    if part not in names:
        raise HTTPException(
            422, f"問題に「{part}」という段がありません。ML-Studio の"
            "「段」の欄で段を選び直してください。"
        )
    projected: dict[str, Any] = ml_quest.part_problem(problem, part)

    return projected


def started_as(
    problem_path: Optional[str], part: Optional[str],
    test: Callable[[dict[str, Any]], bool]
) -> bool:
    """
    登録したデータの始めた問題 (段に分けた問題なら, その段) が, ある種類の
    問題かを返す関数

    一覧の行ごとに問題を読み直さないよう, ファイルの更新の時刻ごとに覚える

    Parameters
    ----------
    problem_path: Optional[str]
        始めた問題の problem.yaml の場所 (問題から始めていなければ None)
    part: Optional[str]
        記録した段の名前
    test: Callable[[dict[str, Any]], bool]
        問題の設定から種類を見分ける関数 (ML-Quest の is_text_target など.
        覚えるときの鍵にもなるので, 毎回同じ関数を渡す)

    Returns
    ----------
    matched: bool
        その種類の問題か (問題が無いか読めなければ偽)
    """
    if not problem_path:
        return False
    try:
        stamp = Path(problem_path).stat().st_mtime_ns
    except OSError:
        return False
    matched = cached_started_as(str(problem_path), part, stamp, test)

    return matched


@functools.lru_cache(maxsize=128)
def cached_started_as(
    path: str, part: Optional[str], stamp: int,
    test: Callable[[dict[str, Any]], bool]
) -> bool:
    """
    問題がある種類の問題かを, ファイルの更新の時刻ごとに覚えて返す関数

    Parameters
    ----------
    path: str
        problem.yaml の場所
    part: Optional[str]
        段の名前
    stamp: int
        ファイルの更新の時刻 (ナノ秒. 変わったら読み直す)
    test: Callable[[dict[str, Any]], bool]
        問題の設定から種類を見分ける関数

    Returns
    ----------
    matched: bool
        その種類の問題か (読めないか段が無ければ偽)
    """
    try:
        matched = bool(test(scoped(ml_quest.load_problem(Path(path)), part)))
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError,
            HTTPException):
        return False

    return matched


def merged(
    path: Path, part: Optional[str], updated: dict[str, Any]
) -> dict[str, Any]:
    """
    段だけの問題の設定で変えた答えを, 今のファイルの問題の設定に戻す関数

    Parameters
    ----------
    path: Path
        problem.yaml
    part: Optional[str]
        段の名前
    updated: dict[str, Any]
        scoped で取り出して変えた, 段が 1 つの問題の設定

    Returns
    ----------
    whole: dict[str, Any]
        保存する問題の設定 (段が 1 つの問題は updated のまま)
    """
    # 今のファイルが段に分けた問題のときだけ戻す
    current = ml_quest.load_problem(path)
    if not part_names(current) or part is None:
        return updated
    whole: dict[str, Any] = ml_quest.merge_part(current, part, updated)

    return whole


def save_scoped(
    updated: dict[str, Any], path: Path, part: Optional[str]
) -> None:
    """
    段だけの問題の設定を, 元の問題の設定に戻して保存する関数

    Parameters
    ----------
    updated: dict[str, Any]
        scoped で取り出して変えた問題の設定
    path: Path
        problem.yaml
    part: Optional[str]
        段の名前

    Returns
    ----------
    None
    """
    # 戻してから ML-Quest で保存
    ml_quest.save_problem(merged(path, part, updated), path)


def project_records(problem: dict[str, Any]) -> list[Any]:
    """
    問題 (段に分けた問題では全ての段) の学習のプロジェクトの記録を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    records: list[Any]
        project の値の並び (段が 1 つなら上の 1 つ)
    """
    # 段に分けた問題は段の中に
    if not part_names(problem):
        return [problem.get("project")]
    records = [entry.get("project") for entry in problem["ml"]["parts"]
               if isinstance(entry, dict)]

    return records
