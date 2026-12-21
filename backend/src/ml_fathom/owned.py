from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ml_fathom.api import EXPORT_LOCK, get_store

router = APIRouter()

# 問題の識別子の形 (ML-Pathfinder の問題のディレクトリの名前. 12 桁の 16 進)
PROBLEM_ID = r"^[0-9a-f]{12}$"

# 消す前に, データセットの書き出しが終わるのを待つ秒数 (書き出しは止める
# 仕組みが無く, 数秒から数十秒で終わる)
EXPORT_WAIT = 120.0

# 書き出しが終わらずに消せないときの理由
EXPORT_BUSY = "データセットの書き出しが終わってから消してください。"

# 画面に出す物の名前 (登録したデータと, 保存した前処理の手順)
SOURCE_LABEL = "データ"
RECIPE_LABEL = "前処理の手順"


class ProblemOwned(BaseModel):
    problem_id: str = Field(
        pattern=PROBLEM_ID, description="ML-Pathfinder の問題の識別子"
    )
    problem_file: str = Field(
        min_length=1, max_length=4096,
        description="problem.yaml の絶対パス"
    )
    projects: list[str] = Field(
        default_factory=list, max_length=100,
        description=(
            "学習のプロジェクトのフォルダの絶対パス (このアプリは使わない)"
        )
    )


def same_place(text: str) -> Optional[Path]:
    """
    記録したパスを, 比べるための絶対パスにする関数

    Parameters
    ----------
    text: str
        problem.yaml のパス

    Returns
    ----------
    path: Optional[Path]
        リンクを解いた絶対パス (解けない形なら None)
    """
    # 無いファイルも比べられるように strict にしない
    try:
        path: Optional[Path] = Path(text).expanduser().resolve()
    except (OSError, ValueError, RuntimeError):
        path = None

    return path


def problem_places(request: Request, body: ProblemOwned) -> set[Path]:
    """
    その問題を指す problem.yaml の場所を集める関数

    Parameters
    ----------
    request: Request
        リクエスト (request.app.state.problems_dir が問題の保存場所)
    body: ProblemOwned
        問題の識別子と problem.yaml の場所

    Returns
    ----------
    places: set[Path]
        受け取った problem.yaml と, 問題の保存場所の中の problem.yaml
    """
    # 記録が受け取ったパスと違う書き方でも, 保存場所の中の同じ問題なら引く
    root: Path = request.app.state.problems_dir
    texts = [body.problem_file, str(root / body.problem_id / "problem.yaml")]
    places = {
        path for path in (same_place(text) for text in texts)
        if path is not None
    }

    return places


def owned_view(counts: tuple[int, int, int]) -> dict[str, Any]:
    """
    数を, 段階をまたいで同じ形の返す値にする関数

    Parameters
    ----------
    counts: tuple[int, int, int]
        登録したデータ, 保存したレシピ, 書き出したときの目印の数

    Returns
    ----------
    view: dict[str, Any]
        remove (画面に出す物の名前と数. 0 の行は出さない), keep (共有して
        残す物. このアプリには無い), busy (途中の処理の理由. 数えるときは
        無い)
    """
    # 書き出したときの目印は画面に出ない記録なので, 数に入れない
    sources, recipes, _ = counts
    remove = [
        {"label": label, "count": count}
        for label, count in ((SOURCE_LABEL, sources), (RECIPE_LABEL, recipes))
        if count > 0
    ]
    view: dict[str, Any] = {"remove": remove, "keep": [], "busy": None}

    return view


def count_or_remove(
    request: Request, body: ProblemOwned, remove: bool
) -> tuple[int, int, int]:
    """
    問題につながる物を数えるか消す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: ProblemOwned
        問題の識別子と problem.yaml の場所
    remove: bool
        消すか

    Returns
    ----------
    counts: tuple[int, int, int]
        登録したデータ, 保存したレシピ, 書き出したときの目印の数

    Raises
    ----------
    HTTPException
        保存場所のファイルを読めないか書けない場合は 422
    """
    places = problem_places(request, body)
    try:
        counts = get_store(request).owned(
            lambda text: same_place(text) in places, remove
        )
    except OSError as error:
        raise HTTPException(
            422, f"データの分析の保存場所を読み書きできません: {error}"
        ) from error

    return counts


@router.post("/problems/owned")
def count_owned(request: Request, body: ProblemOwned) -> dict[str, Any]:
    """
    問題と一緒に消える物を数える関数 (何も変えない)

    Parameters
    ----------
    request: Request
        リクエスト
    body: ProblemOwned
        問題の識別子, problem.yaml の場所, 学習のプロジェクトのフォルダ

    Returns
    ----------
    owned: dict[str, Any]
        remove, keep, busy (owned_view と同じ)
    """
    # 書き出しの最中でも, 消すときに待つので busy にしない
    owned = owned_view(count_or_remove(request, body, remove=False))

    return owned


@router.post("/problems/owned/delete")
def delete_owned(request: Request, body: ProblemOwned) -> dict[str, Any]:
    """
    問題につながる登録したデータ, 保存したレシピ, 書き出したときの目印を
    消す関数

    元のデータのファイルと, 学習のプロジェクトに書き出したデータセットは
    消さない. 書き出しの最中なら, 終わるまで待ってから消す

    Parameters
    ----------
    request: Request
        リクエスト
    body: ProblemOwned
        問題の識別子, problem.yaml の場所, 学習のプロジェクトのフォルダ

    Returns
    ----------
    owned: dict[str, Any]
        消した数の remove, keep, busy (owned_view と同じ)

    Raises
    ----------
    HTTPException
        書き出しが待つ秒数の内に終わらない場合は 409 (何も消さない),
        保存場所のファイルを読めないか書けない場合は 422
    """
    # 書き出しは目印を書くので, 書き出しのロックを取ってから消す
    if not EXPORT_LOCK.acquire(timeout=EXPORT_WAIT):
        raise HTTPException(409, EXPORT_BUSY)
    try:
        counts = count_or_remove(request, body, remove=True)
    finally:
        EXPORT_LOCK.release()
    owned = owned_view(counts)

    return owned
