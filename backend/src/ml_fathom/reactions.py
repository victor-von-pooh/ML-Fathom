import os
import secrets
import shutil
import stat
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_quest
from fastapi import HTTPException

from ml_fathom.jsonable import to_json
from ml_fathom.places import Parent
from ml_fathom.unexpected import message_of

# ランキングの問題の設定から始めた, 反応の表の種類
REACTIONS_KIND = "reactions"

# 反応の表の列の役割 (ML-Quest の ml.parts.<n>.rank の問い)
ROLES = ("user", "item", "time", "reaction", "shown", "presentation")


def is_rank(problem: dict[str, Any]) -> bool:
    """
    役割がランキングかを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 2)

    Returns
    ----------
    rank: bool
        ランキングの骨組みを書き出す役割か
    """
    # 役割の答え (要らない問いの古い答えは除外. 作り方は見ない. 選べなく
    # なった答えが残った古い問題は, ML-Quest の確認が選び直すよう伝える)
    rank = bool(
        ml_quest.active_value(problem, f"{ml_quest.PART}.role") == "rank"
    )

    return rank


def rank_answers(problem: dict[str, Any]) -> dict[str, Any]:
    """
    問題の設定から, 反応の表の列と並べる件数の答えを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (ランキングで学習する役割)

    Returns
    ----------
    answers: dict[str, Any]
        user, item, time, reaction, shown, presentation (列の名前) と
        k (並べる件数)
    """
    # ml.parts.<n>.rank の答え
    base = f"{ml_quest.PART}.rank"
    answers: dict[str, Any] = {}
    for role in ROLES:
        value = ml_quest.active_value(problem, f"{base}.{role}")
        answers[role] = value if isinstance(value, str) and value else None
    answers["k"] = ml_quest.active_value(problem, f"{base}.k")

    return answers


def data_place(problem: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    問題の設定から, 入れた表の場所と読み方を返す関数

    コピーが消えていれば元の場所 (data.origin) を使う

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    place: Optional[dict[str, Any]]
        path, loader (None なら候補の先頭), options. データを入れて
        いなければ None
    """
    # コピーか, 在る元の場所
    location = ml_quest.active_value(problem, "data.source")
    origin = ml_quest.get_value(problem, "data.origin")
    if not isinstance(location, str) or not location:
        return None
    if isinstance(origin, str) and origin and not Path(location).exists() and (
        Path(origin).exists()
    ):
        location = origin
    loader = ml_quest.get_value(problem, "data.loader")
    options = ml_quest.get_value(problem, "data.options")
    place = {
        "path": location,
        "loader": loader if isinstance(loader, str) and loader else None,
        "options": dict(options) if isinstance(options, dict) else {},
    }

    return place


def read_reactions(
    data: ml_eda.Data, answers: dict[str, Any]
) -> ml_eda.Reactions:
    """
    読み込んだ表を, 問題の設定の列で反応の表として読む関数

    Parameters
    ----------
    data: ml_eda.Data
        読み込んだ表 (読み直さない)
    answers: dict[str, Any]
        rank_answers の結果

    Returns
    ----------
    reactions: ml_eda.Reactions
        ML-EDA の load_reactions の結果

    Raises
    ----------
    HTTPException
        列の答えのエラーと, 選んだ反応が残らない場合は 422
    """
    # 骨組みの学習のスクリプトと同じ決まりで, 除く行を数える
    shown = answers["shown"]
    try:
        reactions = ml_eda.load_reactions(
            data, answers["user"], answers["item"], answers["time"],
            answers["reaction"], shown=shown,
            presentation=answers["presentation"] if shown else None
        )
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(422, message_of(
            error, "反応の表の読み込みに失敗しました",
            f"反応の表として読めません: {error}"
        )) from error

    return reactions


def describe(reactions: ml_eda.Reactions) -> dict[str, Any]:
    """
    反応の表の要約を, JSON にできる形で返す関数

    Parameters
    ----------
    reactions: ml_eda.Reactions
        読んだ反応の表

    Returns
    ----------
    summary: dict[str, Any]
        ML-EDA の describe_reactions の結果
    """
    summary: dict[str, Any] = to_json(ml_eda.describe_reactions(reactions))

    return summary


def file_state(path: Path) -> str:
    """
    ファイル 1 つの書き出し先の今の様子を返す関数

    Parameters
    ----------
    path: Path
        書き出し先 (ファイル 1 つ)

    Returns
    ----------
    state: str
        missing, file (前に置いたファイル), occupied (ファイルでないもの)
    """
    # 置き換えてよいのは普通のファイルだけ (リンクの先は書き換えないため)
    if path.is_symlink():
        state = "occupied"
    elif not path.exists():
        state = "missing"
    elif path.is_file():
        state = "file"
    else:
        state = "occupied"

    return state


def copy_file(source: Path, parent: Parent) -> bool:
    """
    反応の表か群分けの表のファイルを, そのまま書き出し先に写す関数

    同じディレクトリの一時ファイルに写してから置き換える (途中で止まっても
    前のファイルが壊れないため)

    Parameters
    ----------
    source: Path
        登録した表
    parent: Parent
        書き出し先の親 (pinned_parent)

    Returns
    ----------
    copied: bool
        写したか (同じファイルなら False)

    Raises
    ----------
    OSError
        読めないか書けない場合
    """
    # 同じファイルはコピーしない
    name = parent.place.name
    origin = os.stat(source)
    try:
        current = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
    except FileNotFoundError:
        current = None
    if current is not None and (current.st_dev, current.st_ino) == (
        origin.st_dev, origin.st_ino
    ):
        return False

    # 一時ファイルを元の権限にそろえ, 写し終えてから置き換える
    temporary = f".{name}.{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    handle = os.open(temporary, flags, 0o600, dir_fd=parent.fd)
    try:
        with open(handle, "wb") as written, open(source, "rb") as read:
            shutil.copyfileobj(read, written)
            os.fchmod(written.fileno(), stat.S_IMODE(origin.st_mode))
        os.replace(
            temporary, name, src_dir_fd=parent.fd, dst_dir_fd=parent.fd
        )
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=parent.fd)
        except FileNotFoundError:
            pass
        raise
    copied = True

    return copied
