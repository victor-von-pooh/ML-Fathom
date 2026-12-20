import json
from typing import Any, Optional

import ml_eda
from fastapi import APIRouter, HTTPException, Request

from ml_fathom.api import (
    Cache,
    find_source,
    get_profile,
    load_source,
    source_key,
)
from ml_fathom.jsonable import to_json

# 頭なしの router (頭は mount する側が決める)
router = APIRouter()

# 散布図と 2 次元の図を描くデータの種類 (ML-EDA の describe_scatter と
# describe_projection が読むもの)
POINT_KINDS = ("table", "timeseries")

# 入力のエラーとして理由を返す ML-EDA の例外 (列のエラー, 列の数のエラー
# など. 他の例外は ML-EDA の不具合なので, 入力のエラーに見せない)
INPUT_ERRORS = (ValueError,)

# 2 次元の図 (主成分分析をするので, 同じデータと目的変数では使い回す)
PROJECTION_CACHE = Cache(16)

# 散布図 (列を選び替えて戻ったときに求め直さないよう, 組ごとに使い回す)
SCATTER_CACHE = Cache(64)


def table_source(request: Request, source_id: str) -> dict[str, Any]:
    """
    散布図と 2 次元の図を描ける登録したデータを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    source: dict[str, Any]
        登録したデータ

    Raises
    ----------
    HTTPException
        無い場合は 404, 表と時系列でない場合は 422
    """
    source = find_source(request, source_id)
    if source["kind"] not in POINT_KINDS:
        raise HTTPException(
            422, "散布図と 2 次元の図は、表と時系列のデータだけで描けます。"
        )

    return source


@router.get("/sources/{source_id}/scatter")
def get_scatter(
    request: Request, source_id: str, x: Optional[str] = None,
    y: Optional[str] = None, color: Optional[str] = None
) -> dict[str, Any]:
    """
    2 つの列の散布図の点を返す関数 (列を省くと分析の結果から組を選ぶ)

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    x: Optional[str] = None
        横軸の列, x と y の両方を省くと組を選ぶ
    y: Optional[str] = None
        縦軸の列
    color: Optional[str] = None
        色分けの列, None か空の場合は色分けしない

    Returns
    ----------
    result: dict[str, Any]
        suggestion (選んだ組. 列を渡した場合は None) と scatter (ML-EDA の
        describe_scatter の結果. 組を選べなければ None)

    Raises
    ----------
    HTTPException
        無い場合は 404, 片方の列だけを渡した場合, 列のエラー, 表と時系列で
        ないデータは 422
    """
    # 同じデータ, 目的変数, 組の結果があれば使い回す
    source = table_source(request, source_id)
    if (x is None) != (y is None):
        raise HTTPException(422, "横軸と縦軸の列は、両方を選んでください。")
    key = json.dumps(
        [source_key(source), source.get("target"), x, y, color or None]
    )
    cached: Optional[dict[str, Any]] = SCATTER_CACHE.get(key)
    if cached is not None:
        return cached

    # 列を省いたら, 分析の結果 (キャッシュ) から最初の組を選ぶ
    suggestion = None
    if x is None or y is None:
        suggestion = ml_eda.suggest_pair(get_profile(request, source_id))
        x, y, color = suggestion["x"], suggestion["y"], suggestion["color"]
    if x is None or y is None:
        result = {"suggestion": suggestion, "scatter": None}
        SCATTER_CACHE.put(key, result)
        return result

    # 読み込み済みの表で点を求める
    data = load_source(source)
    try:
        scatter = to_json(
            ml_eda.describe_scatter(data, x, y, color=color or None)
        )
    except INPUT_ERRORS as error:
        raise HTTPException(
            422, f"散布図を描けません: {error}"
        ) from error
    result = {"suggestion": suggestion, "scatter": scatter}
    SCATTER_CACHE.put(key, result)

    return result


@router.get("/sources/{source_id}/projection")
def get_projection(request: Request, source_id: str) -> dict[str, Any]:
    """
    表の 1 行を 2 次元に縮めた図の点を返す関数 (目的変数で色分けする)

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID

    Returns
    ----------
    result: dict[str, Any]
        ML-EDA の describe_projection の結果

    Raises
    ----------
    HTTPException
        無い場合は 404, 数の列が足りない場合と, 表と時系列でないデータは 422
    """
    # 目的変数ごとにキャッシュ (表に無い目的変数は色分けしない)
    source = table_source(request, source_id)
    key = json.dumps([source_key(source), source.get("target")])
    cached: Optional[dict[str, Any]] = PROJECTION_CACHE.get(key)
    if cached is not None:
        return cached
    data = load_source(source)
    target = source.get("target")
    if target and target not in data.frame.columns:
        target = None
    try:
        result: dict[str, Any] = to_json(
            ml_eda.describe_projection(data, target=target or None)
        )
    except INPUT_ERRORS as error:
        raise HTTPException(422, str(error)) from error
    PROJECTION_CACHE.put(key, result)

    return result
