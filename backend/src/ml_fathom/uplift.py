from typing import Any, Literal, Optional

import ml_eda
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ml_fathom.api import find_source, load_source
from ml_fathom.jsonable import to_json

# 頭なしの router (頭は mount する側が決める)
router = APIRouter()

# 介入の記録の要約を求められるデータの種類 (日時の列のある表も入れる)
UPLIFT_KINDS = ("table", "timeseries")

# エラーとして理由を返す ML-EDA の例外
INPUT_ERRORS = (ValueError, TypeError, KeyError)


class UpliftRequest(BaseModel):
    # 知らない欄は断る (黙って捨てないため)
    model_config = ConfigDict(extra="forbid")
    treatment: str = Field(min_length=1, description="処置の列")
    outcome: str = Field(min_length=1, description="結果の列")
    outcome_kind: Optional[Literal["binary", "amount"]] = Field(
        None, description="結果の種類 (省くと値から決める)"
    )
    id: Optional[str] = Field(None, description="行の id の列")


@router.post("/sources/{source_id}/uplift")
def describe(
    request: Request, source_id: str, body: UpliftRequest
) -> dict[str, Any]:
    """
    介入の記録の表の要約 (群の数, 結果の差, 釣り合い, 気付き) を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: UpliftRequest
        処置の列, 結果の列, 結果の種類, 行の id の列

    Returns
    ----------
    summary: dict[str, Any]
        ML-EDA の describe_uplift の結果

    Raises
    ----------
    HTTPException
        データが無ければ 404, 表でないか列と値のエラーは 422
    """
    # 読み込み済みの表を渡し, 読み直さない
    data = load_source(find_source(request, source_id))
    if data.kind not in UPLIFT_KINDS:
        raise HTTPException(
            422, f"介入の記録の要約は表と時系列だけです (種類 {data.kind})"
        )
    try:
        summary: dict[str, Any] = to_json(ml_eda.describe_uplift(
            data, body.treatment, body.outcome,
            outcome_kind=body.outcome_kind, id=body.id or None
        ))
    except INPUT_ERRORS as error:
        raise HTTPException(
            422, f"介入の記録を要約できません: {error}"
        ) from error

    return summary
