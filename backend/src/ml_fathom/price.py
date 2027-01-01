from typing import Any, Optional

import ml_eda
import ml_quest
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ml_fathom.api import find_source, load_source
from ml_fathom.jsonable import to_json
from ml_fathom.problems import PRICE_KINDS, is_price, linked_problem

# 頭なしの router (頭は mount する側が決める)
router = APIRouter()

# エラーとして理由を返す ML-EDA の例外
INPUT_ERRORS = (ValueError, TypeError, KeyError)


class PriceRequest(BaseModel):
    # 知らない欄は断る (黙って捨てないため)
    model_config = ConfigDict(extra="forbid")
    price: str = Field(min_length=1, description="値段の列")
    units: str = Field(min_length=1, description="販売数の列")
    cost: Optional[str] = Field(None, description="原価の列")
    product: Optional[str] = Field(None, description="商品の id の列")
    id: Optional[str] = Field(None, description="行の id の列")


def excluded(
    request: Request, source_id: str, data: Any
) -> Optional[list[str]]:
    """
    価格の最適化の問題から始めたデータで, ユーザーが予測に使う列に選ばな
    かった列を返す関数

    ML-Quest の受け渡しのデータの分析の drop と同じ決まり

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    data: Any
        読み込み済みの表 (ML-EDA の Data)

    Returns
    ----------
    names: Optional[list[str]]
        表にある除く列 (無ければ None)
    """
    # 問題から始めたデータだけ
    if not isinstance(find_source(request, source_id).get("problem"), str):
        return None
    _, _, problem = linked_problem(request, source_id)
    if not is_price(problem):
        return None
    # 除く列は答えた列だけで決める (他の問いに答える前でも分かるため)
    kept = list(
        ml_quest.active_value(problem, f"{ml_quest.PART}.price.columns") or []
    )
    for role in ("price", "units", "cost", "product", "id"):
        kept.append(
            ml_quest.active_value(problem, f"{ml_quest.PART}.price.{role}")
        )
    listed = ml_quest.active_value(problem, "information.columns") or []
    columns = {str(name) for name in data.frame.columns}
    names = [str(name) for name in listed
             if name not in kept and str(name) in columns]

    return names or None


@router.post("/sources/{source_id}/price")
def describe(
    request: Request, source_id: str, body: PriceRequest
) -> dict[str, Any]:
    """
    値段を変えた記録の表の要約を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    source_id: str
        データの ID
    body: PriceRequest
        値段の列, 売れた数の列, 原価の列, 商品の id の列, 行の id の列

    Returns
    ----------
    summary: dict[str, Any]
        ML-EDA の describe_price の結果 (予測に使わない列は関わりの列から
        除き, excluded に挙げる)

    Raises
    ----------
    HTTPException
        データが無ければ 404, 表でないか列のエラーは 422
    """
    # 読み込み済みの表を渡し, 関わりの列から使わない列を除く
    data = load_source(find_source(request, source_id))
    if data.kind not in PRICE_KINDS:
        raise HTTPException(
            422, f"値段を変えた記録の要約は表と時系列だけです (種類 {data.kind})"
        )
    try:
        summary: dict[str, Any] = to_json(ml_eda.describe_price(
            data, body.price, body.units, cost=body.cost or None,
            product=body.product or None, id=body.id or None,
            exclude=excluded(request, source_id, data)
        ))
    except INPUT_ERRORS as error:
        raise HTTPException(
            422, f"値段を変えた記録を要約できません: {error}"
        ) from error

    return summary
