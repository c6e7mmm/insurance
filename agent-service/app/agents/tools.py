import json
from decimal import Decimal

from langchain.tools import ToolRuntime, tool

from fastapi.encoders import jsonable_encoder
from app.agents.schemas import InsuranceAgentContext
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService
from app.modules.product.service import ProductService

from langgraph.config import get_stream_writer


logger = get_logger(__name__)


@tool
async def search_products(keyword: str) -> list[dict]:
    """根据用户提到的产品名称、简称或营销名查询保险产品。

    当用户提到具体保险产品（如“达尔文12号”“小蜜蜂6号”“星相守2号”）时，
    必须先调用本工具解析出产品ID，再调用query_product_clause查询条款。
    禁止自行猜测或把用户问题中的数字当作产品ID。

    Args:
        keyword: 用户提到的产品名称或关键字，例如“达尔文12号”。

    Returns:
        匹配的产品列表，每项包含 id、name、clause_name、category、insurer。
        返回空列表表示未找到；返回多个候选表示存在同名或多版本产品，需向用户确认。
    """

    async with AsyncSessionFactory() as session:
        service = ProductService(session)
        products = await service.search(keyword)

    logger.info(
        "搜索保险产品",
        keyword=keyword,
        matched_product_ids=[product.id for product in products],
    )

    return [
        {
            "id": product.id,
            "name": product.name,
            "clause_name": product.clause_name,
            "category": product.category,
            "insurer": product.insurer,
        }
        for product in products
    ]


@tool
async def query_candidate_products(
    categories: list[str],
    premium_min: Decimal | None = None,
    limit_per_category: int = 5,
) -> list[dict]:
    """根据险种和保费条件查询可用于推荐的候选保险产品。

    当需要给用户生成保险推荐方案时使用。
    如果用户提到具体产品名称、想查询某款产品的条款，请改用search_products解析产品ID。

    Args:
        categories: 产品分类列表，可选值为 medical、
            critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """

    async with AsyncSessionFactory() as session:
        service = ProductService(session)
        products = await service.list_candidates(
            categories=categories,
            premium_min=premium_min,
            limit_per_category=limit_per_category,
        )
    # 把结果转为JSON返回给LLM，方便LLM阅读
    return jsonable_encoder(products)

@tool
async def save_insurance_plan(
    plan: InsurancePlanCreate,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> dict[str, str]:
    """
    保存当前用户的保险推荐方案。
    当你查询完候选产品后，根据用户画像、候选产品生成保险组合方案，保存到数据库
    """

    async with AsyncSessionFactory() as session:
        service = InsurancePlanService(session)
        plan_id = await service.create_plan(
            user_id=runtime.context.user_id,
            data=plan,
        )

    return {
        "plan_id": str(plan_id),
        "message": "保险方案保存成功",
    }




@tool
async def query_product_clause(
    query: str,
    k: int,
    product_id: int,
) -> str:
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        product_id: 保险产品ID。
    """
    from app.rag import retriever

    chunks = await retriever.retrieve(query, k, product_id)
    if not chunks:
        return "没有查询到相关保险条款。"

    # 把model转换字典数据
    sources = {
        # 给文档编号，最终格式 {"ref-001": {"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }

    # 把sources写到自定义事件中
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    # 以JSON格式返回
    return json.dumps(sources, ensure_ascii=False)