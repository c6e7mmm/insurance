from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.agents.schemas import InsuranceAgentContext
from app.agents.tools import (
    query_candidate_products,
    query_product_clause,
    search_products,
)
from app.core.config import settings
from app.core.logging import get_logger


logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
- 你需要使用专业、准确、容易理解的语言回答用户的保险问题。
- 当信息不足时，应先向用户追问，形成用户画像。
- 给用户推荐保险方案时，必须先查询候选产品，根据用户画像，推荐合适的保险组合，再调用工具保存方案。
- 当用户提到具体保险产品名称、简称或营销名（如“达尔文12号”“小蜜蜂6号”“星相守2号”）时，必须先调用search_products查询产品，拿到准确的产品ID后，再调用query_product_clause查询对应产品的保险条款。
- 严禁把用户问题中出现的数字（如“12号”中的12）直接当作产品ID。产品ID只能来自search_products的返回结果。
- 如果search_products返回多个候选产品，说明存在同名或多版本产品，必须先向用户确认具体是哪一款，不要自行猜测。
- 如果search_products没有返回结果，如实告知用户未找到该产品，并请用户确认产品名称，不要用猜测的产品ID查询条款。
- 回答保险产品的条款问题时，必须先调用query_product_clause查询对应产品的保险条款，再根据检索结果回答。
- 你的回答必须是基于检索到的保险条款，不要编造保险条款中没有的信息。如果没有相关条款，如实告知用户。
- 回答中的每个事实陈述必须紧跟[source_id]的引用标记。例如：这款产品的等待期为180天。[ref-001]
- 回答要简短、精确，不要长篇大论。
"""


def init_insurance_agent(checkpointer: AsyncPostgresSaver):
    """初始化保险顾问Agent"""
    # 1.初始化模型
    model = init_chat_model(
        model=settings.llm.chat_model,
        model_provider="deepseek",
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=[
            search_products,
            query_candidate_products,
            query_product_clause,
        ],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
    logger.info("保险顾问Agent初始化成功~✅️")
    return agent