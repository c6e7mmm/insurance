import re
import unicodedata
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.product.models import Product
from app.modules.product.repository import ProductRepository


_CN_DIGITS = {
    "零": 0, "〇": 0,
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

# 用户口语中常把阿拉伯数字写成中文数字，如“达尔文十二号”“小蜜蜂六号”
_CN_NUMBER_PATTERN = re.compile(r"[零〇一二三四五六七八九十两]+(?=号|$)")


def _cn_number_to_int(text: str) -> int:
    """把“十二”“二十”这类简单中文数字转成整数，支持 0~99。"""
    if "十" in text:
        tens_text, _, ones_text = text.partition("十")
        tens = _CN_DIGITS[tens_text] if tens_text else 1
        ones = _CN_DIGITS[ones_text] if ones_text else 0
        return tens * 10 + ones

    value = 0
    for char in text:
        value = value * 10 + _CN_DIGITS[char]
    return value


def _normalize(text: str) -> str:
    """归一化产品名：全角转半角、去空白、中文数字转阿拉伯数字。"""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\s+", "", text)
    return _CN_NUMBER_PATTERN.sub(
        lambda match: str(_cn_number_to_int(match.group())),
        text,
    )


def _match_rank(product: Product, keyword: str) -> int:
    """匹配优先级：完全同名 > 名称前缀 > 名称包含 > 条款名包含 > 公司名包含。"""
    name = _normalize(product.name)
    clause_name = _normalize(product.clause_name)
    insurer = _normalize(product.insurer)

    if name == keyword:
        return 0
    if name.startswith(keyword):
        return 1
    if keyword in name:
        return 2
    if keyword in clause_name:
        return 3
    if keyword in insurer:
        return 4
    return 5


class ProductService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = ProductRepository(session)

    async def list_products(
        self,
        category: str | None = None,
    ) -> list[Product]:
        return await self.repository.find_by_category(category)

    async def list_candidates(
            self,
            categories: list[str],
            premium_min: Decimal | None,
            limit_per_category: int,
    ) -> list[Product]:
        candidate_products: list[Product] = []

        for category in dict.fromkeys(categories):
            products = await self.repository.find_limited_by_category(
                category=category,
                premium_min=premium_min,
                limit=limit_per_category,
            )
            candidate_products.extend(products)

        return candidate_products

    async def search(
            self,
            keyword: str,
            limit: int = 5,
    ) -> list[Product]:
        """根据用户提到的产品名称/简称检索产品，按匹配度排序。"""
        normalized = _normalize(keyword)
        if not normalized:
            return []

        products = await self.repository.search_by_keyword(normalized)
        products.sort(key=lambda product: (_match_rank(product, normalized), product.id))
        return products[:limit]
