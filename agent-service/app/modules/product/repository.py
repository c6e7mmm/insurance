from decimal import Decimal

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.product.models import Product


def _escape_like(value: str) -> str:
    """转义 LIKE 通配符，避免用户输入中的 % / _ 被当成通配符。"""
    return (
        value.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def find_by_category(
        self,
        category: str | None = None,
    ) -> list[Product]:
        # 1.组装查询条件
        # 1.1.默认只查询active状态的产品
        conditions = [Product.status == "active"]
        # 1.2.如果有category，则添加category过滤
        if category:
            conditions.append(Product.category == category)

        # 2.查询产品列表
        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
        )
        return products.all()

    async def                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         find_limited_by_category(
            self,
            category: str,
            premium_min: Decimal | None,
            limit: int,
    ) -> list[Product]:
        conditions = [
            Product.status == "active",
            Product.category == category,
        ]
        if premium_min is not None:
            conditions.append(Product.min_premium < premium_min)

        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc(),
            )
            .limit(limit)
        )
        return products.all()

    async def search_by_keyword(
            self,
            keyword: str,
            limit: int = 50,
    ) -> list[Product]:
        """按产品名称、条款名称、保险公司做模糊匹配。"""
        pattern = f"%{_escape_like(keyword)}%"
        products = await self.session.scalars(
            select(Product)
            .where(
                Product.status == "active",
                or_(
                    Product.name.ilike(pattern, escape="\\"),
                    Product.clause_name.ilike(pattern, escape="\\"),
                    Product.insurer.ilike(pattern, escape="\\"),
                ),
            )
            .order_by(Product.id.asc())
            .limit(limit)
        )
        return products.all()