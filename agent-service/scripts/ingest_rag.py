import asyncio
import socket
import sys
import time
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Windows 中文环境下 stdout 默认 GBK，日志中的 ✅ 等字符会抛 UnicodeEncodeError，
# 这里放宽编码错误处理，避免脚本启动即崩溃
sys.stdout.reconfigure(errors="replace")
sys.stderr.reconfigure(errors="replace")

from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_openai import OpenAIEmbeddings
import httpx
from mineru.exceptions import TimeoutError as MinerUTimeoutError

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import close_database, AsyncSessionFactory
from app.modules.product.models import Product
from app.modules.product.repository import ProductRepository
from app.rag.pipeline import RAGPipeline


logger = get_logger(__name__)

# MinerU 轮询过程中偶发连接超时，SDK 内部没有重试，这里做整体重试
INGEST_MAX_ATTEMPTS = 3
INGEST_RETRY_DELAY = 10  # 秒，按 attempt 递增
TRANSIENT_ERRORS = (httpx.HTTPError, MinerUTimeoutError)

DOH_RESOLVE_URL = "https://dns.alidns.com/resolve"
DOH_RESOLVE_HOST = "dns.alidns.com"


@lru_cache(maxsize=256)
def _resolve_with_doh(host: str) -> tuple[str, ...]:
    """通过阿里云 DoH 查询域名的 A 记录。"""
    response = httpx.get(
        DOH_RESOLVE_URL,
        params={"name": host, "type": "A"},
        timeout=5,
    )
    response.raise_for_status()
    answers = response.json().get("Answer", [])
    return tuple(a["data"] for a in answers if a.get("type") == 1)


def install_doh_fallback() -> None:
    """系统 DNS 解析失败时回退到 DoH。

    校园网等环境的 DNS 无法解析 MinerU 结果包的 CDN 域名
    （cdn-mineru.openxlab.org.cn），会导致下载结果时 getaddrinfo 失败。
    """
    original_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        try:
            return original_getaddrinfo(host, port, family, type, proto, flags)
        except socket.gaierror:
            # DoH 服务本身的域名不能交给 DoH 解析，避免递归
            if not isinstance(host, str) or host == DOH_RESOLVE_HOST:
                raise
            ips = _resolve_with_doh(host)
            if not ips:
                raise
            logger.warning(
                "系统 DNS 解析失败，已通过 DoH 解析",
                host=host,
                ips=ips,
            )
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    (ip, port),
                )
                for ip in ips
            ]

    socket.getaddrinfo = getaddrinfo


install_doh_fallback()

# MinerU SDK 的每个 HTTP 请求都不带重试，网络抖动时容易中断，
# 这里下沉到单次请求级别做重试，避免整单重新上传、重新解析
MINERU_HTTP_MAX_ATTEMPTS = 5
MINERU_HTTP_BACKOFF = 3  # 秒，按 3、6、12、24 递增，最长 30 秒


def _retry_http_call(func, *args, **kwargs):
    for attempt in range(1, MINERU_HTTP_MAX_ATTEMPTS + 1):
        try:
            return func(*args, **kwargs)
        except httpx.HTTPError as exc:
            if attempt >= MINERU_HTTP_MAX_ATTEMPTS:
                raise
            delay = min(MINERU_HTTP_BACKOFF * 2 ** (attempt - 1), 30)
            logger.warning(
                "MinerU 请求失败，稍后重试",
                attempt=attempt,
                max_attempts=MINERU_HTTP_MAX_ATTEMPTS,
                delay=delay,
                error=str(exc),
            )
            time.sleep(delay)


def install_mineru_http_retry() -> None:
    """给 MinerU SDK 的 HTTP 请求（上传、轮询、下载）加上重试。"""
    from mineru._api import ApiClient

    for method_name in ("get", "post", "put_file", "download"):
        original = getattr(ApiClient, method_name)

        def wrapper(self, *args, _original=original, **kwargs):
            return _retry_http_call(_original, self, *args, **kwargs)

        setattr(ApiClient, method_name, wrapper)


install_mineru_http_retry()


def create_vector_store() -> Milvus:
    # 千问嵌入模型：通过 DashScope 的 OpenAI 兼容接口调用
    embeddings = OpenAIEmbeddings(
        model=settings.rag.embedding_model,
        dimensions=settings.rag.embedding_dimensions,
        api_key=settings.rag.dashscope_api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        # DashScope 不支持 OpenAI 的 token id 入参，必须直接传原文
        check_embedding_ctx_length=False,
        # DashScope 单次请求最多接收 10 条文本
        chunk_size=10,
    )
    return Milvus(
        embedding_function=embeddings,
        collection_name="insurance_collection",
        builtin_function=BM25BuiltInFunction(
            analyzer_params={"type": "chinese"}
        ),
        vector_field=["dense", "sparse"],
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
    )


async def find_all_products() -> list[Product]:
    async with AsyncSessionFactory() as session:
        repository = ProductRepository(session)
        return await repository.find_by_category()


async def ingest_with_retry(pipeline: RAGPipeline, product: Product) -> None:
    """单个产品入库，遇到网络类异常时重试。"""
    for attempt in range(1, INGEST_MAX_ATTEMPTS + 1):
        try:
            await pipeline.ingest(product)
            return
        except TRANSIENT_ERRORS as exc:
            if attempt >= INGEST_MAX_ATTEMPTS:
                raise
            delay = INGEST_RETRY_DELAY * attempt
            logger.warning(
                "入库遇到网络异常，稍后重试",
                product_id=product.id,
                attempt=attempt,
                max_attempts=INGEST_MAX_ATTEMPTS,
                delay=delay,
                error=str(exc),
            )
            await asyncio.sleep(delay)


async def main() -> None:
    vector_store = create_vector_store()
    pipeline = RAGPipeline(vector_store)

    try:
        products = await find_all_products()
        logger.info("开始构建RAG知识库", product_count=len(products))

        for index, product in enumerate(products, start=1):
            logger.info(
                "开始处理保险产品",
                progress=f"{index}/{len(products)}",
                product_id=product.id,
                product_name=product.name,
            )
            await ingest_with_retry(pipeline, product)

        logger.info("RAG知识库构建完成", product_count=len(products))
    finally:
        pipeline.close()
        vector_store.client.close()
        await close_database()


if __name__ == "__main__":
    asyncio.run(main())
