from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI,Request
from app.agents.orchestrator import init_insurance_orchestrator
from app.core.config import settings
from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging, get_logger
from fastapi.responses import JSONResponse
from app.modules.product.router import router as product_router
from app.modules.chat_thread.router import router as chat_threads_router
from app.modules.chat.router import router as chat_router

#日志配置
configure_logging(settings.logging.level)

#获取日志记录器
logger = get_logger(__name__)


# 生命周期管理
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"【{settings.app.name}】应用启动中...")
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import close_checkpointer,init_checkpointer
    from app.rag import close_rag  # 导入模块就会初始化
    try:
        await check_database()
        checkpointer = await init_checkpointer()
        app.state.agent = init_insurance_orchestrator(checkpointer)
        yield
    finally:
        logger.info("应用关闭中... ")
        # 关闭RAG资源
        close_rag()
        await close_database()
        await close_checkpointer()



#初始化FastAPI
app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan,
)

app.include_router(product_router)
app.include_router(chat_threads_router)
app.include_router(chat_router)


@app.exception_handler(ApplicationError)
async def handle_application_error(
    request: Request,
    exc: ApplicationError, # 捕获到的异常（这里用自定义异常基类捕获，所有业务异常都会匹配到）
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, # 异常中自带status
        content={
            "code": exc.code,        # 异常中自带code
            "message": exc.message,  # 异常中自带message
        },
    )

@app.get("/health", summary="健康检测接口")
async def health_check() -> dict[str, str]:
    logger.info("执行健康检查")
    return {"status": "ok"}

if __name__ == "__main__":
    import sys
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop= "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
