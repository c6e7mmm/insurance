from collections.abc import AsyncIterator
from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream import CustomTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.chat.schemas import ChatRequest
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from app.modules.chat_thread.repository import ChatThreadRepository
from app.core.logging import get_logger
logger = get_logger(__name__)

class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def stream_chat(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        # 1.校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.校验通过后，调用Agent

        # 2.1.准备Agent输入
        _input = {"messages": [HumanMessage(content=request.message)]}
        config = {"configurable": {"thread_id": str(request.thread_id)}}

        # 2.2.使用v3协议获取异步事件流
        stream = await self.agent.astream_events(
            _input,
            config,
            version="v3",
        )

        async for event in stream:
            method = event['method']
            # 判断事件类型，可以是messages、interrupts等等
            if method == 'messages':
                data = event['params']['data'][0]
                from langchain_core.messages import AIMessage
                if isinstance(data, AIMessage):
                    yield ServerSentEvent(data=data.text, event="message")
                elif data.get('delta') and data['delta'].get('text'):
                    yield ServerSentEvent(data=data['delta'].get('text'), event="message")

            # # messages类型event
            # {
            #     "method": "messages",
            #     "params": {
            #         "namespace": "chitchat",
            #         "timestamp": 1787117130112,
            #         "data": (  # message类型事件，data是tuple格式
            #             # tuple的第一个位置可能是dict，也可能是AIMessage（手动返回AIMessage的情况）
            #             {"event": "content-block-delta", "delta": {"type": "text-delta", "text": "你好"}},
            #             {"thread_id": "973773a6-4e67-48f1-973a-6592bbff464b", ...}
            #         ),
            #     },
            #     "seq": 416,
            #     "type": "event"
            # }
            #
            # # custom类型event
            # {
            #     "method": "custom",
            #     "params": {
            #         "namespace": "chitchat",
            #         "timestamp": 1787117130112,
            #         "data": {},  # custom类型事件，data格式由事件发起者决定，不确定类型
            #     },
            #     "seq": 416,
            #     "type": "event"
            # }


        # 2.6.返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")

