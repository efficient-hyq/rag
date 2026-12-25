"""用 MCP 服务暴露知识库工具。

mcp 2 将 FastMCP 改名为 MCPServer，`mcp.server.fastmcp` 会直接抛出 ModuleNotFoundError。
本模块使用当前 SDK 的 MCPServer，通过 stdio 提供与 `rag.agent.tools` 相同的五个工具。
工具说明和参数约束以 `TOOLS` 为准，避免两处定义漂移。返回值仍是这些函数原来的 JSON 字符串。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from rag.agent import tools
from rag.shared.logging_utils import configure_console_logging


def _spec(name: str) -> dict[str, Any]:
    for item in tools.TOOLS:
        function = item["function"]
        if function["name"] == name:
            return function
    raise KeyError(name)


def _field(tool_name: str, param_name: str) -> Any:
    """从 TOOLS 取出参数说明和数值边界，交给 MCP 在调用前校验。"""
    prop = _spec(tool_name)["parameters"]["properties"][param_name]
    bounds: dict[str, int] = {}
    if "minimum" in prop:
        bounds["ge"] = int(prop["minimum"])
    if "maximum" in prop:
        bounds["le"] = int(prop["maximum"])
    return Field(description=str(prop["description"]), **bounds)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[None]:
    """服务真正启动后再配置日志，避免测试导入时改掉根日志。"""
    configure_console_logging()
    logger = logging.getLogger("rag.agent.mcp_server")
    logger.info("知识库 MCP 服务启动 | transport=stdio")
    try:
        yield None
    finally:
        logger.info("知识库 MCP 服务停止")


mcp = MCPServer(
    "rag",
    title="知识库检索",
    description="检索已发布知识库中的文档片段。",
    instructions=(
        "依据知识库资料回答问题。先用 search_knowledge_base 或 grep_docs 查找，"
        "摘要不够时再对返回的 node_id 调用 read_chunk。同文档前后文用 read_neighbors，"
        "必要前置用 get_dependencies。只使用工具返回的 node_id，不要编造。"
        "已废弃、已过时和删除线章节不能当作资料。单次检索不超过 15 条。"
    ),
    lifespan=_lifespan,
)


@mcp.tool(description=_spec("search_knowledge_base")["description"], structured_output=False)
def search_knowledge_base(
    query: Annotated[str, _field("search_knowledge_base", "query")],
    top_k: Annotated[int, _field("search_knowledge_base", "top_k")] = tools.DEFAULT_TOP_K,
) -> str:
    return tools.search_knowledge_base(query=query, top_k=top_k)


@mcp.tool(description=_spec("read_chunk")["description"], structured_output=False)
def read_chunk(
    node_id: Annotated[str, _field("read_chunk", "node_id")],
) -> str:
    return tools.read_chunk(node_id=node_id)


@mcp.tool(description=_spec("get_dependencies")["description"], structured_output=False)
def get_dependencies(
    node_id: Annotated[str, _field("get_dependencies", "node_id")],
) -> str:
    return tools.get_dependencies(node_id=node_id)


@mcp.tool(description=_spec("read_neighbors")["description"], structured_output=False)
def read_neighbors(
    node_id: Annotated[str, _field("read_neighbors", "node_id")],
    radius: Annotated[int, _field("read_neighbors", "radius")] = 1,
) -> str:
    return tools.read_neighbors(node_id=node_id, radius=radius)


@mcp.tool(description=_spec("grep_docs")["description"], structured_output=False)
def grep_docs(
    pattern: Annotated[str, _field("grep_docs", "pattern")],
    max_results: Annotated[int, _field("grep_docs", "max_results")] = tools.MAX_TOP_K,
    offset: Annotated[int, _field("grep_docs", "offset")] = 0,
) -> str:
    return tools.grep_docs(pattern=pattern, max_results=max_results, offset=offset)


def main() -> None:
    """以 stdio 启动知识库 MCP 服务。协议占用 stdout，日志在启动时改到 stderr。"""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
