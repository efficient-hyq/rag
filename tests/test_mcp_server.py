from __future__ import annotations

import asyncio
import inspect
import unittest
from unittest.mock import patch

from mcp.server.mcpserver.exceptions import ToolError

from rag.agent import tools
from rag.agent.mcp_server import mcp


class McpServerTests(unittest.TestCase):
    def test_exposes_existing_tools_with_the_same_contract(self) -> None:
        listed = asyncio.run(mcp.list_tools())
        by_name = {item.name: item for item in listed}
        expected = {item["function"]["name"]: item["function"] for item in tools.TOOLS}

        self.assertEqual(set(by_name), set(expected))
        for name, spec in expected.items():
            published = by_name[name]
            self.assertEqual(published.description, spec["description"])
            self.assertIsNone(published.output_schema)
            schema = published.input_schema
            self.assertEqual(set(schema["required"]), set(spec["parameters"]["required"]))
            signature = inspect.signature(tools.FUNCTIONS[name])
            for param_name, prop in spec["parameters"]["properties"].items():
                field = schema["properties"][param_name]
                self.assertEqual(field["description"], prop["description"])
                if "minimum" in prop:
                    self.assertEqual(field["minimum"], prop["minimum"])
                if "maximum" in prop:
                    self.assertEqual(field["maximum"], prop["maximum"])
                if param_name not in spec["parameters"]["required"]:
                    self.assertEqual(field["default"], signature.parameters[param_name].default)

    def test_tools_delegate_and_keep_json_text(self) -> None:
        cases = {
            "search_knowledge_base": ({"query": "谷歌订阅"}, {"query": "谷歌订阅", "top_k": 12}),
            "read_chunk": ({"node_id": "n1"}, {"node_id": "n1"}),
            "get_dependencies": ({"node_id": "n1"}, {"node_id": "n1"}),
            "read_neighbors": ({"node_id": "n1"}, {"node_id": "n1", "radius": 1}),
            "grep_docs": ({"pattern": "PAY_ERROR"}, {"pattern": "PAY_ERROR", "max_results": 15, "offset": 0}),
        }
        for name, (arguments, expected) in cases.items():
            with self.subTest(name=name):
                with patch.object(tools, name, return_value='{"ok":true}') as mocked:
                    result = asyncio.run(mcp.call_tool(name, arguments))
                self.assertEqual(result.content[0].text, '{"ok":true}')
                mocked.assert_called_once_with(**expected)

    def test_rejects_arguments_outside_the_tool_schema(self) -> None:
        cases = (
            ("search_knowledge_base", {"top_k": 12}),
            ("search_knowledge_base", {"query": "谷歌订阅", "top_k": 16}),
            ("read_neighbors", {"node_id": "n1", "radius": 0}),
            ("grep_docs", {"pattern": "PAY_ERROR", "offset": -1}),
        )
        for name, arguments in cases:
            with self.subTest(name=name, arguments=arguments):
                with patch.object(tools, name, return_value="[]") as mocked:
                    with self.assertRaises(ToolError):
                        asyncio.run(mcp.call_tool(name, arguments))
                mocked.assert_not_called()
