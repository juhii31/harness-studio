import unittest

from backend.tool_registry import ToolRegistry
from backend.tools import add, multiply, word_count


class TestToolRegistry(unittest.TestCase):

    def setUp(self):
        self.registry = ToolRegistry()

        self.registry.register("add", "Add numbers", add)
        self.registry.register("multiply", "Multiply numbers", multiply)
        self.registry.register("word_count", "Count words", word_count)

    def test_registration(self):
        self.assertEqual(len(self.registry.tools), 3)

    def test_get_tool(self):
        tool = self.registry.get("add")
        self.assertEqual(tool.name, "add")
        self.assertEqual(tool.function, add)

    def test_execute_add(self):
        result = self.registry.execute("add", a=10, b=20)
        self.assertEqual(result, 30)

    def test_execute_multiply(self):
        result = self.registry.execute("multiply", a=5, b=4)
        self.assertEqual(result, 20)

    def test_word_count(self):
        result = self.registry.execute(
            "word_count",
            text="Building an agent harness"
        )
        self.assertEqual(result, 4)

    def test_list_tools(self):
        tools = self.registry.list_tools()
        self.assertEqual(len(tools), 3)

        names = [tool["name"] for tool in tools]

        self.assertIn("add", names)
        self.assertIn("multiply", names)
        self.assertIn("word_count", names)

    def test_duplicate_registration(self):
        with self.assertRaises(ValueError):
            self.registry.register("add", "Duplicate", add)

    def test_unknown_tool(self):
        with self.assertRaises(KeyError):
            self.registry.execute("unknown_tool")

    def test_missing_arguments(self):
        with self.assertRaises(TypeError):
            self.registry.execute("add", a=10)


if __name__ == "__main__":
    unittest.main()