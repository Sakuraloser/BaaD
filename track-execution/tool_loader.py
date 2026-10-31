# -*- coding: utf-8 -*-
"""工具加载：本地 .py 工具，统一成 Tool。"""
import importlib.util
import inspect
import os


# ============================================================================
# Tool / ToolSet / ToolProvider
# ============================================================================
class Tool:
    """统一工具：一个名字 + 描述 + JSON Schema 参数 + 可调用实现。

    任何来源的本地 .py 工具都先归一化成 Tool，
    上层 solve 只认 Tool，不关心工具从哪来。
    """

    def __init__(self, name: str, description: str = "", parameters: dict = None, fn=None):
        self.name = name
        self.description = description
        self.parameters = parameters or {"type": "object", "properties": {}}
        self.fn = fn or (lambda **kw: "")

    def to_openai(self) -> dict:
        """转成 OpenAI function-calling 格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    async def run(self, **kwargs) -> str:
        """执行工具并统一转成字符串（异常向上抛，由调用方决定如何记录）。

        同时支持同步 fn 和异步 fn（如本地 async def run）。
        """
        result = self.fn(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return str(result)


class ToolSet:
    """一组工具；同时提供「给 API 的 openai 列表」和「按名执行的 impl 字典」。"""

    def __init__(self, tools):
        self.tools = list(tools)

    @property
    def openai(self) -> list:
        return [t.to_openai() for t in self.tools]

    @property
    def impl(self) -> dict:
        return {t.name: t for t in self.tools}

    async def invoke(self, name: str, kwargs: dict) -> str:
        tool = self.impl.get(name)
        if tool is None:
            return f"[{name}] 未实现"
        return await tool.run(**kwargs)

    def __len__(self):
        return len(self.tools)

    def __bool__(self):
        return bool(self.tools)


class ToolProvider:
    """工具来源抽象：把一串名字解析成 Tool 列表。"""

    def load(self, names) -> list:
        raise NotImplementedError


class LocalFileToolProvider(ToolProvider):
    """从 <base>/tools/<name>.py 加载工具（NAME/DESCRIPTION/PARAMETERS/run）。"""

    def __init__(self, base_dir: str):
        self.base_dir = base_dir

    def load(self, names) -> list:
        tools = []
        for name in names:
            if not name:
                continue
            path = name if os.path.isfile(name) else os.path.join(self.base_dir, "tools", f"{name}.py")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"找不到工具 {name!r}（应存在 {path}）")
            spec = importlib.util.spec_from_file_location(f"_tool_{name}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            tools.append(Tool(
                name=getattr(mod, "NAME", name),
                description=getattr(mod, "DESCRIPTION", ""),
                parameters=getattr(mod, "PARAMETERS", {"type": "object", "properties": {}}),
                fn=getattr(mod, "run"),
            ))
        return tools


def build_tool_provider(source: str, base_dir: str) -> ToolProvider:
    if source == "local":
        return LocalFileToolProvider(base_dir)
    raise ValueError(f"未知工具来源 {source!r}，仅支持: local")
