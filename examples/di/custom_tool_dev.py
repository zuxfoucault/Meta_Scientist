#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Time    : 2024/3/22 10:54
@Author  : alexanderwu
@File    : custom_tool.py
"""

_model2 = 'Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int8'
_model = "Qwen/QwQ-32B"
from local_dev.llm_client_local import SEARCH_LLM, RequestType
SEARCH_LLM.initialize(
    optimize_kwargs={"model": _model, "temperature": 0.7},
    vl_kwargs={"model": _model2, "temperature": 0.7})

# from metagpt.roles.di.data_interpreter import DataInterpreter
from metagpt.roles.di.data_interpreter_dev import DataInterpreter
from metagpt.tools.tool_registry import register_tool


from metagpt.configs.models_config import ModelsConfig
from metagpt.context import Context
context = Context()
context.config.llm = ModelsConfig.default().get(_model)
_llm = SEARCH_LLM.get_instance()
_llm_config = _llm.optimize_llm.config

from metagpt.config2 import Config

_llmc = Config.default()
_llmc.llm.model = 'Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int8'


@register_tool()
def magic_function(arg1: str, arg2: int) -> dict:
    """
    The magic function that does something.

    Args:
        arg1 (str): ...
        arg2 (int): ...

    Returns:
        dict: ...
    """
    return {"arg1": arg1 * 3, "arg2": arg2 * 5}


async def main():
    di = DataInterpreter(tools=["magic_function"], context=context)
    await di.run("Just call the magic function with arg1 'A' and arg2 2. Tell me the result.")


if __name__ == "__main__":
    import asyncio

    di = DataInterpreter(tools=["magic_function"], context=context)
    __import__("IPython").embed()
    q = __import__("functools").partial(__import__("os")._exit, 0); q()

    asyncio.run(main())
