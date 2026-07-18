#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Time    : 2025/3/30 15:28
@Author  : zuxfoucault
@File    : llm_dev.py
"""
from typing import Optional

from metagpt.configs.llm_config import LLMConfig
# from metagpt.context import Context
from metagpt.context_dev import Context
from metagpt.provider.base_llm import BaseLLM


def LLM(llm_config: Optional[LLMConfig] = None, context: Context = None) -> BaseLLM:
    """get the default llm provider if name is None"""
    # print('llm')
    # __import__("IPython").embed()
    # q = __import__("functools").partial(__import__("os")._exit, 0); q()
    ctx = context or Context()
    if llm_config is not None:
        return ctx.llm_with_cost_manager_from_llm_config(llm_config)
    return ctx.llm()
