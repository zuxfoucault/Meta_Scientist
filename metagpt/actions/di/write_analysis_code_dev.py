# -*- encoding: utf-8 -*-
"""
@Date    :   2025/04/26 21:28:39
@Author  :   zuxfoucault
@File    :   write_analysis_code_dev.py
"""
from __future__ import annotations

# BUG:
from local_dev.llm_client_local import SEARCH_LLM
_llm = SEARCH_LLM.get_instance() if SEARCH_LLM._instance else None

from metagpt.actions import Action
from metagpt.prompts.di.write_analysis_code import (
    CHECK_DATA_PROMPT,
    DEBUG_REFLECTION_EXAMPLE,
    INTERPRETER_SYSTEM_MSG,
    REFLECTION_PROMPT,
    REFLECTION_SYSTEM_MSG,
    STRUCTUAL_PROMPT,
    SIMPLE_PYTHON_BLOCK,
)
from metagpt.schema import Message, Plan
from metagpt.utils.common import CodeParser, remove_comments
from metagpt.logs import logger


class WriteAnalysisCode(Action):
    async def _debug_with_reflection(self, context: list[Message], working_memory: list[Message]):
        reflection_prompt = REFLECTION_PROMPT.format(
            debug_example=DEBUG_REFLECTION_EXAMPLE,
            context=context,
            previous_impl=working_memory,
        )

        # NOTE: test if just below line would work
        if _llm:
          self.llm = _llm.optimize_llm
        rsp = await self._aask(reflection_prompt, system_msgs=[REFLECTION_SYSTEM_MSG])
        # reflection = json.loads(CodeParser.parse_code(block=None, text=rsp))
        # return reflection["improved_impl"]
        reflection = CodeParser.parse_code(block=None, text=rsp)
        return reflection

    async def run(
        self,
        user_requirement: str,
        plan_status: str = "",
        tool_info: str = "",
        working_memory: list[Message] = None,
        use_reflection: bool = False,
        memory: list[Message] = None,
        **kwargs,
    ) -> str:
        structual_prompt = STRUCTUAL_PROMPT.format(
            user_requirement=user_requirement,
            plan_status=plan_status,
            tool_info=tool_info,
        )

        working_memory = working_memory or []
        memory = memory or []
        context = self.llm.format_msg(memory + [Message(content=structual_prompt, role="user")] + working_memory)

        # LLM call
        if use_reflection:
            code = await self._debug_with_reflection(context=context, working_memory=working_memory)
        else:
            # BUG:
            # if _llm:
            #     rsp = await _llm.optimize_llm.aask(context, system_msgs=[INTERPRETER_SYSTEM_MSG], **kwargs)
            # else:
            #     rsp = await self.llm.aask(context, system_msgs=[INTERPRETER_SYSTEM_MSG], **kwargs)
            if _llm:
                self.llm = _llm.optimize_llm
            rsp = await self.llm.aask(context, system_msgs=[INTERPRETER_SYSTEM_MSG], **kwargs)
            code = CodeParser.parse_code(text=rsp, lang="python")
            # code, is_code = CodeParser.parse_code_check(block=None, text=rsp)
            # counter = 0
            # max_iterations = 5
            # while not is_code and counter < max_iterations:
            #     counter += 1
            #     logger.debug(f"ParseErr context87: {context}")
            #     logger.debug(f"ParseErr rsp88: {rsp}")
            #     logger.debug(f"ParseErr context89 #retry: {counter}")
            #     context = context.append({'content': f"Based on previous feedback: {rsp}"
            #                               f"generate the python code as the format: {SIMPLE_PYTHON_BLOCK}",
            #                               'role': 'user'})
            #     rsp = await self.llm.aask(context, system_msgs=[INTERPRETER_SYSTEM_MSG], **kwargs)
            #     code, is_code = CodeParser.parse_code_check(block=None, text=rsp)

        return code


class CheckData(Action):
    async def run(self, plan: Plan) -> dict:
        finished_tasks = plan.get_finished_tasks()
        code_written = [remove_comments(task.code) for task in finished_tasks]
        code_written = "\n\n".join(code_written)
        prompt = CHECK_DATA_PROMPT.format(code_written=code_written)
        # BUG:
        if _llm:
            self.llm = _llm.optimize_llm
        rsp = await self._aask(prompt)
        code = CodeParser.parse_code(text=rsp)
        return code
