# -*- encoding: utf-8 -*-
"""
@Date    :   2025/03/11 13:19:39
@Author  :   zuxfoucault
@File    :   write_quantum_code.py
"""
from __future__ import annotations

# BUG:
from local_dev.llm_client_local import SEARCH_LLM
_llm = SEARCH_LLM.get_instance() if SEARCH_LLM._instance else None

from metagpt.actions import Action
from metagpt.prompts.di.write_quantum_code import (
    CHECK_RESULTS_PROMPT,
    DEBUG_REFLECTION_EXAMPLE,
    RESEARCHER_SYSTEM_MSG,
    REFLECTION_PROMPT,
    REFLECTION_SYSTEM_MSG,
    STRUCTUAL_PROMPT,
    SIMPLE_PYTHON_BLOCK,
)
from metagpt.schema import Message, Plan
from metagpt.utils.common import CodeParser, remove_comments
from metagpt.logs import logger

# NOTE:
from metagpt.utils.text import generate_prompt_chunk, reduce_message_length
from metagpt.ext.sela.data.dataset_quantum import get_source_code

class WriteAlgorithmCode(Action):
    async def _debug_with_reflection(self, context: list[Message], working_memory: list[Message]):
        reflection_prompt = REFLECTION_PROMPT.format(
            debug_example=DEBUG_REFLECTION_EXAMPLE,
            context=context,
            classical_algorithm=get_source_code(),
            previous_impl=working_memory,
        )

        logger.debug(f"WriteAlgorithmCode reflection_prompt41: {reflection_prompt}")

        # NOTE: plasticity
        if _llm:
          self.llm = _llm.optimize_llm
        rsp = await self._aask(reflection_prompt, system_msgs=[REFLECTION_SYSTEM_MSG])

        # retry_count = 0
        # while retry_count < 3:
        #     try:
        #         rsp = await self._aask(reflection_prompt, system_msgs=[REFLECTION_SYSTEM_MSG])
        #         break
        #     except Exception as e:
        #         logger.error(f"Error during LLM request: {str(e)}")
        #         if "BadRequestError" in str(e):
        #             logger.debug(f"_debug previous_impl41: {working_memory}")
        #             reflection_prompt = reduce_message_length(rsp, self.llm.model_name, system_text=[REFLECTION_SYSTEM_MSG])
        #             retry_count += 1

        # reflection = json.loads(CodeParser.parse_code(block=None, text=rsp))
        # return reflection["improved_impl"]
        reflection = CodeParser.parse_code(block=None, text=rsp)
        logger.debug(f"WriteAlgorithmCode reflection41: {reflection}")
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
        # NOTE: plasticity
        if _llm:
          self.llm = _llm.optimize_llm
        context = self.llm.format_msg(memory + [Message(content=structual_prompt, role="user")] + working_memory)

        # LLM call
        if use_reflection:
            code = await self._debug_with_reflection(context=context, working_memory=working_memory)
        else:
            # # BUG:
            if _llm:
                self.llm = _llm.optimize_llm
            rsp = await self.llm.aask(context, system_msgs=[RESEARCHER_SYSTEM_MSG], **kwargs)
            code = CodeParser.parse_code(text=rsp, lang="python")

        return code


class CheckData(Action):
    async def run(self, plan: Plan) -> dict:
        finished_tasks = plan.get_finished_tasks()
        code_written = [remove_comments(task.code) for task in finished_tasks]
        code_written = "\n\n".join(code_written)
        prompt = CHECK_RESULTS_PROMPT.format(code_written=code_written)
        # BUG:
        if _llm:
            self.llm = _llm.optimize_llm
        rsp = await self._aask(prompt)
        code = CodeParser.parse_code(text=rsp)
        return code


class CheckResult(Action):
    async def run(self, plan: Plan) -> dict:
        logger.debug(f"running CheckResult")
        finished_tasks = plan.get_finished_tasks()
        code_written = [remove_comments(task.code) for task in finished_tasks]
        code_written = "\n\n".join(code_written)
        prompt = CHECK_RESULTS_PROMPT.format(code_written=code_written)
        # "think about how to impove it and suggest new code snippets"
        # BUG:
        if _llm:
            self.llm = _llm.optimize_llm
        # BUG:
        # rsp = await self._aask(prompt) # replace CheckResult sys prompt
        rsp = await self.llm.aask(prompt, system_msgs=[RESEARCHER_SYSTEM_MSG])
        code = CodeParser.parse_code(text=rsp)
        return code
