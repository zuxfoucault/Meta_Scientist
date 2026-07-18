from __future__ import annotations

from local_dev.llm_client_local import SEARCH_LLM

_llm = SEARCH_LLM.get_instance() if SEARCH_LLM._instance else None

import json
from typing import Literal

from pydantic import Field, model_validator

# from metagpt.actions.di.ask_review import ReviewConst
# from metagpt.actions.di.execute_nb_code import ExecuteNbCode
from metagpt.actions.di.execute_nb_q_code import ExecuteNbCode

# from metagpt.actions.di.write_analysis_code import CheckData, WriteAnalysisCode
# from metagpt.actions.di.write_quantum_code import CheckData, WriteAlgorithmCode, CheckResult
from metagpt.actions.di.write_q_coder import CheckData, WriteAlgorithmCode, CheckResult
from metagpt.logs import logger

# from metagpt.prompts.di.write_quantum_code import DATA_INFO
from metagpt.prompts.di.write_quantum_code import RESULT_INFO

# from metagpt.roles import Role
# from metagpt.roles.role_dev import Role
from metagpt.roles.role_quantum import RoleQuantum as Role
from metagpt.schema import Message, Task, TaskResult

# from metagpt.strategy.task_type import TaskType
from metagpt.strategy.task_type_quantum import TaskType

# from metagpt.tools.tool_recommend import BM25ToolRecommender, ToolRecommender
# from metagpt.tools.tool_recommend_dev import BM25ToolRecommender, ToolRecommender
from metagpt.tools.tool_recommend_quantum import BM25ToolRecommender, ToolRecommender
from metagpt.utils.common import CodeParser
from metagpt.utils.report import ThoughtReporter

REACT_THINK_PROMPT = """
# User Requirement
{user_requirement}
# Context
{context}

Output a json following the format:
```json
{{
    "thoughts": str = "Thoughts on current situation, reflect on how you should proceed to fulfill the user requirement",
    "state": bool = "Decide whether you need to take more actions to complete the user requirement. Return true if you think so. Return false if you think the requirement has been completely fulfilled."
}}
```
"""


class QuantumSearch(Role):
    name: str = "QS"
    profile: str = "Qauntum machine learning algorithm researcher"
    auto_run: bool = True
    use_plan: bool = True
    use_reflection: bool = False
    execute_code: ExecuteNbCode = Field(default_factory=ExecuteNbCode, exclude=True)
    tools: list[str] = []  # Use special symbol ["<all>"] to indicate use of all registered tools
    # goal: str = "based on the forward-forward algorithm, design a quantum version of quantum forward-forward algorithm utilizing quantum properties to enhance the model performance" # goal can't be set here
    tool_recommender: ToolRecommender = None
    react_mode: Literal["plan_and_act", "react"] = "plan_and_act"
    max_react_loop: int = 50  # used for react mode
    user_requirement: str = ""

    @model_validator(mode="after")
    def set_plan_and_tool(self) -> "Search":
        self._set_react_mode(react_mode=self.react_mode, max_react_loop=self.max_react_loop, auto_run=self.auto_run)
        self.use_plan = (
            self.react_mode == "plan_and_act"
        )  # create a flag for convenience, overwrite any passed-in value
        if self.tools and not self.tool_recommender:
            self.tool_recommender = BM25ToolRecommender(tools=self.tools)
        if _llm:
            self.llm = _llm.optimize_llm
        logger.debug(f"set_plan_and_tool: probably need to set up a _get_prefix here?")
        self.set_actions([WriteAlgorithmCode])
        self._set_state(0)
        return self

    @property
    def working_memory(self):
        return self.rc.working_memory

    async def _think(self) -> bool:
        """Useful in 'react' mode. Use LLM to decide whether and what to do next."""
        self.user_requirement = self.get_memories()[-1].content
        context = self.working_memory.get()

        if not context:
            # just started the run, we need action certainly
            self.working_memory.add(self.get_memories()[0])  # add user requirement to working memory
            self._set_state(0)
            return True

        prompt = REACT_THINK_PROMPT.format(user_requirement=user_requirement, context=context)
        async with ThoughtReporter(enable_llm_stream=True):
            rsp = await self.llm.aask(prompt)
            # BUG:
            logger.debug(f"_think:prompt: {prompt}")
            logger.debug(f"_think:self.llm: {self.llm}")
            logger.debug(f"_think:rsp: {rsp}")
        rsp_dict = json.loads(CodeParser.parse_code(text=rsp, lang="json"))
        self.working_memory.add(Message(content=rsp_dict["thoughts"], role="assistant"))
        need_action = rsp_dict["state"]
        self._set_state(0) if need_action else self._set_state(-1)

        return need_action

    async def _act(self) -> Message:
        """Useful in 'react' mode. Return a Message conforming to Role._act interface."""
        code, _, _ = await self._write_and_exec_code()
        return Message(content=code, role="assistant", sent_from=self._setting, cause_by=WriteAlgorithmCode)

    async def _plan_and_act(self) -> Message:
        self._set_state(0)
        try:
            rsp = await super()._plan_and_act()
            await self.execute_code.terminate()
            return rsp
        except Exception as e:
            await self.execute_code.terminate()
            raise e

    async def _act_on_task(self, current_task: Task) -> TaskResult:
        """Useful in 'plan_and_act' mode. Wrap the output in a TaskResult for review and confirmation."""
        code, result, is_success = await self._write_and_exec_code()

        # save `code` to scratchpad.py
        try:
            with open("scratchpad.py", "w", encoding="utf-8") as f:
                f.write(code)
            logger.info("Code saved to scratchpad.py successfully")
        except Exception as e:
            logger.error(f"Failed to save code to scratchpad.py: {e}")

        task_result = TaskResult(code=code, result=result, is_success=is_success)
        return task_result

    async def _write_and_exec_code(self, max_retry: int = 30):  # max_retry default: 3
        counter = 0
        success = False

        # plan info
        plan_status = self.planner.get_plan_status() if self.use_plan else ""

        # tool info
        if self.tool_recommender:
            context = (
                self.working_memory.get()[-1].content if self.working_memory.get() else ""
            )  # thoughts from _think stage in 'react' mode
            plan = self.planner.plan if self.use_plan else None
            tool_info = await self.tool_recommender.get_recommended_tool_info(context=context, plan=plan)
        else:
            tool_info = ""

        # data info
        # await self._check_data()
        # result info
        # await self._check_result()

        while not success and counter < max_retry:
            ### write code ###
            code, cause_by = await self._write_code(counter, plan_status, tool_info)

            self.working_memory.add(Message(content=code, role="assistant", cause_by=cause_by))

            ### execute code ###
            result, success = await self.execute_code.run(code)
            # print(result)
            logger.info("execute code result:")
            logger.info(f"{result}")

            self.working_memory.add(Message(content=result, role="user", cause_by=ExecuteNbCode))

            ### process execution result ###
            counter += 1

            # if not success and counter >= max_retry:
            #     logger.info("coding failed!")
            #     review, _ = await self.planner.ask_review(auto_run=False, trigger=ReviewConst.CODE_REVIEW_TRIGGER)
            #     if ReviewConst.CHANGE_WORDS[0] in review:
            #         counter = 0  # redo the task again with help of human suggestions

        return code, result, success

    async def _write_code(
        self,
        counter: int,
        plan_status: str = "",
        tool_info: str = "",
    ):
        todo = self.rc.todo  # todo is WriteQuantumCode or WriteAlgorithmCode
        # NOTE: for coder
        if todo.init_coder:
            todo.init_coder()  # init third party coder
        # todo.init_coder() # init third party coder
        logger.debug(f"if coder?: {todo}")
        logger.debug(f"if coder?: {todo.coder}")
        logger.info(f"ready to {todo.name}")
        use_reflection = counter > 0 and self.use_reflection  # only use reflection after the first trial

        code = await todo.run(
            user_requirement=self.user_requirement,
            plan_status=plan_status,
            tool_info=tool_info,
            working_memory=self.working_memory.get(),
            use_reflection=use_reflection,
        )

        return code, todo

    async def _check_data(self):
        if (
            not self.use_plan
            or not self.planner.plan.get_finished_tasks()
            or self.planner.plan.current_task.task_type
            not in [
                TaskType.DATA_PREPROCESS.type_name,
                TaskType.FEATURE_ENGINEERING.type_name,
                TaskType.MODEL_TRAIN.type_name,
            ]
        ):
            return
        logger.info("Check updated data")
        # BUG:
        # if _llm:
        #     _chat = CheckData(model_config=_llm_config)
        #     code = await _chat.run(self.planner.plan)
        # else:
        #     code = await CheckData().run(self.planner.plan)
        code = await CheckData().run(self.planner.plan)
        if not code.strip():
            return
        result, success = await self.execute_code.run(code)
        if success:
            print(result)
            result_info = RESULT_INFO.format(info=result)
            self.working_memory.add(Message(content=result_info, role="user", cause_by=CheckData))

    async def _check_result(self):
        if (
            not self.use_plan
            or not self.planner.plan.get_finished_tasks()
            or self.planner.plan.current_task.task_type
            not in [
                TaskType.QUANTUM_ALGORITHM.type_name,
                TaskType.QUANTUM_MACHINE_LEARNING_ALGORITHM.type_name,
                TaskType.QUANTUM_FORWARD_FORWARD_ALGORITHM.type_name,
            ]
        ):
            return
        logger.info("Check updated result and code")
        code = await CheckResult().run(self.planner.plan)
        if not code.strip():
            return
        result, success = await self.execute_code.run(code)
        if success:
            # print(result)
            logger.info(f"Successfully execute code, result:")
            logger.info(f"{result}")
            result_info = RESULT_INFO.format(info=result)
            self.working_memory.add(Message(content=result_info, role="user", cause_by=CheckResult))
