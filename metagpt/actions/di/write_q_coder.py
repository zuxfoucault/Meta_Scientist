# -*- encoding: utf-8 -*-
"""
@Date    :   2025/05/20 21:05:39
@Author  :   zuxfoucault
@File    :   write_q_coder.py
"""

from __future__ import annotations

import os

# Set AIDER_DISABLE_PLAYWRIGHT to True
os.environ["AIDER_DISABLE_PLAYWRIGHT"] = "True"

# BUG:
from local_dev.llm_client_local import SEARCH_LLM

_llm = SEARCH_LLM.get_instance() if SEARCH_LLM._instance else None

from typing import Any
from pydantic import Field

from aider.coders import Coder
from aider.models import Model
from aider.io import InputOutput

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
from metagpt.config2 import config
from metagpt.utils.common import OutputParser


PREDICTION_RESULT_FILE_PROPMPT = """
## Saving Dev and Test Predictions
1. Save the quantum-enhanced model prediction results of the dev set in the csv file `./dev_predictions.csv`
2. Save the quantum-enhanced model prediction results of the test set in the csv file `./test_predictions.csv`
3. Specifically, calling the function {qs_code} to save predictions
- Both files should contain a single column named `target` with the predicted values.
4. Make sure the prediction results are in the same format as the target column in the original training set. 
"""

# NOTE: need to adapt for FF
LOAD_DATA_DIGITS = """
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from metagpt.ext.sela.data.dataset_quantum import get_split_dataset_path
from metagpt.ext.sela.utils import DATA_CONFIG
import pandas as pd

def load_data_digits():
    # Load the digits dataset with features (X_digits) and labels (y_digits)
    split_dataset_path = get_split_dataset_path("digits", DATA_CONFIG)
    train_wo_target_path = split_dataset_path["train_wo_target"]
    train_target_path = split_dataset_path["train_target"]
    dev_wo_target_path = split_dataset_path["dev_wo_target"]
    dev_target_path = split_dataset_path["dev_target"]
    test_wo_target_path = split_dataset_path["test_wo_target"]
    test_target_path = split_dataset_path["test_target"]

    # Load csv files into numpy arrays
    X_train = pd.read_csv(train_wo_target_path).to_numpy()
    y_train = pd.read_csv(train_target_path).to_numpy()
    X_dev = pd.read_csv(dev_wo_target_path).to_numpy()
    y_dev = pd.read_csv(dev_target_path).to_numpy()
    X_test = pd.read_csv(test_wo_target_path).to_numpy()
    y_test = pd.read_csv(test_target_path).to_numpy()

    return X_train, X_dev, X_test, y_train, y_dev, y_test
"""


class WriteAlgorithmCode(Action):
    # Exclude coder from serialization
    model_config = {"arbitrary_types_allowed": True}
    coder: Any = Field(default=None, exclude=True)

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
        # rsp = self.coder.run(reflection_prompt)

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
        # reflection = CodeParser.parse_code(block=None, text=rsp, lang="python")
        # code = CodeParser.parse_code_think(block=None, text=rsp, lang="python")
        code = OutputParser.parse_python_code(text=rsp)
        logger.debug(f"Write_q_Code reflection_after_parse83: {code}")
        return code

    def init_coder(self):
        fnames = [f"{config.workspace.path}/scratchpad.py"]
        io = InputOutput(yes=True, chat_history_file=f"{config.workspace.path}/test_aider.txt")
        if _llm:
            self.llm = _llm.optimize_llm
        model = self.llm.config.model
        logger.debug(f"aider model: {model}")

        # catching vllm hosted models
        if "qwen" in model.lower():
            model = "hosted_vllm/" + model

        aider_model = Model(model)
        if "hosted_vllm" in model.lower():
            # aider_model.extra_params = {"api_key": "None", "api_base": "http://kn170:8000/v1"}
            aider_model.extra_params = {"api_key": "None", "api_base": self.llm.config.base_url}

        self.coder = Coder.create(
            main_model=aider_model,
            fnames=fnames,
            io=io,
            stream=False,
            use_git=False,
            edit_format="diff",
            detect_urls=False,
        )  # edit_format="udiff", previously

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
            # BUG:
            if _llm:
                self.llm = _llm.optimize_llm
            # rsp = await self.llm.aask(context, system_msgs=[RESEARCHER_SYSTEM_MSG], **kwargs)
            # TODO: run test
            logger.debug(f"WriteAlgorithmCode context: {context}")
            while context[-1]["content"] == "":
                context.pop()

            if len(context) == 0:
                return

            rsp = self.coder.run(context[-1]["content"])

            logger.debug(f"WriteAlgorithmCode context: {context[-1]['content']}")
            _content = f"Important! Don't generate dataset! Make sure to load data from this:\n {LOAD_DATA_DIGITS} r\n\n # Python code to check:\n {rsp}"
            context = [{"role": "user", "content": _content}]
            logger.debug(f"WriteAlgorithmCode check load_data_digits: {context[-1]['content']}")
            rsp = await self.llm.aask(context, system_msgs=[RESEARCHER_SYSTEM_MSG], **kwargs)
            logger.debug(f"After check load_data_digits: {rsp}")

            _content = f"Make sure the python code following the instruction:\n {PREDICTION_RESULT_FILE_PROPMPT} r\n\n # Python code to check:\n {rsp}"
            context = [{"role": "user", "content": _content}]
            logger.debug(f"WriteAlgorithmCode check prediction.csv: {context[-1]['content']}")
            rsp = await self.llm.aask(context, system_msgs=[RESEARCHER_SYSTEM_MSG], **kwargs)
            logger.debug(f"After check prediction.csv: {rsp}")

            # logger.debug(f"WriteAlgorithmCode context: {context[-1]['content']}")
            _content = f"Output the python code in the format that will be exctuted in the pytnon interpreter\n\n # Python code to parse:\n {rsp}"
            context = [{"role": "user", "content": _content}]
            logger.debug(f"WriteAlgorithmCode clean python code context: {context[-1]['content']}")
            rsp = await self.llm.aask(context, system_msgs=[RESEARCHER_SYSTEM_MSG], **kwargs)
            logger.debug(f"After clean python: {rsp}")

            # code = CodeParser.parse_code_think(text=rsp, lang="python")
            code = OutputParser.parse_python_code(text=rsp)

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
        code = CodeParser.parse_code_think(text=rsp, lang="python")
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
