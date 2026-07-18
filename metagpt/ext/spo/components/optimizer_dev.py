# -*- coding: utf-8 -*-
# @Date    : 8/12/2024 22:00 PM
# @Author  : issac
# @Desc    : optimizer for prompt

import asyncio
from pathlib import Path
from typing import List

from metagpt.ext.spo.prompts.optimize_prompt import PROMPT_OPTIMIZE_PROMPT
from metagpt.ext.spo.utils import load
from metagpt.ext.spo.utils.data_utils import DataUtils
# from metagpt.ext.spo.utils.evaluation_utils import EvaluationUtils
from metagpt.ext.spo.utils.evaluation_utils_dev import EvaluationUtils
from metagpt.ext.spo.utils.llm_client_dev import SPO_LLM, RequestType, extract_content
from metagpt.ext.spo.utils.prompt_utils import PromptUtils
from metagpt.logs import logger


class PromptOptimizer:
    def __init__(
        self,
        optimized_path: str = None,
        initial_round: int = 1,
        max_rounds: int = 10,
        name: str = "",
        template: str = "",
    ) -> None:
        self.dataset = name
        self.root_path = Path(optimized_path) / self.name
        self.top_scores = []
        self.round = initial_round
        self.max_rounds = max_rounds
        self.template = template

        self.prompt_utils = PromptUtils(self.root_path)
        self.data_utils = DataUtils(self.root_path)
        self.evaluation_utils = EvaluationUtils(self.root_path)
        self.llm = SPO_LLM.get_instance()

    def optimize(self):
        for opt_round in range(self.max_rounds):
            # loop = asyncio.new_event_loop()
            # asyncio.set_event_loop(loop)
            # loop.run_until_complete(self._optimize_prompt())
            # prompt = loop.run_until_complete(self._optimize_prompt())
            prompt = self._optimize_prompt()
            logger.info(f"Prompt generated in round {self.round}: {prompt}")
            self.round += 1

        self.show_final_result()

    def show_final_result(self):
        best_round = self.data_utils.get_best_round()

        logger.info("\n" + "=" * 50)
        logger.info("\n🏆 OPTIMIZATION COMPLETED - FINAL RESULTS 🏆\n")
        logger.info(f"\n📌 Best Performing Round: {best_round['round']}")
        logger.info(f"\n🎯 Final Optimized Prompt:\n{best_round['prompt']}")
        logger.info("\n" + "=" * 50 + "\n")

    # async def _optimize_prompt(self):
    def _optimize_prompt(self):
        prompt_path = f"{self.root_path}/prompts"
        load.set_file_name(self.template)

        data = self.data_utils.load_results(prompt_path)

        if self.round == 1:
            
            logger.info("\n⚡ RUNNING Round 1 PROMPT ⚡\n")

            directory = self.prompt_utils.create_round_directory(prompt_path, self.round)
            # Load prompt using prompt_utils

            prompt, _, _, _ = load.load_meta_data()
            self.prompt = prompt
            self.prompt_utils.write_prompt(directory, prompt=self.prompt)
            # new_samples = await self.evaluation_utils.execute_prompt(self, directory, initial=True)
            # _, answers = await self.evaluation_utils.evaluate_prompt(
            #     self, None, new_samples, path=prompt_path, data=data, initial=True
            # )
            
            # print("prompt")
            # __import__("IPython").embed()
            # q = __import__("functools").partial(__import__("os")._exit, 0); q()

            # new_samples = asyncio.run(self.evaluation_utils.execute_prompt(self, directory, initial=True))
            # _, answers = asyncio.run(self.evaluation_utils.evaluate_prompt(
            #     self, None, new_samples, path=prompt_path, data=data, initial=True
            # ))
            new_samples = self.evaluation_utils.execute_prompt(self, directory, initial=True)
            # NOTE: new_samples is another qa set with llm generated answers
            _, answers = self.evaluation_utils.evaluate_prompt(
                self, None, new_samples, path=prompt_path, data=data, initial=True
            )
            self.prompt_utils.write_answers(directory, answers=answers)
 
            # BUG:
            # print(f"_optimize_prompt: {self.round}")
            # __import__("IPython").embed()
            # q = __import__("functools").partial(__import__("os")._exit, 0); q()

        _, requirements, qa, count = load.load_meta_data()

        directory = self.prompt_utils.create_round_directory(prompt_path, self.round + 1)

        samples = self.data_utils.get_best_round()

        logger.info(f"\n🚀Round {self.round+1} OPTIMIZATION STARTING 🚀\n")
        logger.info(f"\nSelecting prompt for round {samples['round']} and advancing to the iteration phase\n")


        golden_answer = self.data_utils.list_to_markdown(qa)
        best_answer = self.data_utils.list_to_markdown(samples["answers"])

        optimize_prompt = PROMPT_OPTIMIZE_PROMPT.format(
            prompt=samples["prompt"],
            answers=best_answer,
            requirements=requirements,
            golden_answers=golden_answer,
            count=count,
        )

        # BUG:
        # here is the issue, due to anthropic call failed
        # print(f"optimize_prompt: optimize_prompt")
        # response = await self.llm.responser(
        #     request_type=RequestType.OPTIMIZE, messages=[{"role": "user", "content": optimize_prompt}]
        # )
        # response = asyncio.run(self.llm.responser(
        #     request_type=RequestType.OPTIMIZE, messages=[{"role": "user", "content": optimize_prompt}]
        # ))
        response = self.llm.responser(
            request_type=RequestType.OPTIMIZE, messages=[{"role": "user", "content": optimize_prompt}]
        )

        # NOTE: what's modified
        modification = extract_content(response, "modification")

        logger.info(f"Modification of this round: {modification}")

        # NOTE: generated optimized prompt
        prompt = extract_content(response, "prompt")

        if prompt:
            self.prompt = prompt
        else:
            self.prompt = ""

        logger.info("\n🎯 NEW PROMPT GENERATED 🎯\n")
        logger.info(f"\nRound {self.round+1} Prompt: {self.prompt}\n")

        self.prompt_utils.write_prompt(directory, prompt=self.prompt)

        logger.info("\n⚡ RUNNING OPTIMIZED PROMPT ⚡\n")
        # new_samples = await self.evaluation_utils.execute_prompt(self, directory, data)
        new_samples = self.evaluation_utils.execute_prompt(self, directory, data)

        logger.info("\n📊 EVALUATING OPTIMIZED PROMPT 📊\n")

        # success, answers = await self.evaluation_utils.evaluate_prompt(
        #     self, samples, new_samples, path=prompt_path, data=data, initial=False
        # )
        success, answers = self.evaluation_utils.evaluate_prompt(
            self, samples, new_samples, path=prompt_path, data=data, initial=False
        )

        self.prompt_utils.write_answers(directory, answers=answers)

        logger.info("\n🎯 OPTIMIZATION RESULT 🎯\n")
        logger.info(f"\nRound {self.round + 1} Optimization: {'✅ SUCCESS' if success else '❌ FAILED'}\n")

        # BUG:
        # if self.round == 2:
        #     print(f"_optimize_prompt: {self.round}")
        #     __import__("IPython").embed()
        #     q = __import__("functools").partial(__import__("os")._exit, 0); q()
        return prompt

    async def _test_prompt(self):
    # def _test_prompt(self):
        load.set_file_name(self.template)

        prompt_path = f"{self.root_path}/prompts"
        data = self.data_utils.load_results(prompt_path)

        directory = self.prompt_utils.create_round_directory(prompt_path, self.round)
        # Load prompt using prompt_utils

        new_sample = await self.evaluation_utils.execute_prompt(self, directory, data)
        # new_sample = self.evaluation_utils.execute_prompt(self, directory, data)
        self.prompt_utils.write_answers(directory, answers=new_sample["answers"], name="test_answers.txt")

        logger.info(new_sample)

        logger.info(self.round)

        return None
