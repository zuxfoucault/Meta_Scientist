# add source_algorithm
import json
from typing import Any, List, Optional

from metagpt.ext.sela.utils import clean_json_from_rsp, load_data_config

# BUG:
from metagpt.logs import logger
from metagpt.llm import LLM as _LLM
from local_dev.llm_client_local import SEARCH_LLM
from metagpt.provider.base_llm import BaseLLM


def LLM(_llm: Optional[BaseLLM] = None) -> BaseLLM:
    """get the default llm provider if name is None"""
    # return _LLM(ModelsConfig.default().get('Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int4'))
    return SEARCH_LLM.get_instance().optimize_llm


# from metagpt.configs.models_config import ModelsConfig


DATA_CONFIG = load_data_config()


DATASET_ALGORITHM_DESCRIPTION_SELA_PROMPT = """
# Dataset Description
{dataset}

# Dataset Metadata
{metadata}

# Dataset Head
{head}

# Quantum Algorithm Development
{source_algorithm}
"""

DATASET_DESCRIPTION_CUSTOM_PROMPT = """
# Dataset Description
{dataset_description}
"""

# BUG: minimizing task_type at the initial stage of protocal developing
# DATASET_INSIGHT_PROMPT = """
# ALGORITHM_INSIGHT_PROMPT = """
# {description}
#
# # Instruction
# Propose insights to help design better quantum machine learning algorithms to improve the performance of the model on this dataset.
#
# Conceptual Design
# a. Intuitive explanation of how the {source_algorithm} works in the classical setting.
# b. Clear mapping of every classical {source_algorithm} operation to its quantum analogue (e.g., data encoding, “goodness” metric, layerwise training without back‑prop).
# c. Comparison of hybrid vs. fully‑quantum options; decide which you will implement and justify the choice.
#
# Circuit / Model Architecture
# a. Data‑embedding strategy (angle, amplitude, or QAE‑style encoding).
# b. Choice and depth of variational blocks; describe parameter counts and entanglement pattern.
# c. Sketch the layered Forward-Forward network (ASCII diagram or pseudo‑code).
# d. Define the “goodness” function you will train on and explain how to measure it on a quantum computer.
#
# Training Workflow
# a. Forward‑only parameter updates for each layer (describe algorithmic steps).
# b. Cost functions and measurement outcomes.
# c. Classical optimization loop (choose optimizer, learning‑rate schedule, number of epochs, shot count).
# d. Batch handling for the dataset; mention whether to use full 64‑pixel vectors or reduced‑dimension PCA/autoencoder preprocessing.
#
# Implementation Plan
# a. Provide a code skeleton in Pennylane.
# b. Highlight library‑specific functions/constructs.
# c. Include placeholders where hyper‑parameter tuning or hardware backend selection occurs.
#
# Evaluation & Benchmarks
# a. Define metrics (accuracy, F1, training time, quantum‑resource usage).
# b. Outline how to perform a classical baseline for comparison.
#
# Extensions & Research Directions
# a. Possible improvements (e.g., quantum convolution, data re‑uploading, quantum dropout).
# b. How to integrate {source_algorithm} with quantum kernel methods or QLoRA fine‑tuning.
#
# Formatting & Reasoning Guidelines
# • Use numbered and indented sub‑sections exactly as above.
# • Think step‑by‑step; show intermediate reasoning for all non‑obvious choices.
# • When citing literature, use inline [Author, Year].
# • Conclude each major section with a one‑sentence “Key Takeaway”.
#
# Failure Modes to Avoid
# • Vague “black‑box” references—always specify circuits, parameters, or functions.
# • Overly large monolithic code dumps; prefer modular snippets.
#  Neglecting NISQ constraints such as depth, noise, and shot cost.
#
# Based on above, please provide 3-5 insights for each of the following tasks:
# Make sure each insight is diverse enough and can be implemented separately.
#
#
# # Format
# ```json
# [
#     {{
#         "task_type": "Quantum Algorithm",
#         "insights": [
#             "insight1",
#             "insight2",
#             "insight3",
#             ...
#             "insightN"
#         ]
#     }},
#     {{
#         "task_type": "Quantum-Enhanced Machine Learning Design",
#         "insights": [
#             "insight1",
#             "insight2",
#             "insight3",
#             ...
#             "insightN"
#         ]
#     }},
#     {{
#         "task_type": "Quantum {source_algorithm} Design",
#         "insights": [
#             "insight1",
#             "insight2",
#             "insight3",
#             ...
#             "insightN"
#         ]
#     }}
# ]
# ```
# """

ALGORITHM_INSIGHT_PROMPT = """
{description}

# Instruction
Propose insights to help design better quantum machine learning algorithms to improve the performance of the model.

Conceptual Design
a. Intuitive explanation of how the {source_algorithm} works in the classical setting.
b. Mapping of every classical {source_algorithm} operation to its quantum analogue.
c. Comparison of hybrid vs. fully‑quantum options; decide which you will implement and justify the choice.

Circuit / Model Architecture
a. Data‑embedding strategy (angle, amplitude, or QAE‑style encoding).
b. Choice and depth of variational blocks; describe parameter counts and entanglement pattern.

Implementation Plan
a. Provide a code skeleton in Pennylane.
b. Highlight library‑specific functions/constructs.
c. Include placeholders where hyper‑parameter tuning or hardware backend selection occurs.

Evaluation & Benchmarks
a. Define metrics (accuracy, F1, training time, quantum‑resource usage).
b. Outline how to perform a classical baseline for comparison.

Extensions & Research Directions
a. Possible improvements (e.g., quantum convolution, data re‑uploading, quantum dropout).

Formatting & Reasoning Guidelines
• Use numbered and indented sub‑sections exactly as above.
• Think step‑by‑step; show intermediate reasoning for all non‑obvious choices.
• When citing literature, use inline [Author, Year].
• Conclude each major section with a one‑sentence “Key Takeaway”.

Based on above, please provide 3-5 insights for each of the following tasks:
Make sure each insight is diverse enough and can be implemented separately.


# Format
```json
[
    {{
        "task_type": "Quantum Algorithm",
        "insights": [
            "insight1",
            "insight2",
            "insight3",
            ...
            "insightN"
        ]   
    }},
    {{
        "task_type": "Quantum-Enhanced Machine Learning Design",
        "insights": [
            "insight1",
            "insight2",
            "insight3",
            ...
            "insightN"
        ]   
    }},
    {{
        "task_type": "Quantum {source_algorithm} Design",
        "insights": [
            "insight1",
            "insight2",
            "insight3",
            ...
            "insightN"
        ]   
    }}
]
```
"""

INTEGRATE_PROMPT = """
# Research Report
{report}

# Instruction
Integrate important information on the Research Report list above into following insights accordingly.

Current Insight:
{insight}

Keep the format, please provide 3-5 insights for each of the following tasks:
Make sure each insight is diverse enough and can be implemented separately.

# Format
```json
[
    {{
        "task_type": "Quantum Algorithm",
        "insights": [
            "insight1",
            "insight2",
            "insight3",
            ...
            "insightN"
        ]   
    }},
    {{
        "task_type": "Quantum-Enhanced Machine Learning Design",
        "insights": [
            "insight1",
            "insight2",
            "insight3",
            ...
            "insightN"
        ]   
    }},
    {{
        "task_type": "Quantum {source_algorithm} Design",
        "insights": [
            "insight1",
            "insight2",
            "insight3",
            ...
            "insightN"
        ]   
    }}
]
```
"""

# BUG: need improve the quantum circuit design prompt, or including web-optimizing machenism
INSIGHT_PROPOSAL_PROMPT = """
You are an AI assistant tasked with developing better quantum machine learning algorithms and proposing new insights to improve its performance. Given the current solution code and development score, suggest innovative approaches to enhance the model performance.

Current Solution Code:
{solution_code}

Development Score: {dev_score}

Based on this information, propose 3-5 new insights across different aspects of the quantum machine learning design, such as Circuit / Model Architecture. Your insights should be specific, actionable, and have the potential to improve the model's performance.

Please format your response as a JSON array with the following structure:
[

    {{
        "task_type": "Quantum Algorithm",
        "insights": [
            "insight1",
            "insight2"
        ]   
    }},
    {{
        "task_type": "Quantum-Enhanced Machine Learning Design",
        "insights": [
            "insight1",
            "insight2"
        ]   
    }},
    {{
        "task_type": "Quantum {source_algorithm} Design",
        "insights": [
            "insight1",
            "insight2"
        ]   
    }}
]
"""

# "task_type": "Quantum Forward-Forward Algorithm Design",

KEY_DATASET_FEATURES = [
    "NumberOfClasses",
    "NumberOfFeatures",
    "NumberOfInstances",
    "NumberOfInstancesWithMissingValues",
    "NumberOfMissingValues",
    "NumberOfNumericFeatures",
    "NumberOfSymbolicFeatures",
]

TASK_TO_ID = []  # placeholder; move to function call


async def integrate_webscrapper(insight, llm, source_algorithm, topic="Quantum Multilayer Perceptron"):
    from metagpt.const import RESEARCH_PATH
    import re

    filename = re.sub(r'[\\/:"*?<>|]+', " ", topic)
    filename = filename.replace("\n", "")
    filepath = RESEARCH_PATH / f"{filename}.md"
    report = filepath.read_text()
    prompt = INTEGRATE_PROMPT.format(report=report, insight=insight, source_algorithm=source_algorithm)
    rsp = await llm.aask(prompt)
    return rsp


class SolutionDesigner:
    data_dir: str = DATA_CONFIG["datasets_dir"]

    async def generate_solutions(self, dataset_info, dataset_name, source_algorithm, save_insight_pool=True):
        llm = LLM()
        if type(dataset_info) == dict:
            description_prompt = DATASET_ALGORITHM_DESCRIPTION_SELA_PROMPT.format(
                dataset=dataset_info["description"],
                metadata=self.metadata_builder(dataset_info["metadata"]),
                head=dataset_info["df_head"],
                source_algorithm=source_algorithm,
            )
        else:
            description_prompt = DATASET_DESCRIPTION_CUSTOM_PROMPT.format(dataset_description=dataset_info)
        # context = DATASET_INSIGHT_PROMPT.format(description=description_prompt)
        context = ALGORITHM_INSIGHT_PROMPT.format(description=description_prompt, source_algorithm=source_algorithm)
        rsp = await llm.aask(context)
        rsp = clean_json_from_rsp(rsp)

        # NOTE: enable webscrapper integration
        integration = True
        if integration:
            rsp = await integrate_webscrapper(rsp, llm, source_algorithm=source_algorithm)
            rsp = clean_json_from_rsp(rsp)

        # BUG:
        try:
            json_obj = json.loads(rsp)
            # return json.dumps(json_obj, indent=4)
        except json.JSONDecodeError as e:
            logger.debug(f"JSONDecodeError355: {e}")
            logger.debug(f"JSONDecodeError_rsp356: {rsp}")
            logger.debug(f"JSONDecodeError_rsp357: {json_obj}")
            return ""
        insight_pool = self.process_insight_pool(json.loads(rsp), source_algorithm)
        if save_insight_pool:
            dataset_path = f"{self.data_dir}/{dataset_name}"
            self.save_insight_pool(dataset_path, insight_pool)
        return insight_pool

    async def propose_new_insights(self, solution, score, source_algorithm):
        llm = LLM()
        context = INSIGHT_PROPOSAL_PROMPT.format(
            solution_code=solution, dev_score=score, source_algorithm=source_algorithm
        )
        rsp = await llm.aask(context)
        rsp = clean_json_from_rsp(rsp)
        new_insights = self.process_insight_pool(json.loads(rsp), source_algorithm)
        return new_insights

    def process_insight_pool(self, insights_rsp, source_algorithm):
        source_algorithm_comment = f"Quantum {source_algorithm} Design"
        TASK_TO_ID = {
            "Quantum Algorithm": 1,
            "Quantum-Enhanced Machine Learning Design": 2,
            source_algorithm_comment: 3,
            "Algorithm Evaluation": 4,
        }

        insight_pool = []
        for task_type_insights in insights_rsp:
            task_type = task_type_insights["task_type"]
            for insight in task_type_insights["insights"]:
                insight_pool.append({"Insight": insight, "Category": task_type, "task_id": TASK_TO_ID[task_type]})
        return insight_pool

    # def process_insight_pool(self, insights_rsp):
    #     # dynamic task_id assignment
    #     insight_pool = []
    #     for task_type_insights in insights_rsp:
    #         task_type = task_type_insights["task_type"]
    #         # Check if task_type exists in TASK_TO_ID, if not, create a new ID
    #         if task_type not in TASK_TO_ID:
    #             # Find the maximum ID currently in use and add 1 for the new task type
    #             max_id = max(TASK_TO_ID.values()) if TASK_TO_ID else 0
    #             TASK_TO_ID[task_type] = max_id + 1
    #             logger.info(f"Created new task_id {TASK_TO_ID[task_type]} for task type: {task_type}")
    #
    #         for insight in task_type_insights["insights"]:
    #             # insight_pool.append({"Insight": insight, "Category": task_type, "task_id": TASK_TO_ID[task_type]})
    #             insight_pool.append({"Insight": insight, "Category": task_type, "task_id": TASK_TO_ID[task_type]})
    #     return insight_pool

    def metadata_builder(self, qualities):
        metadata = {}
        for key in KEY_DATASET_FEATURES:
            metadata[key] = qualities.get(key, "N/A")
        metadata_text = json.dumps(metadata, indent=4)
        return metadata_text

    def save_insight_pool(self, dataset_path, insight_pool):
        # fpath = f"{dataset_path}/ds_analysis_pool.json"
        # fpath = f"{dataset_path}/ds_insight_pool_o3m.json"
        # fpath = f"{dataset_path}/ds_insight_pool_o3_1.json"
        # fpath = f"{dataset_path}/ds_insight_pool_o3_mlp.json"
        fpath = f"{dataset_path}/ds_insight_pool_o3_mlp_int.json"
        with open(fpath, "w") as file:
            json.dump(insight_pool, file, indent=4)
