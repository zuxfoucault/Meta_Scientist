# -*- coding: utf-8 -*-
# @Date    : 3/30/2025 21:42
# @Author  : zuxfoucault
# @Desc    : Entrance of AFlow.

import argparse
from typing import Dict, List

# NOTE: init has to called before any other imports
from local_dev.llm_client_local import SEARCH_LLM
from metagpt.logs import define_log_level
logger = define_log_level(print_level="DEBUG")
# _model = "Qwen/QwQ-32B"
_model = "Skywork/Skywork-OR1-32B-Preview"
# _model = "gpt-4-turbo"

optimize_kwargs_reg = {"model": _model, "temperature": 0.7}
vl_kwargs_reg = {"model": _model, "temperature": 0.7}
optimize_kwargs_qwq32 = {
    "model": _model,
    "temperature": 0.6,
    "top_p": 0.95,
    "min_p": 0,
    "presence_penalty": 1.0,
    # "max_token": 32768, # 131072, # 32768,
    # "max_token": 128000, # 131072, # 32768,
    "max_token": 90000, #100000, # 131072, # 32768,
    "extra_body": dict({"top_k": 40}),
    "rope_scaling": {
        "factor": 4.0,
        # "original_max_position_embeddings": 32768, #40860,
        # "original_max_position_embeddings": 128000, #40860,
        "original_max_position_embeddings": 90000, #100000, #40860,
        "type": "yarn"
    }
}
optimize_kwargs_sk32 = {
    "model": _model,
    "temperature": 1,
    "top_p": 0.95,
    "min_p": 0,
    "presence_penalty": 1.0,
    # "max_token": 32768, # 131072, # 32768,
    # "max_token": 128000, # 131072, # 32768,
    "max_token": 90000, #100000, # 131072, # 32768,
    "extra_body": dict({"top_k": 40}),
    "rope_scaling": {
        "factor": 4.0,
        # "original_max_position_embeddings": 32768, #40860,
        # "original_max_position_embeddings": 128000, #40860,
        "original_max_position_embeddings": 90000, #100000, #40860,
        "type": "yarn"
    }
}

SEARCH_LLM.initialize(
    # optimize_kwargs=optimize_kwargs_reg,
    # vl_kwargs=vl_kwargs_reg)
    optimize_kwargs=optimize_kwargs_sk32,
    vl_kwargs=optimize_kwargs_sk32)

search_llm = SEARCH_LLM.get_instance()

from metagpt.configs.models_config import ModelsConfig
from metagpt.ext.aflow.data.download_data import download
# from metagpt.ext.aflow.scripts.optimizer import Optimizer
from metagpt.ext.aflow.scripts.optimizer_dev import Optimizer


class ExperimentConfig:
    def __init__(self, dataset: str, question_type: str, operators: List[str]):
        self.dataset = dataset
        self.question_type = question_type
        self.operators = operators


EXPERIMENT_CONFIGS: Dict[str, ExperimentConfig] = {
    "DROP": ExperimentConfig(
        dataset="DROP",
        question_type="qa",
        operators=["Custom", "AnswerGenerate", "ScEnsemble"],
    ),
    "HotpotQA": ExperimentConfig(
        dataset="HotpotQA",
        question_type="qa",
        operators=["Custom", "AnswerGenerate", "ScEnsemble"],
    ),
    "MATH": ExperimentConfig(
        dataset="MATH",
        question_type="math",
        operators=["Custom", "ScEnsemble", "Programmer"],
    ),
    "GSM8K": ExperimentConfig(
        dataset="GSM8K",
        question_type="math",
        operators=["Custom", "ScEnsemble", "Programmer"],
    ),
    "MBPP": ExperimentConfig(
        dataset="MBPP",
        question_type="code",
        operators=["Custom", "CustomCodeGenerate", "ScEnsemble", "Test"],
    ),
    "HumanEval": ExperimentConfig(
        dataset="HumanEval",
        question_type="code",
        operators=["Custom", "CustomCodeGenerate", "ScEnsemble", "Test"],
    ),
    "QML": ExperimentConfig(
        dataset="QML",
        question_type="code",
        operators=["Custom", "ScEnsemble", "Programmer", "CustomCodeGenerate", "Test"],
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description="AFlow Optimizer")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(EXPERIMENT_CONFIGS.keys()),
        required=True,
        help="Dataset type",
    )
    parser.add_argument("--sample", type=int, default=4, help="Sample count")
    parser.add_argument(
        "--optimized_path",
        type=str,
        default="metagpt/ext/aflow/scripts/optimized",
        help="Optimized result save path",
    )
    parser.add_argument("--initial_round", type=int, default=1, help="Initial round")
    parser.add_argument("--max_rounds", type=int, default=10, help="Max iteration rounds")
    # parser.add_argument("--max_rounds", type=int, default=3, help="Max iteration rounds")
    # parser.add_argument("--max_rounds", type=int, default=2, help="Max iteration rounds")
    parser.add_argument("--check_convergence", type=bool, default=True, help="Whether to enable early stop")
    # parser.add_argument("--validation_rounds", type=int, default=5, help="Validation rounds")
    parser.add_argument("--validation_rounds", type=int, default=1, help="Validation rounds")
    parser.add_argument(
        "--if_first_optimize",
        type=lambda x: x.lower() == "true",
        default=True,
        help="Whether to download dataset for the first time",
    )
    parser.add_argument(
        "--opt_model_name",
        type=str,
        default="claude-3-5-sonnet-20240620",
        help="Specifies the name of the model used for optimization tasks.",
    )
    parser.add_argument(
        "--exec_model_name",
        type=str,
        default="gpt-4o-mini",
        help="Specifies the name of the model used for execution tasks.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = EXPERIMENT_CONFIGS[args.dataset]
    
    # mini_llm_config = ModelsConfig.default().get("o1-preview")
    # claude_llm_config = ModelsConfig.default().get("claude-3-5-sonnet-20241022")
    #
    # optimize_kwargs = {"model": "claude-3-5-sonnet-20241022", "temperature": 0.7}
    # evaluate_kwargs = {"model": "gpt-4o-mini", "temperature": 0.3}

    
    # mini_llm_config = ModelsConfig.default().get("gpt-4-turbo")
    # mini_llm_config = ModelsConfig.default().get("claude-3-5-sonnet-20241022")
    # claude_llm_config = mini_llm_config
    # test = ModelsConfig.default().get("openai")
    #
    # models_config = ModelsConfig.default()
    # opt_llm_config = models_config.get(args.opt_model_name)
    # if opt_llm_config is None:
    #     raise ValueError(
    #         f"The optimization model '{args.opt_model_name}' was not found in the 'models' section of the configuration file. "
    #         "Please add it to the configuration file or specify a valid model using the --opt_model_name flag. "
    #     )
    #
    # exec_llm_config = models_config.get(args.exec_model_name)
    # if exec_llm_config is None:
    #     raise ValueError(
    #         f"The execution model '{args.exec_model_name}' was not found in the 'models' section of the configuration file. "
    #         "Please add it to the configuration file or specify a valid model using the --exec_model_name flag. "
    #     )
    
    # download(["datasets", "initial_rounds"], if_first_download=args.if_first_optimize)
    optimizer = Optimizer(
        dataset=config.dataset,
        question_type=config.question_type,
        opt_llm_config=search_llm.optimize_llm.config,
        exec_llm_config=search_llm.optimize_llm.config,
        check_convergence=args.check_convergence,
        operators=config.operators,
        optimized_path=args.optimized_path,
        sample=args.sample,
        initial_round=args.initial_round,
        max_rounds=args.max_rounds,
        validation_rounds=args.validation_rounds,
    )

    # Optimize workflow via setting the optimizer's mode to 'Graph'
    optimizer.optimize("Graph")

    # Test workflow via setting the optimizer's mode to 'Test'
    # optimizer.optimize("Test")
