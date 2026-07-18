import argparse
import asyncio

# NOTE: init has to called before any other imports
from local_dev.llm_client_local import SEARCH_LLM, RequestType
from metagpt.logs import define_log_level

logger = define_log_level(print_level="DEBUG")
# _model = "Qwen/QwQ-32B"
# _model = "Skywork/Skywork-OR1-32B-Preview"
# _model = "gpt-4-turbo"
# _model = "claude-3-7-sonnet-20250219"
_model = "claude-4-sonnet-20250514"
# _model = "qwen3-235b-a22b-thinking-2507"
# _model = "Qwen/Qwen3-14B"
# _model = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
# _model = "Qwen/Qwen3-235B-A22B"
# NOTE: REMEMBER TO MODIFY INITIALIZATION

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
    "max_token": 90000,  # 100000, # 131072, # 32768,
    "extra_body": dict({"top_k": 40}),
    "rope_scaling": {
        "factor": 4.0,
        # "original_max_position_embeddings": 32768, #40860,
        # "original_max_position_embeddings": 128000, #40860,
        "original_max_position_embeddings": 90000,  # 100000, #40860,
        "type": "yarn",
    },
}
vl_kwargs_qwq32 = {
    "model": _model,
    "temperature": 0.6,
    "top_p": 0.95,
    "min_p": 0,
    "presence_penalty": 1.0,
    # "max_token": 32768, #40860, # 131072,
    # "max_token": 128000, # 131072, # 32768,
    "max_token": 90000,  # 100000, # 131072, # 32768,
    "extra_body": dict({"top_k": 40}),
    "rope_scaling": {  # setup in huggingface model config
        "factor": 4.0,
        # "original_max_position_embeddings": 32768, # 40860,
        # "original_max_position_embeddings": 128000, #40860,
        "original_max_position_embeddings": 90000,  # 100000, #40860,
        "type": "yarn",
    },
}
optimize_kwargs_skyw32 = {
    "model": _model,
    "temperature": 1,
    "top_p": 0.95,
    "min_p": 0,
    "presence_penalty": 1.0,
    # "max_token": 32768, # 131072, # 32768,
    # "max_token": 128000, # 131072, # 32768,
    "max_token": 90000,  # 100000, # 131072, # 32768,
    "extra_body": dict({"top_k": 40}),
    "rope_scaling": {
        "factor": 4.0,
        # "original_max_position_embeddings": 32768, #40860,
        # "original_max_position_embeddings": 128000, #40860,
        "original_max_position_embeddings": 90000,  # 100000, #40860,
        "type": "yarn",
    },
}
# vl_kwargs_reg = {"model": _model, "temperature": 0.7}
SEARCH_LLM.initialize(optimize_kwargs=optimize_kwargs_reg, vl_kwargs=vl_kwargs_reg)
# optimize_kwargs=optimize_kwargs_skyw32,
# vl_kwargs=optimize_kwargs_skyw32)
# optimize_kwargs={"model": 'Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int4', "temperature": 0.7})
# optimize_kwargs={"model": "gpt-4-turbo", "temperature": 0.7})
logger.info(f"LLM: {_model}")


def test_run():
    llm = SEARCH_LLM.get_instance()
    llm = llm.optimize_llm
    asyncio.run(llm.aask("hello"))
    __import__("IPython").embed()
    q = __import__("functools").partial(__import__("os")._exit, 0)
    q()


# from metagpt.ext.sela.data.custom_task import get_mle_is_lower_better, get_mle_task_id
# from metagpt.ext.sela.runner.autogluon import GluonRunner
# from metagpt.ext.sela.runner.autosklearn import AutoSklearnRunner
# from metagpt.ext.sela.runner.custom import CustomRunner
# from metagpt.ext.sela.runner.mcts import MCTSRunner
# from metagpt.ext.sela.runner.mcts_dev import MCTSRunner
from metagpt.ext.sela.runner.mcts_quantum import MCTSRunner
from metagpt.ext.sela.runner.random_search import RandomSearchRunner

# from metagpt.ext.sela.runner.runner import Runner
# from metagpt.ext.sela.runner.runner_dev import Runner
from metagpt.ext.sela.runner.runner_quantum import Runner


def get_args(cmd=True):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_algorithm", type=str, default="multilayer perceptron algorirhm")
    parser.add_argument("--name", type=str, default="")
    parser.add_argument(
        "--exp_mode",
        type=str,
        default="mcts",
        choices=["mcts", "rs", "base", "custom", "greedy", "autogluon", "random", "autosklearn"],
    )
    parser.add_argument("--role_timeout", type=int, default=999999999)  # o_default: 1000
    get_di_args(parser)
    get_mcts_args(parser)
    get_rs_exp_args(parser)
    if cmd:
        args = parser.parse_args()
    else:
        args = parser.parse_args("")

    # if args.custom_dataset_dir:
    #     args.external_eval = False
    #     args.eval_func = "mlebench"
    #     args.from_scratch = True
    #     args.task = get_mle_task_id(args.custom_dataset_dir)
    #     args.low_is_better = get_mle_is_lower_better(args.task)
    return args


def get_mcts_args(parser):
    parser.add_argument("--load_tree", dest="load_tree", action="store_true")
    parser.add_argument("--no_load_tree", dest="load_tree", action="store_false")
    parser.set_defaults(load_tree=False)
    parser.add_argument("--rollouts", type=int, default=10)  # o_default: 5
    parser.add_argument("--use_fixed_insights", dest="use_fixed_insights", action="store_true")
    parser.set_defaults(use_fixed_insights=False)
    # parser.add_argument("--start_task_id", type=int, default=2) # if preprocessing images
    parser.add_argument("--start_task_id", type=int, default=1)
    parser.add_argument(
        "--from_scratch", dest="from_scratch", action="store_true", help="Generate solutions from scratch"
    )
    parser.set_defaults(from_scratch=False)
    parser.add_argument("--no_external_eval", dest="external_eval", action="store_false")
    parser.set_defaults(external_eval=True)
    parser.add_argument("--eval_func", type=str, default="sela", choices=["sela"])
    parser.add_argument("--custom_dataset_dir", type=str, default=None)
    parser.add_argument("--max_depth", type=int, default=4)
    # parser.add_argument("--max_depth", type=int, default=10)


def get_rs_exp_args(parser):
    parser.add_argument("--rs_mode", type=str, default="single", choices=["single", "set"])
    parser.add_argument("--is_multimodal", action="store_true", help="Specify if the model is multi-modal")


def get_di_args(parser):
    parser.add_argument("--task", type=str, default="titanic")
    parser.add_argument("--low_is_better", dest="low_is_better", action="store_true")
    parser.set_defaults(low_is_better=False)
    parser.add_argument("--reflection", dest="reflection", action="store_true")
    parser.add_argument("--no_reflection", dest="reflection", action="store_false")
    parser.add_argument("--num_experiments", type=int, default=1)
    parser.add_argument("--special_instruction", type=str, default=None, choices=["ag", "stacking", "text", "image"])
    parser.set_defaults(reflection=True)


async def main(args):
    # def main(args):

    if args.exp_mode == "mcts":
        logger.info(f"mcts: args: {args}")
        runner = MCTSRunner(args)
    elif args.exp_mode == "greedy":
        runner = MCTSRunner(args, tree_mode="greedy")
    elif args.exp_mode == "random":
        runner = MCTSRunner(args, tree_mode="random")
    elif args.exp_mode == "rs":
        runner = RandomSearchRunner(args)
    elif args.exp_mode == "base":
        runner = Runner(args)
    # elif args.exp_mode == "autogluon":
    #     runner = GluonRunner(args)
    # elif args.exp_mode == "custom":
    #     runner = CustomRunner(args)
    # elif args.exp_mode == "autosklearn":
    #     runner = AutoSklearnRunner(args)
    else:
        raise ValueError(f"Invalid exp_mode: {args.exp_mode}")
    await runner.run_experiment()
    # runner.run_experiment()


if __name__ == "__main__":
    # test_run()
    # import shutil
    # source = "/gpfs/fs0/project/a/aspuru/foucault/MetaGPT/metagpt/ext/sela/quantum_datasets.yaml"
    # destination = "/gpfs/fs0/project/a/aspuru/foucault/MetaGPT/metagpt/ext/sela/datasets.yaml"
    # shutil.copyfile(source, destination)
    # print("check dataset.yaml")
    # __import__("IPython").embed()
    # q = __import__("functools").partial(__import__("os")._exit, 0); q()

    args = get_args()
    asyncio.run(main(args))
    # main(args)
