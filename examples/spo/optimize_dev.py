import argparse

# from metagpt.ext.spo.components.optimizer_dev import PromptOptimizer
from metagpt.ext.spo.components.optimizer import PromptOptimizer
# from metagpt.ext.spo.utils.llm_client_dev import SPO_LLM
from metagpt.ext.spo.utils.llm_client import SPO_LLM

from metagpt.logs import define_log_level
logger = define_log_level(print_level="DEBUG")


def parse_args():
    parser = argparse.ArgumentParser(description="SPO PromptOptimizer CLI")

    # LLM parameter
    parser.add_argument("--opt-model", type=str, default="claude-3-5-sonnet-20240620", help="Model for optimization")
    # parser.add_argument("--opt-model", type=str, default="claude-3-5-sonnet-20240620", help="Model for optimization")
    # parser.add_argument("--opt-model", type=str, default="claude-3-5-sonnet-20241022", help="Model for optimization")
    # parser.add_argument("--opt-model", type=str, default="claude-3-5-sonnet-v2", help="Model for optimization")
    parser.add_argument("--opt-temp", type=float, default=0.7, help="Temperature for optimization")
    parser.add_argument("--eval-model", type=str, default="gpt-4o-mini", help="Model for evaluation")
    parser.add_argument("--eval-temp", type=float, default=0.3, help="Temperature for evaluation")
    parser.add_argument("--exec-model", type=str, default="gpt-4o-mini", help="Model for execution")
    parser.add_argument("--exec-temp", type=float, default=0, help="Temperature for execution")

    # PromptOptimizer parameter
    parser.add_argument("--workspace", type=str, default="workspace", help="Path for optimized output")
    parser.add_argument("--initial-round", type=int, default=1, help="Initial round number")
    parser.add_argument("--max-rounds", type=int, default=10, help="Maximum number of rounds")
    # parser.add_argument("--template", type=str, default="Poem.yaml", help="Template file name")
    parser.add_argument("--template", type=str, default="ff.yaml", help="Template file name")
    # parser.add_argument("--name", type=str, default="Poem", help="Project name")
    parser.add_argument("--name", type=str, default="ff", help="Project name")

    return parser.parse_args()


def main():
    args = parse_args()

    # SPO_LLM.initialize(
    #     optimize_kwargs={"model": args.opt_model, "temperature": args.opt_temp},
    #     evaluate_kwargs={"model": args.eval_model, "temperature": args.eval_temp},
    #     execute_kwargs={"model": args.exec_model, "temperature": args.exec_temp},
    # )
    
    # _model = "Qwen/QwQ-32B"
    _model = "Skywork/Skywork-OR1-32B-Preview"
    # _model = "gpt-4-turbo"
    optimize_kwargs_qwq32 = {
        "model": _model,
        "temperature": 0.6,
        "top_p": 0.95,
        "min_p": 0,
        "presence_penalty": 1.0,
        # "max_token": 32768, # 131072, # 32768,
        # "max_token": 128000, # 131072, # 32768,
        "max_token": 90000, # 131072, # 32768,
        "extra_body": dict({"top_k": 40}),
        "rope_scaling": {
            "factor": 4.0,
            # "original_max_position_embeddings": 32768, #40860,
            # "original_max_position_embeddings": 128000, #40860,
            "original_max_position_embeddings": 90000, #40860,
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

    SPO_LLM.initialize(
        optimize_kwargs=optimize_kwargs_sk32,
        evaluate_kwargs=optimize_kwargs_sk32,
        execute_kwargs=optimize_kwargs_sk32,
    )

    optimizer = PromptOptimizer(
        optimized_path=args.workspace,
        initial_round=args.initial_round,
        max_rounds=args.max_rounds,
        template=args.template,
        name=args.name,
        # iteration=args.iteration,
    )

    optimizer.optimize()


if __name__ == "__main__":
    main()
