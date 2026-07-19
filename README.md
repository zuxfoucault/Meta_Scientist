# MetaScientist

Self improving agentic framework (Quantum machine-learning implementation) driven by LLM agents with Monte Carlo Tree Search.
This repository is a research fork based on [MetaGPT](https://github.com/FoundationAgents/MetaGPT) and augmented framework to quantum ML pipeline search, integrated with web-search, planning, dual-loop research pipeline.

Framework for the paper: [Automated algorithm search for QML](https://www.researchgate.net/publication/396838895_Automated_Algorithm_Search_for_QML)

## Main entry point

The experiment runner is [`metagpt/ext/sela/run_q_experiment.py`](metagpt/ext/sela/run_q_experiment.py):

```bash
python metagpt/ext/sela/run_q_experiment.py --exp_mode mcts --task qml --rollouts 10
```

Key arguments:

| Argument            | Default   | Description                                                               |
| ------------------- | --------- | ------------------------------------------------------------------------- |
| `--exp_mode`        | `mcts`    | Search strategy: `mcts`, `greedy`, `random`, `rs` (random search), `base` |
| `--task`            | `titanic` | Dataset/task name, as defined in `metagpt/ext/sela/datasets.yaml`         |
| `--rollouts`        | `10`      | Number of MCTS rollouts                                                   |
| `--max_depth`       | `4`       | Maximum search-tree depth                                                 |
| `--num_experiments` | `1`       | Number of repeated experiments                                            |
| `--from_scratch`    | off       | Generate solutions from scratch                                           |
| `--low_is_better`   | off       | Set when the task metric is a loss rather than a score                    |

The quantum-specific search logic lives in:

- `metagpt/ext/sela/runner/mcts_quantum.py` / `runner_quantum.py` — experiment runners
- `metagpt/ext/sela/search/tree_search_quantum.py` — MCTS over quantum ML pipelines
- `metagpt/ext/sela/data/dataset_quantum.py` — quantum dataset handling
- `local_dev/llm_client_local.py` — LLM client used by the runner (model is selected near the top of `run_q_experiment.py`)

## Setup

1. **Install** (Python 3.9–3.11):

   ```bash
   pip install -e .
   ```

2. **Configure the LLM.** Copy `config/config2.example.yaml` to `config/config2.yaml` (or `~/.metagpt/config2.yaml`)
   and fill in your API key(s). Sample provider configs are in `config/examples/`.

3. **Configure datasets.**
   - set `datasets_dir` in `metagpt/ext/sela/data.yaml` to your dataset directory;
   - dataset definitions (metric, target column, prompts) live in `metagpt/ext/sela/datasets.yaml`
     (see `quantum_datasets_o3.yaml` for the quantum benchmark set).

## Acknowledgements

Built on [MetaGPT](https://github.com/FoundationAgents/MetaGPT) and the SELA framework
([paper](https://arxiv.org/abs/2410.17238)). See [LICENSE](LICENSE) (MIT).
