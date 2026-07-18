from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score

# NOTE:
from metagpt.ext.sela.utils import mcts_logger
from metagpt.logs import logger


def evaluate_score(pred, gt, metric):
    try:
        if metric == "accuracy":
            return accuracy_score(gt, pred)
        elif metric == "f1":
            unique_classes = sorted(list(np.unique(gt)))
            if 1 in unique_classes and 0 in unique_classes:
                pos_label = 1
            else:
                pos_label = unique_classes[0] if len(unique_classes) == 2 else None
            return f1_score(gt, pred, pos_label=pos_label)
        elif metric == "f1 weighted":
            return f1_score(gt, pred, average="weighted")
        elif metric == "f1 binary":
            return f1_score(gt, pred, average="binary")
        elif metric == "roc_auc":
            return roc_auc_score(gt, pred)
        elif metric == "rmse":
            # NOTE: squared=False is not supported in sklearn 0.22
            # return mean_squared_error(gt, pred, squared=False)
            return mean_squared_error(gt, pred)
        elif metric == "log rmse":
            # return mean_squared_error(np.log1p(gt), np.log1p(pred), squared=False)
            return mean_squared_error(np.log1p(gt), np.log1p(pred))
        else:
            raise ValueError(f"Metric {metric} not supported")
    except Exception as err:
        logger.error(f"Error evaluating score: {err}")
        return 0


def node_evaluate_score_sela(node):
    # preds = node.get_and_move_predictions("test")["target"]
    _preds = node.get_and_move_predictions("test")
    if _preds is None:
        logger.debug("evaluation failed!")
        return 0
    try:
        preds = _preds["target"]
    except KeyError:
        logger.error(f"KeyError evaluating score")
        return 0
    # preds = _preds["target"]
    gt = node.get_gt("test")["target"]
    metric = node.state["dataset_config"]["metric"]
    return evaluate_score(preds, gt, metric)


def node_evaluate_score_mlebench(node):
    # TODO
    from mlebench.grade import grade_csv
    from mlebench.registry import registry

    competition_id = node.state["task"]
    data_dir = Path(node.state["custom_dataset_dir"]).parent.parent.parent  # prepared/public/../../../
    pred_path = node.get_predictions_path("test")
    new_registry = registry.set_data_dir(data_dir)
    competition = new_registry.get_competition(competition_id)
    submission = Path(pred_path)
    report = grade_csv(submission, competition).to_dict()
    report["submission_path"] = str(submission)
    return report
