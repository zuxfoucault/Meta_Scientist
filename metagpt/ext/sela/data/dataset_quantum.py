import argparse
import asyncio

from local_dev.llm_client_local import SEARCH_LLM

# source_algorithm = "forward-forward algorithm"
source_algorithm = "multilayer perceptron algorirhm"


# NOTE: init has to called before any other imports
# <standalone>
def standalone():
    from local_dev.llm_client_local import SEARCH_LLM
    from metagpt.logs import define_log_level

    logger = define_log_level(print_level="DEBUG")
    # _model = "Qwen/QwQ-32B"
    # _model = "gpt-4-turbo"
    # _model = "Qwen/Qwen2.5-Coder-32B-Instruct"

    # _model = "gpt-4-turbo"
    # _model = "claude-3-7-sonnet-20250219"
    _model = "o3"
    # _model = "Qwen/Qwen3-14B"
    # _model = "o3-mini"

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


# <end of standalone>

from local_dev.llm_client_local import SEARCH_LLM

_llm = SEARCH_LLM.get_instance() if SEARCH_LLM._instance else None


import json
import os
from pathlib import Path

import openml
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np

# from metagpt.ext.sela.insights.solution_designer import SolutionDesigner
# from metagpt.ext.sela.insights.solution_designer_dev import SolutionDesigner
from metagpt.ext.sela.insights.solution_designer_quantum import SolutionDesigner
from metagpt.ext.sela.utils import DATA_CONFIG
from metagpt.const import SELA_DATASETS_DIR

from metagpt.logs import logger
from metagpt.config2 import config


BASE_USER_REQUIREMENT = """
You are an ambious quantum algorithm researcher. Your goal is to design quantum machine learning algorithms and predict the target correctly. Use Pennylane library to implement a codebase for the quantum version of {source_algorithm} and run the code for model prediction.

The source code of {source_algorithm} is list below:
{source_code}

Your goal is to design a quantum version of the above.

Report {metric} on the eval data. Do not plot or make any visualizations.
"""
# NOTE: need to incorperate more instruction or example

# BASE_USER_REQUIREMENT = """
# This is a {datasetname} dataset. Your goal is to predict the target column `{target_col}`.
# Perform data analysis, data preprocessing, feature engineering, and modeling to predict the target.
# Report {metric} on the eval data. Do not plot or make any visualizations.
# """

# USE_AG = """
# - Please use autogluon for model training with presets='medium_quality', time_limit=None, give dev dataset to tuning_data, and use right eval_metric.
# """

TEXT_MODALITY = """
- You could use models from transformers library for this text dataset.
- Use gpu if available for faster training.
"""

IMAGE_MODALITY = """
- You could use models from transformers/torchvision library for this image dataset.
- Use gpu if available for faster training.
"""

STACKING = """
- To avoid overfitting, train a weighted ensemble model such as StackingClassifier or StackingRegressor.
- You could do some quick model prototyping to see which models work best and then use them in the ensemble. 
"""

# QUANTUM_COMPUTING = """
# You could use Pennylane library for implementing the quantum forward-forward algorithm.
# Design quantum neural networks as layered circuits with parameterized rotation gates (RX, RY, RZ) and entanglement operations.
# Encode classical data into quantum states using appropriate mappings (amplitude, angle, or basis encoding).
# Define quantum "goodness" functions using expectation values of Pauli operators or custom observables.
# Generate negative samples through bit-flipping or adding quantum noise to original data.
# Train layer-by-layer, maximizing goodness for positive samples while minimizing it for negative samples.
# Use GPU-accelerated quantum simulators for faster training.
# Consider circuit depth and connectivity constraints when targeting real quantum hardware.
# """
QUANTUM_COMPUTING = """
You should use Pennylane library to implement the quantum {source_algorithm}.
Design quantum neural networks as layered circuits with parameterized rotation gates (RX, RY, RZ) and entanglement operations.
Encode classical data into quantum states using appropriate mappings (amplitude, angle, or basis encoding).
Use GPU-accelerated quantum simulators for faster training.
Consider circuit depth and connectivity constraints when targeting real quantum hardware.
"""

QUANTUM_FRAMEWORK_SPECIFICS = """
For Pennylane implementation:
Building a parameterised quantum neural network
- Wrap every quantum circuit in a qml.QNode

dev  = qml.device("default.qubit", wires=n_wires)

@qml.qnode(dev, interface="autograd")      # or "torch", "tf", "jax"
def circuit(params, x=None):
    qml.templates.AngleEmbedding(x, wires=range(n_wires))
    qml.templates.StronglyEntanglingLayers(params, wires=range(n_wires))
    return qml.expval(qml.PauliZ(0))

- Optimisable weights are plain-NumPy / PennyLane-NumPy arrays, or torch tensors when you choose the corresponding interface.
- Re-using common, well-tested circuit structures
• Import from pennylane.templates
    – qml.templates.StronglyEntanglingLayers
    – qml.templates.BasicEntanglerLayers
    – qml.templates.ArbitraryUnitary etc.
• Combine them exactly like Lego bricks inside the QNode.

- Optimisers for training
• Use pennylane.optimize sub-module.
from pennylane.optimize import SPSA, Adam, GradientDescentOptimizer
opt = SPSA(maxiter=100)
# or opt = Adam(stepsize=0.05)
- A typical training loop:

cost = lambda params, x, y: ((circuit(params, x) - y)**2)

params = 0.01 * np.random.randn(n_layers, n_wires, 3)
for it in range(epochs):
    params, c = opt.step_and_cost(cost, params, x_train, y_train)

Monitoring and visualisation
• Draw the circuit:
print(qml.draw(circuit)(params, x=x_sample))

• Live-plot the cost with matplotlib/plotly
• For deeper diagnostics use qml.metric_tensor, qml.grad, or built-in logging call-backs in Lightning-Log.
"""

# SPECIAL_INSTRUCTIONS = {"ag": USE_AG, "stacking": STACKING, "text": TEXT_MODALITY, "image": IMAGE_MODALITY}
SPECIAL_INSTRUCTIONS = {
    "quantum_computing": QUANTUM_COMPUTING.format(source_algorithm=source_algorithm),
    "quantum_frameowrk": QUANTUM_FRAMEWORK_SPECIFICS,
    "stacking": STACKING,
    "text": TEXT_MODALITY,
    "image": IMAGE_MODALITY,
}

QS_INSTRUCTION = """
## Attention
1. Please do not leak the target label in any form during training.
2. Test set does not have the target column.
3. Ensure the code implementation properly utilize GPU
4. You could utilize dev set to validate and improve model training. {special_instruction}
5. Considering the structures of the source model, propose corresponding quantum implementation insight

## Saving Dev and Test Predictions
1. Save the prediction results of the dev set in the csv file `./dev_predictions.csv`
2. Save the prediction results of the test set in the csv file `./test_predictions.csv`
3. Specifically, calling the function {qs_code} to save predictions
- Both files should contain a single column named `target` with the predicted values.
4. Make sure the prediction results are in the same format as the target column in the original training set. 
- For instance, if the original target column is a list of string, the prediction results should also be strings.

## Output Performance
Print the train and dev set performance in the last step.
"""

QS_PREDICTIONS = """
def save_predictions(df, split, work_dir, task):
    output_dir = os.path.join(work_dir, task)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{split}_predictions.csv")
    df.to_csv(path, index=False)
    print(f"[INFO] predictions saved to {path}")
"""

# TASK_PROMPT = """
# # User requirement
# {user_requirement}
# {additional_instruction}
# # Data directory
# train set (with labels): {train_path}
# dev set (with labels): {dev_path}
# test set (without labels): {test_path}
# dataset description: {data_info_path}
# """
TASK_PROMPT = """
# User requirement
{user_requirement}
{additional_instruction}
# Data directory
dataset description: {data_info_path}
"""


SEED = 100
TRAIN_TEST_SPLIT = 0.8
TRAIN_DEV_SPLIT = 0.75

# OPENML_DATASET_IDS = [
#     # reg
#     41021,
#     42727,
#     41980,
#     42225,
#     531,
#     # cls
#     41143,
#     31,
#     42733,
#     41162,
#     1067,
#     # multi cls
#     40498,
#     40982,
#     12,
#     40984,
#     4538,
# ]
#
# CUSTOM_DATASETS = [
#     ("04_titanic", "Survived"),
#     ("05_house-prices-advanced-regression-techniques", "SalePrice"),
#     # ("06_santander-customer-transaction-prediction", "target"), # BUG: not available
#     ("07_icr-identify-age-related-conditions", "Class"),
# ]
#
# DSAGENT_DATASETS = [("concrete-strength", "Strength"), ("smoker-status", "smoking"), ("software-defects", "defects")]

QUANTUM_DIGITS = [("digits", "target")]


def get_source_code():
    """Read the source code of the forward-forward algorithm from the specified path."""

    algorithm_dict = {
        "forward-forward algorithm": Path(f"{DATA_CONFIG['datasets_dir']}/algorithms/forward_forward"),
        "multilayer perceptron algorirhm": Path(f"{DATA_CONFIG['datasets_dir']}/algorithms/mlp"),
    }

    path = algorithm_dict.get(source_algorithm, None)
    # Look for Python files recursively in the directory and its subdirectories
    py_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".py"):
                py_files.append(Path(root) / file)

    logger.info(f"List .py files: {py_files}")

    if not py_files:
        logger.info(f"No Python files found in {path} or its subdirectories")
        return

    # Read the content of each Python file
    source_code = ""
    for py_file in py_files:
        try:
            with open(py_file, "r") as file:
                file_content = file.read()
                source_code += f"# File: {py_file.name}\n{file_content}\n\n"
        except Exception as e:
            logger.info(f"Error reading {py_file}: {e}")

    logger.info(f"Successfully read source code from {len(py_files)} files")
    logger.info(f"List source code: {source_code}")
    return source_code


def get_split_dataset_path(dataset_name, config):
    datasets_dir = config["datasets_dir"]
    if dataset_name in config["datasets"]:
        dataset = config["datasets"][dataset_name]
        data_path = os.path.join(datasets_dir, dataset["dataset"])
        split_datasets = {
            "train": os.path.join(data_path, "split_train.csv"),
            "train_wo_target": os.path.join(data_path, "split_train_wo_target.csv"),
            "train_target": os.path.join(data_path, "split_train_target.csv"),
            "dev": os.path.join(data_path, "split_dev.csv"),
            "dev_wo_target": os.path.join(data_path, "split_dev_wo_target.csv"),
            "dev_target": os.path.join(data_path, "split_dev_target.csv"),
            "test": os.path.join(data_path, "split_test.csv"),
            "test_wo_target": os.path.join(data_path, "split_test_wo_target.csv"),
            "test_target": os.path.join(data_path, "split_test_target.csv"),
        }
        return split_datasets
    else:
        raise ValueError(
            f"Dataset {dataset_name} not found in config file. Available datasets: {config['datasets'].keys()}"
        )


def get_user_requirement(task_name, config):
    # datasets_dir = config["datasets_dir"]
    if task_name in config["datasets"]:
        dataset = config["datasets"][task_name]
        # data_path = os.path.join(datasets_dir, dataset["dataset"])
        user_requirement = dataset["user_requirement"]
        return user_requirement
    else:
        raise ValueError(
            f"Dataset {task_name} not found in config file. Available datasets: {config['datasets'].keys()}"
        )


def save_datasets_dict_to_yaml(datasets_dict, name="quantum_datasets.yaml"):
    with open(name, "w") as file:
        yaml.dump(datasets_dict, file)


def create_dataset_dict(dataset):
    dataset_dict = {
        "dataset": dataset.name,
        "user_requirement": dataset.create_base_requirement(),
        "metric": dataset.get_metric(),
        "target_col": dataset.target_col,
    }
    return dataset_dict


def generate_qs_instruction(output_dir, special_instruction):
    if special_instruction:
        special_instruction_prompt = SPECIAL_INSTRUCTIONS[special_instruction]
    else:
        special_instruction_prompt = ""
    additional_instruction = QS_INSTRUCTION.format(
        output_dir=output_dir, special_instruction=special_instruction_prompt, qs_code=QS_PREDICTIONS
    )
    return additional_instruction


def generate_task_requirement(task_name, data_config, is_di=True, special_instruction=None):
    user_requirement = get_user_requirement(task_name, data_config)
    split_dataset_path = get_split_dataset_path(task_name, data_config)
    # train_path = split_dataset_path["train"]
    # dev_path = split_dataset_path["dev"]
    # test_path = split_dataset_path["test_wo_target"]
    work_dir = data_config["work_dir"]
    output_dir = f"{work_dir}/{task_name}"
    datasets_dir = data_config["datasets_dir"]
    data_info_path = f"{datasets_dir}/{task_name}/dataset_info.json"
    if is_di:
        additional_instruction = generate_qs_instruction(output_dir, special_instruction)
    else:
        additional_instruction = ""
    user_requirement = TASK_PROMPT.format(
        user_requirement=user_requirement,
        # train_path=train_path,
        # dev_path=dev_path,
        # test_path=test_path,
        additional_instruction=additional_instruction,
        data_info_path=data_info_path,
    )
    print(user_requirement)
    return user_requirement


class ExpDataset:
    description: str = None
    metadata: dict = None
    dataset_dir: str = None
    target_col: str = None
    name: str = None

    def __init__(self, name, dataset_dir, **kwargs):
        self.name = name
        self.dataset_dir = dataset_dir
        self.target_col = kwargs.get("target_col", None)
        self.force_update = kwargs.get("force_update", False)
        # self.save_dataset(target_col=self.target_col)

    def check_dataset_exists(self):
        fnames = [
            "split_train.csv",
            "split_train_wo_target.csv",
            "split_train_target.csv",
            "split_dev.csv",
            "split_dev_wo_target.csv",
            "split_dev_target.csv",
            "split_test.csv",
            "split_test_wo_target.csv",
            "split_test_target.csv",
        ]
        for fname in fnames:
            if not os.path.exists(Path(self.dataset_dir, self.name, fname)):
                return False
        return True

    def check_datasetinfo_exists(self):
        return os.path.exists(Path(self.dataset_dir, self.name, "dataset_info.json"))

    def get_raw_dataset(self):
        raw_dir = Path(self.dataset_dir, self.name, "raw")
        train_df = None
        test_df = None
        if not os.path.exists(Path(raw_dir, "train.csv")):
            raise FileNotFoundError(f"Raw dataset `train.csv` not found in {raw_dir}")
        else:
            train_df = pd.read_csv(Path(raw_dir, "train.csv"))
        if os.path.exists(Path(raw_dir, "test.csv")):
            test_df = pd.read_csv(Path(raw_dir, "test.csv"))
        return train_df, test_df

    def get_raw_dataset_info(self):
        raw_df = pd.read_csv(Path(self.dataset_dir, self.name, "raw", "train.csv"))
        metadata = {
            "NumberOfClasses": raw_df[self.target_col].nunique(),
            "NumberOfFeatures": raw_df.shape[1],
            "NumberOfInstances": raw_df.shape[0],
            "NumberOfInstancesWithMissingValues": int(raw_df.isnull().any(axis=1).sum()),
            "NumberOfMissingValues": int(raw_df.isnull().sum().sum()),
            "NumberOfNumericFeatures": raw_df.select_dtypes(include=["number"]).shape[1],
            "NumberOfSymbolicFeatures": raw_df.select_dtypes(include=["object"]).shape[1],
        }

        df_head_text = self.get_df_head(raw_df)

        dataset_info = {
            "name": self.name,
            "description": "",
            "target_col": self.target_col,
            "metadata": metadata,
            "df_head": df_head_text,
        }
        return dataset_info

    def get_dataset_info(self):
        """
        Get preprocessed dataset_info
        """
        prep_df = pd.read_csv(Path(self.dataset_dir, self.name, "split_train.csv"))
        metadata = {
            "NumberOfClasses": prep_df[self.target_col].nunique(),
            "NumberOfFeatures": prep_df.shape[1],
            "NumberOfInstances": prep_df.shape[0],
            "NumberOfInstancesWithMissingValues": int(prep_df.isnull().any(axis=1).sum()),
            "NumberOfMissingValues": int(prep_df.isnull().sum().sum()),
            "NumberOfNumericFeatures": prep_df.select_dtypes(include=["number"]).shape[1],
            "NumberOfSymbolicFeatures": prep_df.select_dtypes(include=["object"]).shape[1],
        }

        df_head_text = self.get_df_head(prep_df)

        dataset_info = {
            "name": self.name,
            "description": "",
            "target_col": self.target_col,
            "metadata": metadata,
            "df_head": df_head_text,
        }
        return dataset_info

    def get_df_head(self, raw_df):
        return raw_df.head().to_string(index=False)

    def _get_metric(self):
        dataset_info = self.get_dataset_info()
        num_classes = dataset_info["metadata"]["NumberOfClasses"]
        if num_classes == 2:
            metric = "f1 binary"
        elif 2 < num_classes <= 200:
            metric = "f1 weighted"
        elif num_classes > 200 or num_classes == 0:
            metric = "rmse"
        else:
            raise ValueError(f"Number of classes {num_classes} not supported")
        return metric

    def get_metric(self):
        # currently just for digit dataset
        return "accuracy"

    def create_base_requirement(self):
        metric = self.get_metric()
        source_code = get_source_code()
        req = BASE_USER_REQUIREMENT.format(
            datasetname=self.name,
            target_col=self.target_col,
            metric=metric,
            source_algorithm=source_algorithm,
            source_code=source_code,
        )
        return req

    def save_dataset(self, target_col):
        df, test_df = self.get_raw_dataset()
        print(f"Normalize dataset")
        # Initialize MinMaxScaler
        scaler = MinMaxScaler()
        # Fit and transform the DataFrame
        normalized_train_data = scaler.fit_transform(df.drop(columns=target_col))
        arr = np.column_stack((normalized_train_data, df[target_col].to_numpy()))
        # Convert the normalized array back to a DataFrame
        normalized_df = pd.DataFrame(arr, columns=df.columns)
        normalized_df[target_col] = normalized_df[target_col].astype(int)
        if not self.check_dataset_exists() or self.force_update:
            print(f"Saving Dataset {self.name} in {self.dataset_dir}")
            if test_df is not None:
                print(f"test_df found, saving train and test datasets; NOTE:to implement normalization for test_df")
            self.split_and_save(normalized_df, target_col, test_df=test_df)
        else:
            print(f"Dataset {self.name} already exists")
        if not self.check_datasetinfo_exists() or self.force_update:
            print(f"Saving Dataset info for {self.name}")
            dataset_info = self.get_dataset_info()
            self.save_datasetinfo(dataset_info)
        else:
            print(f"Dataset info for {self.name} already exists")

    def save_datasetinfo(self, dataset_info):
        with open(Path(self.dataset_dir, self.name, "dataset_info.json"), "w", encoding="utf-8") as file:
            # utf-8 encoding is required
            json.dump(dataset_info, file, indent=4, ensure_ascii=False)

    def save_split_datasets(self, df, split, target_col=None):
        path = Path(self.dataset_dir, self.name)
        df.to_csv(Path(path, f"split_{split}.csv"), index=False)
        if target_col:
            df_wo_target = df.drop(columns=[target_col])
            df_wo_target.to_csv(Path(path, f"split_{split}_wo_target.csv"), index=False)
            df_target = df[[target_col]].copy()
            if target_col != "target":
                df_target["target"] = df_target[target_col]
                df_target = df_target.drop(columns=[target_col])
            df_target.to_csv(Path(path, f"split_{split}_target.csv"), index=False)

    def split_and_save(self, df, target_col, test_df=None):
        if not target_col:
            raise ValueError("Target column not provided")
        if test_df is None:
            train, test = train_test_split(df, test_size=1 - TRAIN_TEST_SPLIT, random_state=SEED)
        else:
            train = df
            test = test_df
        train, dev = train_test_split(train, test_size=1 - TRAIN_DEV_SPLIT, random_state=SEED)
        self.save_split_datasets(train, "train", target_col)
        self.save_split_datasets(dev, "dev", target_col)
        self.save_split_datasets(test, "test", target_col)


def load_digits_data():
    # Overlays label info onto the input data, making a certain position in the tensor representative of the label
    def overlay_y_on_x(x, y, classes=8):
        # Create a copy of the input tensor x
        x_ = x.copy()
        # for all samples, set the first 8 column values to 0
        x_[:, 0, :classes] *= 0.0
        # For each sample, set the feature at index corresponding to the class y to be the max value in x
        x_[range(x.shape[0]), 0, y] = x.max()
        # Return the transformed tensor
        return x_

    # Generates negative labels for the training data, which are required for contrastive divergence training
    def get_y_neg(y):
        # clone the original labels
        y_neg = y.copy()
        # loop through each sample in the labels
        for idx, y_samp in enumerate(y):
            # create a list of all possible class labels
            allowed_indices = list(range(8))
            # remove the correct label from the list, leaving only incorrect labels
            allowed_indices.remove(y_samp.item())
            # assigning a random label from allowed_indices to y_neg[idx].
            y_neg[idx] = np.array(allowed_indices)[np.random.randint(len(allowed_indices), size=(1,))].item()
        # return the labels with incorrect class, moved to the specified device (CPU or GPU)
        return y_neg

    # Prepares positive and negative pairs for training
    def prepare_positive_negative_pair(x, y):
        # overlay_y_on_x() function returns a 2D tensor of size
        x_positive = overlay_y_on_x(x, y)
        # get_y_neg() function returns a 1D tensor of size (batch_size,) with the negative labels.
        y_negative = get_y_neg(y)
        # overlay_y_on_x() function returns a 2D tensor of size (batch_size,)
        x_negative = overlay_y_on_x(x, y_negative)
        return x_positive, x_negative

    # Load the digits dataset with features (X_digits) and labels (y_digits)
    X_digits, y_digits = load_digits(return_X_y=True)
    # Filter out the 0s and 9s from the dataset
    mask = (y_digits != 8) & (y_digits != 9)
    X_digits, y_digits = X_digits[mask], y_digits[mask]
    # Split the dataset into training and testing sets with 10% of data reserved for testing
    X_train, X_test, y_train, y_test = train_test_split(X_digits, y_digits, test_size=0.1, random_state=42)
    # Normalize the pixel values in the training and testing data
    X_train = np.array([thing.reshape([8, 8]) / 16 * 2 * np.pi for thing in X_train])
    X_test = np.array([thing.reshape([8, 8]) / 16 * 2 * np.pi for thing in X_test])
    # Prepare positive and negative samples
    X_train_positive, X_train_negative = prepare_positive_negative_pair(X_train, y_train)
    X_test_positive, X_test_negative = prepare_positive_negative_pair(X_test, y_test)
    return X_train_positive, X_test_positive, X_train_negative, X_test_negative


class QuantumDataset(ExpDataset):
    def __init__(self, name, dataset_dir, **kwargs):
        self.name = name
        super().__init__(self.name, dataset_dir, **kwargs)

    def get_raw_dataset(self):
        from sklearn.datasets import load_digits
        import pandas as pd

        self.dataset = load_digits(as_frame=True)
        data = self.dataset.data
        target = self.dataset.target
        self.description = self.dataset["DESCR"]
        dataset_df = pd.concat([data, target], axis=1)
        raw_dir = Path(self.dataset_dir, self.name, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        dataset_df.to_csv(Path(raw_dir, "train.csv"), index=False)
        return dataset_df, None

    def _get_dataset_info(self):
        # dataset_info = super().get_dataset_info()
        dataset_df = self.dataset
        metadata = {
            "NumberOfClasses": dataset_df.target_names.shape[0],
            "NumberOfFeatures": dataset_df.data.shape[1],
            "NumberOfInstances": dataset_df.data.shape[0],
            "NumberOfInstancesWithMissingValues": int(dataset_df.data.isnull().any(axis=1).sum()),
            "NumberOfMissingValues": int(dataset_df.data.isnull().sum().sum()),
            "NumberOfNumericFeatures": dataset_df.data.select_dtypes(include=["number"]).shape[1],
            "NumberOfSymbolicFeatures": dataset_df.data.select_dtypes(include=["object"]).shape[1],
        }

        df_head_text = self.get_df_head(dataset_df.data)

        dataset_info = {
            "name": self.name,
            "description": "",
            "target_col": self.target_col,
            "metadata": metadata,
            "df_head": df_head_text,
        }
        dataset_info["name"] = self.name
        dataset_info["description"] = self.description
        # dataset_info["metadata"].update(dataset.qualities)
        return dataset_info

    def get_dataset_info(self):
        dataset_info = super().get_dataset_info()
        # dataset = self.dataset
        dataset_info["name"] = self.name
        dataset_info["description"] = self.description
        return dataset_info


async def process_dataset(
    dataset, solution_designer: SolutionDesigner, save_analysis_pool, datasets_dict, source_algorithm
):
    if save_analysis_pool:
        await solution_designer.generate_solutions(dataset.get_dataset_info(), dataset.name, source_algorithm)
    dataset_dict = create_dataset_dict(dataset)
    datasets_dict["datasets"][dataset.name] = dataset_dict
    logger.debug(f"Processed dataset_dict {datasets_dict}")


def debug_process_dataset(
    dataset,
    # tmp, will code back async
    solution_designer: SolutionDesigner,
    save_analysis_pool,
    datasets_dict,
    source_algorithm=None,
):
    if save_analysis_pool:
        solution_designer.generate_solutions(
            dataset.get_dataset_info(), dataset.name, source_algorithm=source_algorithm
        )
    dataset_dict = create_dataset_dict(dataset)
    datasets_dict["datasets"][dataset.name] = dataset_dict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force_update", action="store_true", help="Force update datasets")
    parser.add_argument("--save_analysis_pool", action="store_true", help="Save analysis pool")
    parser.add_argument(
        "--no_save_analysis_pool", dest="save_analysis_pool", action="store_false", help="Do not save analysis pool"
    )
    parser.set_defaults(save_analysis_pool=True)
    return parser.parse_args()


if __name__ == "__main__":
    standalone()
    # source_algorithm = "forward-forward algorithm"
    source_algorithm = "multilayer perceptron algorirhm"
    datasets_dir = DATA_CONFIG["datasets_dir"]
    args = parse_args()
    force_update = args.force_update
    save_analysis_pool = args.save_analysis_pool
    datasets_dict = {"datasets": {}}
    dataset_name = "digits"
    target_col = "target"
    solution_designer = SolutionDesigner()
    for dataset_name, target_col in QUANTUM_DIGITS:
        quantum_dataset = QuantumDataset(dataset_name, datasets_dir, target_col=target_col, force_update=force_update)

        # debug_process_dataset(quantum_dataset, solution_designer, save_analysis_pool, datasets_dict, source_algorithm)
        asyncio.run(
            process_dataset(quantum_dataset, solution_designer, save_analysis_pool, datasets_dict, source_algorithm)
        )

    # NOTE: solution files
    # fname = SELA_DATASETS_DIR / "quantum_datasets_o3_4.yaml"
    fname = SELA_DATASETS_DIR / "mlp_datasets_o3_int.yaml"
    # fname = SELA_DATASETS_DIR / "quantum_datasets_test.yaml"
    # fname = SELA_DATASETS_DIR / "quantum_datasets_sky.yaml"
    save_datasets_dict_to_yaml(datasets_dict, name=fname)
    logger.info(f"Saved datasets dict to {fname}")
