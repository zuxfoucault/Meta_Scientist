# Prompt for taking on "model_train" tasks
QUANTUM_ALGORITHM_PROMPT = """
The current task is to design and implement a high-performance quantum algorithm. Follow these guidelines:

• Parameter selection
– Tune variational parameters (angles, layer depth, iterations, number of Grover or QAOA steps) to maximise success probability or cost-function value.
– Employ classical optimisers well-suited for rugged landscapes (e.g., COBYLA, SPSA, Adam, Bayesian optimisation).

• Performance focus
– Prioritise maximising fidelity, success probability, or problem-specific quality metrics.
– Feel free to employ complex or cutting-edge techniques when they offer measurable gains.

The current task is about designing an machine learning algorithm that uilizing quantum properties, please ensure high performance:
- Focuse on model performance.
- Use the data from previous task result directly, do not mock or reload data yourself.
- Set suitable hyperparameters for the model, make metrics as high as possible.
"""
# • NISQ constraints
# – Limit total circuit depth and 2-qubit-gate count to what the designated hardware can reliably execute; keep it ≤ ≈3 000 CNOTs when unspecified.
# – Actively include error-mitigation techniques (e.g., zero-noise extrapolation, measurement-error mitigation, dynamical decoupling).
# – Reuse and uncompute ancilla qubits promptly to minimise decoherence.

# • Core algorithm families you may leverage
# – Unstructured search → Grover’s algorithm, amplitude amplification, quantum counting.
# – Integer factoring / period finding → Shor’s algorithm, quantum order-finding variants.
# – Combinatorial optimisation / Max-Cut / portfolio problems → QAOA, VQE, Quantum Annealing.
# – Linear-system solving / machine-learning subroutines → HHL, Quantum PCA, QSVM, Quantum k-means, etc.
# • Resource usage
# – Whenever simulation is needed, prefer state-vector simulators for ≤ 20 qubits and noisy density-matrix or stabiliser simulators for larger systems.
# – If real quantum hardware is available, route jobs through the specified backend; do not mock or reload devices yourself.
#
# • Data handling
# – Utilise the data, quantum circuits, and hardware context obtained from the previous task directly; do NOT regenerate or fabricate them.

# • Exclusions
# – Avoid algorithms known to require full-fault-tolerance (e.g., large-scale surface-code magic-state distillation beyond NISQ reach).
# – Do not employ classical algorithms as substitutes; the goal is to exploit genuine quantum advantage.

# • Parameter selection
# – Tune variational parameters (angles, layer depth, iterations, number of Grover or QAOA steps) to maximise success probability or cost-function value.
# – Employ classical optimisers well-suited for rugged landscapes (e.g., COBYLA, SPSA, Adam, Bayesian optimisation).
# – Use a sufficient number of shots while respecting run-time quotas.

# The current task is about designing an machine learning algorithm that uilizing quantum properties, please ensure high performance:
# - Avoid the use of SVM because of its high training time.
# - Focuse on model performance.
# - If non-numeric columns exist, perform label encode together with all steps.
# - Use the data from previous task result directly, do not mock or reload data yourself.
# - Set suitable hyperparameters for the model, make metrics as high as possible.

QUANTUM_MACHINE_LEARNING_ALGORITHM_PROMPT = """
The current task is to build a top-performing, quantum-enhanced machine-learning model. Adhere to every guideline below:

1. ALGORITHMS YOU MAY USE
• Supervised learning
– Quantum Support-Vector Machine (QSVM), quantum kernel ridge regression, quantum Fisher kernels.
– Variational / parameterised-circuit classifiers and regressors: VQC, Quantum Neural Network (QNN), Quantum Circuit Learning.
• Unsupervised / generative learning
– Quantum GAN (QGAN), Quantum Boltzmann Machine, Quantum Autoencoder, Quantum Born Machine.
• Hybrid-layer techniques
– Quanvolution for images, quantum feature maps + classical DNN heads, quantum-boosted tree ensembles.
• Reinforcement / sequential variants
– Quantum policy gradient, quantum-inspired bandits, if relevant to the dataset.

2. MODEL-SELECTION & TUNING
• Optimise trainable circuit parameters (rotation angles, layer depth, learning rate, number of repetitions) for the chosen quality metric (accuracy, F1, AUC, log-loss, MSE, etc.).
• Apply k-fold cross-validation or the specific validation split already defined in the previous task.

3. EMBEDDING / FEATURE MAP
• Choose a feature map that balances expressivity and depth (ZZFeatureMap, PauliFeatureMap, amplitude or angle encoding, IQP, data-reuploading).
• Match qubit count to feature dimension; reduce dimensionality (PCA, feature selection) if features > available qubits.

4. PERFORMANCE FOCUS
• Your first priority is to maximise the chosen evaluation metric. Feel free to leverage cutting-edge or custom quantum components when they yield measurable gains over classical baselines.
• Provide a concise justification for why the selected quantum approach can outperform (or match with lower resources) the best classical alternative.

5. EXCLUSIONS
• Do NOT replace the quantum core with a purely classical model; the goal is genuine quantum advantage.
"""

# QUANTUM_MACHINE_LEARNING_ALGORITHM_PROMPT = """
# The current task is to build a top-performing, quantum-enhanced machine-learning model. Adhere to every guideline below:
#
# 1. ALGORITHMS YOU MAY USE
# • Supervised learning
# – Quantum Support-Vector Machine (QSVM), quantum kernel ridge regression, quantum Fisher kernels.
# – Variational / parameterised-circuit classifiers and regressors: VQC, Quantum Neural Network (QNN), Quantum Circuit Learning.
# • Unsupervised / generative learning
# – Quantum GAN (QGAN), Quantum Boltzmann Machine, Quantum Autoencoder, Quantum Born Machine.
# • Hybrid-layer techniques
# – Quanvolution for images, quantum feature maps + classical DNN heads, quantum-boosted tree ensembles.
# • Reinforcement / sequential variants
# – Quantum policy gradient, quantum-inspired bandits, if relevant to the dataset.
#
# 2. NISQ HARDWARE CONSTRAINTS
# • Keep total circuit depth and 2-qubit-gate count within the backend’s coherence budget (≤≈3 000 CNOTs unless otherwise specified).
# • Reuse and uncompute ancilla qubits promptly; insert error-mitigation (zero-noise extrapolation, measurement-error mitigation, Clifford data regression, dynamical decoupling).
#
# 3. MODEL-SELECTION & TUNING
# • Optimise trainable circuit parameters (rotation angles, layer depth, learning rate, number of repetitions) for the chosen quality metric (accuracy, F1, AUC, log-loss, MSE, etc.).
# • Apply k-fold cross-validation or the specific validation split already defined in the previous task.
#
# 4. DATA HANDLING RULES
# • Use the exact feature matrix, labels, and preprocessing artifacts handed over from the previous step; DO NOT reload, regenerate, or fabricate data.
# • If categorical columns, label-encode or one-hot them before quantum embedding; scale/normalise numerical columns to match the chosen feature map’s range.
#
# 5. EMBEDDING / FEATURE MAP
# • Choose a feature map that balances expressivity and depth (ZZFeatureMap, PauliFeatureMap, amplitude or angle encoding, IQP, data-reuploading).
# • Match qubit count to feature dimension; reduce dimensionality (PCA, feature selection) if features > available qubits.
#
# 6. TRAINING PIPELINE
# • Construct a hybrid loop: quantum forward pass → classical cost evaluation → classical optimiser update.
# • Log training loss, validation metric, shot count, circuit depth, parameter count, and wall-clock time.
#
# 7. RESOURCE USAGE
# • For ≤20 qubits use state-vector simulation; beyond that switch to a specified real quantum backend.
# • Batch and parallelise jobs to honour any queue-time or runtime quotas.
#
# 8. PERFORMANCE FOCUS
# • Your first priority is to maximise the chosen evaluation metric. Feel free to leverage cutting-edge or custom quantum components when they yield measurable gains over classical baselines.
# • Provide a concise justification for why the selected quantum approach can outperform (or match with lower resources) the best classical alternative.
#
# 9. EXCLUSIONS
# • Do NOT replace the quantum core with a purely classical model; the goal is genuine quantum advantage.
# """

QUANTUM_FORWARD_FORWARD_ALGORITHM_PROMPT = """
The current task is to implement a high-performing, quantum-native version of Hinton’s Forward-Forward (FF) training paradigm.  Follow ALL of the directives below.

1. CORE CONCEPT
• Each “layer” is a small, parameterised quantum circuit (PQC) that receives
a feature-encoded quantum state and outputs one or more expectation values
(“activations”).
• Training proceeds with ONLY two forward passes per mini-batch
– Positive pass  : true data → compute goodness Gp
– Negative pass  : corrupted / contrastive data → compute goodness Gn
Layer parameters θ are updated to increase (Gp – Gn) without ever computing
gradients that flow backward through other layers.
• No classical back-propagation!  All updates are local to the layer that
produced the activations.

2. ALGORITHMIC BUILDING BLOCKS
• Quantum layers you may employ
– Shallow hardware-efficient ansätze (RY + CZ or native-gate entanglers)
– Data-reuploading PQCs for higher expressive power
– Tensor-network inspired blocks (MPS, TTN) for >20 qubits on simulators
• Goodness metrics
– Squared L2 norm of activations; or log-cosh variants for stability.
• Negative-data constructors
– Shuffle labels, add Gaussian noise, or apply random Pauli masks to the
encoded state; choose a technique that preserves input statistics while
destroying class correlation.

3. NISQ HARDWARE CONSTRAINTS
• Circuit depth ≤≈3 000 CNOTs (or the explicit backend limit).
• Actively reuse / uncompute ancillas; insert error-mitigation (zero-noise
extrapolation, measurement-error mitigation, dynamical decoupling).

4. DATA & EMBEDDING RULES
• Use the EXACT datasets and preprocessing artefacts passed from the previous
task—do NOT reload or fabricate data.
• Label-encode / one-hot any remaining categorical columns before embedding.
• Choose angle, amplitude, or IQP feature maps that balance expressivity and
depth; reduce dimensionality if features > available qubits.

5. TRAINING PIPELINE
Step 1  Build k stacked quantum layers (L1 … Lk).
Step 2  For each mini-batch:
a. Positive pass – feed true samples; store activations & Gp.
b. Negative pass – feed corrupted samples; store activations & Gn.
c. Parameter update – for each layer i
θᵢ ← θᵢ + η · ∂Goodness( Gpᵢ – Gnᵢ ) / ∂θᵢ
using a local optimiser (SPSA, Adam, RMSProp, COBYLA).
Step 3  Periodically evaluate a held-out validation set with ONLY a forward pass; report accuracy, F1, AUC, or task-specific metric.
Log per-epoch: metric value, shot count, circuit depth, run-time.

6. HYPERPARAMETERS
• Learning rate η, number of layers k, qubits per layer q, ansatz depth d, optimiser type, batch size, corruption strength for negative data, number of training epochs. Tune them via Bayesian optimisation or grid search subject to hardware runtime quotas.

7. RESOURCE USAGE
• Use state-vector simulation for ≤20 qubits; switch to noisy simulators or the specified real backend beyond that.
• Queue and parallelise jobs prudently to meet execution limits.

8. PERFORMANCE FOCUS
• Your primary goal is to maximise the official evaluation metric while demonstrating that the FF approach can match or exceed classical back-prop-trained baselines under NISQ constraints.
• Feel free to incorporate cutting-edge quantum components or custom goodness measures when they measurably improve performance.

9. EXCLUSIONS
• Do NOT fall back to classical neural networks or traditional back-prop-based hybrid models.
• Avoid algorithms that assume full fault-tolerant quantum error correction.
"""

# Prompt for taking on "eda" tasks
EDA_PROMPT = """
The current task is about exploratory data analysis, please note the following:
- Distinguish column types with `select_dtypes` for tailored analysis and visualization, such as correlation.
- Remember to `import numpy as np` before using Numpy functions.
"""

# Prompt for taking on "data_preprocess" tasks
DATA_PREPROCESS_PROMPT = """
The current task is about data preprocessing, please note the following:
- Monitor data types per column, applying appropriate methods.
- Ensure operations are on existing dataset columns.
- Avoid writing processed data to files.
- **ATTENTION** Do NOT make any changes to the label column, such as standardization, etc.
- Prefer alternatives to one-hot encoding for categorical data.
- Only encode or scale necessary columns to allow for potential feature-specific engineering tasks (like time_extract, binning, extraction, etc.) later.
- Each step do data preprocessing to train, must do same for test separately at the same time.
- Always copy the DataFrame before processing it and use the copy to process.
"""

# Prompt for taking on "feature_engineering" tasks
FEATURE_ENGINEERING_PROMPT = """
The current task is about feature engineering. when performing it, please adhere to the following principles:
- Generate as diverse features as possible to improve the model's performance step-by-step. 
- Use available feature engineering tools if they are potential impactful.
- Avoid creating redundant or excessively numerous features in one step.
- Exclude ID columns from feature generation and remove them.
- Each feature engineering operation performed on the train set must also applies to the dev/test separately at the same time.
- **ATTENTION** Do NOT use the label column to create features, except for cat encoding.
- Use the data from previous task result if exist, do not mock or reload data yourself.
- Always copy the DataFrame before processing it and use the copy to process.
"""

# Prompt for taking on "model_train" tasks
MODEL_TRAIN_PROMPT = """
The current task is about training a model, please ensure high performance:
- For tabular datasets - you have access to XGBoost, CatBoost, random forest, extremely randomized trees, k-nearest neighbors, linear regression, etc.
- For image datasets - you have access to Swin Transformer, ViT, ResNet, EfficientNet, etc.
- For text datasets - you have access to Electra, DeBERTa, GPT-2, BERT, etc.
- Avoid the use of SVM because of its high training time.
- Keep in mind that your user prioritizes results and is highly focused on model performance. So, when needed, feel free to use models of any complexity to improve effectiveness, such as XGBoost, CatBoost, etc.
- If non-numeric columns exist, perform label encode together with all steps.
- Use the data from previous task result directly, do not mock or reload data yourself.
- Set suitable hyperparameters for the model, make metrics as high as possible.
"""

# Prompt for taking on "model_evaluate" tasks
MODEL_EVALUATE_PROMPT = """
The current task is about evaluating a model, please note the following:
- Ensure that the evaluated data is same processed as the training data. If not, remember use object in 'Done Tasks' to transform the data.
- Use trained model from previous task result directly, do not mock or reload model yourself.
"""

# Prompt for taking on "algorithm_evaluate" tasks
ALGORITHM_EVALUATE_PROMPT = """
The current task is about evaluating an algorithm, please note the following:
- Use trained model from previous task result directly, do not mock or reload model yourself.
"""

# Prompt for taking on "image2webpage" tasks
IMAGE2WEBPAGE_PROMPT = """
The current task is about converting image into webpage code. please note the following:
- Single-Step Code Generation: Execute the entire code generation process in a single step, encompassing HTML, CSS, and JavaScript. Avoid fragmenting the code generation into multiple separate steps to maintain consistency and simplify the development workflow.
- Save webpages: Be sure to use the save method provided.
"""

# Prompt for taking on "web_scraping" tasks
WEB_SCRAPING_PROMPT = """
- Remember to view and print the necessary HTML content in a separate task to understand the structure first before scraping data. Such as `html_content = await view_page_element_to_scrape(...)\nprint(html_content)`.
- Since the data required by user may not correspond directly to the actual HTML element names, you should thoroughly analyze the HTML structure and meanings of all elements in your context first. Ensure the `class_` in your code should derived from the actual HTML structure directly, not based on your knowledge. To ensure it, analyse the most suitable location of the 'class_' in the actual HTML content before code.
- Reuse existing html object variable from previous code (if any) to extract data, do not mock or hard code a html variable yourself.
"""
