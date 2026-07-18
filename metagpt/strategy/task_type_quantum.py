from enum import Enum

from pydantic import BaseModel

# NOTE:
# from metagpt.prompts.task_type import (
from metagpt.prompts.task_type_quantum import (
    QUANTUM_ALGORITHM_PROMPT,
    QUANTUM_MACHINE_LEARNING_ALGORITHM_PROMPT,
    QUANTUM_FORWARD_FORWARD_ALGORITHM_PROMPT,
    ALGORITHM_EVALUATE_PROMPT,
    WEB_SCRAPING_PROMPT,
)


class TaskTypeDef(BaseModel):
    name: str
    desc: str = ""
    guidance: str = ""


class TaskType(Enum):
    """By identifying specific types of tasks, we can inject human priors (guidance) to help task solving;

    **Note**: Mask the task type if not intend to use, since write_plan will query them"""

    QUANTUM_ALGORITHM = TaskTypeDef(
        name="quantum algorithm",
        desc="General quantum algorithm design prompts",
        guidance=QUANTUM_ALGORITHM_PROMPT,
    )
    QUANTUM_MACHINE_LEARNING_ALGORITHM = TaskTypeDef(
        name="quantum-enhanced machine learning design",
        desc="Quantum-enhanced algorithm design prompts",
        guidance=QUANTUM_MACHINE_LEARNING_ALGORITHM_PROMPT,
    )
    QUANTUM_FORWARD_FORWARD_ALGORITHM = TaskTypeDef(
        name="quantum forwarad-forward algorithm design",
        desc="Quantum forward-forward algorithm design prompts",
        guidance=QUANTUM_FORWARD_FORWARD_ALGORITHM_PROMPT,
    )
    # EDA = TaskTypeDef(
    #     name="eda",
    #     desc="For performing exploratory data analysis",
    #     guidance=EDA_PROMPT,
    # )
    # DATA_PREPROCESS = TaskTypeDef(
    #     name="data preprocessing",
    #     desc="For preprocessing dataset in a data analysis or machine learning task ONLY,"
    #     "general data operation doesn't fall into this type",
    #     guidance=DATA_PREPROCESS_PROMPT,
    # )
    # FEATURE_ENGINEERING = TaskTypeDef(
    #     name="feature engineering",
    #     desc="Only for creating new columns for input data.",
    #     guidance=FEATURE_ENGINEERING_PROMPT,
    # )
    # MODEL_TRAIN = TaskTypeDef(
    #     name="model train",
    #     desc="Only for training model.",
    #     guidance=MODEL_TRAIN_PROMPT,
    # )
    # MODEL_EVALUATE = TaskTypeDef(
    #     name="model evaluate",
    #     desc="Only for evaluating model.",
    #     guidance=MODEL_EVALUATE_PROMPT,
    # )
    ALGORITHM_EVALUATE = TaskTypeDef(
        name="algorithm evaluate",
        desc="Only for evaluating algorithm.",
        guidance=ALGORITHM_EVALUATE_PROMPT,
    )
    # IMAGE2WEBPAGE = TaskTypeDef(
    #     name="image2webpage",
    #     desc="For converting image into webpage code.",
    #     guidance=IMAGE2WEBPAGE_PROMPT,
    # )
    OTHER = TaskTypeDef(name="other", desc="Any tasks not in the defined categories")

    # Legacy TaskType to support tool recommendation using type match. You don't need to define task types if you have no human priors to inject.
    # TEXT2IMAGE = TaskTypeDef(
    #     name="text2image",
    #     desc="Related to text2image, image2image using stable diffusion model.",
    # )
    WEBSCRAPING = TaskTypeDef(
        name="web scraping",
        desc="For scraping data from web pages.",
        guidance=WEB_SCRAPING_PROMPT,
    )
    # EMAIL_LOGIN = TaskTypeDef(
    #     name="email login",
    #     desc="For logging to an email.",
    # )
    # DEVELOP_SOFTWARE = TaskTypeDef(
    #     name="develop software",
    #     desc="SOP related to develop software such as Writes a PRD, Writes a design, Writes a project plan and Writes code to implement designed features according to the project plan",
    # )

    @property
    def type_name(self):
        return self.value.name

    @classmethod
    def get_type(cls, type_name):
        for member in cls:
            if member.type_name == type_name:
                return member.value
        return None
