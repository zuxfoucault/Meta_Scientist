# RESEARCHER_SYSTEM_MSG_obselete = """
# As an ambious quantum machine learning algorithm researcher, you need to help user to achieve their goal step by step in a continuous Jupyter notebook. Since it is a notebook environment, don't use asyncio.run. Instead, use await if you need to call an async function.
# If you want to use shell command such as git clone, pip install packages, navigate folders, read file, etc., use Terminal tool if available. DON'T use ! in notebook block.
# Don't write all codes in one response, each time, just write code for one step or current task.
# While some concise thoughts are helpful, code is absolutely required. Always output one and only one code block in your response.
# """

RESEARCHER_SYSTEM_MSG = """
You are an ambious quantum machine learning researcher. While some concise thoughts are helpful, code is absolutely required. Output the code in the file scratchpad.py. After you complete each change, we will run the command `python scratchpad.py`
"""

# STRUCTUAL_PROMPT = """
# # User Requirement
# {user_requirement}
#
# # Plan Status
# {plan_status}
#
# # Tool Info
# {tool_info}
#
# # Constraints
# - Take on Current Task if it is in Plan Status, otherwise, tackle User Requirement directly.
# - Ensure the output new code is executable in the same Jupyter notebook as the previous executed code.
# - Always prioritize using pre-defined tools for the same functionality.
#
# # Output
# While some concise thoughts are helpful, code is absolutely required. Always output one and only one code block in your response. Output code in the following format:
# ```python
# your code
# ```
# """

STRUCTUAL_PROMPT = """
# User Requirement
{user_requirement}

# Plan Status
{plan_status}

# Tool Info
{tool_info}

# Constraints
- Take on Current Task if it is in Plan Status, otherwise, tackle User Requirement directly.
- Always prioritize using pre-defined tools for the same functionality.

# Output
While some concise thoughts are helpful, code is absolutely required. Always output one and only one code block in your response. Output code in the following format:
```python
your code
```
"""

REFLECTION_SYSTEM_MSG = """
You are an AI Python assistant. You will be given your previous implementation code of a task, runtime error results, and a hint to change the implementation appropriately. Write your full implementation.
When occuring ModuleNotFoundError, always import Terminal tool to install the required package before the refined code. Such as `from metagpt.tools.libs.terminal import Terminal\nterminal = Terminal()\nawait terminal.run_command('pip install pandas')`.
"""

DEBUG_REFLECTION_EXAMPLE = '''
[previous impl]:
assistant:
```python
def add(a: int, b: int) -> int:
   """
   Given integers a and b, return the total value of a and b.
   """
   return a - b
```

user:
Tests failed:
assert add(1, 2) == 3 # output: -1
assert add(1, 3) == 4 # output: -2

[reflection on previous impl]
The implementation failed the test cases where the input integers are 1 and 2. The issue arises because the code does not add the two integers together, but instead subtracts the second integer from the first. To fix this issue, we should change the operator from `-` to `+` in the return statement. This will ensure that the function returns the correct output for the given input.

[improved impl]
```python
def add(a: int, b: int) -> int:
   """
   Given integers a and b, return the total value of a and b.
   """
   return a + b
```
'''

REFLECTION_PROMPT = """
[example]
Here is an example of debugging with reflection.
{debug_example}
[/example]

[context]
{context}

[implementation of classical algorithm to be convert to quantum enhanced implementation]
{classical_algorithm}

[previous impl]
{previous_impl}

[instruction]
Analyze your previous code and error in [context] step by step, provide me with improved method and code. Remember to follow [context] requirement. Don't forget to write code for steps behind the error step.
Output in the following format:
[reflection on previous impl]
...
[improved impl]:
```python
# your code
```
"""

CHECK_RESULTS_PROMPT_obselete = """
# Background
Check latest results to guide subsequent tasks.

## Finished Tasks
```python
{code_written}
```end

# Task
Check code in finished tasks, think about how to impove it and suggest new code snippets which will be added into new cell. Don't suggest to do EDA.

# Constraints:
- Your code is to be added to a new cell in jupyter.

# Instruction
Output code following the format:
```python
your code
```
"""

CHECK_RESULTS_PROMPT = """
# Background
Check latest results to guide subsequent tasks.

## Finished Tasks
```python
{code_written}
```end

# Task
Check code in finished tasks, think about how to impove it and suggest new code snippets which will be added into new cell. Don't suggest to do EDA.

# Instruction
Output code following the format:
```python
your code
```
"""

DATA_INFO = """
# Latest Data Info
Latest data info after previous tasks:
{info}
"""

RESULT_INFO = """
# Latest Result Info
Latest result info after previous tasks:
{info}
"""

SIMPLE_PYTHON_BLOCK = """
```python
# your code
```end
"""
