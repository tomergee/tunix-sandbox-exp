# Tunix SWE-Bench RL Integration Plan using Agent Sandbox

This document summarizes the plan to integrate SWE-Bench with the Tunix library for Reinforcement Learning, using the agent-sandbox controller for environment management.

## 1. Initial Exploration of Tunix

-   **Repository:** https://github.com/google/tunix
-   Cloned to: `/usr/local/google/home/glottman/dev/jetski_main/experiment1/tunix`
-   **Purpose:** Tunix is a JAX-based library for LLM post-training, supporting SFT, RL (PPO, GRPO), Preference Optimization (DPO), and Knowledge Distillation.
-   **Observation:** No direct support or examples for SWE-Bench were found in the repository.

## 2. Objective: Train an RL Agent on SWE-Bench using Tunix

The goal is to use Tunix's RL capabilities (e.g., GRPO) to train an LLM to generate patches for issues in the SWE-Bench dataset.

## 3. Integration Plan with Agent Sandbox Warm Pool

To optimize performance and reduce latency, we will use a warm pool of pre-started sandbox pods. The `agent-sandbox` controller will maintain a `Sandbox` resource with multiple replicas. The reward function will lease a pod from this pool, execute tests within the running container using Kubernetes API, and then release the pod back to the pool.

### Key Components:

1.  **`swebench-warmpool.yaml`:** Defines a `Sandbox` resource acting as a warm pool of pre-started pods.
2.  **`base_tool.py`:** Defines the abstract `BaseTool` class, providing a standard interface for tools callable by the agent.
3.  **`tool_manager.py`:** Contains the `ToolManager` class, responsible for registering, discovering, and executing tools.
4.  **`swebench_tool.py`:** Implements `SWEBenchSandboxTool`, a specific tool for interacting with the SWE-Bench warm pool. This tool uses `agentic_sandbox.SandboxClient` internally to identify pods belonging to the warm pool and the Kubernetes API to manage pod labels and execute commands.
5.  **`swebench_rewards.py`:** The core reward function `evaluate_swebench_patch` is now redesigned to:
    *   Initialize the `ToolManager` with the `SWEBenchSandboxTool`.
    *   Parse the LLM's completion, expecting a JSON list of tool calls (e.g., `{"name": "swebench_sandbox", "arguments": {"action": "setup_repo", ...}}`).
    *   Use the `ToolManager` to execute the sequence of tool calls on the `SWEBenchSandboxTool`.
    *   Determine the reward based on the success/failure and output of the tool calls, especially the `run_tests` action.
6.  **`swebench_data.py`:** (Unchanged) Loads SWE-Bench instances and formats them.
7.  **`swebench_env.py`:** (Unchanged) Helper to load instance details.
8.  **`train_swebench_rl.py`:** (Unchanged) Main Tunix training script.

## 4. Interaction Diagram

![RL Training Loop for Code Generation: Tunix System](/usr/local/google/home/glottman/.gemini/jetski/brain/6840126e-7f75-4076-9564-52d39013656b/tunix_swebench_toolmanager_diagram_v5_1769119954079.png)

## 5. Code Implementation Details

### `glottman/swebench_rewards.py`

This file now uses the `ToolManager` to orchestrate actions within the sandbox. The LLM is expected to produce a JSON list of tool calls, for example:

```json
[
  {"name": "swebench_sandbox", "arguments": {"action": "setup_repo"}, "id": "setup"},
  {"name": "swebench_sandbox", "arguments": {"action": "apply_patch", "patch_content": "<git diff content>"}, "id": "patch"},
  {"name": "swebench_sandbox", "arguments": {"action": "run_tests"}, "id": "test"}
]
```

The `evaluate_swebench_patch` function parses this JSON, injects instance-specific details like `repo_url` into the arguments, executes the calls via `ToolManager`, and determines the reward based on the outcomes. A `cleanup` call is automatically appended.


### `glottman/train_swebench_rl.py`
```python
# train_swebench_rl.py

# ... other imports from grpo_gemma.ipynb ...
# Example imports (adjust based on your actual notebook)
import os
import jax
import qwix
from flax import nnx
from tunix.models.gemma3 import model as gemma_lib
from tunix.generate import sampler as sampler_lib
from tunix.generate import tokenizer_adapter as tokenizer_lib
from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner, ClusterConfig
from tunix.rl import rl_cluster as rl_cluster_lib
from tunix.sft import metrics_logger

from . import swebench_rewards # Import your reward function
from . import swebench_data   # Import your data loader

# ==== Placeholder values from notebook ====
MODEL_ID = "google/gemma-3-1b-it"
GEMMA_TOKENIZER_PATH = "gs://gemma-data/tokenizers/tokenizer_gemma3.model"
MAX_PROMPT_LENGTH = 2048
TOTAL_GENERATION_STEPS = 512
TEMPERATURE = 0.7
TOP_K = 50
TOP_P = 1.0
EOS_TOKENS = [1] # Example EOS token
TRAIN_MICRO_BATCH_SIZE = 1
EVAL_EVERY_N_STEPS = 10
MAX_STEPS = 100
CKPT_DIR = "/tmp/tunix_swebench_ckpt"
NUM_GENERATIONS = 2
NUM_ITERATIONS = 1
BETA = 0.08
EPSILON = 0.2
RANK = 16
ALPHA = 32.0

def main():
    # Load model, tokenizer, LoRA application (as in notebook)
    print("Loading tokenizer...")
    tokenizer = tokenizer_lib.Tokenizer(tokenizer_path=GEMMA_TOKENIZER_PATH)
    # local_model_path = snapshot_download(repo_id=MODEL_ID)
    local_model_path = "/tmp/gemma-3-1b-it" # Placeholder path
    os.makedirs(local_model_path, exist_ok=True)

    print("Loading model...")
    # model_config = gemma_lib.ModelConfig.gemma3_1b_it()
    # MESH = [(1, 1), ("fsdp", "tp")]
    # mesh = jax.make_mesh(*MESH)
    # with mesh:
    #     gemma3 = params_safetensors_lib.create_model_from_safe_tensors(
    #         local_model_path, (model_config), mesh
    #     )
    #     lora_policy = get_lora_model(gemma3, mesh) # Example function

    # Placeholder for model and policy
    class DummyModel:
        def get_model_input(self):
            return {"input_ids": jax.numpy.zeros((1, 1), dtype=jax.numpy.int32)}

    gemma3 = DummyModel()
    lora_policy = gemma3
    # reference = gemma3

    print("Setting up configs...")
    cluster_config = ClusterConfig(
        # batch_size=TRAIN_MICRO_BATCH_SIZE * jax.device_count(),
        batch_size=TRAIN_MICRO_BATCH_SIZE,
        eval_every_n_steps=EVAL_EVERY_N_STEPS,
        max_steps=MAX_STEPS,
        mini_batch_size=TRAIN_MICRO_BATCH_SIZE,
        train_micro_batch_size=TRAIN_MICRO_BATCH_SIZE,
        metrics_logging_options=metrics_logger.MetricsLoggerOptions(log_dir=f"{CKPT_DIR}/tb"),
        checkpoint_root_directory=CKPT_DIR,
    )
    grpo_config = GRPOConfig(
        num_generations=NUM_GENERATIONS,
        num_iterations=NUM_ITERATIONS,
        beta=BETA,
        epsilon=EPSILON,
    )

    print("Creating RLCluster...")
    rl_cluster = rl_cluster_lib.RLCluster(
        actor=lora_policy,
        reference=gemma3, # or a separate reference model
        tokenizer=tokenizer,
        cluster_config=cluster_config,
    )

    print("Creating GRPOLearner...")
    grpo_trainer = GRPOLearner(
        rl_cluster=rl_cluster,
        reward_fns=[swebench_rewards.evaluate_swebench_patch],
        algo_config=grpo_config,
    )

    print("Loading datasets...")
    train_dataset = swebench_data.get_train_dataset()
    # val_dataset = swebench_data.get_val_dataset()
    val_dataset = None

    print("Starting training...")
    # grpo_trainer.train(train_dataset, val_dataset)
    print("Training finished (dummy run).")

if __name__ == "__main__":
    main()
```

### `glottman/swebench_data.py`
```python
# swebench_data.py
import grain
import jax
import numpy as np

def load_swebench_instances():
    # Load your SWE-Bench instances, e.g., from a JSON file
    # Example format: [{'instance_id': '...', 'prompt': '...', 'repo_url': '...', 'commit_hash': '...', 'test_command': '...'}]
    # Placeholder data:
    return [
        {
            'instance_id': 'pytest-dev__pytest_7133',
            'prompt': 'The test suite in pytest is failing on windows, please fix.',
            'repo_url': 'https://github.com/pytest-dev/pytest.git',
            'commit_hash': 'aaaf7c35a331',
            'test_command': 'python -m pytest tests/test_example.py'
        },
        {
            'instance_id': 'django__django_4567',
            'prompt': 'Fix the admin interface bug in Django for model X.',
            'repo_url': 'https://github.com/django/django.git',
            'commit_hash': 'dummycommit',
            'test_command': './tests/runtests.py --settings=test_sqlite'
        },
    ]

def get_train_dataset():
    data = load_swebench_instances()

    def format_fn(item):
        return {
            "prompts": item['prompt'], # LLM input
            "instance_id": item['instance_id'], # Passed to reward func
            # Tunix seems to expect these keys based on the notebook
            "question": item['prompt'],
            "answer": "", # Not used in reward, but might be expected
        }

    # Create a grain.CustomMapDataset
    num_records = len(data)
    dataset = grain.CustomMapDataset(
        source=grain.IndexSampler(num_records, shard_options=grain.NoSharding()),
        load_fn=lambda index: format_fn(data[index])
    )

    # Add batching
    dataset = dataset.batch(1) # Batch size of 1 for now
    return dataset

if __name__ == '__main__':
    dataset = get_train_dataset()
    for batch in dataset:
        print(batch)
```

### `glottman/swebench_env.py`
```python
# swebench_env.py

def load_instance(instance_id):
    """Loads instance details. Placeholder implementation."""
    print(f"Loading instance details for: {instance_id}")
    # In a real implementation, this would fetch details from a file or database
    if instance_id == 'pytest-dev__pytest_7133':
        return {
            'instance_id': 'pytest-dev__pytest_7133',
            'prompt': 'The test suite in pytest is failing on windows, please fix.',
            'repo_url': 'https://github.com/pytest-dev/pytest.git',
            'commit_hash': 'aaaf7c35a331d6hp',
            'test_command': 'pytest tests/test_foo.py' # Example test command
        }
    elif instance_id == 'django__django_4567':
         return {
            'instance_id': 'django__django_4567',
            'prompt': 'Fix the admin interface bug in Django for model X.',
            'repo_url': 'https://github.com/django/django.git',
            'commit_hash': 'eff78aeff78a',
            'test_command': './tests/runtests.py --settings=test_sqlite tests.modeltests.test_app'
        }
    return None
```

## 5. Next Steps & Challenges

*   **Build Runner Image:** Create `your-swebench-runner-image:latest` with all dependencies.
*   **Populate Data:** Update `swebench_data.py` and `swebench_env.py` with real data.
*   **Complete Trainer:** Fill in placeholder sections in `train_swebench_rl.py` (model loading, etc.).
*   **K8s Setup:** Ensure `agent-sandbox` is running and accessible from where the training script runs.
*   **Build Runner Image:** Create `glottman/swebench-runner:latest` with all dependencies.
*   **Populate Data:** Update `swebench_data.py` and `swebench_env.py` with real data.
*   **Complete Trainer:** Fill in placeholder sections in `train_swebench_rl.py` (model loading, etc.).
*   **K8s Setup:** Ensure `agent-sandbox` controller and the `swebench-warmpool` are running.
*   **LLM Prompt Engineering:** Crucially, adapt the LLM prompts to output the desired JSON format for tool calls. Provide examples and clear instructions.
*   **Tool Robustness:** Enhance `SWEBenchSandboxTool` to handle various errors, timeouts, and edge cases more gracefully.
*   **Scalability:** While `ToolManager` supports parallel execution, the current reward loop is sequential. Explore asynchronous patterns if higher throughput is needed.
*   **Patch Handling:** The `apply_patch` action in `SWEBenchSandboxTool` needs to be robust.


