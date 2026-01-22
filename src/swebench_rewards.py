# swebench_rewards.py
import json
import time
from kubernetes import config, client
from kubernetes.client.rest import ApiException

from . import swebench_env
from . import base_tool
from .tool_manager import ToolManager
from .swebench_tool import SWEBenchSandboxTool

# Load Kubernetes config
try:
    config.load_kube_config()
except config.ConfigException:
    print("Kubernetes config not found, trying in-cluster config")
    try:
        config.load_incluster_config()
    except config.ConfigException:
        print("Failed to load Kubernetes config")

# Initialize ToolManager
# Note: SWEBenchSandboxTool now manages k8s client internally
swebench_tool_instance = SWEBenchSandboxTool(name="swebench_sandbox", description="Interacts with a SWE-Bench sandbox environment.")
tool_map = {"swebench_sandbox": SWEBenchSandboxTool}
tool_manager = ToolManager(tool_map)

def parse_llm_completion(completion: str) -> list[base_tool.ToolCall]:
    """Parses the LLM output to extract tool calls."""
    try:
        # Expect LLM to output a JSON list of tool calls
        calls_data = json.loads(completion)
        if not isinstance(calls_data, list):
            calls_data = [calls_data] # Handle single call case
            
        tool_calls = []
        for i, call in enumerate(calls_data):
            tool_calls.append(base_tool.ToolCall(
                name=call['name'],
                arguments=call['arguments'],
                id=call.get('id', f"call_{i}")
            ))
        return tool_calls
    except json.JSONDecodeError as e:
        print(f"Error decoding LLM completion as JSON: {e} - Completion: {completion[:100]}...")
        return []
    except Exception as e:
        print(f"Error parsing tool calls: {e}")
        return []

def evaluate_swebench_patch(prompts, completions, **kwargs):
    """
    Calculates rewards for generated patches by executing tool calls in an agent-sandbox.
    """
    instance_id = kwargs['instance_id'][0]  # Assuming batch size of 1
    llm_output = completions[0]
    
    instance = swebench_env.load_instance(instance_id)
    if not instance:
        print(f"[{instance_id}] Failed to load instance")
        return [-2.0]  # Fatal error

    repo_url = instance['repo_url']
    commit_hash = instance['commit_hash']
    test_command = instance['test_command']

    tool_calls = parse_llm_completion(llm_output)

    if not tool_calls:
        print(f"[{instance_id}] No valid tool calls parsed from LLM output.")
        return [-2.0]

    # Inject instance details into arguments
    for call in tool_calls:
        if call.name == "swebench_sandbox":
            if call.arguments.get("action") == "setup_repo":
                call.arguments.setdefault("repo_url", repo_url)
                call.arguments.setdefault("commit_hash", commit_hash)
            elif call.arguments.get("action") == "run_tests":
                call.arguments.setdefault("test_command", test_command)

    # Ensure cleanup is the last step if any sandbox action was called
    if (any(c.name == "swebench_sandbox" for c in tool_calls) and
        not any(c.name == "swebench_sandbox" and c.arguments.get("action") == "cleanup" for c in tool_calls)):

        tool_calls.append(base_tool.ToolCall(name="swebench_sandbox", arguments={"action": "cleanup"}, id="cleanup"))

    print(f"[{instance_id}] Executing tool calls: {[dc.__dict__ for dc in tool_calls]}")
    # Execute calls sequentially. Parallel=True could be used if tools are independent.
    results = tool_manager.execute_calls(tool_calls, parallel=False)

    reward = -2.0  # Default to error
    test_passed = False
    for call_id, result in results.items():
        print(f"[{instance_id}] {call_id}: {result.name} -> Output: {str(result.output)[:500]}, Error: {result.error}")
        if result.error:
            action = "unknown"
            for call in tool_calls:
                if call.id == call_id:
                    action = call.arguments.get('action', 'unknown')
                    break
            
            if result.name == "swebench_sandbox":
                if "Failed to lease" in result.error:
                    reward = -3.0 # Pool exhaustion
                elif action == "apply_patch":
                    reward = -0.5  # Patch failed
                elif action == "run_tests":
                    reward = -1.0  # Tests failed
                elif action == "setup_repo":
                    reward = -2.0 # Setup failed
                # else: reward remains -2.0 for other tool errors
            break # Stop on first error
        
        if result.name == "swebench_sandbox" and not result.error:
            action = "unknown"
            for call in tool_calls:
                if call.id == call_id:
                    action = call.arguments.get('action', 'unknown')
                    break
            if action == "run_tests":
                # NEW: Check for test success signal in output
                if "TEST_PASSED" in str(result.output): # This signal needs to be added in SWEBenchSandboxTool
                     test_passed = True
                     reward = 1.0
                else:
                     reward = -1.0 # Tests failed or did not explicitly pass
                     test_passed = False
                break # Test result is the final outcome for reward

    # Fallback if test wasn't clearly run or passed
    if reward == -2.0 and not test_passed:
         print(f"[{instance_id}] Tests did not explicitly pass.")
         # Potentially keep -2.0 or set to -1.0 if setup was fine
         if any(c.id == 'setup_repo' and results.get(c.id) and not results[c.id].error for c in tool_calls):
             reward = -1.0

    print(f"[{instance_id}] Final Reward: {reward}")
    return [reward]
