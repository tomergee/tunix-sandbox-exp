from __future__ import annotations

import time
from typing import Any, Dict

from . import base_tool
from kubernetes import client, config, stream
from agentic_sandbox import SandboxClient

DEFAULT_NAMESPACE = "agent-sandbox"
WARMPOOL_NAME = "swebench-warmpool"

class SWEBenchSandboxTool(base_tool.BaseTool):
    """Tool for interacting with a SWE-Bench sandbox environment using SandboxClient."""

    def __init__(self, name: str, description: str):
        super().__init__(name, description)
        self.k8s_core_v1 = client.CoreV1Api()
        self.sandbox_client = SandboxClient(sandbox_name=WARMPOOL_NAME, namespace=DEFAULT_NAMESPACE)
        self.leased_pod: str | None = None

    def _get_pod_names(self) -> list[str]:
        """Get pod names managed by the SandboxClient."""
        try:
            return self.sandbox_client.get_pod_names()
        except Exception as e:
            print(f"Error getting pod names from SandboxClient: {e}")
            return []

    def _lease_pod(self) -> str | None:
        # Find a free pod from the ones managed by SandboxClient
        pod_names = self._get_pod_names()
        if not pod_names:
            print("No pods found for this sandbox.")
            return None

        try:
            for pod_name in pod_names:
                pod = self.k8s_core_v1.read_namespaced_pod(name=pod_name, namespace=DEFAULT_NAMESPACE)
                if pod.metadata.labels.get("status") == "free" and pod.status.phase == "Running":
                    # Mark as busy
                    self.k8s_core_v1.patch_namespaced_pod(
                        name=pod_name,
                        namespace=DEFAULT_NAMESPACE,
                        body={"metadata": {"labels": {"status": "busy"}}}
                    )
                    self.leased_pod = pod_name
                    print(f"Leased pod: {self.leased_pod}")
                    return self.leased_pod
            return None
        except client.ApiException as e:
            print(f"Error leasing pod: {e}")
            return None

    def _release_pod(self):
        if self.leased_pod:
            try:
                self.k8s_core_v1.patch_namespaced_pod(
                    name=self.leased_pod,
                    namespace=DEFAULT_NAMESPACE,
                    body={"metadata": {"labels": {"status": "free"}}}
                )
                print(f"Released pod: {self.leased_pod}")
                self.leased_pod = None
            except client.ApiException as e:
                print(f"Error releasing pod {self.leased_pod}: {e}")
                self.leased_pod = None

    def _exec_command(self, command: list[str]) -> tuple[str, int]:
        if not self.leased_pod:
            raise Exception("No pod leased")
        # Still use stream for direct exec, as SandboxClient.exec_command might have different semantics
        try:
            api_response = stream.stream(
                self.k8s_core_v1.connect_get_namespaced_pod_exec,
                name=self.leased_pod,
                namespace=DEFAULT_NAMESPACE,
                command=command,
                stderr=True, stdin=False, stdout=True, tty=False,
                _preload_content=False
            )
            output = ""
            while api_response.is_open():
                api_response.update(timeout=1)
                if api_response.peek_stdout():
                    output += api_response.read_stdout()
                if api_response.peek_stderr():
                    output += api_response.read_stderr()
            api_response.close()
            return output, api_response.returncode if api_response.returncode is not None else -1
        except client.ApiException as e:
            raise Exception(f"Error executing command in {self.leased_pod}: {e}")

    def setup_repo(self, repo_url: str, commit_hash: str) -> base_tool.ToolOutput:
        """Clones the repo and checks out the specific commit."""
        if not self.leased_pod and not self._lease_pod():
            return base_tool.ToolOutput(name=self.name, error="Failed to lease a sandbox pod.")

        commands = [
            "rm -rf /workspace",
            "mkdir -p /workspace",
            f"git clone {repo_url} /workspace",
            "cd /workspace",
            f"git checkout {commit_hash}"
        ]
        try:
            output, exit_code = self._exec_command(["/bin/sh", "-c", " && ".join(commands)])
            if exit_code != 0 or "fatal:" in output or "error:" in output:
                return base_tool.ToolOutput(name=self.name, error=f"Repo setup failed: {output}")
            return base_tool.ToolOutput(name=self.name, output="Repo setup successful.")
        except Exception as e:
            return base_tool.ToolOutput(name=self.name, error=str(e))

    def apply_patch(self, patch_content: str) -> base_tool.ToolOutput:
        """Applies the given patch content to the workspace."""
        if not self.leased_pod:
            return base_tool.ToolOutput(name=self.name, error="No pod leased. Run setup_repo first.")

        try:
            patch_file = "/workspace/patch.diff"
            escaped_patch = patch_content.replace("'", "'\\''")
            write_cmd = f"echo '{escaped_patch}' > {patch_file}"
            self._exec_command(["/bin/sh", "-c", write_cmd])

            apply_output, apply_exit_code = self._exec_command(["/bin/sh", "-c", f"cd /workspace && git apply -v {patch_file}"])
            if apply_exit_code != 0 or "error:" in apply_output:
                return base_tool.ToolOutput(name=self.name, error=f"Patch application failed: {apply_output}", output=apply_output)
            return base_tool.ToolOutput(name=self.name, output=f"Patch applied: {apply_output}")
        except Exception as e:
            return base_tool.ToolOutput(name=self.name, error=str(e))

    def run_tests(self, test_command: str) -> base_tool.ToolOutput:
        """Runs the specified test command in the workspace."""
        if not self.leased_pod:
            return base_tool.ToolOutput(name=self.name, error="No pod leased. Run setup_repo first.")

        try:
            output, exit_code = self._exec_command(["/bin/sh", "-c", f"cd /workspace && {test_command}"])
            if exit_code == 0:
                return base_tool.ToolOutput(name=self.name, output=output + "\nTEST_PASSED")
            else:
                return base_tool.ToolOutput(name=self.name, output=output, error=f"Tests failed with exit code {exit_code}")
        except Exception as e:
            return base_tool.ToolOutput(name=self.name, error=str(e))

    def cleanup(self) -> base_tool.ToolOutput:
        """Releases the leased pod."""
        self._release_pod()
        return base_tool.ToolOutput(name=self.name, output="Sandbox released.")

    def apply(self, action: str, **kwargs) -> base_tool.ToolOutput:
        """Router for different sandbox actions."""
        if action == "setup_repo":
            return self.setup_repo(kwargs['repo_url'], kwargs['commit_hash'])
        elif action == "apply_patch":
            return self.apply_patch(kwargs['patch_content'])
        elif action == "run_tests":
            return self.run_tests(kwargs['test_command'])
        elif action == "cleanup":
            return self.cleanup()
        else:
            return base_tool.ToolOutput(name=self.name, error=f"Unknown action: {action}")

