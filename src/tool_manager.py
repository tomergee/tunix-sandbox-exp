# Copied from tunix_example/agentic/tools/tool_manager.py
from __future__ import annotations

from concurrent import futures
import inspect
from typing import Any, Dict, List, Type
import uuid

from . import base_tool

class ToolManager:
  """Centralized router and executor for managing multiple tools in an agent system."""

  def __init__(self, tool_map: Dict[str, Type[base_tool.BaseTool]], *, desc_fallback: str = ""):
    self._tool_dict: Dict[str, base_tool.BaseTool] = {}
    for name, cls in tool_map.items():
      if inspect.isabstract(cls):
        raise TypeError(f"Cannot instantiate abstract tool class '{name}'.")
      self._tool_dict[name] = cls(name=name, description=(cls.__doc__ or desc_fallback))

  @property
  def names(self) -> List[str]:
    return list(self._tool_dict.keys())

  def get_tools(self) -> List[base_tool.BaseTool]:
    return list(self._tool_dict.values())

  def get_json_schema(self) -> List[dict[str, Any]]:
    return [tool.get_json_schema() for tool in self._tool_dict.values()]

  def run(self, tool_name: str, **kwargs: Any) -> base_tool.ToolOutput:
    tool = self._tool_dict.get(tool_name)
    if tool is None:
      return base_tool.ToolOutput(name=tool_name, error=f"Tool '{tool_name}' not registered.")
    try:
      return tool.apply(**kwargs)
    except Exception as e:
      return base_tool.ToolOutput(name=tool_name, error=f"{type(e).__name__}: {e}")

  def execute_calls(self, calls: List[base_tool.ToolCall], parallel: bool = True) -> Dict[str, base_tool.ToolOutput]:
    outputs = {}
    if not parallel:
      for call in calls:
        cid = call.id or str(uuid.uuid4())
        outputs[cid] = self.run(tool_name=call.name, **call.arguments)
      return outputs

    with futures.ThreadPoolExecutor() as executor:
      future_to_id = {
          executor.submit(self.run, tool_name=call.name, **call.arguments): (call.id or str(uuid.uuid4()))
          for call in calls
      }
      for future in futures.as_completed(future_to_id):
        cid = future_to_id[future]
        try:
          outputs[cid] = future.result()
        except Exception as e:
          outputs[cid] = base_tool.ToolOutput(name="ExecutionError", error=f"{type(e).__name__}: {e}")
    return outputs
