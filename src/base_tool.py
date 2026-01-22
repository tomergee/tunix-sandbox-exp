# Copied and adapted from tunix_example/agentic/tools/base_tool.py
from __future__ import annotations

import inspect
import json
from typing import Any, Dict, List, Literal, Optional, Type

import dacite
import dataclasses
from docstring_parser import parse

DEFAULT_FIELD_TYPE = 'string'

@dataclasses.dataclass
class ToolCall:
  name: str
  arguments: Dict[str, Any]
  id: Optional[str] = None

@dataclasses.dataclass
class ToolOutput:
  name: str
  output: Optional[str] = None
  error: Optional[str] = None
  id: Optional[str] = None

def _get_type(hint: Any) -> str:
  if hint == str:
    return 'string'
  if hint == int:
    return 'integer'
  if hint == float:
    return 'number'
  if hint == bool:
    return 'boolean'
  if hint == list:
    return 'array'
  if hint == dict:
    return 'object'
  if getattr(hint, '__origin__', None) == Literal:
    return 'string' # Treat Literal as string for schema
  return DEFAULT_FIELD_TYPE

def _get_enum(hint: Any) -> List[Any] | None:
  if getattr(hint, '__origin__', None) == Literal:
    return list(hint.__args__)
  return None

class BaseTool:
  def __init__(self, name: str, description: str):
    self._name = name
    self._description = description

  @property
  def name(self) -> str:
    return self._name

  @property
  def description(self) -> str:
    return self._description

  def get_json_schema(self) -> Dict[str, Any]:
    full_schema = {
        'type': 'function',
        'function': {
            'name': self.name,
            'description': self.description,
        }
    }
    try:
      signature = inspect.signature(self.apply)
      docstring = parse(inspect.getdoc(self.apply))
      params = signature.parameters
      required = [
          name
          for name, param in params.items()
          if param.default == inspect.Parameter.empty
      ]
      properties = {}
      for name, param in params.items():
        param_doc = next((p for p in docstring.params if p.arg_name == name), None)
        param_type = _get_type(param.annotation)
        properties[name] = {
            'type': param_type,
            'description': param_doc.description if param_doc else '',
        }
        enum_values = _get_enum(param.annotation)
        if enum_values:
          properties[name]['enum'] = enum_values

      if properties:
        full_schema['function']['parameters'] = {
            'type': 'object',
            'properties': properties,
            'required': required,
        }
    except Exception:
      # Fallback or error
      pass
    return full_schema

  def to_mcp_json(self) -> Dict[str, Any]:
    schema = self.get_json_schema()['function']
    return {
        'name': schema['name'],
        'description': schema['description'],
        'parameters': schema.get('parameters', {}),
    }

  def apply(self, **kwargs) -> ToolOutput:
    raise NotImplementedError

  async def apply_async(self, **kwargs) -> ToolOutput:
    # Default async implementation calls the sync version
    return self.apply(**kwargs)

  def __str__(self) -> str:
    return f'{self.name}: {self.description}'
