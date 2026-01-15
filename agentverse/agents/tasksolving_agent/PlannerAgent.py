"""
PlannerAgent - Planning agent for evaluation chain design.
This agent analyzes instructions and generates evaluation plans.
"""

from __future__ import annotations

import os
import json
import glob
import yaml
import re
from typing import Dict, List, Any, Optional
from pydantic import Field

from agentverse.agents import agent_registry
from agentverse.agents.base import BaseAgent
from agentverse.message import Message
from agentverse.logging import logger

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def load_general_indicator_map(path: str) -> Dict[str, str]:
    """Load general indicator mapping from YAML file"""
    with open(path, encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return {item['name']: item['description'] for item in data['general_indicators']}


def load_yaml_files(specific_dir: str, domain_file: str):
    """Load specific indicator and domain YAML files"""
    specific_files = glob.glob(os.path.join(specific_dir, "*.yaml"))
    specific_data = {}
    for path in specific_files:
        cat = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            specific_data[cat] = yaml.safe_load(f)
    
    with open(domain_file, encoding="utf-8") as f:
        domain_data = yaml.safe_load(f)
    
    return specific_data, domain_data


def fix_general_ind_descriptions(general_ind_list: List[Dict], general_indicator_map: Dict[str, str]) -> List[Dict]:
    """Fix general indicator descriptions using YAML content"""
    for ind in general_ind_list:
        name = ind.get('name')
        if name in general_indicator_map:
            ind['description'] = general_indicator_map[name]
    return general_ind_list


def build_planner_prompt(entry: Dict, specific_data: Dict, domain_data: Dict, general_indicators: List[Dict]) -> List[Dict]:
    """Build prompt for planner agent"""
    general_ind_str = '\n'.join([f"- {item['name']}: {item['description']}" for item in general_indicators])
    
    system_content = (
        'You are an intelligent PlannerAgent responsible for designing a multi-step evaluation chain.\n'
        'Use Chain-of-Thought reasoning and strictly follow this logical sequence:\n\n'
        '1) Data Reference:\n'
        '   - Categories & Subcategories: select matching entries from specific_indicator_details/*.yaml. If no match, create a new category/subcategory.\n'
        '   - Domains: select matching entries from domain_details.yaml (e.g., Technology, Healthcare, Finance, Education, Entertainment, Science). If no match, create a new domain.\n'
        '   - General Indicators: you must select only from the following list. Do not invent new general indicators.\n'
        f'{general_ind_str}\n'
        '   - Specific Indicators: for complex tasks, select from the matching subcategory YAML under specific_indicator_details. If no match, create new indicators.\n\n'
        '2) Complexity Determination (strict rule):\n'
        '   - **Only** set `complexity="simple"` if the instruction **strictly** does all of the following:\n'
        '     1. Performs a verbatim operation (echo, print, or copy) with **no** change whatsoever.\n'
        '     2. Has **no** requirement for:\n'
        '        - translation, rewriting, paraphrasing, summarization\n'
        '        - classification, tagging, labeling\n'
        '        - explanation, reasoning, planning, recommendation\n'
        '        - formatting beyond an exact copy (e.g. changing line breaks, bullet styles, markup)\n'
        '        - any computational or decision logic.\n'
        '   - **All** other tasks—including trivial formatting changes, whitespace trimming, simple arithmetic, yes/no questions, or template merges—must be treated as `complex`.\n'
        '   - **Default** to `complex` if there is **any** doubt.\n\n'
        '3) Chain Steps:\n'
        '   - For simple tasks (complexity="simple"):\n'
        '     * Step order 1: Basic evaluation phase (BasicEvalAgent, step_id = 1)\n'
        '     * Step order 2: Debate phase (DebaterAgent1, DebaterAgent2, DebaterAgent3, step_id = 3)\n'
        '     * Step order 3: Decision phase (JudgeAgent, step_id = 4)\n\n'
        '   - For complex tasks (complexity="complex"):\n'
        '     * Step order 1: Basic evaluation phase (BasicEvalAgent with general_ind, step_id = 1)\n'
        '     * Step order 2: Model evaluation phase (EvalAgent1, EvalAgent2, EvalAgent3 with specific_ind, step_id = 2)\n'
        '     * Step order 3: Debate phase (DebaterAgent1, DebaterAgent2, DebaterAgent3, step_id = 3)\n'
        '     * Step order 4: Decision phase (JudgeAgent, step_id = 4)\n\n'
        '4) Indicator Selection and Weighting:\n'
        '   - Select the most relevant indicators based on the instruction, output, category, and domain.\n'
        '   - Assign appropriate weights to each indicator.\n'
    )
    
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(entry, ensure_ascii=False)},
    ]


def get_planner_function_schema():
    """Get function schema for planner agent"""
    step_schema = {
        "type": "object",
        "properties": {
            "step_id": {"type": "integer"},
            "step_description": {"type": "string"},
            "general_ind": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "weight": {"type": "number"}
                    },
                    "required": ["name", "description", "weight"]
                }
            },
            "specific_ind": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "assigned_agent": {"type": "string"},
                        "weight": {"type": "number"}
                    },
                    "required": ["name", "description", "assigned_agent", "weight"]
                }
            },
            "assigned_agent": {"type": ["string", "array"]},
            "order": {"type": "integer"}
        },
        "required": ["step_id", "step_description", "assigned_agent", "order"]
    }
    
    return [{
        "name": "plan_evaluation_chain",
        "description": "Outputs a JSON object describing the evaluation planning chain.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "instruction": {"type": "string"},
                "input": {"type": "string"},
                "output": {"type": "string"},
                "category": {"type": "string"},
                "subcategory": {"type": "string"},
                "domain": {"type": "string"},
                "complexity": {"type": "string", "enum": ["simple", "complex"]},
                "steps": {"type": "array", "items": step_schema}
            },
            "required": ["id", "instruction", "input", "output", "category", "subcategory", "domain", "complexity", "steps"]
        }
    }]


@agent_registry.register("planner")
class PlannerAgent(BaseAgent):
    """Planning agent that generates evaluation plans for instructions."""
    
    general_indicator_yaml: str = Field(default="", description="Path to general indicator YAML file")
    specific_indicator_dir: str = Field(default="", description="Directory containing specific indicator YAML files")
    domain_yaml: str = Field(default="", description="Path to domain YAML file")
    use_openai_client: bool = Field(default=False, description="Whether to use OpenAI client directly")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Load indicator mappings
        self.general_indicator_map = {}
        self.specific_data = {}
        self.domain_data = {}
        self.general_indicators = []
        
        if self.general_indicator_yaml and os.path.exists(self.general_indicator_yaml):
            self.general_indicator_map = load_general_indicator_map(self.general_indicator_yaml)
            self.general_indicators = [{"name": k, "description": v} for k, v in self.general_indicator_map.items()]
        
        if self.specific_indicator_dir and self.domain_yaml:
            if os.path.exists(self.specific_indicator_dir) and os.path.exists(self.domain_yaml):
                self.specific_data, self.domain_data = load_yaml_files(
                    self.specific_indicator_dir, self.domain_yaml
                )
    
    def step(self, env_description: str = "") -> Message:
        """Generate evaluation plan synchronously"""
        return self._plan(env_description)
    
    async def astep(self, env_description: str = "") -> Message:
        """Generate evaluation plan asynchronously"""
        return self._plan(env_description)
    
    def _plan(self, env_description: str = "") -> Message:
        """Internal planning method"""
        try:
            # Parse input data
            if env_description:
                try:
                    entry = json.loads(env_description)
                except json.JSONDecodeError:
                    # Try to extract from memory
                    chat_history = self.memory.to_string(add_sender_prefix=True)
                    if chat_history:
                        # Try to parse last message as JSON
                        lines = chat_history.strip().split('\n')
                        if lines:
                            entry = json.loads(lines[-1])
                    else:
                        entry = {"instruction": env_description}
            else:
                # Get from memory
                chat_history = self.memory.to_string(add_sender_prefix=True)
                if chat_history:
                    lines = chat_history.strip().split('\n')
                    if lines:
                        entry = json.loads(lines[-1])
                else:
                    entry = {}
            
            # Build prompt
            messages = build_planner_prompt(entry, self.specific_data, self.domain_data, self.general_indicators)
            
            # Call LLM
            if self.use_openai_client and OpenAI:
                # Use OpenAI client directly
                client = OpenAI(
                    api_key=os.getenv("DASHSCOPE_API_KEY", ""),
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                )
                response = client.chat.completions.create(
                    model="qwen-plus-2025-01-25",
                    messages=messages,
                    functions=get_planner_function_schema(),
                    function_call={"name": "plan_evaluation_chain"},
                )
                args = response.choices[0].message.function_call.arguments
                if isinstance(args, dict):
                    plan = args
                else:
                    plan = json.loads(args)
            else:
                # Use agent's LLM
                prompt = messages[0]["content"] + "\n\n" + messages[1]["content"]
                response = self.llm.generate_response(prompt)
                # Parse response (simplified - may need custom parser)
                parsed = self.output_parser.parse(response)
                plan = json.loads(parsed.return_values.get("output", "{}"))
            
            # Fix general indicator descriptions
            for step in plan.get("steps", []):
                if "general_ind" in step:
                    step["general_ind"] = fix_general_ind_descriptions(
                        step["general_ind"], self.general_indicator_map
                    )
            
            # Format result
            result_data = {
                "plan": plan,
                "timestamp": __import__('datetime').datetime.utcnow().isoformat() + 'Z'
            }
            
            message_content = json.dumps(result_data, ensure_ascii=False, indent=2)
            
            logger.info(f"PlannerAgent generated plan with {len(plan.get('steps', []))} steps")
            
        except Exception as e:
            logger.error(f"PlannerAgent planning failed: {e}")
            result_data = {
                "error": str(e),
                "plan": {}
            }
            message_content = json.dumps(result_data, ensure_ascii=False, indent=2)
        
        message = Message(
            content=message_content,
            sender=self.name,
            receiver=self.get_receiver(),
        )
        
        return message
    
    def add_message_to_memory(self, messages: List[Message]) -> None:
        """Add messages to memory"""
        self.memory.add_message(messages)
    
    def reset(self) -> None:
        """Reset the agent"""
        self.memory.reset()
