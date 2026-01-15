"""
JudgeAgent - Final decision agent that makes the final quality judgment.
This agent synthesizes all evaluation phases and makes the final decision.
"""

from __future__ import annotations

import os
import json
import re
from typing import List, Dict, Any, Optional
from pydantic import Field
from datetime import datetime

from agentverse.agents import agent_registry
from agentverse.agents.base import BaseAgent
from agentverse.message import Message
from agentverse.logging import logger

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


DECISION_LABELS = [
    {
        "label": "excellent",
        "range": "0.9-1.0",
        "description": "Outstanding instruction: highly clear, unambiguous, comprehensive, and extremely valuable for model fine-tuning."
    },
    {
        "label": "good",
        "range": "0.8-0.9",
        "description": "Good instruction: clear and useful, with minor flaws or missing some coverage, still valuable for fine-tuning."
    },
    {
        "label": "average",
        "range": "0.6-0.8",
        "description": "Average instruction: somewhat clear but with notable issues, limited value for fine-tuning."
    },
    {
        "label": "poor",
        "range": "0-0.6",
        "description": "Poor instruction: ambiguous, low quality, or not suitable for fine-tuning."
    }
]


def clean_text(text: str) -> str:
    """Clean text data to remove invalid control characters"""
    if not isinstance(text, str):
        return str(text)
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    text = text.replace('\u2028', ' ')
    text = text.replace('\u2029', ' ')
    text = text.replace('\uFEFF', '')
    return text


def build_judge_prompt(item: Dict) -> str:
    """Build prompt for judge agent"""
    instruction = clean_text(item.get("instruction", ""))
    input_text = clean_text(item.get("input", ""))
    output = clean_text(item.get("output", ""))
    category = clean_text(item.get("category", ""))
    subcategory = clean_text(item.get("subcategory", ""))
    domain = clean_text(item.get("domain", ""))
    complexity = clean_text(item.get("complexity", ""))
    
    basic_eval = ""
    model_eval = ""
    debate_and_consensus = ""
    
    for step in item.get("steps", []):
        if step.get("step_id") == 1:
            basic_eval = clean_text(json.dumps(step, ensure_ascii=False, indent=2))
        if step.get("step_id") == 2:
            model_eval = clean_text(json.dumps(step, ensure_ascii=False, indent=2))
        if step.get("step_id") == 3:
            debate_and_consensus = clean_text(json.dumps(step, ensure_ascii=False, indent=2))
    
    label_desc = "\n".join([
        f"- '{d['label']}' ({d['range']}): {d['description']}" for d in DECISION_LABELS
    ])
    
    prompt = f"""
You are an expert judge for data selection in large language model fine-tuning. Based on the following information, please conduct a thorough and rigorous evaluation of the instruction's value for model fine-tuning.

Instruction: {instruction}
Input: {input_text}
Output: {output}
Category: {category}
Subcategory: {subcategory}
Domain: {domain}
Complexity: {complexity}
Basic Evaluation: {basic_eval}
Model Evaluation: {model_eval}
Debate and Consensus: {debate_and_consensus}

Evaluate the instruction by following these steps:
1. Identify and discuss the clarity, specificity, and ambiguity of the instruction, input, and output.
2. Examine the comprehensiveness and quality of the output, considering its coverage and relevance to the instruction.
3. Analyze the information from the basic evaluation, model evaluation, and debate/consensus phases to gather additional perspectives and evidence.
4. Assess the potential value of this instruction for improving model generalization and its suitability for fine-tuning, taking into account its category, subcategory, domain, and complexity.

Decision Labels:
{label_desc}

Please provide your judgment with:
- decision_score: A score (0-1) representing the quality
- decision_label: One of the labels above
- reasoning: Step-by-step reasoning justifying your decision
"""
    return prompt


def get_judge_function_schema():
    """Get function schema for judge agent"""
    return [
        {
            "type": "function",
            "function": {
                "name": "judge_instruction_quality",
                "description": "Judge the quality of the instruction for model fine-tuning.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "decision_score": {
                            "type": "number",
                            "description": "A score (0-1) representing the quality of the instruction for fine-tuning."
                        },
                        "decision_label": {
                            "type": "string",
                            "enum": ["excellent", "good", "average", "poor"],
                            "description": "Instruction quality label"
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Step-by-step, rigorous Chain-of-Thought reasoning justifying the decision."
                        }
                    },
                    "required": ["decision_score", "decision_label", "reasoning"]
                }
            }
        }
    ]


@agent_registry.register("judge")
class JudgeAgent(BaseAgent):
    """Final decision agent that makes the final quality judgment."""
    
    use_openai_client: bool = Field(default=False, description="Whether to use OpenAI client directly")
    
    def step(self, env_description: str = "") -> Message:
        """Make final judgment synchronously"""
        return self._judge(env_description)
    
    async def astep(self, env_description: str = "") -> Message:
        """Make final judgment asynchronously"""
        return self._judge(env_description)
    
    def _judge(self, env_description: str = "") -> Message:
        """Internal judgment method"""
        try:
            # Parse input data
            if env_description:
                try:
                    item = json.loads(env_description)
                except json.JSONDecodeError:
                    item = {}
            else:
                # Get from memory
                chat_history = self.memory.to_string(add_sender_prefix=True)
                if chat_history:
                    try:
                        item = json.loads(chat_history.split('\n')[-1])
                    except:
                        item = {}
                else:
                    item = {}
            
            # Build judge prompt
            prompt = build_judge_prompt(item)
            
            # Call LLM for judgment
            if self.use_openai_client and OpenAI:
                client = OpenAI(
                    api_key=os.getenv("DASHSCOPE_API_KEY", ""),
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                )
                try:
                    response = client.chat.completions.create(
                        model="qwen-plus",
                        messages=[
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": "Please judge the instruction quality."}
                        ],
                        functions=get_judge_function_schema(),
                        function_call={"name": "judge_instruction_quality"},
                    )
                    function_call = response.choices[0].message.function_call
                    if function_call:
                        args = function_call.arguments
                        if isinstance(args, dict):
                            judgment = args
                        else:
                            judgment = json.loads(args)
                    else:
                        judgment = {"decision_score": 0.0, "decision_label": "poor", "reasoning": "Failed to get judgment"}
                except Exception as e:
                    logger.error(f"Judge LLM call failed: {e}")
                    judgment = {"decision_score": 0.0, "decision_label": "poor", "reasoning": f"Error: {str(e)}"}
            else:
                # Use agent's LLM (simplified)
                response = self.llm.generate_response(prompt)
                parsed = self.output_parser.parse(response)
                # Try to extract judgment from response
                content = parsed.return_values.get("output", "{}")
                try:
                    judgment = json.loads(content)
                except:
                    # Fallback: try to extract score and label
                    score_match = re.search(r"score[:\s]+([0-9.]+)", content, re.IGNORECASE)
                    label_match = re.search(r"label[:\s]+(excellent|good|average|poor)", content, re.IGNORECASE)
                    judgment = {
                        "decision_score": float(score_match.group(1)) if score_match else 0.0,
                        "decision_label": label_match.group(1) if label_match else "poor",
                        "reasoning": content
                    }
            
            # Format result
            result_data = {
                "judgment": judgment,
                "timestamp": datetime.utcnow().isoformat() + 'Z'
            }
            
            message_content = json.dumps(result_data, ensure_ascii=False, indent=2)
            logger.info(f"{self.name} made judgment: {judgment.get('decision_label', 'unknown')} ({judgment.get('decision_score', 0.0)})")
            
        except Exception as e:
            logger.error(f"{self.name} judgment failed: {e}")
            result_data = {
                "error": str(e),
                "judgment": {"decision_score": 0.0, "decision_label": "poor", "reasoning": f"Error: {str(e)}"}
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
