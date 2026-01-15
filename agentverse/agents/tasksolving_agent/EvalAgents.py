"""
EvalAgent - Specific evaluation agent for LLM-based indicator evaluation.
Each EvalAgent focuses on specific evaluation dimensions.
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
    import openai
except ImportError:
    openai = None


AGENT_MODEL_MAP = {
    "EvalAgent1": "qwen-plus",
    "EvalAgent2": "qwen-plus",
    "EvalAgent3": "qwen-plus",
}

AGENT_FOCUS = {
    "EvalAgent1": "Your focus: coverage, completeness, recall, and depth.",
    "EvalAgent2": "Your focus: fluency, clarity, coherence, and style.",
    "EvalAgent3": "Your focus: accuracy, factuality, consistency, and precision.",
}


def get_prompt_for_agent(agent: str, indicator: Dict, context: Dict) -> str:
    """Build prompt for evaluation agent"""
    base_context = (
        f"[Instruction]: {context.get('instruction', '')}\n"
        f"[Input]: {context.get('input', '')}\n"
        f"[Output]: {context.get('output', '')}\n"
        f"[Category]: {context.get('category', '')}\n"
        f"[Subcategory]: {context.get('subcategory', '')}\n"
        f"[Domain]: {context.get('domain', '')}\n"
    )
    indicator_info = (
        f"[Indicator Name]: {indicator.get('name', '')}\n"
        f"[Indicator Description]: {indicator.get('description', '')}\n"
    )
    
    strict_header = (
        "You are an expert evaluator and must apply a rigorous, evidence-based rubric.\n"
        "Evaluation instructions:\n"
        "1. Analyze the entire context and indicator requirements without omission.\n"
        "2. Identify any missing or underdeveloped elements—penalize omissions heavily.\n"
        "3. Provide a concise chain-of-thought outlining which criterion was fully met, partially met, or missing.\n"
        "4. After reasoning, output ONLY the final score as a decimal between 0.00 and 1.00, with two decimal places, on a separate line prefixed by 'Score:'.\n"
    )
    
    domain_focus = AGENT_FOCUS.get(agent, "Your focus: all relevant evaluation dimensions.\n")
    
    return strict_header + domain_focus + base_context + indicator_info


def call_llm_and_parse_score(system_prompt: str, agent: str, client) -> float:
    """Call LLM and parse score from response"""
    model = AGENT_MODEL_MAP.get(agent, "qwen-plus")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Please score according to the above instructions."}
    ]
    try:
        response = client.ChatCompletion.create(
            model=model,
            messages=messages,
        )
        text = response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"LLM call failed for {agent}: {e}")
        text = "0.00"
    
    match = re.search(r"(0?\.\d{1,2}|1\.00)", text)
    if match:
        return float(match.group(1))
    else:
        return 0.0


@agent_registry.register("eval_agent")
class EvalAgent(BaseAgent):
    """Specific evaluation agent for LLM-based indicator evaluation."""
    
    agent_id: str = Field(default="EvalAgent1", description="Agent identifier (EvalAgent1, EvalAgent2, or EvalAgent3)")
    use_openai_client: bool = Field(default=False, description="Whether to use OpenAI client directly")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.agent_id not in AGENT_MODEL_MAP:
            logger.warn(f"Unknown agent_id {self.agent_id}, defaulting to EvalAgent1")
            self.agent_id = "EvalAgent1"
    
    def step(self, env_description: str = "") -> Message:
        """Evaluate indicators synchronously"""
        return self._evaluate(env_description)
    
    async def astep(self, env_description: str = "") -> Message:
        """Evaluate indicators asynchronously"""
        return self._evaluate(env_description)
    
    def _evaluate(self, env_description: str = "") -> Message:
        """Internal evaluation method"""
        try:
            # Parse input data
            if env_description:
                try:
                    data = json.loads(env_description)
                except json.JSONDecodeError:
                    data = {"context": {}, "indicators": []}
            else:
                # Get from memory
                chat_history = self.memory.to_string(add_sender_prefix=True)
                if chat_history:
                    try:
                        data = json.loads(chat_history.split('\n')[-1])
                    except:
                        data = {"context": {}, "indicators": []}
                else:
                    data = {"context": {}, "indicators": []}
            
            context = data.get("context", {})
            indicators = data.get("indicators", [])
            
            if not indicators:
                logger.warn(f"{self.name}: No indicators provided for evaluation")
                evaluation_results = []
            else:
                # Initialize client
                if self.use_openai_client and openai:
                    client = openai
                    client.api_key = os.getenv("DASHSCOPE_API_KEY", "")
                    client.api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
                else:
                    # Use agent's LLM (simplified - may need custom implementation)
                    client = None
                
                evaluation_results = []
                for indicator in indicators:
                    # Only evaluate indicators assigned to this agent
                    if indicator.get("assigned_agent") != self.agent_id:
                        continue
                    
                    try:
                        prompt = get_prompt_for_agent(self.agent_id, indicator, context)
                        
                        if client:
                            score = call_llm_and_parse_score(prompt, self.agent_id, client)
                        else:
                            # Use agent's LLM
                            response = self.llm.generate_response(prompt)
                            parsed = self.output_parser.parse(response)
                            # Try to extract score from response
                            content = parsed.return_values.get("output", "0.00")
                            match = re.search(r"(0?\.\d{1,2}|1\.00)", content)
                            score = float(match.group(1)) if match else 0.0
                        
                        evaluation_results.append({
                            "indicator_name": indicator.get("name", ""),
                            "score": score,
                            "reasoning": f"Evaluated by {self.agent_id}",
                            "timestamp": datetime.utcnow().isoformat() + 'Z'
                        })
                    except Exception as e:
                        logger.error(f"Error evaluating indicator {indicator.get('name')}: {e}")
                        evaluation_results.append({
                            "indicator_name": indicator.get("name", ""),
                            "score": 0.0,
                            "reasoning": f"Error: {str(e)}",
                            "timestamp": datetime.utcnow().isoformat() + 'Z'
                        })
            
            # Format result
            result_data = {
                "agent": self.agent_id,
                "evaluation_results": evaluation_results,
                "timestamp": datetime.utcnow().isoformat() + 'Z'
            }
            
            message_content = json.dumps(result_data, ensure_ascii=False, indent=2)
            logger.info(f"{self.name} evaluated {len(evaluation_results)} indicators")
            
        except Exception as e:
            logger.error(f"{self.name} evaluation failed: {e}")
            result_data = {
                "agent": self.agent_id,
                "error": str(e),
                "evaluation_results": []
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
