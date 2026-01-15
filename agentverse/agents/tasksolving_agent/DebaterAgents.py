"""
DebaterAgent - Debate agent for collaborative evaluation through debate.
Multiple debater agents engage in debate to reach consensus.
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


DEBATE_MODEL_MAP = {
    "DebaterAgent1": "qwen3-8b",
    "DebaterAgent2": "qwen3-14b",
    "DebaterAgent3": "qwen3-32b",
}


def get_debate_prompt(context: Dict, evaluation_results: Dict, agent_id: str) -> str:
    """Build prompt for debate agent"""
    prompt = (
        f"You are {agent_id}, participating in a debate about instruction quality evaluation.\n\n"
        f"Context:\n"
        f"Instruction: {context.get('instruction', '')}\n"
        f"Output: {context.get('output', '')}\n"
        f"Category: {context.get('category', '')}\n"
        f"Domain: {context.get('domain', '')}\n\n"
        f"Evaluation Results:\n{json.dumps(evaluation_results, ensure_ascii=False, indent=2)}\n\n"
        f"Please provide your debate arguments, considering:\n"
        f"1. The strengths and weaknesses of the evaluation\n"
        f"2. Areas of agreement or disagreement\n"
        f"3. Your position and reasoning\n"
        f"4. Your confidence level (0.0-1.0)\n"
    )
    return prompt


@agent_registry.register("debater")
class DebaterAgent(BaseAgent):
    """Debate agent for collaborative evaluation through debate."""
    
    agent_id: str = Field(default="DebaterAgent1", description="Agent identifier")
    use_openai_client: bool = Field(default=False, description="Whether to use OpenAI client directly")
    debate_strategy: str = Field(default="multi_round", description="Debate strategy: vote, confidence_weight, multi_round, evidence_retrieval")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.agent_id not in DEBATE_MODEL_MAP:
            logger.warn(f"Unknown agent_id {self.agent_id}, defaulting to DebaterAgent1")
            self.agent_id = "DebaterAgent1"
    
    def step(self, env_description: str = "") -> Message:
        """Participate in debate synchronously"""
        return self._debate(env_description)
    
    async def astep(self, env_description: str = "") -> Message:
        """Participate in debate asynchronously"""
        return self._debate(env_description)
    
    def _debate(self, env_description: str = "") -> Message:
        """Internal debate method"""
        try:
            # Parse input data
            if env_description:
                try:
                    data = json.loads(env_description)
                except json.JSONDecodeError:
                    data = {"context": {}, "evaluation_results": {}}
            else:
                # Get from memory
                chat_history = self.memory.to_string(add_sender_prefix=True)
                if chat_history:
                    try:
                        data = json.loads(chat_history.split('\n')[-1])
                    except:
                        data = {"context": {}, "evaluation_results": {}}
                else:
                    data = {"context": {}, "evaluation_results": {}}
            
            context = data.get("context", {})
            evaluation_results = data.get("evaluation_results", {})
            
            # Build debate prompt
            prompt = get_debate_prompt(context, evaluation_results, self.agent_id)
            
            # Generate debate response
            if self.use_openai_client and openai:
                client = openai
                client.api_key = os.getenv("DASHSCOPE_API_KEY", "")
                client.api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
                model = DEBATE_MODEL_MAP.get(self.agent_id, "qwen3-8b")
                
                try:
                    response = client.ChatCompletion.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": "Please provide your debate arguments."}
                        ],
                    )
                    debate_content = response.choices[0].message.content.strip()
                except Exception as e:
                    logger.error(f"Debate LLM call failed: {e}")
                    debate_content = f"{self.agent_id} has no additional arguments."
            else:
                # Use agent's LLM
                response = self.llm.generate_response(prompt)
                parsed = self.output_parser.parse(response)
                debate_content = parsed.return_values.get("output", f"{self.agent_id} has no additional arguments.")
            
            # Format result
            result_data = {
                "agent": self.agent_id,
                "debate_arguments": debate_content,
                "strategy": self.debate_strategy,
                "timestamp": datetime.utcnow().isoformat() + 'Z'
            }
            
            message_content = json.dumps(result_data, ensure_ascii=False, indent=2)
            logger.info(f"{self.name} provided debate arguments")
            
        except Exception as e:
            logger.error(f"{self.name} debate failed: {e}")
            result_data = {
                "agent": self.agent_id,
                "error": str(e),
                "debate_arguments": ""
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
