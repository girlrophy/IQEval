"""
BasicEvalAgent - An agent for evaluating text using multiple indicators.
This agent evaluates text based on configurable indicators without using LLM.
"""

from __future__ import annotations

import os
import json
import importlib
import importlib.util
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
from pydantic import Field

from agentverse.agents import agent_registry
from agentverse.agents.base import BaseAgent
from agentverse.message import Message
from agentverse.logging import logger


# Indicator implementation directory - adjust this path as needed
# This should point to where your indicator modules are located
# Default: look for my_BasicEvalAgent in the parent directory of agentverse
_default_indicator_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 
    'my_BasicEvalAgent'
)
INDICATOR_DIR = _default_indicator_dir

# Mapping from indicator names to py file names
INDICATOR_MAP = {
    'word_num': 'word_num',
    'word_rep': 'word_rep',
    'PPL': 'PPL',
    'IFD': 'IFD',
    'MTLD': 'MTLD',
    'char_rep': 'char_rep',
    'alphanumeric': 'alphanumeric',
    'stopword': 'stopword',
    'length': 'length',
    'avg_linelength': 'avg_linelength'
    # Can continue to add more
}


def load_indicator_func(ind_name: str, indicator_dir: str = None):
    """Dynamically load the calculate method of indicators"""
    py_name = INDICATOR_MAP.get(ind_name)
    if not py_name:
        raise ValueError(f"Unknown indicator: {ind_name}")
    
    # Use provided directory or default
    search_dir = indicator_dir if indicator_dir else INDICATOR_DIR
    
    try:
        # Try to import from my_BasicEvalAgent module (if installed as package)
        module = importlib.import_module(f"my_BasicEvalAgent.{py_name}")
        if hasattr(module, 'calculate'):
            return module.calculate
    except ImportError:
        pass
    
    # If import fails, try to load from file directly
    indicator_file = os.path.join(search_dir, f"{py_name}.py")
    if os.path.exists(indicator_file):
        try:
            spec = importlib.util.spec_from_file_location(f"my_BasicEvalAgent.{py_name}", indicator_file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                if hasattr(module, 'calculate'):
                    return module.calculate
                else:
                    raise ValueError(f"Indicator module {py_name} does not have 'calculate' function")
            else:
                raise ValueError(f"Failed to create spec for {indicator_file}")
        except Exception as e:
            raise ValueError(f"Cannot load indicator {ind_name} from {indicator_file}: {e}")
    else:
        raise ValueError(
            f"Cannot find indicator file: {indicator_file}. "
            f"Please ensure the indicator module exists or set the correct indicator_dir."
        )


def evaluate_one_step(text: str, indicators: List[Dict], indicator_dir: str = None) -> List[Dict]:
    """Evaluate text using the given indicators"""
    results = []
    for ind in indicators:
        name = ind['name']
        definition = ind.get('description', '')
        weight = ind.get('weight', 1.0)
        try:
            func = load_indicator_func(name, indicator_dir)
            start = time.time()
            score, input_stats, anomaly, anomaly_info = func(text)
            exec_time = round(time.time() - start, 3)
        except Exception as e:
            logger.error(f"Error evaluating indicator {name}: {e}")
            score, input_stats, anomaly, anomaly_info = 0.0, {}, True, str(e)
            exec_time = 0.0
        results.append({
            'name': name,
            'description': definition,
            'weight': weight,
            'value': score,
            'execution_time': exec_time,
            'input_stats': input_stats,
            'anomaly': anomaly,
            'anomaly_info': anomaly_info
        })
    return results


@agent_registry.register("basic_eval")
class BasicEvalAgent(BaseAgent):
    """An agent that evaluates text using multiple indicators without LLM."""
    
    indicator_dir: str = Field(default="", description="Directory containing indicator modules")
    indicators: List[Dict] = Field(default_factory=list, description="List of indicators to use")
    input_data_path: Optional[str] = Field(default=None, description="Path to input JSON file (optional)")
    output_data_path: Optional[str] = Field(default=None, description="Path to output JSON file (optional)")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Normalize indicator_dir path if provided
        if self.indicator_dir:
            self.indicator_dir = os.path.abspath(os.path.expanduser(self.indicator_dir))
    
    def step(self, env_description: str = "") -> Message:
        """Evaluate text synchronously"""
        return self._evaluate(env_description)
    
    async def astep(self, env_description: str = "") -> Message:
        """Evaluate text asynchronously"""
        return self._evaluate(env_description)
    
    def _evaluate(self, env_description: str = "") -> Message:
        """Internal evaluation method"""
        # Try to parse input from env_description (JSON format)
        text = ""
        indicators = self.indicators
        
        try:
            # Try to parse JSON from env_description
            if env_description:
                try:
                    env_data = json.loads(env_description)
                    text = env_data.get('text', '')
                    if 'indicators' in env_data:
                        indicators = env_data['indicators']
                except json.JSONDecodeError:
                    # If not JSON, treat as plain text
                    text = env_description
        except Exception as e:
            logger.warn(f"Failed to parse env_description: {e}, using as plain text")
            text = env_description
        
        # If no text from env_description, try to get from memory
        if not text:
            chat_history = self.memory.to_string(add_sender_prefix=True)
            if chat_history:
                # Try to extract text from last message
                lines = chat_history.strip().split('\n')
                if lines:
                    text = lines[-1]
        
        # If still no text and input_data_path is provided, read from file
        if not text and self.input_data_path and os.path.exists(self.input_data_path):
            try:
                with open(self.input_data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                # Extract text from first item
                if data and isinstance(data, list) and len(data) > 0:
                    text = data[0].get('output', '')
                    # Try to get indicators from steps
                    for item in data:
                        for step in item.get('steps', []):
                            if step.get('assigned_agent') == 'BasicEvalAgent':
                                indicators = step.get('general_ind', indicators)
                                break
            except Exception as e:
                logger.error(f"Failed to read input file: {e}")
        
        if not text:
            logger.warn("No text provided for evaluation")
            evaluation_results = []
        elif not indicators:
            logger.warn("No indicators provided for evaluation")
            evaluation_results = []
        else:
            # Perform evaluation
            indicator_dir = self.indicator_dir if self.indicator_dir else None
            try:
                evaluation_results = evaluate_one_step(text, indicators, indicator_dir)
                logger.info(f"Evaluated text with {len(evaluation_results)} indicators")
            except Exception as e:
                logger.error(f"Evaluation failed: {e}")
                evaluation_results = []
        
        # Format results as JSON string
        result_data = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'text': text,
            'indicators': evaluation_results,
            'summary': {
                'total_indicators': len(evaluation_results),
                'anomalies': sum(1 for r in evaluation_results if r.get('anomaly', False)),
                'avg_value': sum(r.get('value', 0) for r in evaluation_results) / len(evaluation_results) if evaluation_results else 0
            }
        }
        
        # Save to file if output path is provided
        if self.output_data_path:
            try:
                os.makedirs(os.path.dirname(self.output_data_path), exist_ok=True)
                with open(self.output_data_path, 'w', encoding='utf-8') as f:
                    json.dump(result_data, f, ensure_ascii=False, indent=2)
                logger.info(f"Results saved to {self.output_data_path}")
            except Exception as e:
                logger.error(f"Failed to save results to file: {e}")
        
        # Create message with evaluation results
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
