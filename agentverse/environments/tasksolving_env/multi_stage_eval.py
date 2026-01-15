"""
Multi-Stage Evaluation Environment
This environment orchestrates the four-stage evaluation workflow:
1. Planning phase (PlannerAgent)
2. Evaluation phase (BasicEvalAgent, EvalAgents)
3. Debate phase (DebaterAgents)
4. Decision phase (JudgeAgent)
"""

from __future__ import annotations

import json
import asyncio
from typing import List, Dict, Any, Optional
from pydantic import Field

from agentverse.environments.tasksolving_env.basic import BasicEnvironment
from agentverse.agents.base import BaseAgent
from agentverse.message import Message
from agentverse.logging import logger
from agentverse.environments import env_registry


@env_registry.register("multi_stage_eval")
class MultiStageEvaluationEnvironment(BasicEnvironment):
    """Multi-stage evaluation environment for instruction quality assessment."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.current_stage = 0
        self.evaluation_plan = None
        self.stage_results = {}
    
    async def step(self) -> List[Message]:
        """Execute one step of the multi-stage evaluation"""
        if self.current_stage == 0:
            # Planning phase
            return await self._planning_phase()
        elif self.current_stage == 1:
            # Basic evaluation phase
            return await self._basic_eval_phase()
        elif self.current_stage == 2:
            # Model evaluation phase (if complex task)
            return await self._model_eval_phase()
        elif self.current_stage == 3:
            # Debate phase
            return await self._debate_phase()
        elif self.current_stage == 4:
            # Decision phase
            return await self._decision_phase()
        else:
            # All stages complete
            return []
    
    async def _planning_phase(self) -> List[Message]:
        """Execute planning phase"""
        logger.info("=" * 60)
        logger.info("Stage 1: Planning Phase")
        logger.info("=" * 60)
        
        planner_agent = self._get_agent_by_type("planner")
        if not planner_agent:
            logger.error("PlannerAgent not found")
            return []
        
        # Get instruction data from task description or environment
        instruction_data = self._get_instruction_data()
        
        # Call planner agent
        env_description = json.dumps(instruction_data, ensure_ascii=False)
        message = await planner_agent.astep(env_description)
        
        # Parse plan from response
        try:
            plan_data = json.loads(message.content)
            self.evaluation_plan = plan_data.get("plan", {})
            self.stage_results["planning"] = self.evaluation_plan
            
            # Update current stage based on complexity
            complexity = self.evaluation_plan.get("complexity", "complex")
            if complexity == "simple":
                self.current_stage = 1  # Skip model eval, go to basic eval
            else:
                self.current_stage = 1  # Go to basic eval first
            
            logger.info(f"Planning complete. Complexity: {complexity}")
            logger.info(f"Plan has {len(self.evaluation_plan.get('steps', []))} steps")
            
        except Exception as e:
            logger.error(f"Failed to parse planning result: {e}")
            self.current_stage = -1  # Error state
        
        return [message]
    
    async def _basic_eval_phase(self) -> List[Message]:
        """Execute basic evaluation phase"""
        logger.info("=" * 60)
        logger.info("Stage 2: Basic Evaluation Phase")
        logger.info("=" * 60)
        
        basic_eval_agent = self._get_agent_by_type("basic_eval")
        if not basic_eval_agent:
            logger.error("BasicEvalAgent not found")
            return []
        
        # Get step 1 configuration from plan
        step1 = self._get_step_by_id(1)
        if not step1:
            logger.error("Step 1 (basic evaluation) not found in plan")
            return []
        
        # Prepare evaluation data
        eval_data = {
            "text": self.evaluation_plan.get("output", ""),
            "indicators": step1.get("general_ind", [])
        }
        
        # Call basic eval agent
        env_description = json.dumps(eval_data, ensure_ascii=False)
        message = await basic_eval_agent.astep(env_description)
        
        # Store results
        try:
            result_data = json.loads(message.content)
            self.stage_results["basic_eval"] = result_data
            logger.info("Basic evaluation complete")
        except Exception as e:
            logger.error(f"Failed to parse basic eval result: {e}")
        
        # Move to next stage
        complexity = self.evaluation_plan.get("complexity", "complex")
        if complexity == "simple":
            self.current_stage = 3  # Skip model eval, go to debate
        else:
            self.current_stage = 2  # Go to model eval
        
        return [message]
    
    async def _model_eval_phase(self) -> List[Message]:
        """Execute model evaluation phase (only for complex tasks)"""
        logger.info("=" * 60)
        logger.info("Stage 3: Model Evaluation Phase")
        logger.info("=" * 60)
        
        # Get step 2 configuration from plan
        step2 = self._get_step_by_id(2)
        if not step2:
            logger.warn("Step 2 (model evaluation) not found, skipping")
            self.current_stage = 3
            return []
        
        # Get eval agents
        eval_agents = self._get_agents_by_type("eval_agent")
        if not eval_agents:
            logger.error("EvalAgents not found")
            return []
        
        # Prepare context and indicators
        context = {
            "instruction": self.evaluation_plan.get("instruction", ""),
            "input": self.evaluation_plan.get("input", ""),
            "output": self.evaluation_plan.get("output", ""),
            "category": self.evaluation_plan.get("category", ""),
            "subcategory": self.evaluation_plan.get("subcategory", ""),
            "domain": self.evaluation_plan.get("domain", "")
        }
        
        specific_indicators = step2.get("specific_ind", [])
        
        # Group indicators by assigned agent
        agent_indicators = {}
        for indicator in specific_indicators:
            agent_name = indicator.get("assigned_agent", "EvalAgent1")
            if agent_name not in agent_indicators:
                agent_indicators[agent_name] = []
            agent_indicators[agent_name].append(indicator)
        
        # Call each eval agent
        messages = []
        eval_results = {}
        
        for agent in eval_agents:
            agent_id = getattr(agent, 'agent_id', agent.name)
            if agent_id in agent_indicators:
                eval_data = {
                    "context": context,
                    "indicators": agent_indicators[agent_id]
                }
                env_description = json.dumps(eval_data, ensure_ascii=False)
                message = await agent.astep(env_description)
                messages.append(message)
                
                try:
                    result_data = json.loads(message.content)
                    eval_results[agent_id] = result_data
                except Exception as e:
                    logger.error(f"Failed to parse eval result from {agent_id}: {e}")
        
        self.stage_results["model_eval"] = eval_results
        logger.info(f"Model evaluation complete with {len(messages)} agents")
        
        # Move to debate phase
        self.current_stage = 3
        
        return messages
    
    async def _debate_phase(self) -> List[Message]:
        """Execute debate phase"""
        logger.info("=" * 60)
        logger.info("Stage 4: Debate Phase")
        logger.info("=" * 60)
        
        # Get debater agents
        debater_agents = self._get_agents_by_type("debater")
        if not debater_agents:
            logger.error("DebaterAgents not found")
            return []
        
        # Prepare debate context
        context = {
            "instruction": self.evaluation_plan.get("instruction", ""),
            "input": self.evaluation_plan.get("input", ""),
            "output": self.evaluation_plan.get("output", ""),
            "category": self.evaluation_plan.get("category", ""),
            "subcategory": self.evaluation_plan.get("subcategory", ""),
            "domain": self.evaluation_plan.get("domain", "")
        }
        
        evaluation_results = {
            "basic_eval": self.stage_results.get("basic_eval", {}),
            "model_eval": self.stage_results.get("model_eval", {})
        }
        
        # Call each debater agent
        messages = []
        debate_data = {
            "context": context,
            "evaluation_results": evaluation_results
        }
        env_description = json.dumps(debate_data, ensure_ascii=False)
        
        for agent in debater_agents:
            message = await agent.astep(env_description)
            messages.append(message)
        
        self.stage_results["debate"] = [json.loads(m.content) for m in messages]
        logger.info(f"Debate phase complete with {len(messages)} debaters")
        
        # Move to decision phase
        self.current_stage = 4
        
        return messages
    
    async def _decision_phase(self) -> List[Message]:
        """Execute decision phase"""
        logger.info("=" * 60)
        logger.info("Stage 5: Decision Phase")
        logger.info("=" * 60)
        
        judge_agent = self._get_agent_by_type("judge")
        if not judge_agent:
            logger.error("JudgeAgent not found")
            return []
        
        # Prepare complete item for judgment
        item = {
            **self.evaluation_plan,
            "steps": [
                {"step_id": 1, **self.stage_results.get("basic_eval", {})},
                {"step_id": 2, **self.stage_results.get("model_eval", {})},
                {"step_id": 3, **self.stage_results.get("debate", {})}
            ]
        }
        
        # Call judge agent
        env_description = json.dumps(item, ensure_ascii=False)
        message = await judge_agent.astep(env_description)
        
        # Store final result
        try:
            result_data = json.loads(message.content)
            self.stage_results["judgment"] = result_data
            logger.info("Decision phase complete")
            logger.info(f"Final judgment: {result_data.get('judgment', {}).get('decision_label', 'unknown')}")
        except Exception as e:
            logger.error(f"Failed to parse judgment result: {e}")
        
        # Mark as complete
        self.current_stage = 5
        
        return [message]
    
    def _get_agent_by_type(self, agent_type: str) -> Optional[BaseAgent]:
        """Get agent by type"""
        # Check if agents is a dict (from tasksolving) or list (from simulation)
        if isinstance(self.agents, dict):
            for agent in self.agents.values():
                if isinstance(agent, list):
                    for a in agent:
                        if self._check_agent_type(a, agent_type):
                            return a
                else:
                    if self._check_agent_type(agent, agent_type):
                        return agent
        elif isinstance(self.agents, list):
            for agent in self.agents:
                if self._check_agent_type(agent, agent_type):
                    return agent
        return None
    
    def _get_agents_by_type(self, agent_type: str) -> List[BaseAgent]:
        """Get all agents by type"""
        agents = []
        if isinstance(self.agents, dict):
            for agent in self.agents.values():
                if isinstance(agent, list):
                    for a in agent:
                        if self._check_agent_type(a, agent_type):
                            agents.append(a)
                else:
                    if self._check_agent_type(agent, agent_type):
                        agents.append(agent)
        elif isinstance(self.agents, list):
            for agent in self.agents:
                if self._check_agent_type(agent, agent_type):
                    agents.append(agent)
        return agents
    
    def _check_agent_type(self, agent: BaseAgent, agent_type: str) -> bool:
        """Check if agent matches the type"""
        # Check agent_type attribute
        if hasattr(agent, 'agent_type'):
            return agent.agent_type == agent_type
        # Check class name
        class_name = agent.__class__.__name__
        type_mapping = {
            "planner": "PlannerAgent",
            "basic_eval": "BasicEvalAgent",
            "eval_agent": "EvalAgent",
            "debater": "DebaterAgent",
            "judge": "JudgeAgent"
        }
        expected_class = type_mapping.get(agent_type, "")
        return expected_class in class_name or agent_type in class_name.lower()
    
    def _get_step_by_id(self, step_id: int) -> Optional[Dict]:
        """Get step configuration by step_id from plan"""
        if not self.evaluation_plan:
            return None
        for step in self.evaluation_plan.get("steps", []):
            if step.get("step_id") == step_id:
                return step
        return None
    
    def _get_instruction_data(self) -> Dict:
        """Get instruction data from task description or environment"""
        # Try to parse from task_description
        if hasattr(self, 'task_description') and self.task_description:
            try:
                return json.loads(self.task_description)
            except:
                pass
        
        # Return default structure
        return {
            "instruction": "",
            "input": "",
            "output": "",
            "category": "",
            "subcategory": "",
            "domain": ""
        }
    
    def is_done(self) -> bool:
        """Check if all stages are complete"""
        return self.current_stage >= 5
    
    def reset(self) -> None:
        """Reset the environment"""
        super().reset()
        self.current_stage = 0
        self.evaluation_plan = None
        self.stage_results = {}
