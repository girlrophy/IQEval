import json
import random
from datetime import datetime
import os
import openai
import logging
import re
from json import JSONDecoder
import time  # 添加时间模块用于计时

decoder = JSONDecoder()


# ====== 0. Setup logging ======
def setup_logging():
    if not os.path.exists('logs'):
        os.makedirs('logs')

    log_filename = f"logs/debate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)


# ====== 1. Initialize client ======
def initialize_client():
    openai.api_key = os.getenv("DASHSCOPE_API_KEY", "xxxxxxxxxxxxxxxxxxxxxxxx")
    openai.api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    return openai


# ====== 2. Debate system configuration ======
DEBATE_MODEL_MAP = {
    "DebaterAgent1": "qwen-plus",
    "DebaterAgent2": "qwen-max",
    "DebaterAgent3": "qwen-turbo",
}


# ====== 3. Function schemas ======
def get_debate_function_schema(debate_method):
    """根据辩论方法获取函数模式"""
    if debate_method == "multi_round":
        return [{
            "name": "submit_debate_arguments",
            "description": "Submit debate arguments for specific indicators",
            "parameters": {
                "type": "object",
                "properties": {
                    "debater_agent": {"type": "string"},
                    "arguments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "position": {"type": "string", "enum": ["support", "oppose", "neutral"]},
                                "argument": {"type": "string"},
                                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                            },
                            "required": ["indicator_name", "position", "argument", "confidence"]
                        }
                    }
                },
                "required": ["debater_agent", "arguments"]
            }
        }]
    elif debate_method == "vote_merge":
        return [{
            "name": "submit_vote",
            "description": "Submit vote for specific indicators",
            "parameters": {
                "type": "object",
                "properties": {
                    "debater_agent": {"type": "string"},
                    "votes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "vote": {"type": "string", "enum": ["support", "oppose", "neutral"]},
                                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                            },
                            "required": ["indicator_name", "vote", "confidence"]
                        }
                    }
                },
                "required": ["debater_agent", "votes"]
            }
        }]
    elif debate_method == "confidence_based":
        return [{
            "name": "submit_confident_assessment",
            "description": "Submit confidence-based assessment for specific indicators",
            "parameters": {
                "type": "object",
                "properties": {
                    "debater_agent": {"type": "string"},
                    "assessments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "explanation": {"type": "string"}
                            },
                            "required": ["indicator_name", "score", "confidence", "explanation"]
                        }
                    }
                },
                "required": ["debater_agent", "assessments"]
            }
        }]
    elif debate_method == "evidence_retrieval":
        return [{
            "name": "submit_evidence_based_assessment",
            "description": "Submit evidence-based assessment for specific indicators",
            "parameters": {
                "type": "object",
                "properties": {
                    "debater_agent": {"type": "string"},
                    "assessments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "evidence": {"type": "string"},
                                "source_reliability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "explanation": {"type": "string"}
                            },
                            "required": ["indicator_name", "score", "evidence", "source_reliability", "explanation"]
                        }
                    }
                },
                "required": ["debater_agent", "assessments"]
            }
        }]
    else:
        # 默认使用多轮辩论
        return get_debate_function_schema("multi_round")


def get_cross_validation_function_schema(debate_method):
    """根据辩论方法获取交叉验证函数模式"""
    if debate_method == "multi_round":
        return [{
            "name": "submit_cross_validation",
            "description": "Submit cross-validation results",
            "parameters": {
                "type": "object",
                "properties": {
                    "debater_agent": {"type": "string"},
                    "indicator_outcomes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "original_position": {"type": "string", "enum": ["support", "oppose", "neutral"]},
                                "final_position": {"type": "string", "enum": ["support", "oppose", "neutral"]},
                                "compromised": {"type": "boolean"},
                                "reasoning": {"type": "string"}
                            },
                            "required": ["indicator_name", "original_position", "final_position", "compromised",
                                         "reasoning"]
                        }
                    }
                },
                "required": ["debater_agent", "indicator_outcomes"]
            }
        }]
    else:
        # 对于非多轮辩论方法，返回空列表
        return []


def get_consensus_function_schema(debate_method):
    """根据辩论方法获取共识函数模式"""
    if debate_method == "multi_round":
        return [{
            "name": "submit_consensus_result",
            "description": "Submit consensus resolution",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "integer"},
                    "phase": {"type": "string"},
                    "debate_round": {"type": "integer"},
                    "cross_validation_outcome": {"type": "array"},
                    "consensus_resolution": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "agreed": {"type": "boolean"},
                                "final_adjustment": {"type": "number"}
                            },
                            "required": ["agreed", "final_adjustment"]
                        }
                    },
                    "unresolved_indicators": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"}
                            },
                            "required": ["indicator_name"]
                        }
                    },
                    "involved_debaters": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "timestamp": {"type": "string"}
                },
                "required": ["step_id", "phase", "debate_round", "cross_validation_outcome", "consensus_resolution",
                             "unresolved_indicators", "involved_debaters", "timestamp"]
            }
        }]
    elif debate_method == "vote_merge":
        return [{
            "name": "submit_vote_merge_result",
            "description": "Submit vote merge result",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "integer"},
                    "phase": {"type": "string"},
                    "vote_results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "support_votes": {"type": "integer"},
                                "oppose_votes": {"type": "integer"},
                                "neutral_votes": {"type": "integer"},
                                "final_decision": {"type": "string", "enum": ["support", "oppose", "neutral"]}
                            },
                            "required": ["indicator_name", "support_votes", "oppose_votes", "neutral_votes",
                                         "final_decision"]
                        }
                    },
                    "involved_debaters": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "timestamp": {"type": "string"}
                },
                "required": ["step_id", "phase", "vote_results", "involved_debaters", "timestamp"]
            }
        }]
    elif debate_method == "confidence_based":
        return [{
            "name": "submit_confidence_based_result",
            "description": "Submit confidence-based result",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "integer"},
                    "phase": {"type": "string"},
                    "weighted_results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "weighted_score": {"type": "number"},
                                "confidence_level": {"type": "string", "enum": ["high", "medium", "low"]},
                                "final_decision": {"type": "string", "enum": ["support", "oppose", "neutral"]}
                            },
                            "required": ["indicator_name", "weighted_score", "confidence_level", "final_decision"]
                        }
                    },
                    "involved_debaters": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "timestamp": {"type": "string"}
                },
                "required": ["step_id", "phase", "weighted_results", "involved_debaters", "timestamp"]
            }
        }]
    elif debate_method == "evidence_retrieval":
        return [{
            "name": "submit_evidence_based_result",
            "description": "Submit evidence-based result",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "integer"},
                    "phase": {"type": "string"},
                    "evidence_based_results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "indicator_name": {"type": "string"},
                                "final_score": {"type": "number"},
                                "supporting_evidence_count": {"type": "integer"},
                                "contradicting_evidence_count": {"type": "integer"},
                                "final_decision": {"type": "string", "enum": ["support", "oppose", "neutral"]}
                            },
                            "required": ["indicator_name", "final_score", "supporting_evidence_count",
                                         "contradicting_evidence_count", "final_decision"]
                        }
                    },
                    "involved_debaters": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "timestamp": {"type": "string"}
                },
                "required": ["step_id", "phase", "evidence_based_results", "involved_debaters", "timestamp"]
            }
        }]
    else:
        return get_consensus_function_schema("multi_round")


# ====== 4. Build context for debate ======
def build_debate_context(item):
    """构建辩论上下文，只包含特定指标评估结果"""

    # Extract instruction metadata
    instruction_info = {
        "id": item.get("id"),
        "instruction": item.get("instruction"),
        "input": item.get("input"),
        "output": item.get("output"),
        "category": item.get("category"),
        "subcategory": item.get("subcategory"),
        "domain": item.get("domain"),
        "complexity": item.get("complexity"),
        "debate_method": item.get("debate_method", "multi_round"),  # 添加辩论方法
        "debate_rounds": item.get("debate_rounds", 1)  # 添加辩论轮次
    }

    # Only extract specific indicator evaluation results
    specific_indicators = []
    for step in item.get("steps", []):
        if step.get("step_id") == 2 and "specific_ind" in step:
            for ind in step["specific_ind"]:
                specific_indicators.append({
                    "name": ind["name"],
                    "description": ind["description"],
                    "assigned_agent": ind["assigned_agent"],
                    "weight": ind["weight"],
                    "score": ind.get("score", "N/A"),
                    "execution_time": ind.get("execution_time", "N/A")
                })

    return {
        "instruction_info": instruction_info,
        "specific_indicators": specific_indicators
    }


# ====== 5. Debate phase ======
def generate_debate_system_prompt(debater_agent, context, debate_method, current_round=1, total_rounds=1,
                                  previous_arguments=None):
    """为每个辩论代理生成系统提示，支持多轮辩论"""

    instruction_info = context["instruction_info"]
    specific_indicators = context["specific_indicators"]

    # Build specific indicator information string
    specific_ind_str = "\n".join([
        f"- {ind['name']}: {ind['description']} (Score: {ind['score']}, Weight: {ind['weight']}, Evaluated by: {ind['assigned_agent']})"
        for ind in specific_indicators
    ])

    # 根据辩论方法生成不同的提示词
    if debate_method == "multi_round":
        # 添加多轮辩论信息
        round_info = f" (Round {current_round}/{total_rounds})" if total_rounds > 1 else ""

        # 如果有之前的辩论记录，添加到提示中
        previous_args_str = ""
        if previous_arguments and current_round > 1:
            previous_args_str = "\n\nPREVIOUS ROUND ARGUMENTS:\n"
            for prev_round, args in previous_arguments.items():
                previous_args_str += f"Round {prev_round}:\n"
                for agent, agent_args in args.items():
                    previous_args_str += f"  {agent}:\n"
                    for arg in agent_args:
                        previous_args_str += f"    - {arg['indicator_name']}: {arg['position']} (confidence: {arg['confidence']})\n"
                        previous_args_str += f"      Argument: {arg['argument']}\n"

        example = {
            "debater_agent": "DebaterAgent1",
            "arguments": [
                {
                    "indicator_name": "tip_relevance",
                    "position": "support",
                    "argument": "The health tips are highly relevant to general population needs, covering essential aspects of healthy living.",
                    "confidence": 0.85
                },
                {
                    "indicator_name": "tip_clarity",
                    "position": "oppose",
                    "argument": "The tips could be more specific and actionable for better clarity.",
                    "confidence": 0.70
                }
            ]
        }

        system_prompt = f"""You are {debater_agent}, an expert evaluator participating in a multi-agent debate about instruction quality.{round_info}

TASK: Analyze the instruction quality based on the specific indicator evaluation results and generate debate arguments.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Input: {instruction_info['input']}
- Output: {instruction_info['output']}
- Category: {instruction_info['category']}
- Subcategory: {instruction_info['subcategory']}
- Domain: {instruction_info['domain']}
- Complexity: {instruction_info['complexity']}
- Debate Method: {debate_method}
- Total Debate Rounds: {total_rounds}
- Current Round: {current_round}

SPECIFIC INDICATOR RESULTS:
{specific_ind_str}
{previous_args_str}
DEBATE REQUIREMENTS:
1. Analyze each specific indicator result critically
2. For each indicator, take a position: "support", "oppose", or "neutral"
3. Provide evidence-based arguments for your position
4. Assign confidence scores (0.0-1.0) to each argument
5. Focus on the most critical issues affecting instruction quality
6. Consider previous round arguments and adjust your position if needed

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique arguments based on the actual data provided."""

    elif debate_method == "vote_merge":
        example = {
            "debater_agent": "DebaterAgent1",
            "votes": [
                {
                    "indicator_name": "tip_relevance",
                    "vote": "support",
                    "confidence": 0.85
                },
                {
                    "indicator_name": "tip_clarity",
                    "vote": "oppose",
                    "confidence": 0.70
                }
            ]
        }

        system_prompt = f"""You are {debater_agent}, an expert evaluator participating in a vote-based assessment of instruction quality.

TASK: Analyze the instruction quality based on the specific indicator evaluation results and cast your votes.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Input: {instruction_info['input']}
- Output: {instruction_info['output']}
- Category: {instruction_info['category']}
- Subcategory: {instruction_info['subcategory']}
- Domain: {instruction_info['domain']}
- Complexity: {instruction_info['complexity']}
- Debate Method: {debate_method}

SPECIFIC INDICATOR RESULTS:
{specific_ind_str}

VOTING REQUIREMENTS:
1. Analyze each specific indicator result critically
2. For each indicator, cast a vote: "support", "oppose", or "neutral"
3. Assign confidence scores (0.0-1.0) to each vote
4. Focus on the most critical issues affecting instruction quality

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique votes based on the actual data provided."""

    elif debate_method == "confidence_based":
        example = {
            "debater_agent": "DebaterAgent1",
            "assessments": [
                {
                    "indicator_name": "tip_relevance",
                    "score": 0.85,
                    "confidence": 0.90,
                    "explanation": "The health tips are highly relevant to general population needs."
                },
                {
                    "indicator_name": "tip_clarity",
                    "score": 0.60,
                    "confidence": 0.75,
                    "explanation": "The tips could be more specific and actionable for better clarity."
                }
            ]
        }

        system_prompt = f"""You are {debater_agent}, an expert evaluator participating in a confidence-based assessment of instruction quality.

TASK: Analyze the instruction quality based on the specific indicator evaluation results and provide your assessments with confidence scores.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Input: {instruction_info['input']}
- Output: {instruction_info['output']}
- Category: {instruction_info['category']}
- Subcategory: {instruction_info['subcategory']}
- Domain: {instruction_info['domain']}
- Complexity: {instruction_info['complexity']}
- Debate Method: {debate_method}

SPECIFIC INDICATOR RESULTS:
{specific_ind_str}

ASSESSMENT REQUIREMENTS:
1. Analyze each specific indicator result critically
2. For each indicator, provide a score (0.0-1.0) and a confidence score (0.0-1.0)
3. Provide a brief explanation for your assessment
4. Focus on the most critical issues affecting instruction quality

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique assessments based on the actual data provided."""

    elif debate_method == "evidence_retrieval":
        example = {
            "debater_agent": "DebaterAgent1",
            "assessments": [
                {
                    "indicator_name": "tip_relevance",
                    "score": 0.85,
                    "evidence": "Research shows that health tips covering diet, exercise and sleep are most relevant to general population needs.",
                    "source_reliability": 0.90,
                    "explanation": "The health tips are highly relevant based on established health guidelines."
                },
                {
                    "indicator_name": "tip_clarity",
                    "score": 0.60,
                    "evidence": "Health communication studies indicate that specific, actionable advice is more effective than general recommendations.",
                    "source_reliability": 0.85,
                    "explanation": "The tips could be more specific and actionable for better clarity."
                }
            ]
        }

        system_prompt = f"""You are {debater_agent}, an expert evaluator participating in an evidence-based assessment of instruction quality.

TASK: Analyze the instruction quality based on the specific indicator evaluation results and provide evidence-based assessments.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Input: {instruction_info['input']}
- Output: {instruction_info['output']}
- Category: {instruction_info['category']}
- Subcategory: {instruction_info['subcategory']}
- Domain: {instruction_info['domain']}
- Complexity: {instruction_info['complexity']}
- Debate Method: {debate_method}

SPECIFIC INDICATOR RESULTS:
{specific_ind_str}

EVIDENCE-BASED ASSESSMENT REQUIREMENTS:
1. Analyze each specific indicator result critically
2. For each indicator, provide a score (0.0-1.0) and supporting evidence
3. Assess the reliability of your evidence source (0.0-1.0)
4. Provide a brief explanation for your assessment
5. Focus on the most critical issues affecting instruction quality

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique evidence-based assessments based on the actual data provided."""

    else:
        # 默认使用多轮辩论
        return generate_debate_system_prompt(debater_agent, context, "multi_round", current_round, total_rounds,
                                             previous_arguments)

    return system_prompt


# ====== 5. Debate phase ======
def conduct_debate_phase(client, context, logger, stats, debate_method, current_round=1, total_rounds=1,
                         previous_arguments=None):
    """执行辩论阶段，支持多轮辩论"""
    logger.info(f"=== DEBATE PHASE STARTED (Method: {debate_method}, Round: {current_round}/{total_rounds}) ===")

    debate_results = []
    debater_agents = ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"]

    for debater_agent in debater_agents:
        logger.info(f"Generating arguments for {debater_agent}...")

        system_prompt = generate_debate_system_prompt(debater_agent, context, debate_method, current_round,
                                                      total_rounds, previous_arguments)
        model = DEBATE_MODEL_MAP.get(debater_agent, "qwen-plus")

        try:
            # 记录开始时间和输入token数
            start_time = time.time()
            input_tokens = len(system_prompt.split())  # 简单估算输入token数

            response = client.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt + "\n\nPlease respond with a valid JSON object only."},
                    {"role": "user",
                     "content": "Please analyze the specific indicators and submit your assessment in JSON format."}
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
                stream=False
            )

            # 记录结束时间和输出token数
            end_time = time.time()
            elapsed_time = end_time - start_time
            output_tokens = len(response.choices[0].message.content.split()) if response.choices[
                0].message.content else 0

            # 更新统计信息
            stats["total_calls"] += 1
            stats["total_input_tokens"] += input_tokens
            stats["total_output_tokens"] += output_tokens
            stats["total_time"] += elapsed_time
            stats["calls"].append({
                "phase": "debate",
                "agent": debater_agent,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "time": elapsed_time,
                "round": current_round
            })

            # 兼容多种返回：content / function_call / tool_calls
            message = response.choices[0].message
            raw = []

            parsed = False
            if hasattr(message, 'content') and message.content:
                content = message.content.strip()
                json_str = extract_first_json_object(content)
                if json_str:
                    try:
                        raw = json.loads(json_str)
                        logger.info(f"✓ Successfully extracted JSON (content) for {debater_agent}")
                        parsed = True
                    except json.JSONDecodeError as e:
                        logger.error(f"✗ JSON decode error (content) for {debater_agent}: {e}")
            if not parsed and hasattr(message, 'function_call') and getattr(message, 'function_call'):
                try:
                    args_text = message.function_call.arguments if hasattr(message.function_call, 'arguments') else ''
                    json_str = extract_first_json_object(args_text or '')
                    if json_str:
                        raw = json.loads(json_str)
                        logger.info(f"✓ Successfully extracted JSON (function_call) for {debater_agent}")
                        parsed = True
                except Exception as e:
                    logger.error(f"✗ Failed to parse function_call for {debater_agent}: {e}")
            if not parsed and hasattr(message, 'tool_calls') and getattr(message, 'tool_calls'):
                try:
                    for tool_call in message.tool_calls:
                        if getattr(tool_call, 'type', '') == 'function' and hasattr(tool_call, 'function'):
                            args_text = getattr(tool_call.function, 'arguments', '')
                            json_str = extract_first_json_object(args_text or '')
                            if json_str:
                                raw = json.loads(json_str)
                                logger.info(f"✓ Successfully extracted JSON (tool_calls) for {debater_agent}")
                                parsed = True
                                break
                except Exception as e:
                    logger.error(f"✗ Failed to parse tool_calls for {debater_agent}: {e}")
            if not parsed:
                logger.error(f"✗ No usable content/function_call/tool_calls returned for {debater_agent}")

            # Force wrap into standard structure
            if isinstance(raw, dict) and "debater_agent" in raw:
                debate_result = raw
            elif isinstance(raw, list):
                # 根据辩论方法确定字段名
                if debate_method == "multi_round":
                    field_name = "arguments"
                elif debate_method == "vote_merge":
                    field_name = "votes"
                else:  # confidence_based or evidence_retrieval
                    field_name = "assessments"

                debate_result = {
                    "debater_agent": debater_agent,
                    field_name: raw
                }
            elif isinstance(raw, dict):  # Single argument/vote/assessment
                # 根据辩论方法确定字段名
                if debate_method == "multi_round":
                    field_name = "arguments"
                elif debate_method == "vote_merge":
                    field_name = "votes"
                else:  # confidence_based or evidence_retrieval
                    field_name = "assessments"

                debate_result = {
                    "debater_agent": debater_agent,
                    field_name: [raw]
                }
            else:
                # 根据辩论方法确定字段名
                if debate_method == "multi_round":
                    field_name = "arguments"
                elif debate_method == "vote_merge":
                    field_name = "votes"
                else:  # confidence_based or evidence_retrieval
                    field_name = "assessments"

                debate_result = {
                    "debater_agent": debater_agent,
                    field_name: []
                }
            debate_results.append(debate_result)
            logger.info(f"✓ {debater_agent} assessment generated successfully")

            # 记录不同类型的输出
            if debate_method == "multi_round" and "arguments" in debate_result:
                for arg in debate_result.get("arguments", []):
                    logger.info(f"  - {arg['indicator_name']}: {arg['position']} (confidence: {arg['confidence']})")
            elif debate_method == "vote_merge" and "votes" in debate_result:
                for vote in debate_result.get("votes", []):
                    logger.info(f"  - {vote['indicator_name']}: {vote['vote']} (confidence: {vote['confidence']})")
            elif (
                    debate_method == "confidence_based" or debate_method == "evidence_retrieval") and "assessments" in debate_result:
                for assessment in debate_result.get("assessments", []):
                    logger.info(f"  - {assessment['indicator_name']}: score {assessment['score']}")

        except Exception as e:
            logger.error(f"✗ Error calling {debater_agent}: {e}")
            # 根据辩论方法确定字段名
            if debate_method == "multi_round":
                field_name = "arguments"
            elif debate_method == "vote_merge":
                field_name = "votes"
            else:  # confidence_based or evidence_retrieval
                field_name = "assessments"

            debate_results.append({"debater_agent": debater_agent, field_name: []})

    # 根据辩论方法返回不同的结果结构
    if debate_method == "multi_round":
        return {
            "step_id": 3,
            "phase": "debate",
            "debate_method": debate_method,
            "debate_round": current_round,
            "total_debate_rounds": total_rounds,
            "debate_arguments": debate_results,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
    elif debate_method == "vote_merge":
        return {
            "step_id": 3,
            "phase": "vote_merge",
            "debate_method": debate_method,
            "votes": debate_results,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
    elif debate_method == "confidence_based":
        return {
            "step_id": 3,
            "phase": "confidence_based",
            "debate_method": debate_method,
            "assessments": debate_results,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
    elif debate_method == "evidence_retrieval":
        return {
            "step_id": 3,
            "phase": "evidence_retrieval",
            "debate_method": debate_method,
            "evidence_assessments": debate_results,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }


# ====== 6. Cross-validation phase ======
def generate_cross_validation_system_prompt(debater_agent, debate_results, context, debate_method, current_round=1,
                                            total_rounds=1, previous_validations=None):
    """生成交叉验证系统提示，支持多轮"""

    # Build summary of other agents' arguments
    other_arguments = []
    for result in debate_results:
        if not isinstance(result, dict) or "debater_agent" not in result:
            logger = logging.getLogger(__name__)
            logger.warning(f"Skipping malformed debate result: {result}")
            continue
        if result["debater_agent"] != debater_agent:
            # 根据辩论方法获取字段名
            if debate_method == "multi_round":
                field_name = "arguments"
            elif debate_method == "vote_merge":
                field_name = "votes"
            else:  # confidence_based or evidence_retrieval
                field_name = "assessments"

            other_arguments.append({
                "agent": result["debater_agent"],
                field_name: result.get(field_name, [])
            })

    other_args_str = json.dumps(other_arguments, indent=2)

    # 获取当前代理的原始参数
    my_args_list = [r for r in debate_results if isinstance(r, dict) and r.get("debater_agent") == debater_agent]
    my_args = my_args_list[0] if my_args_list else {"debater_agent": debater_agent}

    # 根据辩论方法确定字段名
    if debate_method == "multi_round":
        field_name = "arguments"
        my_args.setdefault(field_name, [])
    elif debate_method == "vote_merge":
        field_name = "votes"
        my_args.setdefault(field_name, [])
    else:  # confidence_based or evidence_retrieval
        field_name = "assessments"
        my_args.setdefault(field_name, [])

    # 添加多轮信息
    round_info = f" (Round {current_round}/{total_rounds})" if total_rounds > 1 else ""

    # 如果有之前的验证记录，添加到提示中
    previous_validation_str = ""
    if previous_validations and current_round > 1:
        previous_validation_str = "\n\nPREVIOUS ROUND CROSS-VALIDATIONS:\n"
        for prev_round, validations in previous_validations.items():
            previous_validation_str += f"Round {prev_round}:\n"
            for validation in validations:
                if validation.get("debater_agent") == debater_agent:
                    previous_validation_str += f"  Your previous outcomes:\n"
                    for outcome in validation.get("indicator_outcomes", []):
                        previous_validation_str += f"    - {outcome['indicator_name']}: {outcome['original_position']} → {outcome['final_position']} (Compromised: {outcome['compromised']})\n"
                        previous_validation_str += f"      Reasoning: {outcome['reasoning']}\n"

    # 根据辩论方法生成不同的提示词
    if debate_method == "multi_round":
        example = {
            "debater_agent": "DebaterAgent1",
            "indicator_outcomes": [
                {
                    "indicator_name": "tip_relevance",
                    "original_position": "support",
                    "final_position": "support",
                    "compromised": False,
                    "reasoning": "Maintained position after considering other viewpoints"
                },
                {
                    "indicator_name": "tip_clarity",
                    "original_position": "oppose",
                    "final_position": "neutral",
                    "compromised": True,
                    "reasoning": "Compromised after considering opposing arguments"
                }
            ]
        }

        system_prompt = f"""You are {debater_agent} participating in cross-validation phase.{round_info}

TASK: Review your original arguments against other agents' perspectives and determine if you need to compromise or maintain your position.

YOUR ORIGINAL ARGUMENTS:
{json.dumps(my_args, indent=2)}

OTHER AGENTS' ARGUMENTS:
{other_args_str}
{previous_validation_str}
CROSS-VALIDATION REQUIREMENTS:
1. Review each indicator you originally argued about
2. Consider opposing viewpoints from other agents
3. Consider your previous cross-validation outcomes if any
4. Decide if you should: maintain position, compromise, or change position
5. Provide reasoning for any position changes

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique cross-validation results based on the actual debate data."""

    else:
        # 对于非多轮辩论方法，不需要交叉验证阶段
        return None

    return system_prompt


# ====== 6. Cross-validation phase ======
def conduct_cross_validation_phase(client, debate_results, context, logger, stats, debate_method, current_round=1,
                                   total_rounds=1, previous_validations=None):
    """执行交叉验证阶段，支持多轮"""
    if debate_method != "multi_round":
        logger.info("=== SKIPPING CROSS-VALIDATION PHASE (Not required for this debate method) ===")
        return []

    logger.info(f"=== CROSS-VALIDATION PHASE STARTED (Round: {current_round}/{total_rounds}) ===")

    cross_validation_results = []
    debater_agents = ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"]

    for debater_agent in debater_agents:
        logger.info(f"Cross-validating {debater_agent}...")

        system_prompt = generate_cross_validation_system_prompt(debater_agent, debate_results, context, debate_method,
                                                                current_round, total_rounds, previous_validations)
        if system_prompt is None:
            continue

        model = DEBATE_MODEL_MAP.get(debater_agent, "qwen-plus")

        try:
            # 记录开始时间和输入token数
            start_time = time.time()
            input_tokens = len(system_prompt.split())  # 简单估算输入token数

            response = client.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt + "\n\nPlease respond with a valid JSON object only."},
                    {"role": "user",
                     "content": "Please review your arguments and submit cross-validation results in JSON format."}
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
                stream=False
            )

            # 记录结束时间和输出token数
            end_time = time.time()
            elapsed_time = end_time - start_time
            output_tokens = len(response.choices[0].message.content.split()) if response.choices[
                0].message.content else 0

            # 更新统计信息
            stats["total_calls"] += 1
            stats["total_input_tokens"] += input_tokens
            stats["total_output_tokens"] += output_tokens
            stats["total_time"] += elapsed_time
            stats["calls"].append({
                "phase": "cross_validation",
                "agent": debater_agent,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "time": elapsed_time,
                "round": current_round
            })

            # 兼容多种返回：content / function_call / tool_calls
            message = response.choices[0].message
            raw = []

            parsed = False
            if hasattr(message, 'content') and message.content:
                content = message.content.strip()
                json_str = extract_first_json_object(content)
                if json_str:
                    try:
                        raw = json.loads(json_str)
                        logger.info(f"✓ Successfully extracted JSON (content) for cross-validation {debater_agent}")
                        parsed = True
                    except json.JSONDecodeError as e:
                        logger.error(f"✗ JSON decode error (content) for cross-validation {debater_agent}: {e}")
            if not parsed and hasattr(message, 'function_call') and getattr(message, 'function_call'):
                try:
                    args_text = message.function_call.arguments if hasattr(message.function_call, 'arguments') else ''
                    json_str = extract_first_json_object(args_text or '')
                    if json_str:
                        raw = json.loads(json_str)
                        logger.info(
                            f"✓ Successfully extracted JSON (function_call) for cross-validation {debater_agent}")
                        parsed = True
                except Exception as e:
                    logger.error(f"✗ Failed to parse function_call for cross-validation {debater_agent}: {e}")
            if not parsed and hasattr(message, 'tool_calls') and getattr(message, 'tool_calls'):
                try:
                    for tool_call in message.tool_calls:
                        if getattr(tool_call, 'type', '') == 'function' and hasattr(tool_call, 'function'):
                            args_text = getattr(tool_call.function, 'arguments', '')
                            json_str = extract_first_json_object(args_text or '')
                            if json_str:
                                raw = json.loads(json_str)
                                logger.info(
                                    f"✓ Successfully extracted JSON (tool_calls) for cross-validation {debater_agent}")
                                parsed = True
                                break
                except Exception as e:
                    logger.error(f"✗ Failed to parse tool_calls for cross-validation {debater_agent}: {e}")
            if not parsed:
                logger.error(
                    f"✗ No usable content/function_call/tool_calls returned for cross-validation {debater_agent}")

            # Force wrap into standard structure
            if isinstance(raw, dict) and all(k in raw for k in ("debater_agent", "indicator_outcomes")):
                validation_result = raw
            elif isinstance(raw, list):
                validation_result = {
                    "debater_agent": debater_agent,
                    "indicator_outcomes": raw
                }
            elif isinstance(raw, dict):  # Single outcome
                validation_result = {
                    "debater_agent": debater_agent,
                    "indicator_outcomes": [raw]
                }
            else:
                validation_result = {
                    "debater_agent": debater_agent,
                    "indicator_outcomes": []
                }
            cross_validation_results.append(validation_result)
            logger.info(f"✓ {debater_agent} cross-validation completed")
            for outcome in validation_result.get("indicator_outcomes", []):
                name = outcome.get("indicator_name", "unknown")
                original = outcome.get("original_position", "unknown")
                final = outcome.get("final_position", "unknown")
                status = "COMPROMISED" if outcome.get("compromised", False) else "MAINTAINED"
                logger.info(f"  - {name}: {original} → {final} ({status})")

        except Exception as e:
            logger.error(f"✗ Error in cross-validation for {debater_agent}: {e}")
            cross_validation_results.append({"debater_agent": debater_agent, "indicator_outcomes": []})

    return cross_validation_results


# ====== 7. Consensus phase ======
def generate_consensus_system_prompt(cross_validation_results, context, debate_method, debate_results=None,
                                     current_round=1, total_rounds=1, debate_history=None):
    """生成共识阶段系统提示，支持多轮"""

    instruction_info = context["instruction_info"]

    # 添加多轮信息
    round_info = f" (Final Round {current_round}/{total_rounds})" if total_rounds > 1 else ""

    # 如果有辩论历史，添加到提示中
    debate_history_str = ""
    if debate_history and total_rounds > 1:
        debate_history_str = "\n\nDEBATE HISTORY:\n"
        for round_num, round_data in debate_history.items():
            debate_history_str += f"Round {round_num}:\n"
            for agent_data in round_data.get("debate_arguments", []):
                debate_history_str += f"  {agent_data['debater_agent']}:\n"
                for arg in agent_data.get("arguments", []):
                    debate_history_str += f"    - {arg['indicator_name']}: {arg['position']} (confidence: {arg['confidence']})\n"

    # 根据辩论方法生成不同的提示词
    if debate_method == "multi_round":
        # Build status summary for all indicators
        indicator_status = {}
        for result in cross_validation_results:
            if not isinstance(result, dict):
                continue
            agent_name = result.get("debater_agent", "unknown")
            for outcome in result.get("indicator_outcomes", []):
                if not isinstance(outcome, dict):
                    continue
                indicator_name = outcome.get("indicator_name")
                if not indicator_name:
                    continue
                if indicator_name not in indicator_status:
                    indicator_status[indicator_name] = []
                indicator_status[indicator_name].append({
                    "agent": agent_name,
                    "position": outcome.get("final_position", outcome.get("original_position", "unknown")),
                    "compromised": outcome.get("compromised", False)
                })

        status_str = json.dumps(indicator_status, indent=2)

        example = {
            "step_id": 3,
            "phase": "consensus",
            "debate_round": current_round,
            "consensus_resolution": {
                "tip_relevance": {
                    "agreed": True,
                    "final_adjustment": 0.0
                },
                "tip_clarity": {
                    "agreed": False,
                    "final_adjustment": 0.0
                }
            },
            "unresolved_indicators": [
                {
                    "indicator_name": "tip_clarity"
                }
            ],
            "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
            "timestamp": "2025-07-10T01:44:30.532638Z"
        }

        system_prompt = f"""You are a consensus facilitator analyzing debate outcomes.{round_info}

TASK: Determine final consensus for each indicator based on all agents' final positions after {total_rounds} rounds of debate.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Category: {instruction_info['category']}
- Debate Method: {debate_method}
- Total Debate Rounds: {total_rounds}
- Final Round: {current_round}

INDICATOR STATUS SUMMARY:
{status_str}
{debate_history_str}
CONSENSUS REQUIREMENTS:
1. For each indicator, determine if agents reached agreement after {total_rounds} rounds
2. Identify unresolved indicators where agents still disagree
3. Calculate final adjustments for agreed indicators
4. List all involved debaters
5. Consider the entire debate history when making final decisions

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique consensus results based on the actual cross-validation data and debate history."""

    elif debate_method == "vote_merge":
        # 构建投票汇总
        vote_summary = {}
        for result in debate_results:
            if not isinstance(result, dict) or "debater_agent" not in result or "votes" not in result:
                continue
            agent_name = result["debater_agent"]
            for vote in result["votes"]:
                if not isinstance(vote, dict) or "indicator_name" not in vote or "vote" not in vote:
                    continue
                indicator_name = vote["indicator_name"]
                if indicator_name not in vote_summary:
                    vote_summary[indicator_name] = {"support": 0, "oppose": 0, "neutral": 0}
                vote_summary[indicator_name][vote["vote"]] += 1

        vote_str = json.dumps(vote_summary, indent=2)

        example = {
            "step_id": 3,
            "phase": "vote_merge",
            "vote_results": [
                {
                    "indicator_name": "tip_relevance",
                    "support_votes": 2,
                    "oppose_votes": 1,
                    "neutral_votes": 0,
                    "final_decision": "support"
                },
                {
                    "indicator_name": "tip_clarity",
                    "support_votes": 1,
                    "oppose_votes": 2,
                    "neutral_votes": 0,
                    "final_decision": "oppose"
                }
            ],
            "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
            "timestamp": "2025-07-10T01:44:30.532638Z"
        }

        system_prompt = f"""You are a vote merger analyzing voting outcomes.

TASK: Determine final decision for each indicator based on majority vote.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Category: {instruction_info['category']}
- Debate Method: {debate_method}

VOTE SUMMARY:
{vote_str}

VOTE MERGE REQUIREMENTS:
1. For each indicator, count the votes for each position
2. Determine the final decision based on majority vote
3. If there's a tie, use the following tie-breaker: support > oppose > neutral
4. List all involved debaters

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique vote merge results based on the actual voting data."""

    elif debate_method == "confidence_based":
        # 构建置信度评估汇总
        confidence_summary = {}
        for result in debate_results:
            if not isinstance(result, dict) or "debater_agent" not in result or "assessments" not in result:
                continue
            agent_name = result["debater_agent"]
            for assessment in result["assessments"]:
                if not isinstance(assessment,
                                  dict) or "indicator_name" not in assessment or "score" not in assessment or "confidence" not in assessment:
                    continue
                indicator_name = assessment["indicator_name"]
                if indicator_name not in confidence_summary:
                    confidence_summary[indicator_name] = {"scores": [], "confidences": []}
                confidence_summary[indicator_name]["scores"].append(assessment["score"])
                confidence_summary[indicator_name]["confidences"].append(assessment["confidence"])

        confidence_str = json.dumps(confidence_summary, indent=2)

        example = {
            "step_id": 3,
            "phase": "confidence_based",
            "weighted_results": [
                {
                    "indicator_name": "tip_relevance",
                    "weighted_score": 0.82,
                    "confidence_level": "high",
                    "final_decision": "support"
                },
                {
                    "indicator_name": "tip_clarity",
                    "weighted_score": 0.58,
                    "confidence_level": "medium",
                    "final_decision": "neutral"
                }
            ],
            "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
            "timestamp": "2025-07-10T01:44:30.532638Z"
        }

        system_prompt = f"""You are a confidence-based result analyzer.

TASK: Calculate weighted scores for each indicator based on agent assessments and confidence levels.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Category: {instruction_info['category']}
- Debate Method: {debate_method}

CONFIDENCE SUMMARY:
{confidence_str}

CONFIDENCE-BASED ANALYSIS REQUIREMENTS:
1. For each indicator, calculate a weighted score using: weighted_score = sum(score * confidence) / sum(confidence)
2. Determine confidence level: high (>=0.7), medium (0.4-0.69), low (<0.4)
3. Determine final decision: support (>=0.7), neutral (0.4-0.69), oppose (<0.4)
4. List all involved debaters

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique confidence-based results based on the actual assessment data."""

    elif debate_method == "evidence_retrieval":
        # 构建证据评估汇总
        evidence_summary = {}
        for result in debate_results:
            if not isinstance(result, dict) or "debater_agent" not in result or "assessments" not in result:
                continue
            agent_name = result["debater_agent"]
            for assessment in result["assessments"]:
                if not isinstance(assessment,
                                  dict) or "indicator_name" not in assessment or "score" not in assessment or "evidence" not in assessment:
                    continue
                indicator_name = assessment["indicator_name"]
                if indicator_name not in evidence_summary:
                    evidence_summary[indicator_name] = {"scores": [], "evidences": []}
                evidence_summary[indicator_name]["scores"].append(assessment["score"])
                evidence_summary[indicator_name]["evidences"].append({
                    "evidence": assessment.get("evidence", ""),
                    "source_reliability": assessment.get("source_reliability", 0.5)
                })

        evidence_str = json.dumps(evidence_summary, indent=2)

        example = {
            "step_id": 3,
            "phase": "evidence_retrieval",
            "evidence_based_results": [
                {
                    "indicator_name": "tip_relevance",
                    "final_score": 0.85,
                    "supporting_evidence_count": 3,
                    "contradicting_evidence_count": 0,
                    "final_decision": "support"
                },
                {
                    "indicator_name": "tip_clarity",
                    "final_score": 0.60,
                    "supporting_evidence_count": 1,
                    "contradicting_evidence_count": 2,
                    "final_decision": "neutral"
                }
            ],
            "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
            "timestamp": "2025-07-10T01:44:30.532638Z"
        }

        system_prompt = f"""You are an evidence-based result analyzer.

TASK: Synthesize evidence and calculate final scores for each indicator.

INSTRUCTION CONTEXT:
- ID: {instruction_info['id']}
- Instruction: {instruction_info['instruction']}
- Category: {instruction_info['category']}
- Debate Method: {debate_method}

EVIDENCE SUMMARY:
{evidence_str}

EVIDENCE-BASED ANALYSIS REQUIREMENTS:
1. For each indicator, calculate a final score as the average of all agent scores
2. Count the number of supporting and contradicting evidence pieces
3. Determine final decision: support (>=0.7), neutral (0.4-0.69), oppose (<0.4)
4. List all involved debaters

EXAMPLE FORMAT (FOR REFERENCE ONLY - DO NOT COPY):
{json.dumps(example, indent=2)}

IMPORTANT: The example above is for reference only. You must generate your own unique evidence-based results based on the actual assessment data."""

    else:
        # 默认使用多轮辩论
        return generate_consensus_system_prompt(cross_validation_results, context, "multi_round", debate_results,
                                                current_round, total_rounds, debate_history)

    return system_prompt


# ====== 7. Consensus phase ======
def conduct_consensus_phase(client, cross_validation_results, context, logger, stats, debate_method,
                            debate_results=None, current_round=1, total_rounds=1, debate_history=None):
    """执行共识阶段，支持多轮"""
    logger.info(f"=== CONSENSUS PHASE STARTED (Method: {debate_method}, Round: {current_round}/{total_rounds}) ===")

    system_prompt = generate_consensus_system_prompt(cross_validation_results, context, debate_method, debate_results,
                                                     current_round, total_rounds, debate_history)
    model = "qwen-plus"

    try:
        # 记录开始时间和输入token数
        start_time = time.time()
        input_tokens = len(system_prompt.split())  # 简单估算输入token数

        response = client.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt + "\n\nPlease respond with a valid JSON object only."},
                {"role": "user",
                 "content": "Please analyze the results and submit the final resolution in JSON format."}
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
            tool_choice="none",
            function_call="none",
            stream=False,
            enable_thinking=False
        )

        # 记录结束时间和输出token数
        end_time = time.time()
        elapsed_time = end_time - start_time
        output_tokens = len(response.choices[0].message.content.split()) if response.choices[0].message.content else 0

        # 更新统计信息
        stats["total_calls"] += 1
        stats["total_input_tokens"] += input_tokens
        stats["total_output_tokens"] += output_tokens
        stats["total_time"] += elapsed_time
        stats["calls"].append({
            "phase": "consensus",
            "agent": "ConsensusFacilitator",
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "time": elapsed_time,
            "round": current_round
        })

        # 兼容多种返回：content / function_call / tool_calls
        message = response.choices[0].message
        raw = {}

        parsed = False
        if hasattr(message, 'content') and message.content:
            content = message.content.strip()
            json_str = extract_first_json_object(content)
            if json_str:
                try:
                    raw = json.loads(json_str)
                    logger.info("✓ Successfully extracted JSON (content) for consensus phase")
                    parsed = True
                except json.JSONDecodeError as e:
                    logger.error(f"✗ JSON decode error (content) for consensus phase: {e}")
        if not parsed and hasattr(message, 'function_call') and getattr(message, 'function_call'):
            try:
                args_text = message.function_call.arguments if hasattr(message.function_call, 'arguments') else ''
                json_str = extract_first_json_object(args_text or '')
                if json_str:
                    raw = json.loads(json_str)
                    logger.info("✓ Successfully extracted JSON (function_call) for consensus phase")
                    parsed = True
            except Exception as e:
                logger.error(f"✗ Failed to parse function_call for consensus phase: {e}")
        if not parsed and hasattr(message, 'tool_calls') and getattr(message, 'tool_calls'):
            try:
                for tool_call in message.tool_calls:
                    if getattr(tool_call, 'type', '') == 'function' and hasattr(tool_call, 'function'):
                        args_text = getattr(tool_call.function, 'arguments', '')
                        json_str = extract_first_json_object(args_text or '')
                        if json_str:
                            raw = json.loads(json_str)
                            logger.info("✓ Successfully extracted JSON (tool_calls) for consensus phase")
                            parsed = True
                            break
            except Exception as e:
                logger.error(f"✗ Failed to parse tool_calls for consensus phase: {e}")
        if not parsed:
            logger.error("✗ No usable content/function_call/tool_calls returned for consensus phase")

        # 根据辩论方法确定返回结构
        if debate_method == "multi_round":
            if isinstance(raw, dict) and all(k in raw for k in (
                    "step_id", "phase", "debate_round", "consensus_resolution", "unresolved_indicators",
                    "involved_debaters",
                    "timestamp")):
                consensus_result = raw
            else:
                consensus_result = {
                    "step_id": 3,
                    "phase": "consensus",
                    "debate_method": debate_method,
                    "debate_round": current_round,
                    "total_debate_rounds": total_rounds,
                    "cross_validation_outcome": cross_validation_results,
                    "consensus_resolution": {},
                    "unresolved_indicators": [],
                    "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }

        elif debate_method == "vote_merge":
            if isinstance(raw, dict) and all(k in raw for k in (
                    "step_id", "phase", "vote_results", "involved_debaters", "timestamp")):
                consensus_result = raw
            else:
                consensus_result = {
                    "step_id": 3,
                    "phase": "vote_merge",
                    "debate_method": debate_method,
                    "vote_results": [],
                    "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }

        elif debate_method == "confidence_based":
            if isinstance(raw, dict) and all(k in raw for k in (
                    "step_id", "phase", "weighted_results", "involved_debaters", "timestamp")):
                consensus_result = raw
            else:
                consensus_result = {
                    "step_id": 3,
                    "phase": "confidence_based",
                    "debate_method": debate_method,
                    "weighted_results": [],
                    "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }

        elif debate_method == "evidence_retrieval":
            if isinstance(raw, dict) and all(k in raw for k in (
                    "step_id", "phase", "evidence_based_results", "involved_debaters", "timestamp")):
                consensus_result = raw
            else:
                consensus_result = {
                    "step_id": 3,
                    "phase": "evidence_retrieval",
                    "debate_method": debate_method,
                    "evidence_based_results": [],
                    "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }

        else:
            # 默认使用多轮辩论
            consensus_result = {
                "step_id": 3,
                "phase": "consensus",
                "debate_method": debate_method,
                "debate_round": current_round,
                "total_debate_rounds": total_rounds,
                "cross_validation_outcome": cross_validation_results,
                "consensus_resolution": {},
                "unresolved_indicators": [],
                "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }

        logger.info("✓ Consensus phase completed")

    except Exception as e:
        logger.error(f"✗ Error in consensus phase: {e}")
        # 根据辩论方法返回不同的错误结果结构
        if debate_method == "multi_round":
            consensus_result = {
                "step_id": 3,
                "phase": "consensus",
                "debate_method": debate_method,
                "debate_round": current_round,
                "total_debate_rounds": total_rounds,
                "cross_validation_outcome": cross_validation_results,
                "consensus_resolution": {},
                "unresolved_indicators": [],
                "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }
        elif debate_method == "vote_merge":
            consensus_result = {
                "step_id": 3,
                "phase": "vote_merge",
                "debate_method": debate_method,
                "vote_results": [],
                "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }
        elif debate_method == "confidence_based":
            consensus_result = {
                "step_id": 3,
                "phase": "confidence_based",
                "debate_method": debate_method,
                "weighted_results": [],
                "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }
        elif debate_method == "evidence_retrieval":
            consensus_result = {
                "step_id": 3,
                "phase": "evidence_retrieval",
                "debate_method": debate_method,
                "evidence_based_results": [],
                "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }
        else:
            consensus_result = {
                "step_id": 3,
                "phase": "consensus",
                "debate_method": debate_method,
                "debate_round": current_round,
                "total_debate_rounds": total_rounds,
                "cross_validation_outcome": cross_validation_results,
                "consensus_resolution": {},
                "unresolved_indicators": [],
                "involved_debaters": ["DebaterAgent1", "DebaterAgent2", "DebaterAgent3"],
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }

    return consensus_result


def extract_first_json_object(text):
    """
    Extract the first complete JSON object from a string using JSONDecoder.raw_decode.
    Returns the JSON string if found, or None otherwise.
    """
    text = text.strip()
    for idx in range(len(text)):
        if text[idx] == '{':
            try:
                obj, end = decoder.raw_decode(text[idx:])
                # Return substring starting from idx with length end
                return text[idx:idx + end]
            except ValueError:
                continue
    return None


# ====== 8. Main debate process ======
def conduct_debate_system(input_json_path, output_json_path, start_id=None):
    """执行完整的辩论系统"""
    logger = setup_logging()
    client = initialize_client()

    logger.info("Starting debate system...")

    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    all_results = []
    total_stats = {
        "total_items": 0,
        "total_calls": 0,
        "total_external_evidence_calls": 0,  # 新增：外部证据调用次数
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "items": []
    }

    for idx, item in enumerate(data):
        # 若提供 start_id，则跳过未到达的记录
        if start_id is not None:
            try:
                item_id = item.get("id")
            except Exception:
                item_id = None
            if item_id is None or item_id < start_id:
                continue

        # 获取辩论方法和轮次
        debate_method = item.get("debate_method", "multi_round")
        debate_rounds = item.get("debate_rounds", 1)  # 默认为1轮
        logger.info(f"Using debate method: {debate_method}, Rounds: {debate_rounds}")

        # 初始化当前项目的统计
        item_start_time = time.time()
        item_stats = {
            "item_id": item.get("id", "unknown"),
            "debate_method": debate_method,
            "debate_rounds": debate_rounds,
            "total_calls": 0,
            "total_external_evidence_calls": 0,  # 新增：外部证据调用次数
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_time": 0,
            "calls": []
        }

        logger.info(f"\n{'=' * 60}")
        logger.info(
            f"Processing item {idx + 1}/{len(data)} (ID: {item.get('id', 'N/A')}, Method: {debate_method}, Rounds: {debate_rounds})")
        logger.info(f"{'=' * 60}")

        # Build debate context
        context = build_debate_context(item)

        # 对于多轮辩论方法，执行多轮辩论和交叉验证
        if debate_method == "multi_round" and debate_rounds > 1:
            logger.info(f"Starting multi-round debate with {debate_rounds} rounds...")

            debate_history = {}  # 存储每轮的辩论结果
            cross_validation_history = {}  # 存储每轮的交叉验证结果

            for round_num in range(1, debate_rounds + 1):
                logger.info(f"\n--- Debate Round {round_num}/{debate_rounds} ---")

                # 准备上一轮的参数（如果有的话）
                previous_arguments = None
                if round_num > 1:
                    previous_arguments = {}
                    for prev_round in range(1, round_num):
                        if prev_round in debate_history:
                            round_args = {}
                            for agent_data in debate_history[prev_round].get("debate_arguments", []):
                                round_args[agent_data["debater_agent"]] = agent_data.get("arguments", [])
                            previous_arguments[prev_round] = round_args

                # Phase 1: Debate phase for current round
                debate_result = conduct_debate_phase(client, context, logger, item_stats, debate_method, round_num,
                                                     debate_rounds, previous_arguments)
                debate_history[round_num] = debate_result

                # Phase 2: Cross-validation phase for current round
                previous_validations = None
                if round_num > 1:
                    previous_validations = {r: cross_validation_history[r] for r in range(1, round_num)}

                cross_validation_results = conduct_cross_validation_phase(
                    client, debate_result["debate_arguments"], context, logger, item_stats, debate_method, round_num,
                    debate_rounds, previous_validations)
                cross_validation_history[round_num] = cross_validation_results

                logger.info(f"--- Completed Round {round_num}/{debate_rounds} ---")

            # 使用最后一轮的结果进行共识阶段
            final_debate_result = debate_history[debate_rounds]
            final_cross_validation_results = cross_validation_history[debate_rounds]

            # Phase 3: Consensus phase using final round results
            consensus_result = conduct_consensus_phase(
                client, final_cross_validation_results, context, logger, item_stats, debate_method,
                None, debate_rounds, debate_rounds, debate_history)

            # 保存完整的辩论历史
            final_debate_result["debate_history"] = debate_history
            final_debate_result["cross_validation_history"] = cross_validation_history

        else:
            # 单轮辩论或其他辩论方法（保持原有逻辑）
            # 初始化变量，避免后续引用错误
            final_debate_result = None
            final_cross_validation_results = []
            debate_history = {}
            cross_validation_history = {}
            
            # Phase 1: Debate phase
            debate_result = conduct_debate_phase(client, context, logger, item_stats, debate_method)

            # Phase 2: Cross-validation phase (only for multi_round)
            cross_validation_results = []
            if debate_method == "multi_round":
                cross_validation_results = conduct_cross_validation_phase(
                    client, debate_result["debate_arguments"], context, logger, item_stats, debate_method)
            else:
                logger.info("Skipping cross-validation phase for non-multi_round debate method")

            # Phase 3: Consensus phase
            if debate_method == "multi_round":
                consensus_result = conduct_consensus_phase(
                    client, cross_validation_results, context, logger, item_stats, debate_method)
            else:
                # 对于非多轮辩论方法，传递辩论结果给共识阶段
                if debate_method == "vote_merge":
                    debate_data = debate_result.get("votes", [])
                elif debate_method == "confidence_based":
                    debate_data = debate_result.get("assessments", [])
                elif debate_method == "evidence_retrieval":
                    debate_data = debate_result.get("evidence_assessments", [])
                else:
                    debate_data = []

                consensus_result = conduct_consensus_phase(
                    client, [], context, logger, item_stats, debate_method, debate_data)

        # 记录项目结束时间
        item_end_time = time.time()
        item_stats["total_time"] = item_end_time - item_start_time

        # 统计外部证据调用次数
        if debate_method == "evidence_retrieval":
            evidence_calls = 0
            if debate_method == "multi_round" and debate_rounds > 1 and debate_history:
                # 多轮辩论情况
                for round_data in debate_history.values():
                    for agent_data in round_data.get("debate_arguments", []):
                        evidence_calls += len(agent_data.get("arguments", []))
            else:
                # 单轮或其他方法
                if debate_method == "multi_round":
                    for agent_data in debate_result.get("debate_arguments", []):
                        evidence_calls += len(agent_data.get("arguments", []))
                elif debate_method == "evidence_retrieval":
                    for agent_data in debate_result.get("evidence_assessments", []):
                        evidence_calls += len(agent_data.get("assessments", []))
            item_stats["total_external_evidence_calls"] = evidence_calls
            total_stats["total_external_evidence_calls"] += evidence_calls

        # 更新总统计
        total_stats["total_items"] += 1
        total_stats["total_calls"] += item_stats["total_calls"]
        total_stats["total_input_tokens"] += item_stats["total_input_tokens"]
        total_stats["total_output_tokens"] += item_stats["total_output_tokens"]
        total_stats["total_time"] += item_stats["total_time"]
        total_stats["items"].append(item_stats)

        # Update original data, add debate results and statistics
        # Find step with step_id=3 and update
        for step in item.get("steps", []):
            if step.get("step_id") == 3:
                # 对于多轮辩论，使用最终结果；对于单轮，使用原有结果
                if debate_method == "multi_round" and debate_rounds > 1 and final_debate_result is not None:
                    step.update(final_debate_result)
                    step["cross_validation"] = final_cross_validation_results
                else:
                    step.update(debate_result)
                    if debate_method == "multi_round":
                        step["cross_validation"] = cross_validation_results
                step["consensus"] = consensus_result
                # 添加统计信息
                step["statistics"] = {
                    "agent_calls": item_stats["total_calls"],
                    "external_evidence_calls": item_stats["total_external_evidence_calls"],
                    "input_tokens": item_stats["total_input_tokens"],
                    "output_tokens": item_stats["total_output_tokens"],
                    "total_tokens": item_stats["total_input_tokens"] + item_stats["total_output_tokens"],
                    "execution_time": item_stats["total_time"],
                    "debate_rounds": debate_rounds
                }
                break

        all_results.append(item)

        # Save intermediate results every 50 items
        if (idx + 1) % 50 == 0:
            intermediate_file = f"debate_intermediate_{idx + 1}.json"
            with open(intermediate_file, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)
            logger.info(f"[SAVED] Intermediate results to {intermediate_file}")

    # Save final results
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 打印统计摘要
    logger.info(f"\n{'=' * 80}")
    logger.info("DEBATE SYSTEM STATISTICS SUMMARY")
    logger.info(f"{'=' * 80}")

    if total_stats["total_items"] > 0:
        avg_calls = total_stats["total_calls"] / total_stats["total_items"]
        avg_evidence_calls = total_stats["total_external_evidence_calls"] / total_stats["total_items"]
        avg_time = total_stats["total_time"] / total_stats["total_items"]
        avg_input_tokens = total_stats["total_input_tokens"] / total_stats["total_items"]
        avg_output_tokens = total_stats["total_output_tokens"] / total_stats["total_items"]
        avg_total_tokens = (total_stats["total_input_tokens"] + total_stats["total_output_tokens"]) / total_stats[
            "total_items"]

        # 添加更多统计信息输出
        logger.info(f"Total items processed: {total_stats['total_items']}")
        logger.info(f"Total agent calls: {total_stats['total_calls']}")
        logger.info(f"Total external evidence calls: {total_stats['total_external_evidence_calls']}")
        logger.info(f"Total input tokens: {total_stats['total_input_tokens']}")
        logger.info(f"Total output tokens: {total_stats['total_output_tokens']}")
        logger.info(f"Total tokens: {total_stats['total_input_tokens'] + total_stats['total_output_tokens']}")
        logger.info(f"Total execution time: {total_stats['total_time']:.2f} seconds")
        logger.info(f"Average agent calls per item: {avg_calls:.2f}")
        logger.info(f"Average external evidence calls per item: {avg_evidence_calls:.2f}")
        logger.info(f"Average execution time per item: {avg_time:.2f} seconds")
        logger.info(f"Average input tokens per item: {avg_input_tokens:.2f}")
        logger.info(f"Average output tokens per item: {avg_output_tokens:.2f}")
        logger.info(f"Average total tokens per item: {avg_total_tokens:.2f}")

        # 按辩论方法分类统计
        methods_stats = {}
        for item_stat in total_stats["items"]:
            method = item_stat["debate_method"]
            if method not in methods_stats:
                methods_stats[method] = {
                    "count": 0,
                    "total_calls": 0,
                    "total_evidence_calls": 0,
                    "total_tokens": 0,
                    "total_time": 0,
                    "avg_rounds": 0
                }
            methods_stats[method]["count"] += 1
            methods_stats[method]["total_calls"] += item_stat["total_calls"]
            methods_stats[method]["total_evidence_calls"] += item_stat["total_external_evidence_calls"]
            methods_stats[method]["total_tokens"] += (
                    item_stat["total_input_tokens"] + item_stat["total_output_tokens"])
            methods_stats[method]["total_time"] += item_stat["total_time"]
            methods_stats[method]["avg_rounds"] += item_stat.get("debate_rounds", 1)

        logger.info(f"\nStatistics by debate method:")
        for method, stats in methods_stats.items():
            avg_rounds = stats["avg_rounds"] / stats["count"]
            logger.info(f"  {method}:")
            logger.info(f"    Items: {stats['count']}")
            logger.info(f"    Avg. rounds: {avg_rounds:.1f}")
            logger.info(f"    Avg. agent calls: {stats['total_calls'] / stats['count']:.2f}")
            logger.info(f"    Avg. evidence calls: {stats['total_evidence_calls'] / stats['count']:.2f}")
            logger.info(f"    Avg. tokens: {stats['total_tokens'] / stats['count']:.2f}")
            logger.info(f"    Avg. time: {stats['total_time'] / stats['count']:.2f} seconds")
    else:
        logger.info("No items were processed.")

    logger.info(f"\n[COMPLETED] Debate system finished!")
    logger.info(f"[SAVED] Final results to {output_json_path}")
    logger.info("=" * 80)


def main():
    """主函数入口"""
    import sys
    if len(sys.argv) < 3:
        print("Usage: python DebateAgents.py <input_json_path> <output_json_path> [start_id]")
        sys.exit(1)
    
    input_json_path = sys.argv[1]
    output_json_path = sys.argv[2]
    start_id = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    conduct_debate_system(input_json_path, output_json_path, start_id)


if __name__ == "__main__":
    main()
