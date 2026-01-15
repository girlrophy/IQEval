import os
from openai import OpenAI
import re
import json

def get_importance_function_schema():
    return [{
        "name": "rate_importance",
        "description": "Evaluate the importance of an instruction for memory retrieval in a multi-agent system, using CoT reasoning. Output a score (1-10) and a brief reason.",
        "parameters": {
            "type": "object",
            "properties": {
                "score": {
                    "type": "number",
                    "description": "Importance score, 1 means not important at all, 10 means absolutely critical."
                },
                "reason": {
                    "type": "string",
                    "description": "A brief reason for the importance score, using step-by-step (CoT) reasoning."
                }
            },
            "required": ["score", "reason"]
        }
    }]

def get_importance_score(record):
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    # Pretty-print the JSON context for clarity
    context_json = json.dumps(record, ensure_ascii=False, indent=2)
    prompt = f"""
You are an expert at evaluating the importance of instructions for memory retrieval in a multi-agent system.
Below is the full context of the instruction and its evaluation result, in JSON format.
Please follow the numbered steps to reason about its importance (Chain-of-Thought, CoT):
==== Instruction Evaluation JSON Context ====
{context_json}
==== End Context ====

Step 1. Carefully read and analyze the instruction, input, output, and all evaluation steps.
Step 2. Consider the potential impact of this instruction and its evaluation result on future planning and decision-making for the agent.
Step 3. Judge the importance of this instruction for memory retrieval, considering its uniqueness, generalizability, and value for future tasks.
Step 4. Assign an importance score from 1 to 10, where:
  - 1 = not important at all (almost no value for future planning)
  - 5 = moderately important (some value, but not critical)
  - 10 = absolutely critical (essential for future planning and decision-making)
Step 5. Output both the score and a brief reason for your judgment, using step-by-step logic.
"""
    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {"role": "system", "content": prompt}
        ],
        functions=get_importance_function_schema(),
        function_call={"name": "rate_importance"}
    )
    # Parse function-call output
    function_call = response.choices[0].message.function_call
    if function_call and hasattr(function_call, "arguments"):
        args = json.loads(function_call.arguments)
        return float(args.get("score", 5)), args.get("reason", "")
    # fallback: try to parse from text
    text = response.choices[0].message.content
    match = re.search(r"([1-9]|10)(?:\D|$)", text)
    score = float(match.group(1)) if match else 5
    reason = text
    return score, reason 