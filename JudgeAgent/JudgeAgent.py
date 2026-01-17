import json
import os
import re
from datetime import datetime
from openai import OpenAI
import inspect



# Set default input and output file paths here
DEFAULT_INPUT_PATH = r""
DEFAULT_OUTPUT_PATH = r""
DEFAULT_LOG_PATH = r""

# Define decision label ranges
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

# Clean text data to remove invalid control characters
def clean_text(text):
    if not isinstance(text, str):
        return str(text)
    # Remove control characters except newlines and tabs
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    # Replace problematic characters
    text = text.replace('\u2028', ' ')  # Line separator
    text = text.replace('\u2029', ' ')  # Paragraph separator
    text = text.replace('\uFEFF', '')   # Zero width no-break space
    return text

# Clean function call arguments to fix JSON parsing issues
def clean_function_arguments(arguments_str):
    if not isinstance(arguments_str, str):
        return arguments_str
    # Remove control characters that break JSON parsing
    cleaned = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', arguments_str)
    # Replace newlines in reasoning field with spaces
    cleaned = re.sub(r'"reasoning":\s*"([^"]*(?:\\"[^"]*)*)"', lambda m: f'"reasoning": "{m.group(1).replace(chr(10), " ").replace(chr(13), " ")}"', cleaned)
    return cleaned

# Initialize OpenAI client
def initialize_client():
    import httpx
    # 创建一个没有代理的 httpx 客户端
    http_client = httpx.Client(proxies=None)
    return OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY", "xxxxxxxxxxxx"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        http_client=http_client
    )


# Define function schema for tool-call
def get_function_schema():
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
                            "description": (
                                "Instruction quality label, must be one of: "
                                "'excellent' (0.9-1.0): Outstanding, highly valuable for fine-tuning; "
                                "'good' (0.8-0.9): Clear and useful, minor flaws; "
                                "'average' (0.6-0.8): Somewhat clear, notable issues; "
                                "'poor' (0-0.6): Ambiguous or not suitable for fine-tuning."
                            )
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Step-by-step, rigorous Chain-of-Thought reasoning justifying the decision, considering all relevant aspects."
                        }
                    },
                    "required": ["decision_score", "decision_label", "reasoning"]
                }
            }
        }
    ]

# Build the evaluation prompt from all phases
def build_prompt(item):
    instruction = clean_text(item.get("instruction", ""))
    input = clean_text(item.get("input", ""))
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
Input: {input}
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
5. Weigh all evidence and reasoning from the previous steps to reach a well-justified, objective decision.
6. Assign a decision_score (0-1) and a decision_label according to the following ranges:
{label_desc}

Provide your final decision as a function-call output, including the score, label, and a detailed explanation of your reasoning process.
"""
    return prompt

# Main process
def main():
    """主函数入口，支持命令行参数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="JudgeAgent for instruction quality evaluation")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT_PATH, help="Input JSON file path")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_PATH, help="Output JSON file path")
    parser.add_argument("--log", type=str, default=DEFAULT_LOG_PATH, help="Log file path")
    args = parser.parse_args()
    
    # 设置文件路径
    input_path = args.input
    output_path = args.output
    log_path = args.log
    
    # 验证输入文件路径
    if not input_path:
        print("Error: Input file path is required")
        import sys
        sys.exit(1)
    
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # （2）初始化 OpenAI 客户端
    client = initialize_client()

    processed_count = 0
    total = len(data)
    with open(log_path, "a", encoding="utf-8") as log_file:
        for idx, item in enumerate(data):
            for step in item.get("steps", []):
                if step.get("step_id") == 4:
                    prompt = build_prompt(item)
                    messages = [
                        {"role": "system", "content": prompt}
                    ]
                    try:
                        response = client.chat.completions.create(
                            model="qwen-turbo-2025-04-28",
                            messages=messages,
                            tools=get_function_schema(),
                            tool_choice={"type": "function", "function": {"name": "judge_instruction_quality"}}
                        )
                        # Robust tool_calls handling
                        tool_calls = getattr(response.choices[0].message, "tool_calls", None)
                        if tool_calls is None or len(tool_calls) == 0:
                            print(f"[Warning] No tool_calls in response for item {idx+1}. Raw response:")
                            print(response)
                            with open(LOG_PATH, "a", encoding="utf-8") as log_file:
                                log_file.write(f"[Warning] No tool_calls in response for item {idx+1}. Raw response:\n{response}\n{'-'*60}\n")
                            continue  # Skip this item

                        try:
                            function_call = tool_calls[0]
                            arguments = json.loads(clean_function_arguments(function_call.function.arguments))
                        except json.JSONDecodeError as e:
                            print(f"[Error] JSON parsing failed for item {idx+1}: {str(e)}")
                            print(f"Raw arguments: {function_call.function.arguments}")
                            log_file.write(f"[Error] JSON parsing failed for item {idx+1}: {str(e)}\nRaw arguments: {function_call.function.arguments}\n{'-'*60}\n")
                            continue

                        step["timestamp"] = datetime.utcnow().isoformat() + "Z"
                        step["decision_score"] = arguments["decision_score"]
                        step["decision_label"] = arguments["decision_label"]
                        step["reasoning"] = arguments["reasoning"]
                        step["judge_agent"] = "JudgeAgent"
                        step["model_used"] = "qwen-turbo-2025-04-28"
                        step["raw_model_response"] = str(response)
                        # Print and log
                        print(f"Item {idx+1}/{total} | Score: {arguments['decision_score']} | Label: {arguments['decision_label']}\nReasoning: {arguments['reasoning']}\n{'-'*60}")
                        log_file.write(f"Item {idx+1}/{total} | Score: {arguments['decision_score']} | Label: {arguments['decision_label']}\nReasoning: {arguments['reasoning']}\n{'-'*60}\n")
                        processed_count += 1
                        if processed_count % 10 == 0:
                            # Write cumulative results every 10 items
                            with open(output_path, "w", encoding="utf-8") as out_f:
                                json.dump(data, out_f, ensure_ascii=False, indent=2)
                    except Exception as e:
                        print(f"[Error] API call failed for item {idx+1}: {str(e)}")
                        log_file.write(f"[Error] API call failed for item {idx+1}: {str(e)}\n{'-'*60}\n")
                        continue
    # Final write
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
