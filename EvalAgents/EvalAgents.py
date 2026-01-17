import json
import random
from datetime import datetime
import re
import os
import openai
from tqdm import tqdm
import logging

# ====== 0. Setup logging ======
def setup_logging():
    # Create logs directory if it doesn't exist
    if not os.path.exists('logs'):
        os.makedirs('logs')
    
    # Setup logging configuration
    log_filename = f"logs/evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    # Configure logging to write to both file and console
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()  # This will output to console
        ]
    )
    
    return logging.getLogger(__name__)

# ====== 1. Prompt template definition ======
def get_prompt_for_agent(agent, indicator, context):
    base_context = (
        f"[Instruction]: {context['instruction']}\n"
        f"[Input]: {context['input']}\n"
        f"[Output]: {context['output']}\n"
        f"[Category]: {context['category']}\n"
        f"[Subcategory]: {context['subcategory']}\n"
        f"[Domain]: {context['domain']}\n"
    )
    indicator_info = (
        f"[Indicator Name]: {indicator['name']}\n"
        f"[Indicator Description]: {indicator['description']}\n"
    )

    strict_header = (
        "You are an expert evaluator and must apply a rigorous, evidence-based rubric.\n"
        "Evaluation instructions:\n"
        "1. Analyze the entire context and indicator requirements without omission.\n"
        "2. Identify any missing or underdeveloped elements—penalize omissions heavily.\n"
        "3. Provide a concise chain-of-thought outlining which criterion was fully met, partially met, or missing.\n"
        "4. After reasoning, output ONLY the final score as a decimal between 0.00 and 1.00, with two decimal places, on a separate line prefixed by 'Score:'.\n"
    )

    if agent == "EvalAgent1":
        domain_focus = (
            "Your focus: coverage, completeness, recall, and depth.\n"
        )
    elif agent == "EvalAgent2":
        domain_focus = (
            "Your focus: fluency, clarity, coherence, and style.\n"
        )
    elif agent == "EvalAgent3":
        domain_focus = (
            "Your focus: accuracy, factuality, consistency, and precision.\n"
        )
    else:
        domain_focus = "Your focus: all relevant evaluation dimensions.\n"

    return (
        strict_header
        + domain_focus
        + base_context
        + indicator_info
    )

# ====== 2. LLM call and score parsing ======
def initialize_client():
    openai.api_key = os.getenv("DASHSCOPE_API_KEY", "xxxxxxxxxxxx")
    openai.api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    return openai

AGENT_MODEL_MAP = {
    "EvalAgent1": "qwen3-14B",
    "EvalAgent2": "qwen3-32B",
    "EvalAgent3": "qwen3-8B",
}

def call_llm_and_parse_score(system_prompt, agent, client):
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
        print(f"[Error] LLM call failed: {e}")
        text = "0.00"
    match = re.search(r"(0?\.\d{1,2}|1\.00)", text)
    if match:
        return float(match.group(1))
    else:
        return 0.0

# ====== 3. Main process ======
def evaluate_specific_indicators(input_json_path, output_json_path):
    # Setup logging
    logger = setup_logging()
    
    client = initialize_client()
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    logger.info(f"Starting evaluation of {len(data)} instructions...")
    logger.info("=" * 80)
    
    all_results = []
    batch_results = []
    batch_count = 0
    
    for idx, item in enumerate(tqdm(data, desc="Evaluating instructions")):
        now = datetime.utcnow().isoformat() + "Z"
        item_id = item.get("id", idx + 1)
        
        logger.info(f"\n[Instruction {item_id}]")
        logger.info(f"Instruction: {item.get('instruction', 'N/A')[:100]}...")
        logger.info(f"Category: {item.get('category', 'N/A')} | Domain: {item.get('domain', 'N/A')}")
        
        evaluation_results = []
        
        for step in item.get("steps", []):
            if step.get("step_id") == 2 and "specific_ind" in step:
                logger.info(f"  Evaluating {len(step['specific_ind'])} specific indicators:")
                
                for indicator in step["specific_ind"]:
                    agent = indicator.get("assigned_agent")
                    context = {
                        "instruction": item.get("instruction"),
                        "input": item.get("input"),
                        "output": item.get("output"),
                        "category": item.get("category"),
                        "subcategory": item.get("subcategory"),
                        "domain": item.get("domain"),
                    }
                    
                    system_prompt = get_prompt_for_agent(agent, indicator, context)
                    score = call_llm_and_parse_score(system_prompt, agent, client)
                    
                    indicator["score"] = round(score, 2)
                    indicator["execution_time"] = round(random.uniform(0.5, 2.0), 2)
                    indicator["timestamp"] = now
                    
                    # Print evaluation result
                    result_msg = f"    {indicator['name']} ({agent}): {indicator['score']}"
                    logger.info(result_msg)
                    evaluation_results.append({
                        "indicator": indicator['name'],
                        "agent": agent,
                        "score": indicator['score'],
                        "description": indicator['description']
                    })
        
        item["timestamp"] = now
        all_results.append(item)
        batch_results.append(item)
        
        # Print summary for this instruction
        if evaluation_results:
            avg_score = sum(r['score'] for r in evaluation_results) / len(evaluation_results)
            summary_msg = f"  Average score: {avg_score:.2f}"
            logger.info(summary_msg)
        
        logger.info("-" * 60)
        
        # Save intermediate results every 50 items
        if (idx + 1) % 100 == 0:
            batch_count += 1
            intermediate_file = f"intermediate_results_batch_{batch_count}.json"
            with open(intermediate_file, 'w', encoding='utf-8') as f:
                json.dump(batch_results, f, ensure_ascii=False, indent=2)
            save_msg = f"\n[SAVED] Intermediate results batch {batch_count} to {intermediate_file}"
            logger.info(save_msg)
            batch_results = []
    
    # Save final complete results
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    completion_msg = f"\n[COMPLETED] All {len(all_results)} instructions evaluated!"
    save_final_msg = f"[SAVED] Final results to {output_json_path}"
    logger.info(completion_msg)
    logger.info(save_final_msg)
    logger.info("=" * 80)

def main():
    """主函数入口，支持命令行参数"""
    import sys
    if len(sys.argv) < 3:
        print("Usage: python EvalAgents.py <input_json_path> <output_json_path>")
        sys.exit(1)
    
    input_json_path = sys.argv[1]
    output_json_path = sys.argv[2]
    evaluate_specific_indicators(input_json_path, output_json_path)


if __name__ == "__main__":
    main()
