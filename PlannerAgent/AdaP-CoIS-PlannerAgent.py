import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import os
from datetime import datetime

def test_planner_agent(model_path, lora_path, test_file_path, output_file_path):
    """
    测试PlannerAgent模型
    """
    # 加载测试用例
    print("加载测试用例...")
    with open(test_file_path, 'r', encoding='utf-8') as f:
        test_cases = json.load(f)
    
    print(f"共加载 {len(test_cases)} 个测试用例")
    
    # 加载基础模型和tokenizer
    print("加载模型和tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 加载LoRA权重
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    
    print("\n" + "="*50)
    print("开始测试PlannerAgent...")
    print("="*50)
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n测试用例 {i}/{len(test_cases)}:")
        print(f"Instruction: {test_case['instruction']}")
        if test_case.get('input'):
            print(f"Input: {test_case['input']}")
        print(f"Expected Output: {test_case['output'][:100]}..." if len(test_case['output']) > 100 else f"Expected Output: {test_case['output']}")
        
        # 构建输入格式（与训练数据一致）
        system_prompt = "As a PlannerAgent, you need to generate a multi-step instruction quality evaluation plan for the given triple of {instruction}, {input}, and {output}."
        user_prompt = f"Given a single sample instruction: {{{{instruction: {test_case['instruction']}}}, {{input(can be empty)：{test_case.get('input', '')}}}, {{output：{test_case['output']}}}}}The plan should include: instruction category, subcategory, domain, task complexity, and a three-phase process description comprising general evaluation indicators and their weights, specific evaluation indicators and their weights, EvalAgent assignments (1/2/3) for each indicator, with total weights summing to 1 for each phase, negotiation method (vote merging/confidence retrieval/multi-round debate/evidence retrieval), and number of negotiation rounds (2/3/4, existing only when the negotiation method is multi-round debate). "
        
        # 构建对话格式
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # 格式化输入
        input_text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # 生成响应
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.5,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        response = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
        
        print(f"\n模型响应:")
        print("-" * 50)
        print(response)
        print("-" * 50)
        
        # 评估响应质量
        evaluation_result = evaluate_response(response, test_case)
        
        # 保存结果
        result_entry = {
            "test_case_id": i,
            "instruction": test_case['instruction'],
            "input": test_case.get('input', ''),
            "expected_output": test_case['output'],
            "model_response": response,
            "evaluation": evaluation_result,
            "timestamp": datetime.now().isoformat()
        }
        results.append(result_entry)
        
        # 实时保存到文件
        with open(output_file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result_entry, ensure_ascii=False) + '\n')
    
    # 打印总体统计
    print_summary(results, output_file_path)
    
    return results

def evaluate_response(response, test_case):
    """
    评估模型响应的质量
    """
    evaluation_result = {}
    
    # 检查关键要素
    required_elements = [
        "categorized as",
        "subcategory",
        "domain",
        "complexity level",
        "basic evaluation phase",
        "model evaluation phase", 
        "negotiation phase",
        "decision phase"
    ]
    
    missing_elements = []
    for element in required_elements:
        if element not in response.lower():
            missing_elements.append(element)
    
    evaluation_result['missing_elements'] = missing_elements
    evaluation_result['has_all_required_elements'] = len(missing_elements) == 0
    
    # 检查结构完整性
    structure_indicators = ["stage", "phase", "weight"]
    structure_score = sum(1 for indicator in structure_indicators if indicator in response.lower())
    evaluation_result['structure_score'] = structure_score
    evaluation_result['structure_complete'] = structure_score >= 2
    
    # 检查权重分配
    evaluation_result['has_weight_allocation'] = "weight" in response.lower()
    
    # 响应长度
    evaluation_result['response_length'] = len(response)
    evaluation_result['word_count'] = len(response.split())
    
    # 打印评估结果
    print("\n评估结果:")
    if evaluation_result['has_all_required_elements']:
        print("✅ 包含所有必需要素")
    else:
        print(f"❌ 缺少要素: {missing_elements}")
    
    if evaluation_result['structure_complete']:
        print("✅ 结构完整")
    else:
        print("❌ 结构不完整")
    
    if evaluation_result['has_weight_allocation']:
        print("✅ 包含权重分配")
    else:
        print("❌ 缺少权重分配")
    
    print(f"📊 响应长度: {evaluation_result['response_length']} 字符, {evaluation_result['word_count']} 词")
    
    return evaluation_result

def print_summary(results, output_file_path):
    """
    打印测试结果摘要
    """
    print("\n" + "="*60)
    print("测试结果摘要")
    print("="*60)
    
    total_cases = len(results)
    complete_structure = sum(1 for r in results if r['evaluation']['structure_complete'])
    all_elements = sum(1 for r in results if r['evaluation']['has_all_required_elements'])
    has_weights = sum(1 for r in results if r['evaluation']['has_weight_allocation'])
    
    print(f"总测试用例数: {total_cases}")
    print(f"结构完整: {complete_structure}/{total_cases} ({complete_structure/total_cases*100:.1f}%)")
    print(f"包含所有要素: {all_elements}/{total_cases} ({all_elements/total_cases*100:.1f}%)")
    print(f"包含权重分配: {has_weights}/{total_cases} ({has_weights/total_cases*100:.1f}%)")
    
    avg_length = sum(r['evaluation']['response_length'] for r in results) / total_cases
    avg_words = sum(r['evaluation']['word_count'] for r in results) / total_cases
    print(f"平均响应长度: {avg_length:.0f} 字符, {avg_words:.0f} 词")
    
    print(f"\n结果已保存至: {output_file_path}")

def main():
    """主函数入口，支持命令行参数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="PlannerAgent for instruction quality evaluation")
    parser.add_argument("--model-path", type=str, required=True, help="Base model path")
    parser.add_argument("--lora-path", type=str, required=True, help="LoRA adapter path")
    parser.add_argument("--test-file", type=str, required=True, help="Test cases file path")
    parser.add_argument("--output-file", type=str, help="Output file path (default: auto-generated)")
    args = parser.parse_args()
    
    # 设置文件路径
    base_model_path = args.model_path
    lora_adapter_path = args.lora_path
    test_file_path = args.test_file
    output_file_path = args.output_file or f"AdaP-CoIS_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file_path) if os.path.dirname(output_file_path) else '.', exist_ok=True)
    
    # 运行测试
    results = test_planner_agent(base_model_path, lora_adapter_path, test_file_path, output_file_path)


if __name__ == "__main__":
    main()