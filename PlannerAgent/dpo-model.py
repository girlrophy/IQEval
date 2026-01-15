import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import os
from datetime import datetime

def test_planner_agent(model_path, lora_path, test_file_path, output_file_path, start_index=0):
    """
    测试PlannerAgent模型
    """
    # 强制使用GPU
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"使用GPU: {torch.cuda.get_device_name()}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device("cpu")
        print("警告: 使用CPU运行，性能会较慢")
    
    # 加载测试用例
    print("加载测试用例...")
    with open(test_file_path, 'r', encoding='utf-8') as f:
        test_cases = json.load(f)
    
    print(f"共加载 {len(test_cases)} 个测试用例")
    
    # 加载基础模型和tokenizer
    print("加载模型和tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # 强制模型加载到GPU
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",  # 先尝试自动分配
            trust_remote_code=True
        )
        
        # 如果模型不在GPU上，手动移动到GPU
        if next(model.parameters()).device.type != "cuda" and torch.cuda.is_available():
            print("手动将模型移动到GPU...")
            model = model.to(device)
            
    except Exception as e:
        print(f"自动加载失败: {e}")
        print("尝试手动加载到GPU...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=None,  # 禁用自动device_map
            trust_remote_code=True
        )
        if torch.cuda.is_available():
            model = model.to(device)
    
    # 加载LoRA权重
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    
    # 确认模型设备
    print(f"模型运行在: {next(model.parameters()).device}")
    
    print("\n" + "="*50)
    print("开始测试PlannerAgent...")
    print("="*50)
    
    # 从指定索引开始处理
    if start_index > 0:
        print(f"从第 {start_index} 条数据开始处理")
        test_cases = test_cases[start_index:]
    
    results = []
    
    for i, test_case in enumerate(test_cases, start_index + 1):
        print(f"\n测试用例 {i}/{len(test_cases) + start_index}:")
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
        
              # 生成响应 - 确保输入数据在GPU上
        inputs = tokenizer(input_text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.5,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出 - 修复这里的索引错误
        response = tokenizer.decode(outputs[0][len(inputs['input_ids'][0]):], skip_special_tokens=True)
        
        print(f"\n模型响应:")
        print("-" * 50)
        print(response)
        print("-" * 50)
        
        # 评估响应质量
        evaluation_result = evaluate_response(response, test_case)
        
        # 保存结果
        result_entry = {
            "test_case_id": i,
            "original_index": start_index + i - 1,  # 添加原始索引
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
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 打印总体统计
    print_summary(results, output_file_path, start_index)
    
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

def print_summary(results, output_file_path, start_index=0):
    """
    打印测试结果摘要
    """
    print("\n" + "="*60)
    print("测试结果摘要")
    print("="*60)
    
    total_cases = len(results)
    if total_cases == 0:
        print("没有处理任何测试用例")
        return
    
    complete_structure = sum(1 for r in results if r['evaluation']['structure_complete'])
    all_elements = sum(1 for r in results if r['evaluation']['has_all_required_elements'])
    has_weights = sum(1 for r in results if r['evaluation']['has_weight_allocation'])
    
    print(f"处理范围: 第 {start_index + 1} 条到第 {start_index + total_cases} 条")
    print(f"总测试用例数: {total_cases}")
    print(f"结构完整: {complete_structure}/{total_cases} ({complete_structure/total_cases*100:.1f}%)")
    print(f"包含所有要素: {all_elements}/{total_cases} ({all_elements/total_cases*100:.1f}%)")
    print(f"包含权重分配: {has_weights}/{total_cases} ({has_weights/total_cases*100:.1f}%)")
    
    avg_length = sum(r['evaluation']['response_length'] for r in results) / total_cases
    avg_words = sum(r['evaluation']['word_count'] for r in results) / total_cases
    print(f"平均响应长度: {avg_length:.0f} 字符, {avg_words:.0f} 词")
    
    print(f"\n结果已保存至: {output_file_path}")

if __name__ == "__main__":
    # 首先检查CUDA是否可用
    print("CUDA可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA设备数量:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # 配置路径
    base_model_path = "/root/autodl-tmp/ms-swift/examples/train/tuners/lora/Qwen3-0.6B"
    lora_adapter_path = "/root/autodl-tmp/ms-swift/examples/train/tuners/lora/output/qwen3-dpo-0.6b-model/v0-20251201-151328/checkpoint-317"
    
    # 测试用例文件和输出文件路径
    test_file_path = "/root/autodl-tmp/ms-swift/examples/train/tuners/lora/model-test/model-test.json"  # 替换为你的测试用例JSON文件路径
    output_file_path = f"0.6-dpo_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    
    # 从第1145条数据开始处理
    start_index = 0  # 因为索引从0开始，1144对应第1145条数据
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file_path) if os.path.dirname(output_file_path) else '.', exist_ok=True)
    
    # 运行测试
    results = test_planner_agent(base_model_path, lora_adapter_path, test_file_path, output_file_path, start_index)