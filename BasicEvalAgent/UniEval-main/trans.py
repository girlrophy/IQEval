import json

def simple_integrate_json(input_file, output_file):
    """简化版本的字段整合函数"""
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    result = {
        'src_list': [item.get('instruction', '') for item in data],
        'context_list': [item.get('input', '') for item in data],
        'output_list': [item.get('output', '') for item in data]
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

# 使用示例
simple_integrate_json("/root/autodl-tmp/ms-swift/examples/train/tuners/lora/model-test/compare-test/iqeval-1.json", "data.json")