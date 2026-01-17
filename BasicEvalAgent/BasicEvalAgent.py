import os
import json
import importlib
import time
from datetime import datetime

# Indicator implementation directory
INDICATOR_DIR = os.path.dirname(os.path.abspath(__file__))

# Mapping from indicator names to py file names (updated to correct mapping)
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

def load_indicator_func(ind_name):
    """Dynamically load the calculate method of indicators"""
    py_name = INDICATOR_MAP.get(ind_name)
    if not py_name:
        raise ValueError(f"Unknown indicator: {ind_name}")
    try:
        module = importlib.import_module(f"my_BasicEvalAgent.{py_name}")
        return module.calculate
    except ImportError as e:
        raise ValueError(f"Cannot import indicator {ind_name} from {py_name}: {e}")

def evaluate_one_step(text, indicators):
    results = []
    for ind in indicators:
        name = ind['name']
        definition = ind.get('description', '')
        weight = ind.get('weight', 1.0)
        try:
            func = load_indicator_func(name)
            start = time.time()
            score, input_stats, anomaly, anomaly_info = func(text)
            exec_time = round(time.time() - start, 3)
        except Exception as e:
            score, input_stats, anomaly, anomaly_info = 0.0, {}, True, str(e)
            exec_time = 0.0
        results.append({
            'name': name,
            'description': definition,
            'weight': weight,
            'value': score,  # Add value field
            'execution_time': exec_time,
            'input_stats': input_stats,
            'anomaly': anomaly,
            'anomaly_info': anomaly_info
        })
    return results

def main():
    """主函数入口，支持命令行参数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="BasicEvalAgent for instruction quality evaluation")
    parser.add_argument("--input", type=str, help="Input JSON file path")
    parser.add_argument("--output", type=str, help="Output JSON file path")
    args = parser.parse_args()
    
    # 设置文件路径
    input_json = args.input
    output_json = args.output
    
    # 验证输入和输出文件路径
    if not input_json or not output_json:
        print("Error: Both --input and --output parameters are required")
        return
    
    # If input file doesn't exist, create a sample file
    if not os.path.exists(input_json):
        print(f"Input file {input_json} not found. Please provide the correct path to your JSON file.")
        return
    
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    all_results = []
    processed_count = 0
    for item in data:
        for step in item.get('steps', []):
            if step.get('assigned_agent') == 'BasicEvalAgent':
                text = item.get('output', '')
                indicators = step.get('general_ind', [])
                general_ind_results = evaluate_one_step(text, indicators)
                
                # Update step structure, add timestamp and modify general_ind
                updated_step = {
                    'step_id': step.get('step_id'),
                    'step_description': step.get('step_description'),
                    'general_ind': general_ind_results,
                    'assigned_agent': step.get('assigned_agent'),
                    'timestamp': datetime.utcnow().isoformat() + 'Z',  # Add timestamp
                    'order': step.get('order', 1)
                }
                all_results.append(updated_step)
                processed_count += 1
                print(f"Item id: {item.get('id', 'N/A')}")
                for ind_result in general_ind_results:
                    print(f"  Indicator: {ind_result['name']}, value: {ind_result['value']}, input_stats: {ind_result['input_stats']}")
                print(f"Total processed: {processed_count}\n")
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"Results written to {output_json}")

if __name__ == '__main__':
    main() 