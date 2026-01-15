import json
from typing import Dict, List, Any, Union

def safe_float_conversion(value: Any) -> Union[float, None]:
    """安全地将值转换为浮点数"""
    try:
        return float(value)
    except (ValueError, TypeError):
        return None

def calculate_averages_with_cleaning(json_file_path: str) -> Dict[str, float]:
    """
    计算JSON文件中各列表的平均值，自动清理非数字元素
    
    Args:
        json_file_path: JSON文件路径
        
    Returns:
        包含各列表平均值的字典和清理后的数据
    """
    try:
        # 读取JSON文件
        with open(json_file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        # 定义要计算的列表名称
        target_lists = ['naturalness', 'coherence', 'understandability', 'groundedness']
        
        results = {}
        cleaned_data = {}
        stats = {}
        
        for list_name in target_lists:
            if list_name in data:
                original_values = data[list_name]
                
                # 检查是否为列表
                if isinstance(original_values, list):
                    # 清理数据：转换为数字，过滤掉无法转换的元素
                    cleaned_values = []
                    invalid_count = 0
                    
                    for i, value in enumerate(original_values):
                        converted = safe_float_conversion(value)
                        if converted is not None:
                            cleaned_values.append(converted)
                        else:
                            invalid_count += 1
                            print(f"警告: '{list_name}[{i}]' 的值 '{value}' 不是有效数字，已跳过")
                    
                    # 保存清理后的数据
                    cleaned_data[list_name] = cleaned_values
                    
                    # 计算统计信息
                    if cleaned_values:
                        average = sum(cleaned_values) / len(cleaned_values)
                        results[list_name] = round(average, 4)
                        stats[list_name] = {
                            'original_count': len(original_values),
                            'valid_count': len(cleaned_values),
                            'invalid_count': invalid_count,
                            'min': min(cleaned_values),
                            'max': max(cleaned_values)
                        }
                    else:
                        results[list_name] = None
                        stats[list_name] = {
                            'original_count': len(original_values),
                            'valid_count': 0,
                            'invalid_count': invalid_count,
                            'min': None,
                            'max': None
                        }
                        print(f"错误: '{list_name}' 列表中没有有效数字")
                else:
                    results[list_name] = None
                    print(f"错误: '{list_name}' 不是列表类型")
            else:
                results[list_name] = None
                print(f"错误: 未找到 '{list_name}' 列表")
        
        return results, cleaned_data, stats
        
    except Exception as e:
        print(f"错误: 处理文件时发生异常 - {e}")
        return {}, {}, {}

def print_detailed_results(results: Dict[str, float], stats: Dict, json_file_path: str):
    """打印详细的计算结果"""
    print(f"\n文件 '{json_file_path}' 的详细计算结果:")
    print("=" * 60)
    print(f"{'指标':<20} {'平均值':<10} {'有效数据':<10} {'无效数据':<10} {'最小值':<10} {'最大值':<10}")
    print("-" * 60)
    
    successful_metrics = []
    
    for list_name, average in results.items():
        if list_name in stats:
            stat = stats[list_name]
            if average is not None:
                value_str = f"{average:.4f}"
                min_str = f"{stat['min']:.4f}" if stat['min'] is not None else "N/A"
                max_str = f"{stat['max']:.4f}" if stat['max'] is not None else "N/A"
                successful_metrics.append(average)
            else:
                value_str = "计算失败"
                min_str = "N/A"
                max_str = "N/A"
            
            print(f"{list_name:<20} {value_str:<10} {stat['valid_count']:<10} {stat['invalid_count']:<10} {min_str:<10} {max_str:<10}")
    
    # 计算总体平均（仅计算成功的指标）
    if successful_metrics:
        overall_avg = sum(successful_metrics) / len(successful_metrics)
        print("-" * 60)
        print(f"{'总体平均':<20} {overall_avg:.4f}")

def debug_json_structure(json_file_path: str):
    """调试JSON文件结构"""
    print(f"\n调试JSON文件结构:")
    print("=" * 40)
    
    try:
        with open(json_file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        target_lists = ['naturalness', 'coherence', 'understandability', 'groundedness']
        
        for list_name in target_lists:
            if list_name in data:
                values = data[list_name]
                print(f"\n{list_name}:")
                print(f"  类型: {type(values)}")
                if isinstance(values, list):
                    print(f"  长度: {len(values)}")
                    print(f"  前5个元素: {values[:5]}")
                    print(f"  元素类型: {[type(x) for x in values[:5]]}")
                else:
                    print(f"  值: {values}")
            else:
                print(f"\n{list_name}: 未找到")
                
    except Exception as e:
        print(f"调试错误: {e}")

# 使用示例
if __name__ == "__main__":
    json_file_path = "result.json"  # 你的JSON文件路径
    
    # 首先调试文件结构
    debug_json_structure(json_file_path)
    
    # 计算平均值（自动清理数据）
    averages, cleaned_data, stats = calculate_averages_with_cleaning(json_file_path)
    
    # 打印详细结果
    print_detailed_results(averages, stats, json_file_path)
    
    # 保存清理后的数据和结果
    if cleaned_data:
        # 保存清理后的数据
        cleaned_file = json_file_path.replace('.json', '_cleaned.json')
        with open(cleaned_file, 'w', encoding='utf-8') as f:
            json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
        print(f"\n清理后的数据已保存到: {cleaned_file}")
        
        # 保存统计结果
        result_data = {
            'averages': averages,
            'statistics': stats,
            'cleaned_data_summary': {
                list_name: f"{len(data)}个有效值" for list_name, data in cleaned_data.items()
            }
        }
        output_file = json_file_path.replace('.json', '_results.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        print(f"详细结果已保存到: {output_file}")