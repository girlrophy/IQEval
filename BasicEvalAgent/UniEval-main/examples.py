import json
from utils import convert_to_json
from metric.evaluator import get_evaluator

task = 'dialogue'

file_path = r"data.json"
# Load data from the JSON file
with open(file_path, 'r', encoding='utf-8') as file:
    data = json.load(file)

# Replace the lists with the JSON data
src_list = data['src_list']
context_list = data['context_list']
output_list = data['output_list']

# Prepare data for pre-trained evaluators
data = convert_to_json(output_list=output_list, src_list=src_list, context_list=context_list)

# Initializing the evaluator for the specific task
evaluator = get_evaluator(task)

# Get evaluation scores for multiple metrics
eval_scores = evaluator.evaluate(data)

# Define custom performance thresholds for each metric
custom_thresholds = {
    'naturalness': 0.0,
    'coherence': 0.0,
    'engagingness': 0.0,
    'groundedness': 0.0,
    'understandability': 0.0,
}

# Define dictionaries to store scores for each metric
metric_scores = {}
for metric in custom_thresholds:
    metric_scores[metric] = []

# Find examples with scores greater than the custom threshold for all metrics
high_score_indices = []
for i, example_scores in enumerate(eval_scores):
    is_high_score = True
    for metric, score in example_scores.items():
        if metric in custom_thresholds:
            metric_scores[metric].append(score)
            custom_threshold = custom_thresholds[metric]
            if score <= custom_threshold:
                is_high_score = False
                break
    if is_high_score:
        high_score_indices.append(i)

# Prepare the result dictionary
result = {
    "src_list": src_list,
    "context_list": context_list,
    "output_list": output_list,
}

for metric, scores in metric_scores.items():
    result[metric] = scores

# -------------------------------
# ⭐ 新增：计算四个指标的平均值
# -------------------------------
metrics_to_avg = ["naturalness", "coherence", "understandability", "groundedness"]
avg_results = {}

for m in metrics_to_avg:
    scores = metric_scores.get(m, [])
    if scores:
        avg_results[m + "_avg"] = sum(scores) / len(scores)
    else:
        avg_results[m + "_avg"] = None  # 或者设为 0，根据你需求调整

# 写入结果
result.update(avg_results)


# Save the result to a JSON file
output_file = r"result.json"
with open(output_file, 'w', encoding='utf-8') as file:
    json.dump(result, file, ensure_ascii=False, indent=4)
