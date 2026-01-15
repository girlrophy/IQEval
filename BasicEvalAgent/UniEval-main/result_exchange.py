import json

# Load data from the JSON file
file_path = "example_result.json"
with open(file_path, 'r', encoding='utf-8') as file:
    data = json.load(file)

output_data = []
for i in range(len(data["src_list"])):
    example = {
        "instruction": data["src_list"][i],
        "input": data["context_list"][i],
        "output": data["output_list"][i],
        "naturalness": data["naturalness"][i],
        "coherence": data["coherence"][i],
        "engagingness": data["engagingness"][i],
        "groundedness": data["groundedness"][i],
        "understandability": data["understandability"][i]
    }
    output_data.append(example)

# Save the output_data to a new JSON file
output_file = "unieval.json"
with open(output_file, 'w', encoding='utf-8') as file:
    json.dump(output_data, file, ensure_ascii=False, indent=4)