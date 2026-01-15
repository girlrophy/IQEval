import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

def calculate(text, extra_info=None):
    """
    Calculate text perplexity (PPL), no threshold judgment.
    Supports external input {'model': ..., 'tokenizer': ..., 'device': ...}, otherwise auto-load.
    Returns: (ppl, input_stats, False, '')
    """
    local_model_path = r"C:\Users\rophyLuo\Desktop\Files\Githubcode\LLModels\GPT2"  # ✅ 本地模型路径

    # Prioritize externally provided model and tokenizer
    if extra_info and 'model' in extra_info and 'tokenizer' in extra_info and 'device' in extra_info:
        model = extra_info['model']
        tokenizer = extra_info['tokenizer']
        device = extra_info['device']
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = GPT2TokenizerFast.from_pretrained(local_model_path)
        model = GPT2LMHeadModel.from_pretrained(local_model_path).to(device)

    try:
        inputs = tokenizer(text, return_tensors="pt").input_ids.to(device)
        if inputs.size(1) == 0:
            return 0.0, {}, False, 'Empty text.'
        with torch.no_grad():
            outputs = model(inputs, labels=inputs)
            neg_log_likelihood = outputs.loss
            if not torch.isfinite(neg_log_likelihood):
                ppl = -1
            else:
                ppl = torch.exp(neg_log_likelihood).item()
        input_stats = {
            'model_used': local_model_path,
            'output_token_count': int(inputs.size(1)),
            'value': ppl
        }
        return ppl, input_stats, False, ''
    except Exception as e:
        return 0.0, {}, False, f'Error: {e}'