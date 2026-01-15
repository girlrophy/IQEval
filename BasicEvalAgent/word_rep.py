from collections import Counter

def calculate(text, extra_info=None):
    """
    计算词 n-gram 重复率（默认3-gram）。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    rep_len = 3
    tokens = text.lower().split()
    if len(tokens) < rep_len:
        ratio = 0.0
    else:
        ngrams = [' '.join(tokens[i:i+rep_len]) for i in range(len(tokens)-rep_len+1)]
        freq = Counter(ngrams)
        total_ngrams = len(ngrams)
        repeated_ngrams = sum(1 for v in freq.values() if v > 1)
        ratio = repeated_ngrams / total_ngrams if total_ngrams > 0 else 0.0
    input_stats = {
        'ngram_repetition_ratio': ratio,
        'rep_len': rep_len
    }
    return ratio, input_stats, False, '' 