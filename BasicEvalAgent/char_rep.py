from collections import Counter
import math

def calculate(text, extra_info=None):
    """
    计算字符 n-gram 重复率（默认6-gram）。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    rep_len = 6
    char_ngrams = [text[i:i+rep_len] for i in range(len(text)-rep_len+1)]
    freq = Counter(char_ngrams)
    freq_values = sorted(freq.values(), reverse=True)
    num_no_rep_ngrams = len([v for v in freq_values if v == 1])
    num_rep_ngrams = min(int(math.sqrt(len(freq_values))), len(freq_values)-num_no_rep_ngrams) if freq_values else 0
    repetition_ratio = sum(freq_values[:num_rep_ngrams])/sum(freq_values) if sum(freq_values) else 0.0
    input_stats = {
        'char_ngram_repetition_ratio': repetition_ratio,
        'rep_len': rep_len
    }
    return repetition_ratio, input_stats, False, '' 