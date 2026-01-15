def calculate(text, extra_info=None):
    """
    计算文本中字母字符比例。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    total_chars = len(text)
    alpha_count = sum(1 for c in text if c.isalpha())
    ratio = alpha_count / total_chars if total_chars > 0 else 0.0
    input_stats = {
        'alphanumeric_ratio': ratio,
        'total_chars': total_chars,
        'alpha_count': alpha_count
    }
    return ratio, input_stats, False, '' 