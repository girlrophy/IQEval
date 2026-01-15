def calculate(text, extra_info=None):
    """
    计算文本的平均行长度。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    lines = [line for line in text.splitlines() if line.strip()]
    total_chars = sum(len(line) for line in lines)
    avg_length = total_chars / len(lines) if lines else 0.0
    input_stats = {
        'avg_line_length': avg_length,
        'line_count': len(lines)
    }
    return avg_length, input_stats, False, '' 