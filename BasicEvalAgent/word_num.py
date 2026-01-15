def calculate(text, extra_info=None):
    """
    按空格进行切分，统计非空词元数量（包含数字、标点包裹的片段等）。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    # 使用默认的空白分割，并过滤掉空字符串
    tokens = [t for t in text.split(' ') if t != '']
    word_count = len(tokens)
    input_stats = {
        'word_count': word_count
    }
    return word_count, input_stats, False, ''