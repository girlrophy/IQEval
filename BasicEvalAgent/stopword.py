def calculate(text, extra_info=None):
    """
    计算文本中停用词比例。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    stopwords = set([
        'the', 'is', 'in', 'at', 'of', 'a', 'and', 'to', 'it', 'for', 'on', 'with', 'as', 'by', 'that', 'from', 'this', 'be', 'or', 'an', 'are', 'was', 'were', 'but', 'not', 'have', 'has', 'had', 'they', 'you', 'we', 'he', 'she', 'him', 'her', 'his', 'their', 'them', 'our', 'us', 'will', 'would', 'can', 'could', 'should', 'may', 'might', 'do', 'does', 'did', 'so', 'if', 'then', 'than', 'which', 'who', 'whom', 'what', 'when', 'where', 'why', 'how', 'all', 'any', 'some', 'no', 'nor', 'more', 'most', 'such', 'only', 'own', 'same', 'other', 'each', 'few', 'both', 'either', 'neither', 'much', 'many', 'every', 'about', 'above', 'below', 'between', 'into', 'through', 'during', 'before', 'after', 'again', 'further', 'once'
    ])
    tokens = text.lower().split()
    total = len(tokens)
    stop_count = sum(1 for t in tokens if t in stopwords)
    ratio = stop_count / total if total > 0 else 0.0
    input_stats = {
        'stopword_ratio': ratio,
        'stopword_count': stop_count,
        'total_tokens': total
    }
    return ratio, input_stats, False, '' 