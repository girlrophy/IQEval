def calculate(text, extra_info=None):
    """
    统计文本的总字符数（包含数字、空格、标点、换行等所有字符）。
    返回: (score, input_stats, anomaly, anomaly_info)
    """
    letter_count = len(text)
    input_stats = {
        'letter_count': letter_count
    }
    return letter_count, input_stats, False, ''