from collections import Counter

def calculate(text, extra_info=None):
    """
    计算文本的词汇多样性（双向 MTLD）。
    - 使用字母序列作为词：与 word_num 保持一致性
    - 正向与反向计算的平均值，提高稳健性
    返回: (score, input_stats, anomaly, anomaly_info)
    """

    def split_alpha_words(s):
        words = []
        buf = []
        for ch in s:
            if ch.isalpha():
                buf.append(ch.lower())
            else:
                if buf:
                    words.append(''.join(buf))
                    buf = []
        if buf:
            words.append(''.join(buf))
        return words

    def mtld_one_direction(words, threshold=0.72):
        if not words:
            return 0.0
        factors = 0.0
        types = set()
        token_count = 0
        for w in words:
            token_count += 1
            types.add(w)
            ttr = len(types) / token_count
            if ttr <= threshold:
                factors += 1.0
                types.clear()
                token_count = 0
        if token_count > 0:
            # 部分因子补偿
            ttr = len(types) / token_count if token_count > 0 else 1.0
            excess = (1 - ttr) / (1 - threshold) if ttr < threshold else 1.0
            factors += excess
        return len(words) / factors if factors > 0 else 0.0

    words = split_alpha_words(text)
    forward = mtld_one_direction(words)
    backward = mtld_one_direction(list(reversed(words))) if words else 0.0
    mtld_value = (forward + backward) / 2.0 if words else 0.0

    input_stats = {
        'mtld_value': mtld_value,
        'token_count': len(words),
        'forward': forward,
        'backward': backward
    }
    return mtld_value, input_stats, False, ''