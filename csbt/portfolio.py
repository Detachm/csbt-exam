from .config import CAP


def neutral_weights(score, beta, cap=CAP):
    """由一天的截面得分得到目标权重：美元中性、BTC β 中性，总敞口为 1，单币不超过 cap。"""
    raise NotImplementedError
