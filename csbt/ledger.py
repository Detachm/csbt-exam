def simulate(m, targets):
    """按 (天 × 币) 目标权重逐日成交并记账，首日空仓起步，末日平仓。

    返回字典，每项都是 (天 × 币) 矩阵，单位是占本金的比例：
    weight 成交后的权重，trade 成交额，price 价格损益，funding 资金费损益，impact 系数为 1 时的冲击成本。
    """
    raise NotImplementedError
