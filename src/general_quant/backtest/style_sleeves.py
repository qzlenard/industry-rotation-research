"""Monthly close-weight drift, turnover and net industry sleeve returns."""

import numpy as np
import pandas as pd
from .costs import LinearTransactionCostModel


def ledger(w, returns, rates):
    gross = (w * returns).sum(axis=1)
    before = np.zeros_like(w)
    before[1:] = w[:-1] * (1 + returns[:-1]) / (1 + gross[:-1, None])
    np.testing.assert_allclose(before[1:].sum(1), 1)
    delta = w - before
    traded = np.abs(delta).sum(axis=1)
    nominal = np.abs(np.diff(w, axis=0, prepend=np.zeros_like(w[:1]))).sum(axis=1)
    d = dict(gross=gross, traded=traded, nominal_net10=gross - nominal * 0.001)
    trades = pd.DataFrame({"executed_trade_weight": delta.ravel()})
    for rate in rates:
        _, cost = LinearTransactionCostModel(rate, rate).calculate(trades)
        d[f"net{rate}"] = gross - cost.transaction_cost.to_numpy().reshape(w.shape).sum(
            axis=1
        )
    return pd.DataFrame(d)
