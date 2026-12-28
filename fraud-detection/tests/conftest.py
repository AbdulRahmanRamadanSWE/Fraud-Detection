import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_frame():
    rng = np.random.default_rng(7)
    n = 160
    amount = rng.lognormal(mean=3, sigma=1, size=n)
    country = rng.choice(["PS", "US", "GB"], size=n)
    fraud = (amount > np.quantile(amount, 0.85)).astype(int)
    return pd.DataFrame(
        {"id": np.arange(n), "amount": amount, "country": country, "is_fraud": fraud}
    )
