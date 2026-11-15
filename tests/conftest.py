import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from xai_aml.common import load_config, seed_everything


@pytest.fixture
def config():
    cfg = load_config()
    cfg["model"]["hidden_dim"] = 8
    cfg["model"]["layers"] = 2
    seed_everything(42)
    return cfg


@pytest.fixture
def context():
    # Deux virements 0→1, un voisin connecté et un compte situé deux sauts plus loin.
    return Data(
        x=torch.tensor([[1., 1.], [1., 1.], [1., 0.], [1., 0.]]),
        edge_index=torch.tensor([[0, 0, 1, 2, 3], [1, 1, 2, 3, 1]]),
        edge_attr=torch.tensor([[0., 1., 0., 0., 1., 0.],
                                [0., 4., 0., 0., 0., 1.],
                                [1., 2., 1., 1., 1., 0.],
                                [2., 0., 0., 1., 1., 0.],
                                [3., 1., 2., 0., 0., 1.]]),
        y=torch.tensor([1, 0, 0, 1, 0]), target_pos=torch.tensor([0]),
    )


@pytest.fixture
def transactions():
    rows = []
    for i, split in enumerate(["train", "train", "validation", "test"]):
        u, v = ("A", "B") if i < 2 else ("B", "C")
        rows.append({"tx_id": f"fixture:{i}", "source_row": i,
                     "source": "1:" + u, "target": "1:" + v,
                     "from_bank": "1", "from_account": u, "to_bank": "1", "to_account": v,
                     "timestamp": 1662000000 + i * 3600, "amount_received": 10. + i,
                     "amount_paid": 10. + i, "receiving_currency": "USD" if i < 3 else "EUR",
                     "payment_currency": "USD", "payment_format": "ACH",
                     "label": i % 2, "split": split})
    return pd.DataFrame(rows)
