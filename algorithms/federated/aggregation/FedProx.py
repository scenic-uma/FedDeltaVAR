from .FedAvg import FedAvg

class FedProx(FedAvg):
    """
    Federated Proximal (FedProx) strategy. Aggregation is the same as FedAvg;
    the proximal term (mu / 2) * ||w - w_global||^2 is added to the local loss
    during training (FedRNN.fit, when mu > 0).
    """
    pass