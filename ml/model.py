"""Model architecture shared by CUDA training and CPU prediction."""

from torch import nn

from prepare_data import FEATURES


HIDDEN_NEURONS = 8


class MLP(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(nn.Linear(len(FEATURES), HIDDEN_NEURONS), nn.ReLU(),
                         nn.Linear(HIDDEN_NEURONS, 1))
