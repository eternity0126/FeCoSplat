from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from .loss import Loss


@dataclass
class LossMseCfg:
    weight: float


@dataclass
class LossMseCfgWrapper:
    mse: LossMseCfg


class LossMse(Loss[LossMseCfg, LossMseCfgWrapper]):
    def forward(
        self,
        prediction: Float[Tensor, "batch view channel height width"],
        target: Float[Tensor, "batch view channel height width"],
        l1_loss: bool = False,
        clamp_large_error: float = 0.0,
    ) -> Float[Tensor, ""]:
        delta = prediction - target

        if clamp_large_error > 0:
            valid_mask = (delta ** 2) < clamp_large_error
            delta = delta[valid_mask]

        if l1_loss:
            return self.cfg.weight * (delta.abs()).mean()
        return self.cfg.weight * (delta**2).mean()
