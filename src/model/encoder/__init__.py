from .encoder import Encoder
from .encoder_fecosplat import EncoderFeCoSplat, EncoderFeCoSplatCfg

ENCODERS = {
    "fecosplat": EncoderFeCoSplat,
}

EncoderCfg = EncoderFeCoSplatCfg

def get_encoder(cfg: EncoderCfg) -> Encoder:
    return ENCODERS[cfg.name](cfg)
