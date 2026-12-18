"""The one change to LeWAM's model for our environments: frames smaller than 224 pixels are upsampled to 224.

Why: LeWAM's default encoder (resnet18dp, Diffusion Policy's ResNet18) center/random-crops every frame to 202 pixels
in code. Our Scene and AntMaze frames are 64 pixels. Upsampling (bilinear) to 224 keeps their encoder, crop and
feature-map size unchanged; the information is the 64-pixel frame either way. Frames of 224 pixels or more are not
touched, so for Push-T, FourRoom, Cube and Reacher this module changes nothing.

Imported (for its side effect) by train_lewam_ours.py and eval_lewam_on_hjepa_tasks.py, so training and evaluation
see the same input path. The patch is applied in memory; the LeWAM repository is not edited.
"""
import torch.nn.functional as F

from lewam.models import encoders

MIN_SIDE = 224
def _patch(cls):
    """Same rule for the ViT-tiny encoder (used by the GCBC baseline, Dec 9): inputs under 224 px are upsampled first."""
    if getattr(cls, "_lewam_ours_patched", False):
        return
    orig = cls.features

    def features(self, pixels):
        if pixels.shape[-1] < MIN_SIDE or pixels.shape[-2] < MIN_SIDE:
            pixels = F.interpolate(pixels, size=(MIN_SIDE, MIN_SIDE), mode="bilinear", align_corners=False)
        return orig(self, pixels)

    cls.features = features
    cls._lewam_ours_patched = True


_patch(encoders.ResNetEncoder)
_patch(encoders.ViTEncoder)

# The ViT is built for the upsampled size, so its position embeddings match the 224-px input (16 x 16 patches of 14).
from lewam.models import lewam as _lewam_model  # noqa: E402

if not getattr(_lewam_model, "_lewam_ours_patched", False):
    _build_encoder = _lewam_model.build_encoder

    def _build_encoder_ours(backbone, output_dim, proj_hidden, size="tiny", img_size=224, checkpoint=None):
        if backbone == "vit":
            img_size = max(int(img_size), MIN_SIDE)
        return _build_encoder(backbone, output_dim, proj_hidden, size=size, img_size=img_size, checkpoint=checkpoint)

    _lewam_model.build_encoder = _build_encoder_ours
    _lewam_model._lewam_ours_patched = True
