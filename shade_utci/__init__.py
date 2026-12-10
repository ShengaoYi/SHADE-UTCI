"""SHADE-UTCI: Shadow-Hybrid Attention-Decoupled Emulator for the Universal Thermal Climate Index."""

__version__ = "1.0.0"
__all__ = ["build_model", "DecoupledShadowUNet", "SHADEUTCI", "SolweigPatchDataset"]


def __getattr__(name):
    if name == "build_model":
        from .factory import build_model
        return build_model
    if name in {"DecoupledShadowUNet", "SHADEUTCI"}:
        from . import model
        return getattr(model, name)
    if name == "SolweigPatchDataset":
        from .dataset import SolweigPatchDataset
        return SolweigPatchDataset
    raise AttributeError(name)
