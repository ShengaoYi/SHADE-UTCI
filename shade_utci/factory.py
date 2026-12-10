"""Build SHADE-UTCI from config.py (the only construction path; train, evaluate and predict use it)."""
import hashlib
import json

from .model import DecoupledShadowUNet


def build_model(config, dataset, target_stats):
    """SHADE-UTCI with the configuration of the paper.

    The MODEL_TYPE suffix is a hash of the architecture settings; a checkpoint only loads
    into a model built with the same settings.
    """
    if config.MORPHOLOGY_VARIABLES != ["BuildingHeight", "Trees", "DEM"]:
        raise ValueError("SHADE-UTCI requires BuildingHeight, Trees, DEM in this order")
    if not config.ADD_VALID_MASK_CHANNEL:
        raise ValueError("SHADE-UTCI requires ADD_VALID_MASK_CHANNEL=True")
    extra = dict(
        met_channels=len(config.MET_VARIABLES) + int("Wd" in config.MET_VARIABLES),
        shadow_history_hours=config.V7_SHADOW_HISTORY_HOURS,
        trunk_ratio=config.V7_TRUNK_RATIO,
        tree_transmissivity=config.V7_TREE_TRANSMISSIVITY,
        height_attention=bool(config.V7B_HEIGHT_ATTENTION),
        hidden=config.SOLAR_GEOMETRY_HIDDEN,
        heads=config.SOLAR_ATTENTION_HEADS, layers=config.SOLAR_ATTENTION_LAYERS,
        ranges=config.SOLAR_QUERY_RANGES_METRES,
        max_range=config.SOLAR_MAX_RANGE_METRES,
        lateral=config.SOLAR_MAX_LATERAL_METRES,
        receiver_height=config.SOLAR_RECEIVER_HEIGHT_METRES,
        visibility_weight=config.SOLAR_VISIBILITY_LOSS_WEIGHT,
    )
    instance = DecoupledShadowUNet(
        dataset.input_channels, dataset.scalar_channels, config.TARGET_VARIABLES,
        target_stats, config.SOLWEIG_UTCI_MODULE, config.CONTEXT_SIZE, config.PATCH_SIZE,
        config.BASE_CHANNELS, config.SCALAR_HIDDEN_DIM, config.SSTR_REFERENCE_W_M2,
        config.SSTR_LOG_RANGE, **extra,
    )
    if not extra["height_attention"]:
        instance.MODEL_TYPE += "-noattn"
    signature = json.dumps(extra, sort_keys=True)
    instance.MODEL_TYPE += ":" + hashlib.sha256(signature.encode()).hexdigest()[:12]
    return instance
