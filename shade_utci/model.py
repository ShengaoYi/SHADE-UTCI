"""SHADE-UTCI network: static/dynamic decoupled backbone with exact ground shadow.

Static branch (hour independent, computed once per location):
    normalized building height, canopy height, terrain and the validity mask on the
    896 x 896 context -> five-scale residual encoder (896 ... 56) with dilated context
    mixing, plus a small geometry encoder used by height-aware solar attention (HSA).
    Nothing here sees weather or the sun.
Dynamic branch (per hour):
    * SOLWEIG ground shadow for hours h ... h-3 and its lag features (eight channels)
      -> full-resolution pyramid on the central 512 x 512 region;
    * FiLM at every scale from 25 scalar features and pooled central meteorology;
    * HSA on the cached 1/8 and 1/16 static features.
A single decoder, a full-resolution shadow refinement block, then the output chain:
direct Tmrt -> fixed UTCI polynomial, with absorbed-radiation reconstruction as an
auxiliary task.

`encode_static` / `decode_hour` expose the split for inference caching: one static
pass per location, then one pass per hour.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .height_attention import HeightCrossAttention
from .blocks import DilatedResidualBlock, Down, RadiationClosure, ResidualBlock, Up, _groups
from .physics import load_utci_polynomial, tmrt_from_sstr, utci_from_forcing
from . import shadow_cache
from .solar_shadow import ground_lag_weights

BASE_SCALARS = 16
MORPH_CHANNELS = 3   # normalized BuildingHeight, Trees, DEM (dataset order)


def _zero(module: nn.Module) -> nn.Module:
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)
    return module


class DynamicShadowPyramid(nn.Module):
    """Full-resolution shadow channels -> features at 512, 256, 128, 64, 32."""

    def __init__(self, in_channels: int, widths):
        super().__init__()
        self.stage0 = nn.Sequential(nn.Conv2d(in_channels, widths[0], 3, padding=1), nn.SiLU(),
                                    ResidualBlock(widths[0], widths[0]))
        self.downs = nn.ModuleList()
        for i in range(1, len(widths)):
            layers = [nn.Conv2d(widths[i - 1], widths[i], 3, stride=2, padding=1),
                      nn.GroupNorm(_groups(widths[i]), widths[i]), nn.SiLU()]
            if i <= 2:
                layers.append(ResidualBlock(widths[i], widths[i]))
            self.downs.append(nn.Sequential(*layers))

    def forward(self, x):
        features = [self.stage0(x)]
        for down in self.downs:
            features.append(down(features[-1]))
        return features


class ScaleFusion(nn.Module):
    """static (cropped) + shadow feature, modulated by scalar/weather FiLM."""

    def __init__(self, channels: int):
        super().__init__()
        self.merge = nn.Sequential(nn.Conv2d(channels * 2, channels, 1, bias=False),
                                   nn.GroupNorm(_groups(channels), channels), nn.SiLU())
        self.residual = ResidualBlock(channels, channels)

    def forward(self, static, shadow, gamma, beta):
        x = static + self.merge(torch.cat((static, shadow), 1))
        x = x * (1.0 + gamma) + beta
        return self.residual(x)


class DecoupledShadowUNet(nn.Module):
    # Identifier stored in checkpoints; kept unchanged so released weights load.
    MODEL_TYPE = "DecoupledExactShadow-v7b"

    def __init__(
        self, input_channels: int, scalar_channels: int, variable_names,
        target_stats: dict, utci_module_path, context_size: int = 896,
        target_size: int = 512, base_channels: int = 24,
        scalar_hidden: int = 128, sstr_reference: float = 400.0,
        sstr_log_range: float = 2.0, *, met_channels: int = 9,
        shadow_history_hours: int = 3, trunk_ratio: float = 0.25,
        tree_transmissivity: float = 0.03, height_attention: bool = True,
        hidden: int = 64, heads: int = 4, layers: int = 2,
        ranges=(8., 24., 64., 128., 192.), max_range: float = 384.,
        lateral: float = 4., receiver_height: float = 1.1,
        visibility_weight: float = 0.03,
    ):
        super().__init__()
        del scalar_channels  # the dataset's base count; the model needs the full scalar vector
        if context_size <= target_size or context_size % 16 or target_size % 16:
            raise ValueError("context/target size must be divisible by 16 with context > target")
        if shadow_history_hours < 1:
            raise ValueError("SHADE-UTCI needs at least one hour of shadow history")
        self.context_size, self.target_size = int(context_size), int(target_size)
        self.backbone_channels = int(input_channels)           # base13
        self.met_channels = int(met_channels)
        self.history = int(shadow_history_hours)
        self.trunk_ratio, self.transmissivity = float(trunk_ratio), float(tree_transmissivity)
        self._cached_shadow = None  # set by forward() when the dataset sent cached shadow
        self.use_attention = bool(height_attention)
        self.visibility_weight = float(visibility_weight)
        self.variable_names = list(variable_names)
        self.utci_index = self.variable_names.index("UTCI")
        self.tmrt_index = self.variable_names.index("TMRT")
        self.shadow_index = self.variable_names.index("Shadow")
        self.radiation_indices = [self.variable_names.index(n) for n in ("Kdown", "Kup", "Ldown", "Lup")]
        self.sstr_reference, self.sstr_log_range = float(sstr_reference), float(sstr_log_range)
        means = [float(target_stats[n]["mean"]) for n in self.variable_names]
        stds = [float(target_stats[n]["std"]) for n in self.variable_names]
        self.register_buffer("target_mean", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("target_std", torch.tensor(stds, dtype=torch.float32))
        self.register_buffer("lag_weights", torch.tensor(ground_lag_weights(self.history)),
                             persistent=False)
        self.utci_polynomial = load_utci_polynomial(utci_module_path)

        c = base_channels
        widths = (c, c * 2, c * 4, c * 8, c * 16)
        self.widths = widths
        # ---- static encoder: morphology + valid mask only
        self.stem = ResidualBlock(MORPH_CHANNELS + 1, c)
        self.down1, self.down2 = Down(c, c * 2), Down(c * 2, c * 4)
        self.down3, self.down4 = Down(c * 4, c * 8), Down(c * 8, c * 16)
        self.context_mixer = nn.Sequential(*[DilatedResidualBlock(c * 16, d) for d in (1, 2, 4, 8)])
        if self.use_attention:
            self.geometry_encoder = nn.Sequential(
                nn.Conv2d(4, 16, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(32, hidden, 3, stride=2, padding=1), nn.SiLU(),
                ResidualBlock(hidden, hidden))
            args = dict(geometry_channels=hidden, met_channels=met_channels, hidden=hidden,
                        heads=heads, ranges=ranges, max_range=max_range, lateral=lateral,
                        receiver_height=receiver_height)
            self.attention8 = nn.ModuleList([HeightCrossAttention(c * 8, stride=8, **args)
                                             for _ in range(layers)])
            self.attention16 = nn.ModuleList([HeightCrossAttention(c * 16, stride=16, **args)
                                              for _ in range(layers)])
        # ---- dynamic branch
        self.shadow_channels = (self.history + 1) + 4
        self.shadow_pyramid = DynamicShadowPyramid(self.shadow_channels, widths)
        film_width = 2 * sum(widths)
        self.scalar_film = nn.Sequential(nn.Linear(self.scalar_count, scalar_hidden), nn.SiLU(),
                                         _zero(nn.Linear(scalar_hidden, film_width)))
        self.weather_film = nn.Sequential(nn.Conv2d(met_channels, 64, 1), nn.SiLU(),
                                          _zero(nn.Conv2d(64, film_width, 1)))
        self.fusions = nn.ModuleList([ScaleFusion(w) for w in widths])
        # ---- single centre decoder and output chain
        self.up4, self.up3 = Up(c * 16, c * 8, c * 8), Up(c * 8, c * 4, c * 4)
        self.up2, self.up1 = Up(c * 4, c * 2, c * 2), Up(c * 2, c, c)
        self.shadow_refine = nn.Sequential(ResidualBlock(c + self.shadow_channels, c),
                                           _zero(nn.Conv2d(c, c, 1)))
        self.head = nn.Conv2d(c, len(self.variable_names), 1)
        self.radiation_closure = RadiationClosure(5)

    # ------------------------------------------------------------------ helpers
    @property
    def scalar_count(self) -> int:
        return BASE_SCALARS + 1 + 2 * (self.history + 1)

    @staticmethod
    def _crop(feature, size):
        top = (feature.shape[-2] - size) // 2
        left = (feature.shape[-1] - size) // 2
        return feature[..., top:top + size, left:left + size]

    def _check(self, spatial, scalars, physics_forcing=None):
        if spatial.shape[1] != self.backbone_channels + 4:
            raise ValueError(f"SHADE-UTCI expects base {self.backbone_channels} + 4 raw geometry channels")
        if spatial.shape[-2:] != (self.context_size, self.context_size):
            raise ValueError(f"SHADE-UTCI expects {self.context_size}^2 context")
        if scalars.shape[1] != self.scalar_count:
            raise ValueError(f"SHADE-UTCI expects {self.scalar_count} scalars, got {scalars.shape[1]}")
        if physics_forcing is not None and physics_forcing.shape[-2:] != (self.target_size,) * 2:
            raise ValueError("physics forcing must be the centre target window")

    def _met(self, spatial):
        return spatial[:, MORPH_CHANNELS:MORPH_CHANNELS + self.met_channels]

    def exact_shadow(self, spatial, scalars):
        """(B, K+1, n, n) SOLWEIG ground shadow for hours h..h-K.

        Read from the precomputed cache channel when the dataset supplied it
        (bit-identical, see shadow_cache.py); otherwise ray-marched here.
        """
        if self._cached_shadow is not None:
            altitude = scalars[:, BASE_SCALARS + 1::2].float()
            return shadow_cache.decode(self._cached_shadow, self.history + 1, self.transmissivity), altitude
        raw = spatial[:, self.backbone_channels:self.backbone_channels + 4]
        return shadow_cache.compute(raw, scalars, self.history, self.trunk_ratio, self.transmissivity,
                                    self.context_size, self.target_size)

    # ------------------------------------------------------------------ static
    def encode_static(self, spatial):
        """Hour-independent features; cache per location for multi-hour inference."""
        mask = spatial[:, self.backbone_channels - 1:self.backbone_channels]
        x0 = self.stem(torch.cat((spatial[:, :MORPH_CHANNELS], mask), 1))
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.context_mixer(self.down4(x3))
        static = {"x": (x0, x1, x2, x3, x4)}
        if self.use_attention:
            raw = spatial[:, self.backbone_channels:].float()
            static["geometry"] = self.geometry_encoder(torch.cat((spatial[:, :MORPH_CHANNELS], raw[:, 3:4]), 1))
        return static

    # ------------------------------------------------------------------ dynamic
    def decode_hour(self, static, spatial, scalars, physics_forcing):
        self._check(spatial, scalars, physics_forcing)
        x0, x1, x2, x3, x4 = static["x"]
        aux = {}
        if self.use_attention:
            raw = spatial[:, self.backbone_channels:].float()
            met = self._met(spatial)
            base = scalars[:, :BASE_SCALARS]
            for layer in self.attention8:
                x3, logit, valid, coverage = layer(x3, static["geometry"], raw, met, base)
            for layer in self.attention16:
                x4, logit16, valid16, _ = layer(x4, static["geometry"], raw, met, base)
            size = self.target_size // 8
            aux.update({
                "solar_visibility_logit": self._crop(logit, size)[:, 0],
                "solar_visibility_valid": self._crop(valid, size)[:, 0],
                "solar_visibility_logit16": self._crop(logit16, size // 2)[:, 0],
                "solar_visibility_valid16": self._crop(valid16, size // 2)[:, 0],
                "solar_context_coverage": self._crop(coverage, size)[:, 0],
                "solar_daylight": scalars[:, 4] > 0,
                "solar_visibility_weight": spatial.new_tensor(self.visibility_weight),
            })

        shadow, altitude = self.exact_shadow(spatial, scalars)
        daylight = (altitude[:, :2] > 0).float()[:, :, None, None].expand(-1, -1, *shadow.shape[-2:])
        lagged = (shadow * self.lag_weights[None, :, None, None]).sum(1, keepdim=True)
        change = shadow[:, :1] - shadow[:, 1:2]
        channels = torch.cat((shadow, lagged, change, daylight), 1).to(x0.dtype)
        shadow_features = self.shadow_pyramid(channels)               # 512..32

        film = self.scalar_film(scalars.float())[:, :, None, None]
        met_centre = self._crop(self._met(spatial), self.target_size)
        weather = self.weather_film(F.adaptive_avg_pool2d(met_centre, self.target_size // 16))
        sizes = [self.target_size // (2 ** k) for k in range(5)]
        fused, offset = [], 0
        for k, (feature, shade, width, size) in enumerate(zip((x0, x1, x2, x3, x4), shadow_features,
                                                              self.widths, sizes)):
            g = film[:, offset:offset + 2 * width]
            w = F.interpolate(weather[:, offset:offset + 2 * width], size=(size, size),
                              mode="bilinear", align_corners=False)
            gamma, beta = (g + w).chunk(2, 1)
            fused.append(self.fusions[k](self._crop(feature, size), shade, gamma, beta))
            offset += 2 * width
        x = self.up4(fused[4], fused[3])
        x = self.up3(x, fused[2])
        x = self.up2(x, fused[1])
        x = self.up1(x, fused[0])
        x = x + self.shadow_refine(torch.cat((x, channels.to(x.dtype)), 1))
        direct = self.head(x).float()
        prediction, outputs = self._outputs(direct, physics_forcing)
        outputs.update(aux)
        outputs["exact_shadow"] = shadow[:, 0]
        outputs["exact_shadow_lagged"] = lagged[:, 0]
        return prediction, outputs

    def forward(self, spatial, scalars, physics_forcing):
        spatial, self._cached_shadow = shadow_cache.split_channel(
            spatial, self.backbone_channels + 4, self.context_size, self.target_size)
        try:
            self._check(spatial, scalars, physics_forcing)
            return self.decode_hour(self.encode_static(spatial), spatial, scalars, physics_forcing)
        finally:
            self._cached_shadow = None

    # ------------------------------------------------------------------ outputs
    def _outputs(self, direct, physics_forcing):
        radiation = torch.stack([direct[:, i] * self.target_std[i] + self.target_mean[i]
                                 for i in self.radiation_indices], 1)
        s = self.shadow_index
        shadow = (direct[:, s] * self.target_std[s] + self.target_mean[s]).clamp(0.0, 1.0)
        closure_inputs = torch.cat((
            radiation.detach() / radiation.new_tensor([1000.0, 300.0, 600.0, 600.0])[None, :, None, None],
            shadow.detach()[:, None]), 1)
        log_sstr = math.log(self.sstr_reference) + self.sstr_log_range * torch.tanh(
            self.radiation_closure(closure_inputs))
        sstr = torch.exp(log_sstr.float())
        t, u = self.tmrt_index, self.utci_index
        tmrt = direct[:, t] * self.target_std[t] + self.target_mean[t]
        ta, rh, wind = (physics_forcing[:, i].float() for i in range(3))
        utci = utci_from_forcing(tmrt, ta, rh, wind, self.utci_polynomial)
        prediction = direct.clone()
        prediction[:, t] = (tmrt - self.target_mean[t]) / self.target_std[t]
        prediction[:, u] = (utci - self.target_mean[u]) / self.target_std[u]
        return prediction, {
            "sstr": sstr, "log_sstr": log_sstr, "direct_prediction": direct,
            "tmrt_direct": tmrt, "utci_direct_hint": direct[:, u] * self.target_std[u] + self.target_mean[u],
            "tmrt_physics": tmrt_from_sstr(sstr), "utci_physics": utci,
            "radiation_components": radiation, "radiation_closure_inputs": closure_inputs,
            "shadow_probability": shadow,
        }


# Public name.
SHADEUTCI = DecoupledShadowUNet
