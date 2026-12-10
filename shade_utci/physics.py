"""Differentiable SOLWEIG physical relations used inside the emulator."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch


STEFAN_BOLTZMANN = 5.67051e-8
LONGWAVE_ABSORPTIVITY = 0.95
SOLWEIG_KELVIN_OFFSET = 273.2
_POLYNOMIAL_CACHE = {}


def load_utci_polynomial(path: Path):
    path = Path(path).resolve()
    if path not in _POLYNOMIAL_CACHE:
        if not path.exists():
            raise FileNotFoundError(
                f"UTCI polynomial module not found: {path}. config.SOLWEIG_UTCI_MODULE "
                "should point to shade_utci/solweig_utci.py."
            )
        spec = importlib.util.spec_from_file_location("_solweig_exact_utci", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load UTCI module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _POLYNOMIAL_CACHE[path] = module.utci_polynomial
    return _POLYNOMIAL_CACHE[path]


def tmrt_from_sstr(sstr: torch.Tensor) -> torch.Tensor:
    return torch.pow(
        sstr.clamp_min(1.0) / (LONGWAVE_ABSORPTIVITY * STEFAN_BOLTZMANN), 0.25
    ) - SOLWEIG_KELVIN_OFFSET


def sstr_from_tmrt(tmrt: torch.Tensor) -> torch.Tensor:
    return LONGWAVE_ABSORPTIVITY * STEFAN_BOLTZMANN * torch.pow(
        (tmrt + SOLWEIG_KELVIN_OFFSET).clamp_min(1.0), 4
    )


def vapor_pressure_kpa(air_temperature: torch.Tensor, rh: torch.Tensor) -> torch.Tensor:
    """Exact saturation-vapour-pressure calculation used by SOLWEIG-GPU."""
    tk = air_temperature + 273.15
    coefficients = (
        -2.8365744e3, -6.028076559e3, 1.954263612e1, -2.737830188e-2,
        1.6261698e-5, 7.0229056e-10, -1.8680009e-13, 2.7150305,
    )
    es = coefficients[7] * torch.log(tk)
    for index in range(7):
        es = es + coefficients[index] * torch.pow(tk, index - 2.0)
    es_hpa = torch.exp(es) * 0.01
    return es_hpa * rh.clamp(0.0, 100.0) / 1000.0


def utci_from_forcing(
    tmrt: torch.Tensor,
    air_temperature: torch.Tensor,
    rh: torch.Tensor,
    wind: torch.Tensor,
    polynomial,
) -> torch.Tensor:
    # Evaluate this high-order polynomial in float32 even under AMP.
    tmrt = tmrt.float()
    air_temperature = air_temperature.float()
    rh = rh.float()
    wind = wind.float().clamp(0.5, 17.0)
    pa = vapor_pressure_kpa(air_temperature, rh)
    return polynomial(tmrt - air_temperature, air_temperature, wind, pa)
