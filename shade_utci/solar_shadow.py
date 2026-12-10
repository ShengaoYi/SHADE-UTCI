"""Batched, receiver-cropped port of SOLWEIG-GPU ground shadow casting.

Mirrors ``shadowingfunction_wallheight_23`` in SOLWEIG-GPU/solweig_gpu/solweig.py
(building shadow ``sh``, vegetation shadow ``vegsh``) and the combination
``shadow = sh - (1 - vegsh) * (1 - psi)`` used for the Shadow output. Wall
illumination outputs are not needed for ground receivers and are omitted.

Differences from the original, all deliberate:
* Many (sample, hour) problems are marched together; each has its own sun.
* Only receivers inside a centre crop are evaluated, sources come from the
  whole context window.
* Sources outside the window or outside the valid geometry support cannot
  occlude (SOLWEIG fills the outside with 0 m; its tile is larger than our
  896 window, so "unknown" is the closer analogue there).
* The march stops once the ray has risen above every possible occluder. Later
  SOLWEIG steps cannot change ``sh`` or ``vegsh`` (see ``_bound``), so the
  result is identical while low-sun loops end much earlier.
"""
from __future__ import annotations

import math

import torch

_FAR = 1.0e9
GROUND_LAG_DECAY_PER_DAY = 33.27  # TsWaveDelay_2015a: weight = exp(-33.27 * dt[days])


def ground_lag_weights(history_hours: int) -> list[float]:
    """Weights of shadow(h), shadow(h-1), ... in SOLWEIG's 1 h surface delay.

    TsWaveDelay keeps ``w = exp(-33.27/24) ~= 0.25`` of the previous delayed
    state each hour. Unrolling the recursion over ``history_hours`` steps and
    giving the remainder to the oldest term keeps the weights summing to 1.
    """
    w = math.exp(-GROUND_LAG_DECAY_PER_DAY / 24.0)
    weights = [(1.0 - w) * w ** k for k in range(history_hours)]
    weights.append(w ** history_hours)
    return weights


def _steps(azimuth, index):
    """SOLWEIG's integer (row, col) shift and path-length factor at a step."""
    sin_a, cos_a, tan_a = torch.sin(azimuth), torch.cos(azimuth), torch.tan(azimuth)
    quarter = math.pi / 4
    steep = ((azimuth >= quarter) & (azimuth < 3 * quarter)) | (
        (azimuth >= 5 * quarter) & (azimuth < 7 * quarter))
    dy = torch.where(steep, torch.sign(sin_a) * index,
                     torch.sign(sin_a) * torch.round(index * tan_a).abs())
    dx = torch.where(steep, -torch.sign(cos_a) * torch.round(index / tan_a).abs(),
                     -torch.sign(cos_a) * index)
    ds = torch.where(steep, (1.0 / sin_a).abs(), (1.0 / cos_a).abs())
    return dx, dy, ds


@torch.no_grad()
def solweig_ground_shadow(
    dsm: torch.Tensor, vegdem: torch.Tensor, vegdem2: torch.Tensor,
    support: torch.Tensor, altitude_deg: torch.Tensor, azimuth_deg: torch.Tensor,
    pixel_size_m: torch.Tensor, receiver_offset: int, receiver_size: int,
    transmissivity: float = 0.03,
):
    """Return (shadow, sh, vegsh) for the centre receivers, each (P, n, n).

    dsm/vegdem/vegdem2: (P, H, W) absolute metres (ground+building, canopy top,
    trunk-zone top). support: (P, H, W) bool valid geometry. Angles in degrees,
    azimuth clockwise from grid north, pixel size in metres. Night problems
    (altitude <= 0) return zeros, as SOLWEIG writes for night hours.
    Output follows SOLWEIG: 1 sunlit, 0 building shadow, psi under canopy.
    """
    if dsm.dim() != 3 or dsm.shape != vegdem.shape or dsm.shape != vegdem2.shape:
        raise ValueError("dsm, vegdem, vegdem2 must share shape (P, H, W)")
    problems, height, width = dsm.shape
    o, n = int(receiver_offset), int(receiver_size)
    if o < 0 or o + n > height or o + n > width:
        raise ValueError("receiver crop lies outside the context window")
    device = dsm.device
    dsm, vegdem, vegdem2 = dsm.float(), vegdem.float(), vegdem2.float()
    support = support.bool()

    sources = torch.stack((
        torch.where(support, dsm, -_FAR),
        torch.where(support, vegdem, -_FAR),
        torch.where(support, vegdem2, -_FAR),
    ), 1).reshape(problems, 3, height * width)
    crop = (slice(None), slice(o, o + n), slice(o, o + n))
    receiver_valid = support[crop]
    a = torch.where(receiver_valid, dsm[crop], _FAR)
    trunk_top = vegdem2[crop]

    altitude = altitude_deg.float().to(device)
    azimuth = torch.deg2rad(azimuth_deg.float().to(device))
    azimuth = torch.where(azimuth == 0, torch.full_like(azimuth, 1e-12), azimuth)
    tan_alt_scaled = torch.tan(torch.deg2rad(altitude.clamp(-89.0, 89.9))) * pixel_size_m.float().to(device)
    day = altitude > 0
    # Highest source minus lowest valid receiver: once dz exceeds this, no
    # source can be above any receiver, so further steps are no-ops.
    top = torch.maximum(torch.where(support, dsm, -_FAR).flatten(1).amax(1),
                        torch.where(support, vegdem, -_FAR).flatten(1).amax(1))
    floor = torch.where(receiver_valid, a, torch.full_like(a, _FAR)).flatten(1).amin(1)
    bound = torch.where(receiver_valid.flatten(1).any(1), top - floor, torch.full_like(top, -1.0))

    f = a.clone()
    sh = torch.zeros_like(a, dtype=torch.bool)
    vegsh = torch.zeros_like(a)
    rows = torch.arange(o, o + n, device=device)
    cols = torch.arange(o, o + n, device=device)
    limit = max(height, width)
    index = 1
    while True:
        step = torch.tensor(float(index), device=device)
        dx, dy, ds = _steps(azimuth, step)
        dz = ds * index * tan_alt_scaled
        active = day & (dx.abs() < limit) & (dy.abs() < limit)
        active &= (dz <= bound) | (index == 1)
        if not bool(active.any()):
            break
        ids = active.nonzero(as_tuple=True)[0]
        r = rows[None, :] + dx[ids, None].long()
        c = cols[None, :] + dy[ids, None].long()
        inside = ((r >= 0) & (r < height))[:, :, None] & ((c >= 0) & (c < width))[:, None, :]
        flat = (r.clamp(0, height - 1)[:, :, None] * width + c.clamp(0, width - 1)[:, None, :])
        flat = flat.reshape(len(ids), 1, n * n).expand(-1, 3, -1)
        gathered = torch.gather(sources[ids], 2, flat).reshape(len(ids), 3, n, n)
        shifted = torch.where(inside[:, None], gathered - dz[ids, None, None, None],
                              torch.full_like(gathered, -_FAR))
        temp, tveg, tveg2 = shifted.unbind(1)
        a_i = a[ids]

        f_i = torch.maximum(f[ids], temp)
        sh_i = f_i > a_i
        veg2 = (tveg > a_i).float() - (tveg2 > a_i).float()
        veg_i = torch.maximum(vegsh[ids], veg2)
        veg_i = torch.where(veg_i * sh_i.float() > 0, torch.zeros_like(veg_i), veg_i)
        if index == 1:
            first = tveg - temp
            first = torch.where(first <= 0, torch.full_like(first, 1000.0), first)
            veg_i = torch.where(first < dz[ids, None, None], torch.ones_like(veg_i), veg_i)
            veg_i = veg_i * (trunk_top[ids] > a_i).float()
        f[ids], sh[ids], vegsh[ids] = f_i, sh_i, veg_i
        index += 1

    sunlit = 1.0 - sh.float()
    veg_open = 1.0 - (vegsh > 0).float()
    shadow = sunlit - (1.0 - veg_open) * (1.0 - float(transmissivity))
    night = ~day[:, None, None]
    zeros = torch.zeros_like(shadow)
    return (torch.where(night, zeros, shadow), torch.where(night, zeros, sunlit),
            torch.where(night, zeros, veg_open))


def geometry_from_raw(raw: torch.Tensor, trunk_ratio: float = 0.25):
    """raw = (B, 4, H, W): BuildingHeight, Trees, DEM (metres), support mask.

    Mirrors SOLWEIG-GPU utci_process: a = DEM + building, vegdem = tree + DEM,
    vegdem2 = trunk_ratio * tree + DEM, negative tree heights clipped to 0.
    """
    building, tree, dem, support = raw.float().unbind(1)
    tree = tree.clamp_min(0.0)
    return dem + building, tree + dem, tree * float(trunk_ratio) + dem, support > 0.5
