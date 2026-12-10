"""Metric, height-aware sparse solar cross-attention (not an exact ray tracer)."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def sample_pixels(values, dx, dy):
    """dx/dy may vary per receiver. Coordinate and height arithmetic stay FP32."""
    b, _, h, w = values.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=values.device),
        torch.linspace(-1, 1, w, device=values.device), indexing="ij",
    )
    grid = torch.stack((xx, yy), -1)[None].expand(b, -1, -1, -1).clone()
    grid[..., 0] += dx.float() * (2 / max(w - 1, 1))
    grid[..., 1] += dy.float() * (2 / max(h - 1, 1))
    return F.grid_sample(values.float(), grid, mode="bilinear",
                         padding_mode="zeros", align_corners=True)


def metric_heights(raw, stride, receiver_height):
    building, tree, dem, mask = raw.float().split(1, 1)
    valid = F.avg_pool2d(mask, stride) > 0.999
    # Max top elevation conservatively retains small tall objects at this scale.
    btop = F.max_pool2d(dem + building, stride)
    ttop = F.max_pool2d(dem + tree, stride)
    receiver = F.avg_pool2d(dem, stride) + receiver_height
    bp = (F.max_pool2d(building, stride) > 0.1).float()
    tp = (F.max_pool2d(tree, stride) > 0.1).float()
    return torch.cat((btop, ttop, receiver, bp, tp, valid.float()), 1)


class HeightCrossAttention(nn.Module):
    def __init__(self, channels, geometry_channels, met_channels, hidden=64,
                 heads=4, stride=8, ranges=(8., 24., 64., 128., 192.),
                 max_range=384., lateral=4., receiver_height=1.1):
        super().__init__()
        if hidden % heads:
            raise ValueError("attention hidden size must be divisible by heads")
        self.heads, self.dim = heads, hidden // heads
        self.stride, self.ranges = stride, tuple(float(d) for d in ranges)
        self.max_range, self.lateral, self.receiver_height = max_range, lateral, receiver_height
        self.count = len(self.ranges) + 3  # three height/altitude-adaptive references
        self.query = nn.Conv2d(channels + met_channels, hidden, 1)
        self.solar_query = nn.Linear(12, hidden)
        self.key = nn.Conv2d(geometry_channels, hidden, 1)
        self.value = nn.Conv2d(geometry_channels, hidden, 1)
        self.offset = nn.Conv2d(hidden, 2 * self.count, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.geometry_bias = nn.Sequential(nn.Conv2d(7, 32, 1), nn.SiLU(),
                                           nn.Conv2d(32, heads, 1))
        self.visibility = nn.Sequential(nn.Conv2d(hidden * 2, 32, 1), nn.SiLU(),
                                        nn.Conv2d(32, 1, 1))
        self.output = nn.Sequential(nn.Conv2d(hidden * 2 + 1, hidden, 1), nn.SiLU(),
                                    nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, feature, geometry, raw, met, scalars):
        b, _, h, w = feature.shape
        geometry = F.adaptive_avg_pool2d(geometry, (h, w))
        met = F.interpolate(met, (h, w), mode="bilinear", align_corners=False)
        q = self.query(torch.cat((feature, met), 1))
        q = q + self.solar_query(scalars[:, :12])[:, :, None, None]
        k, v = self.key(geometry), self.value(geometry)
        offsets = self.offset(F.silu(q)).float().tanh()
        heights = metric_heights(raw, self.stride, self.receiver_height)
        sin_alt = scalars[:, 4].float()
        cos_alt = scalars[:, 5].float().clamp_min(0.03)
        tan_alt = (sin_alt.clamp_min(0) / cos_alt).clamp_min(0.03)
        # True east/north expressed in local raster columns/rows per metre.
        east = scalars[:, 12:14].float()
        north = scalars[:, 14:16].float()
        direction = east * scalars[:, 6:7] + north * scalars[:, 7:8]
        lateral = east * scalars[:, 7:8] - north * scalars[:, 6:7]
        height_extent = (raw[:, :2].float() * raw[:, 3:4]).flatten(1).amax(1).clamp(2, 150)
        distances = [torch.full_like(sin_alt, d) for d in self.ranges]
        distances += [(height_extent * fraction / tan_alt).clamp(2, self.max_range)
                      for fraction in (0.25, 0.5, 1.0)]
        qheads = q.float().reshape(b, self.heads, self.dim, h, w)
        # Local token ensures finite softmax even if all directional rays exit halo.
        local_score = (qheads * k.float().reshape_as(qheads)).sum(2) / math.sqrt(self.dim)
        scores, values, available_rays = [local_score], [v.float()], []
        for i, distance in enumerate(distances):
            along = (distance[:, None, None] * (1 + 0.15 * offsets[:, 2*i])).clamp(0, self.max_range)
            across = self.lateral * offsets[:, 2*i + 1]
            dx = (along * direction[:, 0, None, None] + across * lateral[:, 0, None, None]) / self.stride
            dy = (along * direction[:, 1, None, None] + across * lateral[:, 1, None, None]) / self.stride
            sampled = sample_pixels(torch.cat((k, v, heights), 1), dx, dy)
            key, value, ray = torch.split(sampled, (k.shape[1], v.shape[1], 6), 1)
            # Along-ray vertical rise: lateral offset does not change projected distance.
            rise = along[:, None] * tan_alt[:, None, None, None]
            cb = (ray[:, 0:1] - heights[:, 2:3] - rise).clamp(-200, 200) / 20
            ct = (ray[:, 1:2] - heights[:, 2:3] - rise).clamp(-200, 200) / 20
            bias_input = torch.cat((
                cb, ct, along[:, None] / self.max_range, ray[:, 3:5],
                sin_alt[:, None, None, None].expand(-1, 1, h, w),
                cos_alt[:, None, None, None].expand(-1, 1, h, w),
            ), 1)
            score = (qheads * key.reshape_as(qheads)).sum(2) / math.sqrt(self.dim)
            score = score + self.geometry_bias(bias_input).float()
            available = ray[:, 5:6] > 0.999
            score = score.masked_fill(~available, -1e4)
            scores.append(score)
            values.append(value)
            available_rays.append(available.float())
        weights = torch.softmax(torch.stack(scores, 2), 2)
        context = sum(value.reshape_as(qheads) * weights[:, :, i:i+1]
                      for i, value in enumerate(values)).reshape(b, -1, h, w)
        logit = self.visibility(torch.cat((q.float(), context), 1)).float()
        visible = torch.sigmoid(logit)
        transport = self.output(torch.cat((q.float(), context * visible, visible), 1))
        valid = heights[:, 5:6] > 0.999
        daylight = (sin_alt > 0)[:, None, None, None]
        coverage = torch.stack(available_rays).mean(0)
        return feature + transport * valid * daylight, logit, valid, coverage
