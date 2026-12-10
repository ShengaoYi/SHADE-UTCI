"""Raw metre-valued geometry and true-east/north -> raster-pixel Jacobian."""
from functools import lru_cache
import numpy as np
from pyproj import CRS, Geod, Transformer


@lru_cache(maxsize=32)
def _projection(wkt):
    crs = CRS.from_wkt(wkt)
    if not crs.is_projected:
        raise ValueError("A projected geometry raster CRS is required")
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def metric_basis(reference, longitude, latitude):
    """Columns/rows per physical metre east and north, including convergence."""
    if reference.crs is None:
        raise ValueError("Geometry raster has no CRS")
    projection = _projection(reference.crs.to_wkt())
    geod = Geod(ellps="WGS84")
    x, y = projection.transform(longitude, latitude)
    origin = (~reference.transform) * (x, y)
    vectors = []
    for azimuth in (90.0, 0.0):
        lon, lat, _ = geod.fwd(longitude, latitude, azimuth, 100.0)
        px, py = projection.transform(lon, lat)
        pixel = (~reference.transform) * (px, py)
        vectors.extend([(pixel[0] - origin[0]) / 100, (pixel[1] - origin[1]) / 100])
    result = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(result).all() or np.linalg.norm(result) < 1e-8:
        raise ValueError("Cannot derive metric solar sampling coordinates")
    return result


def raw_geometry(values, valid, domain):
    """Input order: BuildingHeight, Trees, DEM. Heights must already be metres."""
    support = domain.copy()
    for name in ("BuildingHeight", "Trees", "DEM"):
        support &= valid[name] & np.isfinite(values[name])
    channels = []
    for name in ("BuildingHeight", "Trees", "DEM"):
        array = np.where(support, values[name], 0).astype(np.float32)
        if name != "DEM":
            if np.any(array[support] < -0.1):
                raise ValueError(f"{name}: negative above-ground height")
            array = np.maximum(array, 0)
        channels.append(array)
    channels.append(support.astype(np.float32))
    return channels
