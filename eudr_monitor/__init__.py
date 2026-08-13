"""
eudr-deforestation-monitor - pixel-level deforestation analysis for the EUDR.

Typical use:

    from eudr_monitor import AOI, SentinelHubAPI, RobustDeforestationDetector

    aoi = AOI.from_center("Rondonia", lon=-63.50, lat=-9.90, size_km=20)
    api = SentinelHubAPI(download_dir="sentinel_data")   # reads CDSE_* env vars
    scenes = api.search(aoi, "2024-06-01", "2024-09-30", cloud_cover_max=5)

See the README for the full pipeline and for what this tool does and does not
establish under Regulation (EU) 2023/1115.
"""

from .api import (
    AOI,
    SentinelAPI,
    SentinelHubAPI,
    SentinelScene,
    VIETNAM_SEASONS,
)
from .detector import DeforestationResult, RobustDeforestationDetector
from .embeddings import EmbeddingResult, PixelFeatureEmbeddings

__version__ = "0.1.0"

__all__ = [
    "AOI",
    "SentinelScene",
    "SentinelAPI",
    "SentinelHubAPI",
    "VIETNAM_SEASONS",
    "DeforestationResult",
    "RobustDeforestationDetector",
    "EmbeddingResult",
    "PixelFeatureEmbeddings",
]
