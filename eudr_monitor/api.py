"""
Copernicus Data Space Ecosystem (CDSE) access layer for Sentinel-2 L2A.

Two independent clients live here.

SentinelHubAPI
    Sentinel Hub *Process API* hosted on CDSE. Requests only the pixels inside
    an area of interest, at a chosen ground resolution, and returns them as a
    GeoTIFF. A 20 km x 20 km, 5-band, 20 m stack is 985 x 999 pixels, i.e.
    about 20 MB of float32 per date, instead of the ~1 GB of a full Sentinel-2
    granule. Authenticates with an OAuth2 client-credentials grant. This is
    the client the notebook uses.

SentinelAPI
    OData catalogue search plus full-granule ZIP download from the CDSE
    zipper endpoint, with helpers to locate and window-read JP2 band files.
    Authenticates with the resource-owner password grant.

No credentials are stored in this repository. When credentials are not passed
explicitly, both clients read them from the environment:

    SentinelHubAPI  ->  CDSE_CLIENT_ID, CDSE_CLIENT_SECRET
    SentinelAPI     ->  CDSE_USERNAME, CDSE_PASSWORD

See .env.example and the README for how to create an OAuth client at
https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings

Cost note: every Process API request consumes CDSE Processing Units against
the account's monthly quota. A 20 km AOI at 20 m is 985 x 999 pixels; with 5
bands as float32 that is 985 * 999 * 5 * 4 B = 19.7 MB of raster per date,
before any GeoTIFF compression the server applies. Quotas and the PU formula
are documented at
https://documentation.dataspace.copernicus.eu/Quotas.html

VIETNAM_SEASONS encodes the monsoon calendar of the Vietnamese Central
Highlands and is consumed by SentinelHubAPI.search_seasonal(). It is a
region-specific lookup, not a general-purpose season model.

Limitations
    - OAuth2 tokens expire after about 10 minutes; both clients refresh at 8.
    - L2A (atmospherically corrected) products only.
    - Bounding boxes are built in WGS84 with a flat 111 km/degree
      approximation, which is adequate for AOIs of a few tens of kilometres
      but not for large or high-latitude areas.
"""

import os
import math
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import requests

__all__ = [
    "SentinelScene",
    "AOI",
    "SentinelAPI",
    "SentinelHubAPI",
    "VIETNAM_SEASONS",
]


def _safe_print(msg: str, end: str = "\n", flush: bool = False) -> None:
    """print() that survives a non-UTF-8 console.

    The progress messages below contain emoji and box-drawing characters.
    On a Windows console using cp1252 a plain print() of those raises
    UnicodeEncodeError and aborts a running download loop, so unprintable
    characters are replaced instead. Every print() in this module that can
    emit a non-ASCII character goes through here; ASCII-only table rows do
    not need to.

    end and flush are passed through so that in-place progress output
    (end="", flush=True) keeps working.
    """
    try:
        print(msg, end=end, flush=flush)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(
            msg.encode(encoding, errors="replace").decode(encoding, errors="replace"),
            end=end,
            flush=flush,
        )


def _require_env(name: str, purpose: str) -> str:
    """Read a required credential from the environment or fail loudly."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing credential: environment variable {name} is not set.\n"
            f"It is needed for {purpose}.\n"
            "This repository ships no credentials. Create a free account at "
            "https://dataspace.copernicus.eu, then create an OAuth client at "
            "https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings "
            "and set CDSE_CLIENT_ID and CDSE_CLIENT_SECRET.\n"
            "Copy .env.example to .env and fill it in, or export the variables "
            "in your shell before starting Python."
        )
    return value


# ══════════════════════════════════════════════════════════════════════════════
# VIETNAM CENTRAL HIGHLANDS SEASONAL INFO
# ══════════════════════════════════════════════════════════════════════════════

VIETNAM_SEASONS = {
    "dry": {
        "months": [11, 12, 1, 2, 3, 4],
        "description": "Dry Season - Best for satellite imagery",
        "typical_cloud": "5-20%",
        "notes": "Nov-Feb: Cool/clear. Mar-Apr: Hot, still clear before monsoon."
    },
    "wet": {
        "months": [5, 6, 7, 8, 9, 10],
        "description": "Wet/Monsoon Season - Challenging for optical imagery", 
        "typical_cloud": "40-90%",
        "notes": "May-Jun: Onset. Jul-Sep: Peak monsoon. Oct: Transition."
    },
    "early_dry": {
        "months": [11, 12, 1, 2],
        "description": "Early Dry Season - Optimal conditions",
        "typical_cloud": "5-15%",
        "notes": "Best period: cooler, stable, minimal cloud cover."
    },
    "late_dry": {
        "months": [3, 4],
        "description": "Late Dry Season - Hot but clear",
        "typical_cloud": "10-25%",
        "notes": "Still good, increasing heat, occasional pre-monsoon clouds."
    },
    "transition": {
        "months": [4, 5, 10, 11],
        "description": "Transition periods between seasons",
        "typical_cloud": "20-50%",
        "notes": "Variable conditions, some clear windows possible."
    }
}


# ══════════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SentinelScene:
    """Represents a Sentinel-2 scene."""
    id: str
    name: str
    date: str
    cloud_cover: float
    size_mb: float
    online: bool
    bbox: Tuple[float, float, float, float] = None
    tile_id: str = None
    
    def __repr__(self):
        return f"SentinelScene({self.date}, {self.cloud_cover:.1f}% cloud, {self.size_mb:.0f}MB)"


@dataclass 
class AOI:
    """Area of Interest for analysis."""
    name: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    
    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.min_lon + self.max_lon) / 2, (self.min_lat + self.max_lat) / 2)
    
    @property
    def size_km(self) -> Tuple[float, float]:
        width = (self.max_lon - self.min_lon) * 111
        height = (self.max_lat - self.min_lat) * 111
        return (width, height)
    
    @classmethod
    def from_center(cls, name: str, lon: float, lat: float, size_km: float):
        """Create AOI from center point and size in km."""
        half = (size_km / 2) / 111
        return cls(name, lon - half, lat - half, lon + half, lat + half)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN API CLASS
# ══════════════════════════════════════════════════════════════════════════════

class SentinelAPI:
    """
    Full-granule Sentinel-2 access via the CDSE OData catalogue.

    Handles authentication, searching, downloading, and band loading.

    Credentials: pass ``username``/``password`` explicitly, or leave them at
    ``None`` and set ``CDSE_USERNAME`` / ``CDSE_PASSWORD`` in the environment.
    Nothing is stored in this repository.
    """

    # API Endpoints
    TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    DOWNLOAD_URL = "https://zipper.dataspace.copernicus.eu/odata/v1/Products"

    def __init__(
        self,
        username: Optional[str] = None,
        password: Optional[str] = None,
        download_dir: Union[str, Path] = "sentinel_data",
        verbose: bool = True
    ):
        self.username = username or _require_env(
            "CDSE_USERNAME", "the CDSE OData catalogue and download endpoints"
        )
        self.password = password or _require_env(
            "CDSE_PASSWORD", "the CDSE OData catalogue and download endpoints"
        )
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self._token = None
        self._token_time = None
    
    def _log(self, msg: str):
        if self.verbose:
            _safe_print(msg)
    
    # ──────────────────────────────────────────────────────────────────────────
    # AUTHENTICATION
    # ──────────────────────────────────────────────────────────────────────────
    
    def authenticate(self) -> str:
        """Get or refresh access token (auto-refreshes if >8 min old)."""
        if self._token and self._token_time:
            age = (datetime.now() - self._token_time).seconds
            if age < 480:
                return self._token
        
        self._log("🔐 Authenticating...")
        
        response = requests.post(self.TOKEN_URL, data={
            # "cdse-public" is the public, documented client identifier of the
            # CDSE identity service. It is not a secret.
            "client_id": "cdse-public",
            "grant_type": "password",
            "username": self.username,
            "password": self.password,
        }, timeout=30)
        
        if response.status_code == 401:
            raise RuntimeError(
                "Authentication failed (HTTP 401) for the CDSE OData endpoint - "
                "check CDSE_USERNAME and CDSE_PASSWORD."
            )
        response.raise_for_status()
        
        self._token = response.json()["access_token"]
        self._token_time = datetime.now()
        self._log("✅ Authenticated")
        return self._token
    
    # ──────────────────────────────────────────────────────────────────────────
    # SEARCH
    # ──────────────────────────────────────────────────────────────────────────
    
    def search(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        start_date: str,
        end_date: str,
        cloud_cover_max: int = 5,
        max_results: int = 100,
        product_type: str = "S2MSI2A"
    ) -> List[SentinelScene]:
        """
        Search for Sentinel-2 scenes.
        
        Args:
            aoi: AOI object or bbox tuple (min_lon, min_lat, max_lon, max_lat)
            start_date: Start date "YYYY-MM-DD"
            end_date: End date "YYYY-MM-DD"  
            cloud_cover_max: Maximum cloud cover % (default 5)
            max_results: Max scenes to return
            product_type: "S2MSI2A" (L2A) or "S2MSI1C" (L1C)
            
        Returns:
            List of SentinelScene objects sorted by cloud cover (lowest first)
        """
        bbox = aoi.bbox if isinstance(aoi, AOI) else aoi
        
        self._log(f"\n🔍 Searching Sentinel-2 scenes...")
        self._log(f"   📍 BBox: {bbox}")
        self._log(f"   📅 Period: {start_date} to {end_date}")
        self._log(f"   ☁️ Max cloud: {cloud_cover_max}%")
        
        min_lon, min_lat, max_lon, max_lat = bbox
        footprint = f"POLYGON(({min_lon} {min_lat},{max_lon} {min_lat},{max_lon} {max_lat},{min_lon} {max_lat},{min_lon} {min_lat}))"
        
        filters = [
            "Collection/Name eq 'SENTINEL-2'",
            f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq '{product_type}')",
            f"OData.CSC.Intersects(area=geography'SRID=4326;{footprint}')",
            f"ContentDate/Start gt {start_date}T00:00:00.000Z",
            f"ContentDate/Start lt {end_date}T23:59:59.999Z",
            f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and att/OData.CSC.DoubleAttribute/Value lt {cloud_cover_max})"
        ]
        
        params = {
            "$filter": " and ".join(filters),
            "$orderby": "ContentDate/Start desc",
            "$top": max_results,
            "$expand": "Attributes"
        }
        
        response = requests.get(self.ODATA_URL, params=params, timeout=60)
        if response.status_code == 400:
            params.pop("$orderby", None)
            response = requests.get(self.ODATA_URL, params=params, timeout=60)
        response.raise_for_status()
        
        results = response.json().get("value", [])
        scenes = []
        
        for item in results:
            cloud_cover = None
            for attr in item.get("Attributes", []):
                if attr.get("Name") == "cloudCover":
                    cloud_cover = attr.get("Value")
                    break
            
            scenes.append(SentinelScene(
                id=item["Id"],
                name=item["Name"],
                date=item["ContentDate"]["Start"][:10],
                cloud_cover=cloud_cover or 0,
                size_mb=round(item.get("ContentLength", 0) / (1024*1024), 1),
                online=item.get("Online", True)
            ))
        
        scenes.sort(key=lambda s: s.cloud_cover)
        self._log(f"   ✅ Found {len(scenes)} scenes with ≤{cloud_cover_max}% cloud")
        return scenes
    
    def search_year(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        year: int,
        cloud_cover_max: int = 5,
        max_results: int = 50
    ) -> List[SentinelScene]:
        """Search for scenes in a full calendar year."""
        return self.search(aoi, f"{year}-01-01", f"{year}-12-31", cloud_cover_max, max_results)
    
    def search_multi_year(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        years: List[int],
        cloud_cover_max: int = 5,
        max_per_year: int = 10
    ) -> Dict[int, List[SentinelScene]]:
        """Search multiple years, return dict mapping year -> list of scenes."""
        results = {}
        for year in years:
            results[year] = self.search_year(aoi, year, cloud_cover_max, max_per_year)
        return results
    
    # ──────────────────────────────────────────────────────────────────────────
    # DOWNLOAD
    # ──────────────────────────────────────────────────────────────────────────
    
    def download(
        self,
        scene: SentinelScene,
        extract: bool = True
    ) -> Path:
        """
        Download a Sentinel-2 scene.
        
        Args:
            scene: SentinelScene object from search()
            extract: Extract ZIP after download (default True)
            
        Returns:
            Path to downloaded ZIP or extracted folder
        """
        token = self.authenticate()
        zip_path = self.download_dir / f"{scene.name}.zip"
        
        # Skip if already downloaded
        if zip_path.exists() and zip_path.stat().st_size > 100_000_000:
            self._log(f"✅ Already downloaded: {scene.name[:50]}...")
            return self._extract(zip_path) if extract else zip_path
        
        self._log(f"\n📥 Downloading: {scene.name[:50]}...")
        self._log(f"   📅 {scene.date} | ☁️ {scene.cloud_cover:.1f}% | 💾 {scene.size_mb:.0f} MB")
        
        url = f"{self.DOWNLOAD_URL}({scene.id})/$value"
        headers = {"Authorization": f"Bearer {token}"}
        
        response = requests.get(url, headers=headers, stream=True, timeout=600)
        response.raise_for_status()
        
        total = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0 and self.verbose:
                        pct = downloaded / total * 100
                        _safe_print(
                            f"\r   ⬇️ {downloaded/1e6:.0f}/{total/1e6:.0f} MB ({pct:.0f}%)",
                            end="",
                            flush=True,
                        )
        
        self._log(f"\n   ✅ Download complete")
        return self._extract(zip_path) if extract else zip_path
    
    def _extract(self, zip_path: Path) -> Path:
        """Extract ZIP file."""
        extract_dir = zip_path.with_suffix('')
        if extract_dir.exists():
            return extract_dir
        
        self._log(f"   📂 Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_dir)
        return extract_dir
    
    def download_best(self, scenes: List[SentinelScene], extract: bool = True) -> Optional[Path]:
        """Download the scene with lowest cloud cover."""
        if not scenes:
            self._log("❌ No scenes to download")
            return None
        best = min(scenes, key=lambda s: s.cloud_cover)
        return self.download(best, extract=extract)
    
    def download_multi_year(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        years: List[int],
        cloud_cover_max: int = 5
    ) -> Dict[int, Dict]:
        """
        Search and download best scene from each year.
        
        Returns dict: {year: {"scene": SentinelScene, "path": Path}}
        """
        self._log("═"*76)
        self._log("📥 MULTI-YEAR DOWNLOAD")
        self._log("═"*76)
        
        results = self.search_multi_year(aoi, years, cloud_cover_max, max_per_year=5)
        downloaded = {}
        
        for year, scenes in results.items():
            if scenes:
                best = scenes[0]
                self._log(f"\n📅 {year}: {best.name[:45]}...")
                try:
                    path = self.download(best, extract=True)
                    downloaded[year] = {"scene": best, "path": path}
                except Exception as e:
                    self._log(f"   ❌ Error: {e}")
            else:
                self._log(f"\n📅 {year}: No scenes with ≤{cloud_cover_max}% cloud")
        
        self._log(f"\n{'═'*76}")
        self._log(f"📊 Downloaded {len(downloaded)}/{len(years)} years")
        return downloaded
    
    # ──────────────────────────────────────────────────────────────────────────
    # LOAD BANDS
    # ──────────────────────────────────────────────────────────────────────────
    
    def find_band_files(
        self,
        scene_dir: Path,
        bands: List[str] = ["B02", "B03", "B04", "B08", "B11", "B12"]
    ) -> Dict[str, Path]:
        """Find band files in extracted scene directory."""
        band_files = {}
        for band in bands:
            patterns = [
                f"**/*_{band}_10m.jp2",
                f"**/*_{band}_20m.jp2",
                f"**/IMG_DATA/R10m/*_{band}*.jp2",
                f"**/IMG_DATA/R20m/*_{band}*.jp2",
            ]
            for pattern in patterns:
                matches = list(scene_dir.glob(pattern))
                if matches:
                    band_files[band] = matches[0]
                    break
        return band_files
    
    def load_bands(
        self,
        scene_dir: Path,
        aoi: Union[AOI, Tuple[float, float, float, float]] = None,
        bands: List[str] = ["B02", "B03", "B04", "B08"],
        target_shape: Tuple[int, int] = None
    ) -> Dict[str, np.ndarray]:
        """
        Load bands from extracted scene, optionally cropped to AOI.
        
        Args:
            scene_dir: Path to extracted scene
            aoi: Optional AOI to crop to
            bands: List of band names (default: B02,B03,B04,B08)
            target_shape: Optional (height, width) to resample
            
        Returns:
            Dictionary mapping band name to numpy array
        """
        try:
            import rasterio
            from rasterio.windows import from_bounds
        except ImportError:
            raise ImportError("rasterio required for band loading: pip install rasterio")
        
        band_files = self.find_band_files(scene_dir, bands)
        if not band_files:
            raise ValueError(f"No band files found in {scene_dir}")
        
        self._log(f"\n📂 Loading {len(band_files)} bands...")
        
        bbox = aoi.bbox if isinstance(aoi, AOI) else aoi
        result = {}
        
        for band_name, band_path in band_files.items():
            with rasterio.open(band_path) as src:
                if bbox:
                    window = from_bounds(*bbox, src.transform)
                    data = src.read(1, window=window, out_shape=target_shape,
                                   resampling=rasterio.enums.Resampling.bilinear) if target_shape else src.read(1, window=window)
                else:
                    data = src.read(1, out_shape=target_shape,
                                   resampling=rasterio.enums.Resampling.bilinear) if target_shape else src.read(1)
                
                result[band_name] = data.astype(np.float32)
                self._log(f"   ✅ {band_name}: {data.shape}")
        
        return result
    
    # ──────────────────────────────────────────────────────────────────────────
    # UTILITIES
    # ──────────────────────────────────────────────────────────────────────────
    
    def print_availability(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        years: List[int],
        cloud_cover_max: int = 5
    ):
        """Print availability summary for multiple years."""
        results = self.search_multi_year(aoi, years, cloud_cover_max, max_per_year=5)
        
        _safe_print(f"\n📊 AVAILABILITY SUMMARY (<={cloud_cover_max}% cloud):\n")
        print(f"{'Year':<8} {'Scenes':<10} {'Best Cloud%':<12} {'Best Date':<12}")
        _safe_print("─"*45)
        
        available = []
        for year, scenes in results.items():
            if scenes:
                best = scenes[0]
                print(f"{year:<8} {len(scenes):<10} {best.cloud_cover:<12.1f} {best.date:<12}")
                available.append((year, best))
            else:
                print(f"{year:<8} {'0':<10} {'-':<12} {'-':<12}")
        
        _safe_print(f"\n✅ Years with data: {len(available)}/{len(years)}")
        return results
    
    def list_downloaded(self) -> List[Path]:
        """List all downloaded/extracted scenes in download directory."""
        scenes = []
        for item in self.download_dir.iterdir():
            if item.is_dir() and item.name.startswith("S2"):
                scenes.append(item)
        return sorted(scenes)


# ══════════════════════════════════════════════════════════════════════════════
# SENTINEL HUB PROCESS API - DOWNLOAD SPECIFIC AREAS ONLY
# ══════════════════════════════════════════════════════════════════════════════

class SentinelHubAPI:
    """
    Download only specific areas (e.g., 20km x 20km) using Sentinel Hub Process API.
    
    This API allows you to:
    - Download ONLY the pixels in your AOI (not full 110km x 110km scenes)
    - Choose resolution (10m, 20m, 60m)
    - Get cloud-optimized, analysis-ready data
    - Search seasonally for cloud-free imagery
    
    Setup:
    1. Create a free account at https://dataspace.copernicus.eu
    2. Go to https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings
    3. Create an OAuth client (name it, copy the client id and secret)
    4. Put them in CDSE_CLIENT_ID / CDSE_CLIENT_SECRET (see .env.example)

    No credentials are stored in this repository.

    Example:
        shub = SentinelHubAPI(download_dir="sentinel_data")  # reads the env vars
        aoi = AOI.from_center("Dak Lak", 108.05, 12.68, size_km=20)
        
        # Search for cloud-free scenes in dry season
        scenes = shub.search_seasonal(aoi, year=2024, season="dry", cloud_max=10)
        
        # Download specific area at 10m resolution
        path = shub.download_area(aoi, date="2024-03-15", resolution=10)
    """
    
    # CDSE Sentinel Hub endpoints
    TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
    CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
    
    # Band information for Sentinel-2 L2A
    BANDS_10M = ["B02", "B03", "B04", "B08"]  # Blue, Green, Red, NIR
    BANDS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]  # Red-edge, SWIR
    BANDS_60M = ["B01", "B09"]  # Coastal, Water vapor
    
    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        download_dir: Union[str, Path] = "sentinel_data",
        verbose: bool = True
    ):
        """
        Initialize Sentinel Hub API.

        Args:
            client_id: OAuth client ID. Defaults to the CDSE_CLIENT_ID
                environment variable.
            client_secret: OAuth client secret. Defaults to the
                CDSE_CLIENT_SECRET environment variable.
            download_dir: Directory to save downloaded data
            verbose: Print progress messages

        Raises:
            RuntimeError: if no credentials are passed and the environment
                variables are not set.
        """
        self.client_id = client_id or _require_env(
            "CDSE_CLIENT_ID", "the CDSE Sentinel Hub Process and Catalog APIs"
        )
        self.client_secret = client_secret or _require_env(
            "CDSE_CLIENT_SECRET", "the CDSE Sentinel Hub Process and Catalog APIs"
        )
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self._token = None
        self._token_time = None
    
    def _log(self, msg: str):
        if self.verbose:
            _safe_print(msg)
    
    # ──────────────────────────────────────────────────────────────────────────
    # AUTHENTICATION (OAuth2 Client Credentials)
    # ──────────────────────────────────────────────────────────────────────────
    
    def authenticate(self) -> str:
        """Get or refresh OAuth2 access token."""
        if self._token and self._token_time:
            age = (datetime.now() - self._token_time).seconds
            if age < 480:  # Refresh if older than 8 minutes
                return self._token
        
        self._log("🔐 Authenticating with Sentinel Hub...")
        
        response = requests.post(
            self.TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            },
            timeout=30
        )
        
        if response.status_code == 401:
            raise RuntimeError(
                "Authentication failed (HTTP 401)! Please check:\n"
                "1. Create OAuth client at https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings\n"
                "2. Use the client_id and client_secret from the created client"
            )
        response.raise_for_status()
        
        self._token = response.json()["access_token"]
        self._token_time = datetime.now()
        self._log("✅ Authenticated with Sentinel Hub")
        return self._token
    
    # ──────────────────────────────────────────────────────────────────────────
    # CATALOG SEARCH - Find available scenes
    # ──────────────────────────────────────────────────────────────────────────
    
    def search(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        start_date: str,
        end_date: str,
        cloud_cover_max: float = 20.0,
        max_results: int = 50
    ) -> List[SentinelScene]:
        """
        Search for Sentinel-2 L2A scenes using Sentinel Hub Catalog API.
        
        Args:
            aoi: AOI object or bbox tuple (min_lon, min_lat, max_lon, max_lat)
            start_date: Start date "YYYY-MM-DD"
            end_date: End date "YYYY-MM-DD"
            cloud_cover_max: Maximum cloud cover percentage
            max_results: Maximum number of results
            
        Returns:
            List of SentinelScene objects sorted by cloud cover
        """
        token = self.authenticate()
        bbox = aoi.bbox if isinstance(aoi, AOI) else aoi
        
        self._log(f"\n🔍 Searching Sentinel Hub Catalog...")
        self._log(f"   📍 BBox: {bbox}")
        self._log(f"   📅 Period: {start_date} to {end_date}")
        self._log(f"   ☁️ Max cloud: {cloud_cover_max}%")
        
        # Build search request
        search_body = {
            "bbox": list(bbox),
            "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
            "collections": ["sentinel-2-l2a"],
            "limit": max_results,
            "filter": f"eo:cloud_cover < {cloud_cover_max}",
            "filter-lang": "cql2-text"
        }
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(
            self.CATALOG_URL,
            json=search_body,
            headers=headers,
            timeout=60
        )
        response.raise_for_status()
        
        features = response.json().get("features", [])
        scenes = []
        
        for item in features:
            props = item.get("properties", {})
            scenes.append(SentinelScene(
                id=item.get("id", ""),
                name=props.get("title", item.get("id", "")),
                date=props.get("datetime", "")[:10],
                cloud_cover=props.get("eo:cloud_cover", 0),
                size_mb=0,  # Not available in catalog
                online=True,
                tile_id=props.get("sentinel:utm_zone", "") + props.get("sentinel:latitude_band", "") + props.get("sentinel:grid_square", "")
            ))
        
        scenes.sort(key=lambda s: s.cloud_cover)
        self._log(f"   ✅ Found {len(scenes)} scenes with ≤{cloud_cover_max}% cloud")
        return scenes
    
    def search_seasonal(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        year: int,
        season: str = "dry",
        cloud_max: float = 15.0,
        max_results: int = 20
    ) -> List[SentinelScene]:
        """
        Search for scenes by season (optimized for Vietnam Central Highlands).
        
        Args:
            aoi: Area of interest
            year: Year to search
            season: "dry", "wet", "early_dry", "late_dry", or "transition"
            cloud_max: Maximum cloud cover %
            max_results: Max results per month searched (the season is walked
                month by month, so the returned list can be longer than this)

        Returns:
            List of scenes sorted by cloud cover
            
        Vietnam Central Highlands (Dak Lak) Seasons:
            - dry: Nov-Apr (best imagery, clear skies)
            - wet: May-Oct (monsoon, cloudy)
            - early_dry: Nov-Feb (optimal - cool, stable)
            - late_dry: Mar-Apr (hot, mostly clear)
            - transition: Apr-May, Oct-Nov (variable)
        """
        season_info = VIETNAM_SEASONS.get(season.lower())
        if not season_info:
            raise ValueError(f"Unknown season: {season}. Use: {list(VIETNAM_SEASONS.keys())}")
        
        self._log(f"\n🌤️ Seasonal Search: {season_info['description']}")
        self._log(f"   📝 {season_info['notes']}")
        self._log(f"   ☁️ Typical cloud cover: {season_info['typical_cloud']}")
        
        months = season_info["months"]
        all_scenes = []
        
        for month in months:
            # Only "dry" (Nov-Apr) and "early_dry" (Nov-Feb) straddle
            # December, so only for those do November and December belong to
            # the previous calendar year. "wet" (May-Oct), "late_dry" (Mar-Apr)
            # and "transition" (Apr, May, Oct, Nov) all sit inside one
            # calendar year and need no rollover.
            search_year = year
            if season in ("dry", "early_dry") and month in (11, 12):
                search_year = year - 1

            # Calculate date range for this month
            start_date = f"{search_year}-{month:02d}-01"
            if month == 12:
                end_date = f"{search_year}-12-31"
            else:
                next_month = month + 1
                end_date = f"{search_year}-{next_month:02d}-01"
                # Subtract one day
                end_dt = datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=1)
                end_date = end_dt.strftime("%Y-%m-%d")
            
            try:
                scenes = self.search(aoi, start_date, end_date, cloud_max,
                                     max_results=max_results)
                all_scenes.extend(scenes)
            except Exception as e:
                self._log(f"   ⚠️ Error searching {search_year}-{month:02d}: {e}")
        
        # Sort by cloud cover and remove duplicates
        seen_dates = set()
        unique_scenes = []
        for scene in sorted(all_scenes, key=lambda s: s.cloud_cover):
            if scene.date not in seen_dates:
                seen_dates.add(scene.date)
                unique_scenes.append(scene)
        
        self._log(f"\n   ✅ Found {len(unique_scenes)} unique cloud-free scenes for {season} season")
        return unique_scenes
    
    def search_multi_season(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        years: List[int],
        season: str = "dry",
        cloud_max: float = 15.0,
        best_per_year: int = 3
    ) -> Dict[int, List[SentinelScene]]:
        """
        Search multiple years for best scenes per season.
        
        Returns: Dict mapping year to list of best scenes
        """
        results = {}
        for year in years:
            scenes = self.search_seasonal(aoi, year, season, cloud_max)
            results[year] = scenes[:best_per_year]
        return results
    
    # ──────────────────────────────────────────────────────────────────────────
    # DOWNLOAD SPECIFIC AREA (Process API)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _create_evalscript(self, bands: List[str], output_type: str = "FLOAT32") -> str:
        """Create evalscript for downloading bands."""
        bands_str = ", ".join([f'"{b}"' for b in bands])
        returns = ", ".join([f"sample.{b}" for b in bands])
        
        return f"""//VERSION=3
function setup() {{
    return {{
        input: [{{
            bands: [{bands_str}],
            units: "DN"
        }}],
        output: {{
            bands: {len(bands)},
            sampleType: "{output_type}"
        }}
    }};
}}

function evaluatePixel(sample) {{
    return [{returns}];
}}"""
    
    def _create_evalscript_reflectance(self, bands: List[str]) -> str:
        """Create evalscript for reflectance values (scaled 0-1)."""
        bands_str = ", ".join([f'"{b}"' for b in bands])
        returns = ", ".join([f"sample.{b} / 10000" for b in bands])
        
        return f"""//VERSION=3
function setup() {{
    return {{
        input: [{{
            bands: [{bands_str}],
            units: "DN"
        }}],
        output: {{
            bands: {len(bands)},
            sampleType: "FLOAT32"
        }}
    }};
}}

function evaluatePixel(sample) {{
    return [{returns}];
}}"""
    
    def download_area(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        date: str,
        bands: List[str] = None,
        resolution: int = 10,
        output_format: str = "tiff",
        as_reflectance: bool = True
    ) -> Path:
        """
        Download only the specific area (not full scene!) at given resolution.
        
        This is the key advantage: Download only your 20km x 20km AOI,
        not the full 110km x 110km Sentinel-2 granule (~1GB).
        
        Args:
            aoi: Area of interest (e.g., 20km x 20km box)
            date: Date to download "YYYY-MM-DD"
            bands: List of bands (default: B02,B03,B04,B08 at 10m)
            resolution: Pixel resolution in meters (10, 20, or 60)
            output_format: "tiff" or "png"
            as_reflectance: Scale values to 0-1 reflectance (default True)
            
        Returns:
            Path to downloaded file
            
        Example:
            # Download 20km x 20km area at 10m resolution
            aoi = AOI.from_center("Site", 108.05, 12.68, size_km=20)
            path = shub.download_area(aoi, "2024-03-15", resolution=10)
            # Result: 1951 x 1999 pixels, 4 bands, float32 = ~62 MB
            # (the same area at 20 m with 5 bands is ~20 MB)
        """
        token = self.authenticate()
        bbox = aoi.bbox if isinstance(aoi, AOI) else aoi
        aoi_name = aoi.name if isinstance(aoi, AOI) else "area"
        
        # Default bands based on resolution
        if bands is None:
            if resolution <= 10:
                bands = self.BANDS_10M
            elif resolution <= 20:
                bands = self.BANDS_10M + self.BANDS_20M
            else:
                bands = self.BANDS_10M + self.BANDS_20M + self.BANDS_60M
        
        # Calculate output dimensions
        width_deg = bbox[2] - bbox[0]
        height_deg = bbox[3] - bbox[1]
        # Approximate degrees to meters (at equator ~111km/degree)
        width_m = width_deg * 111000 * math.cos(math.radians((bbox[1] + bbox[3]) / 2))
        height_m = height_deg * 111000
        
        width_px = int(width_m / resolution)
        height_px = int(height_m / resolution)
        
        self._log(f"\n📥 Downloading specific area via Sentinel Hub Process API...")
        self._log(f"   📍 BBox: {bbox}")
        self._log(f"   📅 Date: {date}")
        self._log(f"   🔬 Resolution: {resolution}m → {width_px} x {height_px} pixels")
        self._log(f"   📊 Bands: {bands}")
        
        # Create evalscript
        evalscript = self._create_evalscript_reflectance(bands) if as_reflectance else self._create_evalscript(bands)
        
        # Build request
        request_body = {
            "input": {
                "bounds": {
                    "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
                    "bbox": list(bbox)
                },
                "data": [{
                    "type": "sentinel-2-l2a",
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{date}T00:00:00Z",
                            "to": f"{date}T23:59:59Z"
                        }
                    }
                }]
            },
            "output": {
                "width": width_px,
                "height": height_px,
                "responses": [{
                    "identifier": "default",
                    "format": {"type": "image/tiff" if output_format == "tiff" else "image/png"}
                }]
            },
            "evalscript": evalscript
        }
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "image/tiff" if output_format == "tiff" else "image/png"
        }
        
        response = requests.post(
            self.PROCESS_URL,
            json=request_body,
            headers=headers,
            timeout=300
        )
        
        if response.status_code == 400:
            self._log(f"   ❌ Error: {response.text}")
            raise RuntimeError(f"Process API error (HTTP 400): {response.text}")
        response.raise_for_status()
        
        # Save file
        ext = "tif" if output_format == "tiff" else "png"
        filename = f"{aoi_name}_{date}_{resolution}m_{len(bands)}bands.{ext}"
        filepath = self.download_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(response.content)
        
        size_mb = len(response.content) / (1024 * 1024)
        self._log(f"   ✅ Saved: {filepath.name} ({size_mb:.1f} MB)")
        
        return filepath
    
    def download_timeseries(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        dates: List[str],
        bands: List[str] = None,
        resolution: int = 10
    ) -> List[Path]:
        """
        Download multiple dates for time series analysis.
        
        Args:
            aoi: Area of interest
            dates: List of dates ["YYYY-MM-DD", ...]
            bands: Bands to download
            resolution: Pixel resolution
            
        Returns:
            List of paths to downloaded files
        """
        self._log(f"\n📥 Downloading time series: {len(dates)} dates")
        
        paths = []
        for i, date in enumerate(dates, 1):
            self._log(f"\n[{i}/{len(dates)}]")
            try:
                path = self.download_area(aoi, date, bands, resolution)
                paths.append(path)
            except Exception as e:
                self._log(f"   ❌ Failed: {e}")
        
        self._log(f"\n✅ Downloaded {len(paths)}/{len(dates)} images")
        return paths
    
    def download_best_seasonal(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        year: int,
        season: str = "dry",
        cloud_max: float = 15.0,
        n_best: int = 3,
        resolution: int = 10,
        bands: List[str] = None
    ) -> List[Path]:
        """
        Search for best cloud-free scenes in a season and download them.
        
        This is the recommended workflow for getting multiple good images:
        1. Search for scenes in the target season
        2. Take the N best (lowest cloud cover)
        3. Download only your specific AOI for each
        
        Args:
            aoi: Area of interest (e.g., 20km x 20km)
            year: Target year
            season: "dry", "wet", "early_dry", "late_dry"
            cloud_max: Maximum cloud cover for search
            n_best: Number of best scenes to download
            resolution: Output resolution in meters
            bands: Bands to download
            
        Returns:
            List of paths to downloaded files
        """
        self._log(f"\n{'='*70}")
        self._log(f"🛰️ SEASONAL DOWNLOAD: {season.upper()} SEASON {year}")
        self._log(f"{'='*70}")
        
        # Search for scenes
        scenes = self.search_seasonal(aoi, year, season, cloud_max)
        
        if not scenes:
            self._log("❌ No cloud-free scenes found")
            return []
        
        # Take best N scenes
        best_scenes = scenes[:n_best]
        self._log(f"\n📋 Best {len(best_scenes)} scenes:")
        for i, scene in enumerate(best_scenes, 1):
            self._log(f"   {i}. {scene.date} - {scene.cloud_cover:.1f}% cloud")
        
        # Download each
        dates = [scene.date for scene in best_scenes]
        paths = self.download_timeseries(aoi, dates, bands, resolution)
        
        return paths
    
    # ──────────────────────────────────────────────────────────────────────────
    # UTILITIES
    # ──────────────────────────────────────────────────────────────────────────
    
    def print_seasonal_availability(
        self,
        aoi: Union[AOI, Tuple[float, float, float, float]],
        year: int,
        cloud_max: float = 20.0
    ):
        """Print availability summary for all seasons in a year."""
        self._log(f"\n{'='*70}")
        self._log(f"📊 SEASONAL AVAILABILITY - {year}")
        self._log(f"   Location: Vietnam Central Highlands (Dak Lak region)")
        self._log(f"{'='*70}\n")
        
        for season_name, info in VIETNAM_SEASONS.items():
            if season_name in ["early_dry", "late_dry", "transition"]:
                continue  # Skip sub-seasons for overview
            
            scenes = self.search_seasonal(aoi, year, season_name, cloud_max, max_results=10)
            
            self._log(f"\n🌤️ {info['description']}")
            self._log(f"   Months: {info['months']}")
            self._log(f"   Typical clouds: {info['typical_cloud']}")
            self._log(f"   Found: {len(scenes)} scenes with ≤{cloud_max}% cloud")
            
            if scenes:
                self._log(f"   Best 3:")
                for scene in scenes[:3]:
                    self._log(f"      • {scene.date} - {scene.cloud_cover:.1f}% cloud")
