"""
Hand-engineered per-pixel feature vectors for Sentinel-2 imagery.

NAMING - PLEASE READ
--------------------
This module is **not** TESSERA, the pixel-wise Earth-observation foundation
model from the University of Cambridge (https://github.com/ucam-eo/tessera,
arXiv:2506.20380), and it does not reimplement, approximate or wrap it.

``PixelFeatureEmbeddings`` stacks classical, fully deterministic remote-sensing
features into a 128-value vector per pixel:

    dims   0-15   spectral indices (NDVI, NBR, NDMI, EVI, SAVI, BSI, ...)
    dims  16-47   band ratios, normalised bands, differences, polynomials
    dims  48-79   texture from local mean/variance/gradient windows
    dims  80-111  spatial context at 3/7/11/21 pixel scales
    dims 112-127  Tasseled-Cap style derived features

There is no training, no pretraining, no learned weight anywhere in this file,
and no Sentinel-1 input. The only property shared with TESSERA is the width of
the output vector, 128, which here is simply the sum of the five blocks above.
The name "embedding" is used in the loose sense of "a fixed-length vector
describing a pixel", not in the sense of a learned representation.

What the stack is good for: change detection that is harder to fool than a
single index, because a clearing has to move texture, context and spectra at
once before the cosine distance between two years crosses the threshold.
What it is not: a transferable representation. The features are not normalised
against any global statistics, so distances are only comparable within one
analysis run over one area.

Memory
------
One embedding is ``H * W * 128 * 4`` bytes: about 500 MB for a 1000 x 1000
pixel AOI. ``generate_multitemporal_embedding`` has to hold every scene of one
year at once to take the median, so five scenes cost about 2.5 GB plus the
composite. The stack is filled scene by scene and the median is taken in row
blocks with ``overwrite_input=True``, which keeps the peak near that lower
bound instead of the three full copies a naive ``np.stack`` + ``np.median``
would need. See the README Quick start for measured figures.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = ["EmbeddingResult", "PixelFeatureEmbeddings"]


@dataclass
class EmbeddingResult:
    """Results from PixelFeatureEmbeddings-based change analysis."""
    embeddings: Dict[int, np.ndarray]      # {year: (H, W, 128) embedding array}
    embedding_change: np.ndarray            # Max embedding change magnitude per pixel
    change_year: np.ndarray                 # Year of maximum embedding change
    change_direction: Optional[np.ndarray]  # (H, W, 128) difference vector of the
                                            # strongest change, or None when
                                            # track_direction=False (the default,
                                            # because the array costs as much
                                            # memory as a whole embedding)
    confidence: np.ndarray                  # Confidence based on embedding distance
    eudr_compliant: np.ndarray              # True if no post-cutoff change


class PixelFeatureEmbeddings:
    """
    Hand-engineered 128-value feature vector per pixel for Sentinel-2 imagery.

    NOT the TESSERA foundation model. See the module docstring: there is no
    learned component in this class, only deterministic index, ratio, texture
    and neighbourhood arithmetic.

    Each pixel is described by:
    - Spectral signature (vegetation indices, band ratios)
    - Texture features (local variance, gradient magnitude)
    - Spatial context (neighborhood statistics at four scales)
    - Tasseled-Cap style derived features

    The stacked vector enables:
    - Change detection that needs several feature families to move at once
    - Similarity search between pixels within the same analysis run
    - Ranking of disturbance magnitude by cosine distance between years

    Vector layout (128 values total):
    ┌─────────────────────────────────────────────────────────────────┐
    │ Dims 0-15   : Spectral indices (NDVI, NBR, NDMI, EVI, etc.)    │
    │ Dims 16-47  : Band ratios and normalized bands                  │
    │ Dims 48-79  : Texture features (local statistics, not GLCM)     │
    │ Dims 80-111 : Spatial context (neighborhood statistics)         │
    │ Dims 112-127: Derived features (Tasseled Cap, etc.)            │
    └─────────────────────────────────────────────────────────────────┘

    Usage:
        embedder = PixelFeatureEmbeddings()

        # Generate feature vectors for a time series
        embeddings = embedder.generate_timeseries(bands_timeseries)

        # Detect changes using embedding distance
        result = embedder.detect_embedding_changes(embeddings)

        # Get the vector for one specific pixel
        pixel_embedding = embeddings[2024][100, 150, :]  # 128 values
    """
    
    # Embedding dimension breakdown
    N_SPECTRAL = 16      # Spectral indices
    N_RATIOS = 32        # Band ratios
    N_TEXTURE = 32       # Texture features
    N_SPATIAL = 32       # Spatial context
    N_DERIVED = 16       # Derived features
    EMBEDDING_DIM = 128  # Total dimensions - fixed by the five blocks above

    #: Neighbourhood sizes in pixels for the spatial-context block. Exactly
    #: four, because the block is 32 values wide and each scale contributes 8.
    DEFAULT_SPATIAL_SCALES = (3, 7, 11, 21)

    def __init__(
        self,
        texture_window: int = 5,
        spatial_scales: Tuple[int, int, int, int] = DEFAULT_SPATIAL_SCALES,
        normalize: bool = True,
        include_texture: bool = True,
        include_spatial: bool = True,
        eudr_cutoff: int = 2020,
        change_threshold: float = 0.3
    ):
        """
        Initialize the pixel feature generator.

        Args:
            texture_window: Window size for texture computation (default 5)
            spatial_scales: Four neighbourhood sizes in pixels for the spatial
                context block (default 3, 7, 11, 21). At 20 m ground sampling
                the largest scale is 420 m, which is what makes detections
                bleed past the edge of a clearing.
            normalize: Whether to L2-normalize embeddings (default True)
            include_texture: Include texture features (slower but more robust)
            include_spatial: Include spatial context features
            eudr_cutoff: EUDR cutoff year for compliance assessment
            change_threshold: Embedding distance threshold for change detection

        The output width is not configurable: it is fixed at
        ``EMBEDDING_DIM`` = 128 by the five feature blocks. Read it from the
        ``embedding_dim`` property.
        """
        if len(spatial_scales) != 4:
            raise ValueError(
                f"spatial_scales must contain exactly 4 scales, got {len(spatial_scales)}"
            )
        self.texture_window = texture_window
        self.spatial_scales = tuple(int(s) for s in spatial_scales)
        self.normalize = normalize
        self.include_texture = include_texture
        self.include_spatial = include_spatial
        self.eudr_cutoff = eudr_cutoff
        self.change_threshold = change_threshold

    @property
    def embedding_dim(self) -> int:
        """Width of the output vector. Fixed at 128, see EMBEDDING_DIM."""
        return self.EMBEDDING_DIM

    # ──────────────────────────────────────────────────────────────────────────
    # SPECTRAL FEATURES (Dims 0-15)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_spectral_features(
        self, 
        bands: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Compute spectral indices as embedding features.
        
        Returns: (H, W, 16) array of spectral features
        """
        # Auto-detect scale
        sample = bands.get('B08', bands.get('B04', list(bands.values())[0]))
        scale = 10000.0 if np.nanmax(sample) > 100 else 1.0
        shape = sample.shape
        
        # Normalize bands to 0-1
        blue = bands.get('B02', np.zeros(shape)) / scale
        red = bands.get('B04', np.zeros(shape)) / scale
        nir = bands.get('B08', np.zeros(shape)) / scale
        swir1 = bands.get('B11', np.zeros(shape)) / scale
        swir2 = bands.get('B12', np.zeros(shape)) / scale
        
        features = np.zeros((*shape, 16), dtype=np.float32)
        
        # Vegetation indices
        features[..., 0] = self._safe_ratio(nir - red, nir + red)  # NDVI
        features[..., 1] = self._safe_ratio(nir - swir2, nir + swir2)  # NBR
        features[..., 2] = self._safe_ratio(nir - swir1, nir + swir1)  # NDMI
        
        # EVI
        G, C1, C2, L = 2.5, 6.0, 7.5, 1.0
        features[..., 3] = np.clip(
            G * self._safe_ratio(nir - red, nir + C1*red - C2*blue + L), -1, 1
        )
        
        # SAVI (Soil Adjusted Vegetation Index)
        features[..., 4] = self._safe_ratio((nir - red) * 1.5, nir + red + 0.5)
        
        # GNDVI (Green NDVI) - proxy using blue
        features[..., 5] = self._safe_ratio(nir - blue, nir + blue)
        
        # NDWI (Water Index)
        features[..., 6] = self._safe_ratio(blue - nir, blue + nir)
        
        # BSI (Bare Soil Index)
        features[..., 7] = self._safe_ratio(
            (swir1 + red) - (nir + blue),
            (swir1 + red) + (nir + blue)
        )
        
        # NDBI (Built-up Index)
        features[..., 8] = self._safe_ratio(swir1 - nir, swir1 + nir)
        
        # NBR2 (using SWIR bands)
        features[..., 9] = self._safe_ratio(swir1 - swir2, swir1 + swir2)
        
        # Chlorophyll vegetation index proxy
        features[..., 10] = self._safe_ratio(nir, red) - 1.0
        
        # Greenness (Tasseled Cap approximation - the red coefficient is
        # negative, as in every published Tasseled Cap greenness; these
        # coefficients are an approximation, not a published Sentinel-2 set,
        # and they are kept identical to _compute_derived_features dim 1)
        features[..., 11] = -0.283*blue - 0.66*red + 0.577*nir + 0.388*swir1 - 0.072*swir2

        # Brightness
        features[..., 12] = 0.304*blue + 0.279*red + 0.474*nir + 0.559*swir1 + 0.508*swir2

        # Wetness
        features[..., 13] = 0.152*blue + 0.197*red + 0.328*nir - 0.725*swir1 - 0.557*swir2
        
        # Canopy shadow index
        features[..., 14] = np.sqrt((1.0 - blue) * (1.0 - red))
        
        # Forest discrimination index
        features[..., 15] = np.sqrt(nir**2 + swir1**2) - red
        
        return np.clip(features, -3, 3)  # Clip extreme values
    
    # ──────────────────────────────────────────────────────────────────────────
    # BAND RATIO FEATURES (Dims 16-47)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_ratio_features(
        self,
        bands: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Compute band ratios as embedding features.
        
        Returns: (H, W, 32) array of ratio features
        """
        sample = bands.get('B08', list(bands.values())[0])
        scale = 10000.0 if np.nanmax(sample) > 100 else 1.0
        shape = sample.shape
        
        # Normalize
        b02 = bands.get('B02', np.zeros(shape)) / scale + 1e-6
        b04 = bands.get('B04', np.zeros(shape)) / scale + 1e-6
        b08 = bands.get('B08', np.zeros(shape)) / scale + 1e-6
        b11 = bands.get('B11', np.zeros(shape)) / scale + 1e-6
        b12 = bands.get('B12', np.zeros(shape)) / scale + 1e-6
        
        features = np.zeros((*shape, 32), dtype=np.float32)
        
        # Simple ratios
        features[..., 0] = np.log1p(b08 / b04)  # NIR/Red
        features[..., 1] = np.log1p(b08 / b02)  # NIR/Blue
        features[..., 2] = np.log1p(b08 / b11)  # NIR/SWIR1
        features[..., 3] = np.log1p(b08 / b12)  # NIR/SWIR2
        features[..., 4] = np.log1p(b04 / b02)  # Red/Blue
        features[..., 5] = np.log1p(b11 / b12)  # SWIR1/SWIR2
        features[..., 6] = np.log1p(b11 / b04)  # SWIR1/Red
        features[..., 7] = np.log1p(b12 / b04)  # SWIR2/Red
        
        # Normalized bands
        total = b02 + b04 + b08 + b11 + b12 + 1e-6
        features[..., 8] = b02 / total
        features[..., 9] = b04 / total
        features[..., 10] = b08 / total
        features[..., 11] = b11 / total
        features[..., 12] = b12 / total
        
        # Log-transformed bands
        features[..., 13] = np.log1p(b02 * 10)
        features[..., 14] = np.log1p(b04 * 10)
        features[..., 15] = np.log1p(b08 * 10)
        features[..., 16] = np.log1p(b11 * 10)
        features[..., 17] = np.log1p(b12 * 10)
        
        # Band differences
        features[..., 18] = b08 - b04  # NIR - Red
        features[..., 19] = b08 - b11  # NIR - SWIR1
        features[..., 20] = b08 - b12  # NIR - SWIR2
        features[..., 21] = b11 - b12  # SWIR1 - SWIR2
        features[..., 22] = b04 - b02  # Red - Blue
        
        # Polynomial features
        features[..., 23] = b08 * b08  # NIR squared
        features[..., 24] = b04 * b08  # Red * NIR
        features[..., 25] = b11 * b08  # SWIR1 * NIR
        features[..., 26] = np.sqrt(b08)  # sqrt NIR
        features[..., 27] = np.sqrt(b04)  # sqrt Red
        
        # Vegetation structure proxies
        features[..., 28] = (b08 - b04) * (b08 - b11)
        features[..., 29] = (b08 + b04) / (b11 + b12 + 1e-6)
        features[..., 30] = (b08 - b11) / (b08 + b04 + 1e-6)
        features[..., 31] = b08 / (b04 + b11 + 1e-6)
        
        return np.clip(features, -5, 5)
    
    # ──────────────────────────────────────────────────────────────────────────
    # TEXTURE FEATURES (Dims 48-79)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_texture_features(
        self,
        bands: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Compute texture features using local statistics.
        
        Uses efficient convolution-based approach instead of GLCM
        for speed while maintaining discriminative power.
        
        Returns: (H, W, 32) array of texture features
        """
        from scipy.ndimage import uniform_filter

        sample = bands.get('B08', list(bands.values())[0])
        scale = 10000.0 if np.nanmax(sample) > 100 else 1.0
        shape = sample.shape
        w = self.texture_window
        
        features = np.zeros((*shape, 32), dtype=np.float32)
        
        # Process key bands
        band_list = ['B08', 'B04', 'B11', 'B02']
        for i, band_name in enumerate(band_list):
            if band_name not in bands:
                continue
            
            band = bands[band_name].astype(np.float32) / scale
            
            # Local mean
            local_mean = uniform_filter(band, size=w)
            
            # Local variance (texture)
            local_var = uniform_filter(band**2, size=w) - local_mean**2
            local_std = np.sqrt(np.maximum(local_var, 0))
            
            # Store features
            features[..., i*8 + 0] = local_mean
            features[..., i*8 + 1] = local_std
            features[..., i*8 + 2] = local_var
            features[..., i*8 + 3] = self._safe_ratio(local_std, local_mean + 1e-6)  # Coeff of variation
            
            # Range (max - min approximation via quantiles)
            # Using variance-based approximation for speed
            features[..., i*8 + 4] = local_std * 2.5  # ~range proxy
            
            # Entropy approximation using local histogram spread
            features[..., i*8 + 5] = np.log1p(local_var * 100)
            
            # Edge strength (gradient magnitude)
            gy, gx = np.gradient(band)
            features[..., i*8 + 6] = np.sqrt(gx**2 + gy**2)
            
            # Local homogeneity proxy
            features[..., i*8 + 7] = 1.0 / (1.0 + local_var * 10)
        
        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    # ──────────────────────────────────────────────────────────────────────────
    # SPATIAL CONTEXT FEATURES (Dims 80-111)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_spatial_features(
        self,
        bands: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Compute spatial context features using multi-scale neighborhoods.

        The four neighbourhood sizes come from ``self.spatial_scales``
        (default 3, 7, 11, 21 pixels).

        Returns: (H, W, 32) array of spatial features
        """
        from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter
        
        sample = bands.get('B08', list(bands.values())[0])
        scale = 10000.0 if np.nanmax(sample) > 100 else 1.0
        shape = sample.shape
        
        features = np.zeros((*shape, 32), dtype=np.float32)
        
        # Compute NDVI for spatial analysis
        nir = bands.get('B08', np.zeros(shape)) / scale
        red = bands.get('B04', np.zeros(shape)) / scale
        ndvi = self._safe_ratio(nir - red, nir + red)
        
        # Multi-scale context
        scales = self.spatial_scales
        for i, s in enumerate(scales):
            # NDVI at different scales
            ndvi_smooth = uniform_filter(ndvi, size=s)
            features[..., i*8 + 0] = ndvi_smooth
            features[..., i*8 + 1] = ndvi - ndvi_smooth  # Deviation from local mean
            
            # Local max/min (heterogeneity)
            local_max = maximum_filter(ndvi, size=s)
            local_min = minimum_filter(ndvi, size=s)
            features[..., i*8 + 2] = local_max - local_min  # Range
            features[..., i*8 + 3] = self._safe_ratio(ndvi - local_min, local_max - local_min + 1e-6)
            
            # NIR multi-scale
            nir_smooth = uniform_filter(nir, size=s)
            features[..., i*8 + 4] = nir_smooth
            features[..., i*8 + 5] = nir - nir_smooth
            
            # SWIR context (vegetation moisture)
            swir = bands.get('B11', np.zeros(shape)) / scale
            swir_smooth = uniform_filter(swir, size=s)
            features[..., i*8 + 6] = swir_smooth
            features[..., i*8 + 7] = nir_smooth - swir_smooth  # Multi-scale NDMI proxy
        
        return np.clip(features, -3, 3)
    
    # ──────────────────────────────────────────────────────────────────────────
    # DERIVED FEATURES (Dims 112-127)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_derived_features(
        self,
        bands: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Compute derived/combined features.
        
        Returns: (H, W, 16) array of derived features
        """
        sample = bands.get('B08', list(bands.values())[0])
        scale = 10000.0 if np.nanmax(sample) > 100 else 1.0
        shape = sample.shape
        
        features = np.zeros((*shape, 16), dtype=np.float32)
        
        # Get bands
        b02 = bands.get('B02', np.zeros(shape)) / scale
        b04 = bands.get('B04', np.zeros(shape)) / scale
        b08 = bands.get('B08', np.zeros(shape)) / scale
        b11 = bands.get('B11', np.zeros(shape)) / scale
        b12 = bands.get('B12', np.zeros(shape)) / scale
        
        # Tasseled Cap transformations. These coefficients are an
        # approximation in the spirit of the Landsat TM set, not a published
        # Sentinel-2 Tasseled Cap transform; they are duplicated in
        # _compute_spectral_features dims 11-13 and must stay identical there.
        # Brightness
        features[..., 0] = 0.304*b02 + 0.279*b04 + 0.474*b08 + 0.559*b11 + 0.508*b12
        # Greenness (negative red coefficient, as in the published transforms)
        features[..., 1] = -0.283*b02 - 0.66*b04 + 0.577*b08 + 0.388*b11 - 0.072*b12
        # Wetness
        features[..., 2] = 0.152*b02 + 0.197*b04 + 0.328*b08 - 0.725*b11 - 0.557*b12
        # Fourth component
        features[..., 3] = -0.8*b02 + 0.5*b04 + 0.1*b08 + 0.2*b11 - 0.3*b12
        
        # Disturbance index
        features[..., 4] = features[..., 0] - features[..., 1] - features[..., 2]
        
        # Forest cover fraction proxy
        ndvi = self._safe_ratio(b08 - b04, b08 + b04)
        features[..., 5] = np.clip(ndvi * 1.5 - 0.2, 0, 1)  # Approx forest fraction
        
        # Vegetation water content
        features[..., 6] = self._safe_ratio(b08 - b11, b08 + b11) * ndvi
        
        # Soil exposure index
        features[..., 7] = (1 - ndvi) * features[..., 0]
        
        # Shadow index
        features[..., 8] = np.sqrt(np.maximum(0, (1-b02) * (1-b04)))
        
        # Urban index
        features[..., 9] = self._safe_ratio(b11 - b08, b11 + b08) + 0.5
        
        # Combined vegetation health
        nbr = self._safe_ratio(b08 - b12, b08 + b12)
        ndmi = self._safe_ratio(b08 - b11, b08 + b11)
        features[..., 10] = (ndvi + nbr + ndmi) / 3
        
        # Vegetation structure complexity
        features[..., 11] = np.std([ndvi, nbr, ndmi], axis=0)
        
        # Photosynthetic activity
        features[..., 12] = b08 * ndvi
        
        # Canopy density proxy
        features[..., 13] = np.clip(b08 - b04 - b12, -1, 1)
        
        # Fire susceptibility index
        features[..., 14] = (1 - ndmi) * features[..., 0]
        
        # Ecosystem health composite
        features[..., 15] = (features[..., 1] + features[..., 2] + ndvi) / 3
        
        return np.clip(features, -3, 3)
    
    # ──────────────────────────────────────────────────────────────────────────
    # EMBEDDING GENERATION
    # ──────────────────────────────────────────────────────────────────────────
    
    def generate_embedding(
        self,
        bands: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Generate 128-dimensional embedding for a single image.
        
        Args:
            bands: Dict with 'B02', 'B04', 'B08', 'B11', 'B12' arrays
        
        Returns:
            (H, W, 128) embedding array

        The blocks are written straight into the output buffer and the L2
        normalisation is done in place, so the peak allocation is one full
        embedding plus one 32-dim block rather than three full embeddings.
        """
        sample = bands.get('B08', list(bands.values())[0])
        shape = sample.shape

        embedding = np.zeros((*shape, self.EMBEDDING_DIM), dtype=np.float32)

        embedding[..., 0:16] = self._compute_spectral_features(bands)
        embedding[..., 16:48] = self._compute_ratio_features(bands)

        if self.include_texture:
            embedding[..., 48:80] = self._compute_texture_features(bands)
        # else: left at zero

        if self.include_spatial:
            embedding[..., 80:112] = self._compute_spatial_features(bands)
        # else: left at zero

        embedding[..., 112:128] = self._compute_derived_features(bands)

        # L2 normalize in place if requested
        if self.normalize:
            norm = np.linalg.norm(embedding, axis=-1, keepdims=True)
            norm += 1e-8
            embedding /= norm

        return embedding
    
    def generate_timeseries(
        self,
        bands_timeseries: Dict[int, Dict[str, np.ndarray]],
        verbose: bool = True
    ) -> Dict[int, np.ndarray]:
        """
        Generate embeddings for multi-year time series.
        
        Args:
            bands_timeseries: {year: {'B02': arr, 'B04': arr, ...}}
            verbose: Print progress
        
        Returns:
            {year: (H, W, 128) embedding array}
        """
        embeddings = {}
        
        for year in sorted(bands_timeseries.keys()):
            if verbose:
                print(f"   Generating embeddings for {year}...", end=" ")
            
            embeddings[year] = self.generate_embedding(bands_timeseries[year])
            
            if verbose:
                shape = embeddings[year].shape
                print(f"OK shape {shape}")
        
        return embeddings
    
    def generate_multitemporal_embedding(
        self,
        multi_bands: List[Dict[str, np.ndarray]],
        aggregation: str = 'median'
    ) -> np.ndarray:
        """
        Generate embedding from multiple scenes (multitemporal composite).
        
        This creates more robust embeddings by:
        - Reducing cloud/shadow artifacts
        - Capturing phenological variation
        - Improving SNR through aggregation
        
        Args:
            multi_bands: List of band dicts from different dates
            aggregation: How to combine embeddings ('median', 'mean', 'max_green')

        Returns:
            (H, W, 128) composite embedding array

        Memory: the stack of N scene embeddings is unavoidable (a median needs
        all values), so this costs ``N * H * W * 128 * 4`` bytes - about
        2.5 GB for five scenes of 1000 x 1000 pixels. The stack is filled one
        scene at a time and reduced in row blocks with ``overwrite_input``, so
        nothing beyond that stack plus the composite is held at once.
        """
        if aggregation not in ('median', 'mean', 'max_green'):
            raise ValueError(f"Unknown aggregation: {aggregation}")

        if len(multi_bands) == 1:
            return self.generate_embedding(multi_bands[0])

        # Fill the stack scene by scene so that only one intermediate
        # embedding exists at a time.
        first = self.generate_embedding(multi_bands[0])
        n = len(multi_bands)
        H, W, D = first.shape
        stacked = np.empty((n, H, W, D), dtype=np.float32)
        stacked[0] = first
        del first
        for i in range(1, n):
            stacked[i] = self.generate_embedding(multi_bands[i])

        composite = np.empty((H, W, D), dtype=np.float32)

        # Reduce in row blocks of roughly 32 MB per scene, so the reduction
        # itself never allocates another full copy of the stack.
        block = max(1, int(8_000_000 // (W * D)))

        if aggregation == 'median':
            # Median is robust to outliers (clouds, shadows)
            for r0 in range(0, H, block):
                r1 = min(r0 + block, H)
                composite[r0:r1] = np.median(
                    stacked[:, r0:r1], axis=0, overwrite_input=True
                )
        elif aggregation == 'mean':
            for r0 in range(0, H, block):
                r1 = min(r0 + block, H)
                composite[r0:r1] = np.mean(stacked[:, r0:r1], axis=0)
        else:  # max_green: take each pixel from the greenest scene (max NDVI)
            ndvi_dim = 0  # NDVI is the first spectral feature
            for r0 in range(0, H, block):
                r1 = min(r0 + block, H)
                best_idx = np.argmax(stacked[:, r0:r1, :, ndvi_dim], axis=0)
                composite[r0:r1] = np.take_along_axis(
                    stacked[:, r0:r1], best_idx[None, ..., None], axis=0
                )[0]

        del stacked

        # Re-normalize after aggregation (in place)
        if self.normalize:
            norm = np.linalg.norm(composite, axis=-1, keepdims=True)
            norm += 1e-8
            composite /= norm

        return composite
    
    def generate_multitemporal_timeseries(
        self,
        multi_bands_timeseries: Dict[int, List[Dict[str, np.ndarray]]],
        aggregation: str = 'median',
        verbose: bool = True
    ) -> Dict[int, np.ndarray]:
        """
        Generate embeddings from multitemporal composites per year.
        
        Args:
            multi_bands_timeseries: {year: [bands_scene1, bands_scene2, ...]}
                where each bands_scene is {'B02': arr, 'B04': arr, ...}
            aggregation: Composite method ('median', 'mean', 'max_green')
            verbose: Print progress
        
        Returns:
            {year: (H, W, 128) embedding array}
        """
        embeddings = {}
        
        for year in sorted(multi_bands_timeseries.keys()):
            scenes = multi_bands_timeseries[year]
            n_scenes = len(scenes)
            
            if verbose:
                print(f"   {year}: {n_scenes} scene(s)...", end=" ")
            
            if n_scenes == 0:
                continue
            
            embeddings[year] = self.generate_multitemporal_embedding(
                scenes, aggregation=aggregation
            )
            
            if verbose:
                shape = embeddings[year].shape
                print(f"OK {aggregation} composite, shape {shape}")
        
        return embeddings
    
    def analyze_multitemporal(
        self,
        multi_bands_timeseries: Dict[int, List[Dict[str, np.ndarray]]],
        aggregation: str = 'median',
        verbose: bool = True
    ) -> EmbeddingResult:
        """
        Full pipeline with multitemporal composites.
        
        Args:
            multi_bands_timeseries: {year: [bands_scene1, bands_scene2, ...]}
            aggregation: Composite method
            verbose: Print progress
        
        Returns:
            EmbeddingResult
        """
        if verbose:
            total_scenes = sum(len(v) for v in multi_bands_timeseries.values())
            print("Generating multitemporal pixel feature embeddings...")
            print(f"   Total scenes: {total_scenes} across {len(multi_bands_timeseries)} years")
            print(f"   Aggregation: {aggregation}")
            
        embeddings = self.generate_multitemporal_timeseries(
            multi_bands_timeseries, aggregation, verbose
        )
        
        if verbose:
            print("Detecting embedding-based changes...")
            
        return self.detect_embedding_changes(embeddings)
    
    # ──────────────────────────────────────────────────────────────────────────
    # CHANGE DETECTION USING EMBEDDINGS
    # ──────────────────────────────────────────────────────────────────────────
    
    def embedding_distance(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
        metric: str = 'cosine'
    ) -> np.ndarray:
        """
        Compute distance between embeddings.
        
        Args:
            emb1, emb2: (H, W, 128) embedding arrays
            metric: 'cosine', 'euclidean', or 'manhattan'
        
        Returns:
            (H, W) distance array
        """
        if metric == 'cosine':
            # Cosine distance = 1 - cosine similarity
            dot = np.sum(emb1 * emb2, axis=-1)
            norm1 = np.linalg.norm(emb1, axis=-1) + 1e-8
            norm2 = np.linalg.norm(emb2, axis=-1) + 1e-8
            return 1.0 - dot / (norm1 * norm2)
        
        elif metric == 'euclidean':
            return np.sqrt(np.sum((emb1 - emb2) ** 2, axis=-1))
        
        elif metric == 'manhattan':
            return np.sum(np.abs(emb1 - emb2), axis=-1)
        
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    def detect_embedding_changes(
        self,
        embeddings: Dict[int, np.ndarray],
        threshold: float = None,
        metric: str = 'cosine',
        track_direction: bool = False
    ) -> EmbeddingResult:
        """
        Detect changes using embedding distance.

        Args:
            embeddings: {year: (H, W, 128) embedding array}
            threshold: Distance threshold for change (default: self.change_threshold)
            metric: Distance metric to use
            track_direction: Also return the 128-value difference vector of the
                strongest change per pixel. Off by default: the array is as
                large as a whole embedding (about 500 MB for 1000 x 1000
                pixels) and nothing in this repository consumes it.

        Returns:
            EmbeddingResult with change detection outputs
        """
        if threshold is None:
            threshold = self.change_threshold
            
        years = sorted(embeddings.keys())
        if len(years) < 2:
            raise ValueError("Need at least 2 years for change detection")
        
        shape = embeddings[years[0]].shape[:2]
        
        # Initialize outputs
        max_change = np.zeros(shape, dtype=np.float32)
        change_year = np.zeros(shape, dtype=np.int16)
        
        # Track change direction (difference vector of the strongest change)
        change_direction = (
            np.zeros((*shape, self.EMBEDDING_DIM), dtype=np.float32)
            if track_direction else None
        )

        # Compute year-over-year changes
        for i in range(len(years) - 1):
            y1, y2 = years[i], years[i+1]
            emb1, emb2 = embeddings[y1], embeddings[y2]

            # Compute distance
            dist = self.embedding_distance(emb1, emb2, metric)

            # Update where this is the largest change
            is_larger = dist > max_change
            max_change = np.where(is_larger, dist, max_change)
            change_year = np.where(is_larger, y2, change_year)

            # Track direction of change
            if track_direction:
                change_direction[is_larger] = (
                    emb2[is_larger] - emb1[is_larger]
                )

        # Confidence based on how much change exceeds threshold
        confidence = np.clip((max_change - threshold * 0.5) / (threshold * 2), 0, 1)
        confidence = np.where(max_change > threshold, confidence, 0)
        
        # Apply change year only where threshold exceeded
        change_year = np.where(max_change > threshold, change_year, 0)
        
        # EUDR compliance
        eudr_compliant = (change_year == 0) | (change_year <= self.eudr_cutoff)
        
        return EmbeddingResult(
            embeddings=embeddings,
            embedding_change=max_change,
            change_year=change_year,
            change_direction=change_direction,
            confidence=confidence,
            eudr_compliant=eudr_compliant
        )
    
    # ──────────────────────────────────────────────────────────────────────────
    # ANALYSIS & STATISTICS
    # ──────────────────────────────────────────────────────────────────────────
    
    def analyze(
        self,
        bands_timeseries: Dict[int, Dict[str, np.ndarray]],
        verbose: bool = True
    ) -> EmbeddingResult:
        """
        Full pipeline: generate embeddings and detect changes.
        
        Args:
            bands_timeseries: {year: {'B02': arr, 'B04': arr, ...}}
            verbose: Print progress
        
        Returns:
            EmbeddingResult
        """
        if verbose:
            print("Generating pixel feature embeddings...")
            
        embeddings = self.generate_timeseries(bands_timeseries, verbose)
        
        if verbose:
            print("Detecting embedding-based changes...")
            
        return self.detect_embedding_changes(embeddings)
    
    def compute_stats(self, result: EmbeddingResult) -> dict:
        """Compute summary statistics from embedding-based results."""
        total = result.change_year.size
        stable = int(np.sum(result.change_year == 0))
        pre_cutoff = int(np.sum(
            (result.change_year > 0) & (result.change_year <= self.eudr_cutoff)
        ))
        post_cutoff = int(np.sum(result.change_year > self.eudr_cutoff))
        
        # By year breakdown
        years_arr = result.change_year[result.change_year > 0]
        years_unique, counts = np.unique(years_arr, return_counts=True)
        by_year = dict(zip(years_unique.tolist(), counts.tolist()))
        
        return {
            'total_pixels': int(total),
            'stable': stable,
            'stable_pct': 100.0 * stable / total,
            'pre_cutoff': pre_cutoff,
            'pre_cutoff_pct': 100.0 * pre_cutoff / total,
            'post_cutoff': post_cutoff,
            'post_cutoff_pct': 100.0 * post_cutoff / total,
            'eudr_compliant_pct': 100.0 * (stable + pre_cutoff) / total,
            'by_year': by_year,
            # Averaged over exactly the mask they are guarded on: every pixel
            # with a detected change year, whether it falls before or after
            # the cutoff. Guarding on post_cutoff alone reported 0.0 for a
            # scene whose clearing all predates the cutoff.
            'mean_confidence': float(np.nanmean(
                result.confidence[result.change_year > 0]
            )) if (pre_cutoff + post_cutoff) > 0 else 0.0,
            'mean_embedding_change': float(np.nanmean(
                result.embedding_change[result.change_year > 0]
            )) if (pre_cutoff + post_cutoff) > 0 else 0.0,
            'method': 'pixel_feature_embeddings'
        }
    
    def get_pixel_embedding(
        self,
        embeddings: Dict[int, np.ndarray],
        row: int,
        col: int
    ) -> Dict[int, np.ndarray]:
        """
        Extract embedding time series for a single pixel.
        
        Args:
            embeddings: {year: (H, W, 128) array}
            row, col: Pixel coordinates
        
        Returns:
            {year: (128,) embedding vector}
        """
        return {year: emb[row, col, :] for year, emb in embeddings.items()}
    
    def find_similar_pixels(
        self,
        embeddings: np.ndarray,
        query_row: int,
        query_col: int,
        k: int = 10
    ) -> List[Tuple[int, int, float]]:
        """
        Find k most similar pixels to a query pixel.
        
        Args:
            embeddings: (H, W, 128) embedding array
            query_row, query_col: Query pixel coordinates
            k: Number of similar pixels to return
        
        Returns:
            List of (row, col, similarity) tuples
        """
        query = embeddings[query_row, query_col, :]
        
        # Compute similarities
        H, W, D = embeddings.shape
        flat = embeddings.reshape(-1, D)
        
        # Cosine similarity
        dots = flat @ query
        norms = np.linalg.norm(flat, axis=-1) + 1e-8
        query_norm = np.linalg.norm(query) + 1e-8
        sims = dots / (norms * query_norm)
        
        # Get top k (excluding query itself)
        top_k = np.argsort(sims)[::-1][:k+1]
        
        results = []
        for idx in top_k:
            r, c = divmod(idx, W)
            if r == query_row and c == query_col:
                continue
            results.append((r, c, float(sims[idx])))
            if len(results) >= k:
                break
        
        return results
    
    # ──────────────────────────────────────────────────────────────────────────
    # UTILITIES
    # ──────────────────────────────────────────────────────────────────────────
    
    @staticmethod
    def _safe_ratio(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
        """Safe division avoiding NaN/Inf."""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = num / (denom + 1e-10)
            return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
