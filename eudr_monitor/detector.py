"""
Multi-index ensemble deforestation detection with an EUDR cutoff rule.

Four normalised Sentinel-2 indices are computed per acquisition year:

    NDVI  (B08, B04)  general greenness
    NBR   (B08, B12)  burn / severe disturbance, the SWIR2 contrast is large
                      when canopy is replaced by soil, ash or bare ground
    NDMI  (B08, B11)  canopy moisture, drops before greenness in degradation
    EVI   (B08, B04, B02)  greenness with soil and aerosol correction, less
                      prone to saturation over dense tropical canopy

For each consecutive year pair the per-index drop is stacked and reduced with
a **median**, and a pixel is only flagged when at least ``min_indices_agree``
of the indices exceed ``change_threshold`` on their own. A median over the
index stack is insensitive to a single index going wrong, which is the normal
failure mode here: haze inflates blue and wrecks EVI, a thin cirrus veil
depresses NDVI alone, seasonal leaf drop moves NDVI far more than NBR. One
index misbehaving cannot move the median; a real clearing moves all four in
the same direction.

The two tests are NOT independent at the shipped defaults
---------------------------------------------------------
With three or four indices available, ``median(drops) > deforest_threshold``
already implies that at least two individual drops exceed
``deforest_threshold``, and therefore also ``change_threshold`` whenever
``change_threshold <= deforest_threshold`` (0.15 <= 0.25 by default). Sort the
drops ascending: for four values the median is (d2+d3)/2, so a median above T
forces d3 > T and d4 >= d3 > T. The vote can only block a pixel when

    * ``min_indices_agree > floor(n_indices / 2) + (n_indices % 2)``, i.e. 3 or
      more with four indices, or
    * ``change_threshold > deforest_threshold``, or
    * only two indices are available (then the median is the mean of both).

At the shipped defaults (four indices, change 0.15, deforest 0.25, quorum 2)
the vote never rejects a pixel that the median test accepts, and the reported
confidence is therefore 1.0 for essentially every flagged pixel. This is
asserted in ``tests/test_smoke.py`` rather than assumed. Raise
``min_indices_agree`` to 3 if you want the vote to be a real second test.

The EUDR cutoff rule is deliberately simple: a pixel whose detected clearing
year is 0 (stable) or not later than ``eudr_cutoff`` is marked compliant,
anything later is not. See the README for why that is an analysis signal and
not a compliance determination.

All thresholds are constructor arguments. The defaults are heuristic values
that produced plausible maps over the two case-study areas. They have not
been calibrated against reference data.
"""

import warnings
from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.ndimage import median_filter

__all__ = ["DeforestationResult", "RobustDeforestationDetector"]


@dataclass
class DeforestationResult:
    """Results from deforestation analysis."""
    deforestation_year: np.ndarray   # Year of deforestation (0 = stable)
    confidence: np.ndarray           # Fraction of indices that voted for change,
                                     # at flagged pixels; 0 everywhere else
    max_change: np.ndarray           # Ensemble (median) change magnitude at
                                     # flagged pixels; 0 everywhere else - this
                                     # is NOT a per-pixel maximum over the scene
    eudr_compliant: np.ndarray       # True if compliant (no post-cutoff clearing)
    index_stack: Dict                # Time series of indices


class RobustDeforestationDetector:
    """
    Multi-index ensemble approach for robust deforestation detection.
    
    Uses multiple vegetation indices (NDVI, NBR, NDMI, EVI) to reduce 
    false positives from seasonal variation, clouds, and noise.
    
    A pixel is flagged when the median of the per-index drops exceeds
    ``deforest_threshold`` AND at least ``min_indices_agree`` indices each
    exceed ``change_threshold``. Read the module docstring before quoting the
    second condition as an independent test: at the shipped defaults it is
    implied by the first one and never rejects anything.

    Usage (time-series mode):
        detector = RobustDeforestationDetector(eudr_cutoff=2020)
        result = detector.analyze(bands_timeseries)  # {year: {'B04':..., 'B08':...}}
        stats = detector.compute_stats(result)
    
    All thresholds can be configured via constructor parameters.

    Known gap: ``forest_ndvi_min`` / ``forest_nbr_min`` / ``forest_ndmi_min``
    are accepted and stored but are not applied anywhere yet. There is no
    forest mask, so every pixel is analysed, water and roads and existing
    cropland included. Interpreting the output requires knowing what the land
    cover was to begin with.
    """
    
    def __init__(
        self,
        eudr_cutoff: int = 2020,
        change_threshold: float = 0.15,
        deforest_threshold: float = 0.25,
        min_indices_agree: int = 2,
        forest_ndvi_min: float = 0.5,
        forest_nbr_min: float = 0.3,
        forest_ndmi_min: float = 0.1,
        apply_median_filter: bool = True,
        median_filter_size: int = 3
    ):
        """
        Initialize detector with configurable parameters.
        
        Args:
            eudr_cutoff: EUDR cutoff year (Dec 31 of this year)
            change_threshold: Minimum index change to consider as potential change
            deforest_threshold: Strong change threshold = definite deforestation
            min_indices_agree: Minimum number of indices that must agree on change (1-4)
            forest_ndvi_min: Minimum NDVI for forest classification
            forest_nbr_min: Minimum NBR for forest classification
            forest_ndmi_min: Minimum NDMI for forest classification
            apply_median_filter: Whether to apply median filter to reduce noise
            median_filter_size: Size of median filter kernel
        """
        self.eudr_cutoff = eudr_cutoff
        self.change_threshold = change_threshold
        self.deforest_threshold = deforest_threshold
        self.min_indices_agree = min_indices_agree
        self.forest_ndvi_min = forest_ndvi_min
        self.forest_nbr_min = forest_nbr_min
        self.forest_ndmi_min = forest_ndmi_min
        self.apply_median_filter = apply_median_filter
        self.median_filter_size = median_filter_size
    
    # ──────────────────────────────────────────────────────────────────────────
    # SPECTRAL INDICES
    # ──────────────────────────────────────────────────────────────────────────
    
    @staticmethod
    def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
        """Normalized Difference Vegetation Index: (NIR-Red)/(NIR+Red)"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = (nir - red) / (nir + red + 1e-10)
            return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    
    @staticmethod
    def nbr(nir: np.ndarray, swir2: np.ndarray) -> np.ndarray:
        """Normalized Burn Ratio: (NIR-SWIR2)/(NIR+SWIR2) - detects vegetation loss"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = (nir - swir2) / (nir + swir2 + 1e-10)
            return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    
    @staticmethod
    def ndmi(nir: np.ndarray, swir1: np.ndarray) -> np.ndarray:
        """Normalized Difference Moisture Index: (NIR-SWIR1)/(NIR+SWIR1)"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = (nir - swir1) / (nir + swir1 + 1e-10)
            return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    
    @staticmethod
    def evi(nir: np.ndarray, red: np.ndarray, blue: np.ndarray) -> np.ndarray:
        """Enhanced Vegetation Index - better in high biomass regions"""
        G, C1, C2, L = 2.5, 6.0, 7.5, 1.0
        with np.errstate(divide='ignore', invalid='ignore'):
            denom = nir + C1 * red - C2 * blue + L + 1e-10
            result = G * (nir - red) / denom
            return np.clip(np.nan_to_num(result, nan=0.0), -1, 1)
    
    # ──────────────────────────────────────────────────────────────────────────
    # COMPUTE INDICES FROM BANDS
    # ──────────────────────────────────────────────────────────────────────────
    
    def compute_indices(self, bands: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Compute all vegetation indices from Sentinel-2 bands.
        
        Args:
            bands: Dict with keys 'B02','B04','B08','B11','B12'
                   Values should be reflectance (0-1) or DN (0-10000)
        
        Returns:
            Dict with 'ndvi', 'nbr', 'ndmi', 'evi' arrays
        """
        # Auto-detect scale (DN vs reflectance)
        sample = bands.get('B08', bands.get('B04', list(bands.values())[0]))
        scale = 10000.0 if np.nanmax(sample) > 100 else 1.0
        
        blue = bands.get('B02', np.zeros_like(sample)) / scale
        red = bands.get('B04', np.zeros_like(sample)) / scale
        nir = bands.get('B08', np.zeros_like(sample)) / scale
        swir1 = bands.get('B11', np.zeros_like(sample)) / scale
        swir2 = bands.get('B12', np.zeros_like(sample)) / scale
        
        result = {'ndvi': self.ndvi(nir, red)}
        
        if 'B12' in bands:
            result['nbr'] = self.nbr(nir, swir2)
        if 'B11' in bands:
            result['ndmi'] = self.ndmi(nir, swir1)
        if 'B02' in bands:
            result['evi'] = np.clip(self.evi(nir, red, blue), -1, 1)
        
        return result
    
    # ──────────────────────────────────────────────────────────────────────────
    # CHANGE DETECTION (TIME-SERIES)
    # ──────────────────────────────────────────────────────────────────────────
    
    def detect_changes(
        self,
        indices_timeseries: Dict[int, Dict[str, np.ndarray]]
    ) -> DeforestationResult:
        """
        Detect deforestation year from time series of indices.
        
        Args:
            indices_timeseries: {year: {'ndvi': arr, 'nbr': arr, ...}}
        
        Returns:
            DeforestationResult with per-pixel classifications
        """
        years = sorted(indices_timeseries.keys())
        if len(years) < 2:
            raise ValueError("Need at least 2 years for change detection")
        
        # Get shape from first year
        shape = indices_timeseries[years[0]]['ndvi'].shape
        
        # Initialize output arrays
        deforest_year = np.zeros(shape, dtype=np.int16)
        max_change = np.zeros(shape, dtype=np.float32)
        confidence = np.zeros(shape, dtype=np.float32)
        
        # Compute year-over-year changes for each index
        for i in range(len(years) - 1):
            y1, y2 = years[i], years[i+1]
            idx1, idx2 = indices_timeseries[y1], indices_timeseries[y2]
            
            # Calculate change magnitude for each index
            changes = {}
            for idx_name in ['ndvi', 'nbr', 'ndmi', 'evi']:
                if idx_name in idx1 and idx_name in idx2:
                    # Negative change = loss of vegetation
                    changes[idx_name] = idx1[idx_name] - idx2[idx_name]
            
            if not changes:
                continue

            if len(changes) < self.min_indices_agree:
                warnings.warn(
                    f"{y1}->{y2}: only {len(changes)} index/indices available "
                    f"({', '.join(sorted(changes))}) but min_indices_agree="
                    f"{self.min_indices_agree}. No pixel can ever be flagged "
                    f"for this year pair. Download the bands the missing "
                    f"indices need (B02 for EVI, B11 for NDMI, B12 for NBR) "
                    f"or lower min_indices_agree.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Robust ensemble: median of all index changes
            change_stack = np.stack(list(changes.values()), axis=-1)
            ensemble_change = np.median(change_stack, axis=-1)
            
            # Count how many indices agree on significant change
            n_agree = np.sum(change_stack > self.change_threshold, axis=-1)
            
            # Deforestation: strong change + multiple indices agree
            is_deforest = (ensemble_change > self.deforest_threshold) & (n_agree >= self.min_indices_agree)
            
            # Only update if this is the strongest change seen
            stronger = ensemble_change > max_change
            update_mask = is_deforest & stronger
            
            deforest_year[update_mask] = y2
            max_change[update_mask] = ensemble_change[update_mask]
            confidence[update_mask] = n_agree[update_mask] / len(changes)
        
        # Apply median filter to reduce noise. Confidence and max_change get
        # the same treatment, otherwise pixels the filter *adds* would carry
        # confidence 0 and drag the reported mean down, and pixels it removes
        # would keep a magnitude without a year.
        if self.apply_median_filter:
            size = self.median_filter_size
            deforest_year = median_filter(deforest_year, size=size).astype(np.int16)
            confidence = median_filter(confidence, size=size)
            max_change = median_filter(max_change, size=size)
            stable = deforest_year == 0
            confidence[stable] = 0.0
            max_change[stable] = 0.0

        # EUDR compliance
        eudr_compliant = (deforest_year == 0) | (deforest_year <= self.eudr_cutoff)
        
        return DeforestationResult(
            deforestation_year=deforest_year,
            confidence=confidence,
            max_change=max_change,
            eudr_compliant=eudr_compliant,
            index_stack=indices_timeseries
        )
    
    # ──────────────────────────────────────────────────────────────────────────
    # FULL PIPELINE: BANDS → RESULT
    # ──────────────────────────────────────────────────────────────────────────
    
    def analyze(self, bands_timeseries: Dict[int, Dict[str, np.ndarray]]) -> DeforestationResult:
        """
        Full pipeline: compute indices and detect deforestation.
        
        Args:
            bands_timeseries: {year: {'B02': arr, 'B04': arr, 'B08': arr, ...}}
        
        Returns:
            DeforestationResult
        """
        # Compute indices for each year
        indices_ts = {year: self.compute_indices(bands) for year, bands in bands_timeseries.items()}
        
        # Detect changes
        return self.detect_changes(indices_ts)
    
    # ──────────────────────────────────────────────────────────────────────────
    # STATISTICS
    # ──────────────────────────────────────────────────────────────────────────
    
    def compute_stats(self, result: DeforestationResult) -> dict:
        """Compute summary statistics from results."""
        total = result.deforestation_year.size
        stable = int(np.sum(result.deforestation_year == 0))
        pre_cutoff = int(np.sum((result.deforestation_year > 0) & (result.deforestation_year <= self.eudr_cutoff)))
        post_cutoff = int(np.sum(result.deforestation_year > self.eudr_cutoff))
        
        # By year breakdown
        years_arr = result.deforestation_year[result.deforestation_year > 0]
        years_unique, counts = np.unique(years_arr, return_counts=True)
        by_year = dict(zip(years_unique.tolist(), counts.tolist()))
        
        return {
            'total_pixels': int(total),
            'stable_forest': stable,
            'stable_pct': 100.0 * stable / total,
            'pre_cutoff': pre_cutoff,
            'pre_cutoff_pct': 100.0 * pre_cutoff / total,
            'post_cutoff': post_cutoff,
            'post_cutoff_pct': 100.0 * post_cutoff / total,
            'eudr_compliant_pct': 100.0 * (stable + pre_cutoff) / total,
            'by_year': by_year,
            # Averaged over exactly the mask it is guarded on: all pixels with
            # a detected clearing year, before or after the cutoff. Guarding
            # on post_cutoff alone reported 0.00 for scenes whose clearing all
            # predates the cutoff, even though those pixels had confidence 1.0.
            'mean_confidence': float(
                np.nanmean(result.confidence[result.deforestation_year > 0])
            ) if (pre_cutoff + post_cutoff) > 0 else 0.0
        }
    
    @staticmethod
    def estimate_area(
        pixel_count: int,
        resolution: float,
        unit: str = 'ha'
    ) -> float:
        """
        Convert pixel count to area.

        Args:
            pixel_count: Number of pixels
            resolution: Pixel size in meters. Required, deliberately without a
                default: the shipped pipeline runs at 20 m, and silently
                assuming 10 m would understate every area by a factor of four.
            unit: 'ha' for hectares, 'km2' for square kilometers, 'm2' for sq meters

        Returns:
            Area in specified units
        """
        area_m2 = pixel_count * (resolution ** 2)
        
        if unit == 'ha':
            return area_m2 / 10000
        elif unit == 'km2':
            return area_m2 / 1000000
        else:
            return area_m2
