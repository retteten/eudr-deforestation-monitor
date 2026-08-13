# eudr-deforestation-monitor

*Pixel-level forest change detection from Sentinel-2 time series, classified against the EUDR cutoff date of 31 December 2020.*

## What this is

Regulation (EU) 2023/1115, the EU Deforestation Regulation, turns a date into a
market access condition. Cattle, cocoa, coffee, oil palm, rubber, soy and wood
will only be allowed on the EU market if they were produced on land that was not
deforested after 31 December 2020. The operator has to say where the commodity
was grown, plot by plot, and has to be able to back that up. So the technical
question underneath the regulation is narrow and concrete: for a given patch of
ground, was there forest there in 2020, and is there still forest there now?

**When the obligations start to bite is a moving target. The cutoff date is
not.** The regulation entered into force on 29 June 2023, but the date from
which operators and traders actually have to comply has been postponed twice by
amending regulations: first by [Regulation (EU)
2024/3234](https://eur-lex.europa.eu/eli/reg/2024/3234/oj), then by [Regulation
(EU) 2025/2650](https://eur-lex.europa.eu/eli/reg/2025/2650/oj) of 19 December
2025, which as checked in August 2026 sets the start of application at 30 December 2026
for operators and traders generally and 30 June 2027 for natural persons and for
micro and small undertakings. Treat any date in this README as a pointer, not as
the legal position: the mechanism is that the application date lives in
Article 38 and can be moved by a further amending regulation without touching
anything else. Check it at the source before you rely on it — the [consolidated
text on EUR-Lex](https://eur-lex.europa.eu/eli/reg/2023/1115) is authoritative,
and the [Commission's EUDR
page](https://environment.ec.europa.eu/topics/forests/deforestation/regulation-deforestation-free-products_en)
carries the current timeline. What none of the postponements has touched is the
31 December 2020 cutoff itself: it sits in the definition of "deforestation-free"
in Article 2(13), it has survived every amendment so far, and the remote sensing
question below is therefore unaffected by the timing debate. Land cleared in
2022 does not become compliant because the paperwork deadline moved.

Sentinel-2 can answer that at 10-20 m, for free, globally, back to 2017. The
hard part is not getting the imagery, it is not fooling yourself with it. A
single vegetation index over two dates will happily report deforestation where
there was a dry spell, a passing haze layer, a harvest, or a slightly different
sun angle. This repository takes the position that a change claim tied to a
legal cutoff date has to survive more than one way of looking at the pixel.

Two detectors implement that idea. The first computes four independent
normalised indices per year (NDVI, NBR, NDMI, EVI) and flags a pixel only when
the median of their year-over-year drops crosses a threshold, so that one
misbehaving index cannot carry a detection on its own. (It also counts how many
indices agree; at the shipped thresholds that count is implied by the median
test and adds nothing, which is set out in full below rather than glossed
over.) The second stacks 128 hand-built features per pixel - indices, band
ratios, local texture, multi-scale neighbourhood context, Tasseled Cap
components - and compares years by cosine distance in that space. Both then
apply the same cutoff rule: a pixel whose detected clearing year falls after
2020 is separated from one where it falls before, because under the regulation
those two are not the same thing at all.

A working end-to-end notebook goes from CDSE credentials to downloaded imagery
to per-pixel classification to an interactive map, over two case-study
frontiers: the coffee landscape of Đắk Lắk in the Vietnamese Central Highlands,
and the fishbone clearing pattern along BR-364 near Jaci-Paraná in Rondônia,
Brazil.

**This is an analysis tool, not a compliance instrument.** Read
[Status and limitations](#status-and-limitations) before drawing any conclusion
from its output. Nothing here has been validated against reference data.

## Quick start

You need a free Copernicus Data Space Ecosystem account. **No credentials are
included in this repository** and none are needed to read the code - only to
run it against live data.

```bash
git clone https://github.com/retteten/eudr-deforestation-monitor.git
cd eudr-deforestation-monitor

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install jupyterlab
```

Get credentials (takes about two minutes, no payment details required):

1. Register at <https://dataspace.copernicus.eu>.
2. Open <https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings>.
3. Under *OAuth clients*, create a client. Copy the client ID and the secret -
   the secret is shown exactly once.

Then:

```bash
cp .env.example .env      # Windows: copy .env.example .env
# edit .env and fill in CDSE_CLIENT_ID and CDSE_CLIENT_SECRET
```

Check that the package imports, that the credential guard works, and that both
detectors still recover a known clearing — no credentials and no network needed
for the last one:

```bash
python -c "import eudr_monitor; print(eudr_monitor.__all__)"
python tests/test_smoke.py          # or: pytest tests/
```

Run the pipeline:

```bash
jupyter lab notebooks/EUDR_Deforestation.ipynb
```

The notebook loads `.env` automatically if `python-dotenv` is installed.
Otherwise export the two variables in your shell first. Everything the run
downloads or produces goes to `sentinel_data/`, which is git-ignored.

**What the shipped configuration costs.** The default is a 20 x 20 km AOI at
20 m (985 x 999 pixels), six years, five scenes per year, embedding detector.
That is 30 Process API requests of about 20 MB each, roughly 600 MB of
download, and it is the memory-hungry path:

| Detection path (no visualisation cells) | Peak RAM | Compute time |
|---|---|---|
| Index ensemble, six years, one 985 x 999 scene per year | 0.36 GB | ~1 s |
| Embedding detector, six years x five scenes, 500 x 500 px | 1.83 GB | 32 s |
| Embedding detector, six years x five scenes, 700 x 700 px | 3.29 GB | 77 s |
| Embedding detector, shipped 985 x 999 px AOI | ~6.3 GB | ~2.5 min |

Measured on Windows with numpy 2.5 as peak working set, excluding download
time; memory scales linearly in pixel count, and the last row is that linear
extrapolation from the two measured sizes (the notebook prints the same
forecast from its own configuration before it downloads anything). **An 8 GB
machine will struggle with the shipped defaults.** Lower `SCENES_PER_YEAR`,
shrink `AOI_SIZE_KM`, or set `USE_EMBEDDINGS = False`: the index ensemble
holds no 128-value stack at all, so the run is then dominated by the imagery
itself (about 600 MB with `USE_MULTITEMPORAL = True`, which loads all five
scenes per year even though the index path uses only the least cloudy one).
`SAVE_EMBEDDINGS` defaults to `False` because the NPZ for this configuration
is several gigabytes.

Those rows are the detection call, so they are a floor rather than the peak of a
full notebook run: the visualisation cells come afterwards and hold arrays of
their own. The expensive one was the embedding PCA cell, which stacked the first
and last year's embeddings into a single array before fitting — one more full
copy of `2 x 985 x 999 x 128` float32, about 1.0 GB at the shipped size. It now
fits the PCA on 50,000 random pixels per year and projects the rest in blocks.
Measured at the two sizes in the table with scikit-learn 1.9, that removes
0.27 GB at 500 x 500 and 0.48 GB at 700 x 700 from the peak of that cell, which
is the size of the copy in each case; the figure it draws is unchanged. What
remains on top of the detection peak is still substantial: the change cell
computes `abs(emb_last - emb_first)` over the full embeddings, which is roughly
1.0 GB at the shipped size (about 0.26 GB at 500 x 500 and 0.50 GB at
700 x 700) — budget for it rather than assuming the table above is the ceiling.

Using the library directly:

```python
import rasterio
from eudr_monitor import AOI, SentinelHubAPI, RobustDeforestationDetector

BANDS = ["B02", "B04", "B08", "B11", "B12"]
aoi = AOI.from_center("Rondonia", lon=-63.50, lat=-9.90, size_km=20)
api = SentinelHubAPI(download_dir="sentinel_data")   # reads CDSE_* from the environment

bands_by_year = {}
for year in (2019, 2024):
    scenes = api.search(aoi, f"{year}-06-01", f"{year}-09-30", cloud_cover_max=5)
    path = api.download_area(aoi, date=scenes[0].date, bands=BANDS, resolution=20)
    with rasterio.open(path) as src:                 # GeoTIFF -> {band: array}
        data = src.read()
    bands_by_year[year] = {b: data[i] for i, b in enumerate(BANDS)}

detector = RobustDeforestationDetector(eudr_cutoff=2020)
result = detector.analyze(bands_by_year)
stats = detector.compute_stats(result)
print(stats["post_cutoff"], "pixels =",
      detector.estimate_area(stats["post_cutoff"], resolution=20), "ha")
```

## How it works

### Only download the pixels you need

The obvious way to get Sentinel-2 data is to search the catalogue and pull the
matching granules. A granule is 110 x 110 km and about 1 GB. For a 20 x 20 km
area of interest across six years and five dates per year that is roughly 30 GB
of download to use about 3% of it.

`SentinelHubAPI` uses the Sentinel Hub Process API hosted on CDSE instead. It
sends a bounding box, a date, a band list and a generated evalscript, and gets
back a GeoTIFF containing exactly the requested area at the requested ground
resolution. The evalscript is built at request time
(`_create_evalscript_reflectance`), so the band set is a parameter rather than
something hardcoded, and reflectance scaling by 10000 happens server-side. A
20 km AOI at 20 m is 985 x 999 pixels; five bands as float32 is
985 x 999 x 5 x 4 B = 19.7 MB per date, before whatever compression the server
applies to the GeoTIFF. Thirty of those, the shipped six-year configuration,
is about 600 MB rather than tens of gigabytes.

The OAuth2 client-credentials token expires after about ten minutes.
`authenticate()` caches it and refreshes at eight, so long download loops do not
fail halfway through.

`SentinelAPI` is retained as a second, independent client for the OData
catalogue and full-granule ZIP downloads, for the cases where you genuinely need
the whole scene and its metadata. The notebook does not use it.

### Finding usable imagery

Optical deforestation monitoring in the tropics is mostly a cloud problem. The
notebook carries per-region dry-season windows (`REGION_SEASONS`) rather than
searching whole calendar years: June-September for Rondônia, January-April for
the Vietnamese Central Highlands, November-February for West African cocoa. The
search window matters more than the cloud threshold, because the wet-season
scenes that a naive year-wide search returns are unusable regardless.

`VIETNAM_SEASONS` in `eudr_monitor/api.py` encodes the same idea inside the
library, with `search_seasonal()` walking month by month, de-duplicating by
date, and rolling November and December back into the previous calendar year
for the two seasons that straddle December (`dry`, Nov-Apr, and `early_dry`,
Nov-Feb). The other three sit inside one calendar year and need no rollover.

Within each year the notebook downloads up to five of the least cloudy scenes.
What happens to them next differs between the two detectors, and the
difference matters:

- **Embedding detector** (`USE_EMBEDDINGS = True`, the shipped default): each
  of the five scenes is turned into its own 128-value-per-pixel vector, and
  the **median is then taken across scenes in that feature space**, dimension
  by dimension (`generate_multitemporal_embedding`). It is a median composite,
  but of features, not of reflectance. The outlier argument still applies to
  every feature that is a monotone function of the bands, which is most of
  them; it applies only loosely to the texture and neighbourhood features,
  where a cloud edge moves the value in a way that is not simply "too bright".
- **Index ensemble** (`USE_EMBEDDINGS = False`): no compositing at all. The
  notebook uses `scenes[0]`, the single least cloudy scene of the year, and so
  does every index figure in the notebook, including
  `results/multi_index_change_daklak_2019_2024.png`. Cloud robustness here
  rests entirely on the `CLOUD_MAX_PERCENT = 5` search filter and on the
  agreement between four indices, not on compositing.

Per-band median compositing before index computation would be the obvious
improvement and is not implemented.

### Four indices, and why the ensemble beats any one of them

`RobustDeforestationDetector` computes four normalised indices per year:

| Index | Bands | What it responds to |
|---|---|---|
| NDVI | (B08 - B04) / (B08 + B04) | Greenness. The general-purpose vegetation signal, but saturates over dense canopy and is strongly seasonal. |
| NBR | (B08 - B12) / (B08 + B12) | Vegetation loss and burn severity. SWIR2 rises sharply when canopy is replaced by soil, ash or bare ground. |
| NDMI | (B08 - B11) / (B08 + B11) | Canopy water content. Often drops before greenness does, which makes it the sensitive one for degradation rather than clear-cut. |
| EVI | 2.5 (B08 - B04) / (B08 + 6 B04 - 7.5 B02 + 1) | Greenness with soil-background and aerosol correction. Less prone to saturation over dense tropical canopy than NDVI. |

The four are not redundant, and that is the whole point. They are driven by
different physics and they fail differently. Haze inflates the blue band and
therefore wrecks EVI specifically, because EVI is the only one of the four that
uses B02. A thin cirrus veil depresses NDVI. Seasonal leaf drop moves NDVI far
more than it moves NBR. Soil moisture after rain moves NDMI on its own.

So the detector never trusts one index. For each consecutive year pair it stacks
the per-index drops and applies two conditions (`detect_changes`):

1. **Median reduction.** `ensemble_change = median(drops)`. With four values,
   one index going wrong cannot move the median. That single number is then
   tested against `deforest_threshold` (default 0.25).
2. **Voting.** It counts how many indices individually exceed
   `change_threshold` (default 0.15), and requires at least
   `min_indices_agree` of them (default 2).

**These two conditions are not independent at the shipped defaults, and the
second one never rejects anything.** Sort four drops ascending: the median is
`(d2 + d3) / 2`, so a median above 0.25 forces `d3 > 0.25` and `d4 >= d3`, i.e.
at least two individual drops above 0.25 and therefore above the voting
threshold of 0.15. The vote can only bite if `min_indices_agree >= 3`, or if
`change_threshold > deforest_threshold`, or if only two indices are available
(NDVI needs B04/B08, NBR needs B12, NDMI needs B11, EVI needs B02). The
synthetic test in `tests/test_smoke.py` asserts exactly this: of the 144 pixels
that pass the median test, zero are blocked by the vote. Confidence, which is
the fraction of indices that voted, is consequently 1.0 for every flagged pixel
in that test rather than the "2 of 4" the design suggests. The defaults are
left as they are because they produced the maps this repository was built to
look at; raise `min_indices_agree` to 3 to make the vote a real second test.

What the ensemble does buy, at any setting, is the median: an atmospheric or
phenological artefact that moves one index cannot move the median of four. A
3x3 median filter afterwards removes isolated salt-and-pepper detections, on
the reasoning that a single 20 m pixel of clearing surrounded by intact forest
is much more likely to be noise than a real event. The same filter is applied
to the confidence and magnitude rasters, so that pixels the filter adds are not
reported with confidence 0.

### The cutoff rule

This is deliberately the simplest part of the code:

```python
eudr_compliant = (deforest_year == 0) | (deforest_year <= self.eudr_cutoff)
```

A pixel is either stable (`0`), cleared no later than the cutoff year, or
cleared after it. Only the third category is separated out. `compute_stats()`
reports the split as pixel counts and percentages, plus a per-year breakdown,
and `estimate_area()` converts pixel counts to hectares — its `resolution`
argument is deliberately required, because the pipeline runs at 20 m and a
silent 10 m default would understate every area fourfold.

The regulatory cutoff is a moment, 31 December 2020, while the detector's time
resolution is one annual composite. A clearing is attributed to the later year
of the pair it was detected in. That is fine for a clearing in 2023 and it is
exactly the wrong granularity for one in December 2020.

### The 128-value feature vectors

`PixelFeatureEmbeddings` is the second detector. It builds a 128-value vector
per pixel from five blocks: 16 spectral indices, 32 band ratios and normalised
bands, 32 texture features from local mean/variance/gradient windows, 32
multi-scale neighbourhood statistics at 3/7/11/21 pixels (`spatial_scales`,
exactly four because the block is 32 values wide), and 16 Tasseled Cap style
derived features. The Tasseled Cap coefficients are an approximation in the
spirit of the Landsat set, not a published Sentinel-2 transform. The vector is
L2-normalised, and years are compared by cosine distance. The width is not a
parameter: it is fixed at 128 by the five blocks.

The argument for it is the same one as for the index ensemble, taken further: a
clearing changes spectra *and* texture *and* neighbourhood context at once,
whereas most artefacts change only spectra. The cost is interpretability - a
cosine distance of 0.15 does not tell you what changed.

### A note on naming

`PixelFeatureEmbeddings` is **not** TESSERA, the pixel-wise Earth-observation
foundation model from the University of Cambridge
([paper](https://arxiv.org/abs/2506.20380),
[code](https://github.com/ucam-eo/tessera)). This repository does not contain,
reimplement, wrap or approximate that model, and none of its weights are used
anywhere.

| | TESSERA (Cambridge) | `PixelFeatureEmbeddings` (this repo) |
|---|---|---|
| How the vector is produced | Self-supervised training (Barlow Twins) on large unlabelled archives | Fixed arithmetic: indices, ratios, local statistics, Tasseled Cap |
| Learned parameters | Model weights | None |
| Inputs | Sentinel-1 + Sentinel-2 time series | Sentinel-2 optical bands only |
| Transferability | Embeddings comparable across space and time | Comparable only within one analysis run over one area |
| Why 128 values | Chosen latent width of the trained model | Sum of the five hand-built blocks (16+32+32+32+16) |

The class was originally called `TesseraEmbeddings`, which was misleading, and
it was renamed for that reason. The word "embedding" is kept in the loose sense
of "a fixed-length vector describing a pixel", not in the sense of a learned
representation. `notebooks/TESSERA_foundation_model_primer.ipynb` is background
reading about the Cambridge model and contains no code from this repository; if
you want real TESSERA embeddings, use
[geotessera](https://github.com/ucam-eo/geotessera).

### What the case studies are for

**Đắk Lắk, Vietnam** (108.05 E, 12.68 N) is a coffee landscape: a mosaic of
smallholder plots, plantation, regrowth and remnant forest, on a commodity
squarely inside the EUDR scope. It is the hard case. Change here is gradual,
plot boundaries are small relative to 20 m pixels, and the dry-season window is
short. `results/multi_index_change_daklak_2019_2024.png` shows what the four
indices actually look like over this area between 2019 and 2024 - and shows that
they disagree with each other:

![NDVI, NBR, NDMI and EVI over Đắk Lắk in 2019 and 2024, with difference maps and histograms](results/multi_index_change_daklak_2019_2024.png)

Red is loss and blue is gain in the difference column; the dashed red line in
each histogram sits at the `-0.25` deforestation threshold. The four rows do
not agree pixel for pixel, which is the entire argument for the ensemble.

**Jaci-Paraná, Rondônia, Brazil** (63.50 W, 9.90 S, i.e. lon -63.50, lat -9.90
in WGS84) is the opposite: the classic fishbone frontier along BR-364, one of
the most active clearing fronts on the planet, with a long and reliable dry
season. It is the case where the method should obviously work, which makes it
the useful sanity check on the configuration. It is also the AOI the notebook
ships configured for, so reproducing the Đắk Lắk figure above means switching
`AOI_NAME`/`AOI_LON`/`AOI_LAT` and `ACTIVE_REGION` back — see
`results/README.md`.

## Repository layout

| Path | Purpose |
|---|---|
| `eudr_monitor/__init__.py` | Package exports |
| `eudr_monitor/api.py` | `SentinelHubAPI` (Process API, area-limited download, OAuth2 with auto-refresh, generated evalscripts, seasonal search), `SentinelAPI` (OData catalogue and full-granule download), `AOI`, `SentinelScene`, `VIETNAM_SEASONS` |
| `eudr_monitor/detector.py` | `RobustDeforestationDetector`: the four indices, median reduction plus the (at default thresholds redundant) vote, EUDR cutoff classification, statistics and area conversion |
| `eudr_monitor/embeddings.py` | `PixelFeatureEmbeddings`: 128-value hand-engineered per-pixel vectors, multitemporal composites, cosine-distance change detection, similarity search |
| `notebooks/EUDR_Deforestation.ipynb` | End-to-end pipeline: config, scene search, download, embedding-space median composite, detection, index and hotspot visualisations, interactive Folium map, JSON/GeoTIFF export |
| `notebooks/TESSERA_foundation_model_primer.ipynb` | Background note on the Cambridge TESSERA model and on applying learned embeddings to supply-chain risk. No repository code. |
| `tests/test_smoke.py` | Synthetic 12 x 12 pixel clearing through both detectors. No network, no credentials, runs in about a second |
| `docs/deforestation_detection_sota.md` | Curated review of 30 deforestation-detection approaches with links, and which of them are relevant to EUDR work |
| `results/` | One illustrative figure plus a note on its provenance |
| `.env.example` | Credential template with step-by-step instructions for creating a CDSE OAuth client |
| `requirements.txt` | Dependencies, each annotated with where it is imported |

## Data sources and licensing

All imagery comes from **Copernicus Sentinel-2 Level-2A** (atmospherically
corrected surface reflectance), accessed through the **Copernicus Data Space
Ecosystem** Sentinel Hub Process and Catalog APIs at
`sh.dataspace.copernicus.eu`.

Copernicus Sentinel data are provided under the [Legal Notice on the use of
Copernicus Sentinel Data and Service
Information](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
Anyone publishing work derived from this pipeline must carry the required
attribution. Where the data have been processed - which is always the case here,
since the pipeline computes indices and composites - the notice is:

> Contains modified Copernicus Sentinel data [Year]

For the figure in `results/`, that reads: *Contains modified Copernicus Sentinel
data 2019 and 2024.*

**Access and cost.** A free CDSE account is required. Registration asks for no
payment details. Every Process API request consumes Processing Units against a
monthly quota; the code makes no attempt to estimate or limit PU consumption,
and the shipped notebook configuration issues up to 30 requests (six years x
five scenes) of 985 x 999 pixels each. Current quota rules are at
<https://documentation.dataspace.copernicus.eu/Quotas.html>.

**Basemaps.** The Folium map cell loads OpenStreetMap, Esri World Imagery and
OpenTopoMap tiles from their public endpoints. Those carry their own terms and
attribution requirements, which are separate from the Copernicus notice.

**This repository.** Code is MIT licensed (see `LICENSE`). No satellite data are
redistributed here; the pipeline downloads them at run time.

## Status and limitations

This is a working prototype built to explore the problem. It is honest work but
it is not finished work, and the gaps below are real.

**One smoke test, no CI, no regression fixtures.** `tests/test_smoke.py` runs
both detectors over a synthetic scene: uniform forest reflectance plus 0.2 %
noise, with a 12 x 12 pixel bare patch appearing between 2019 and 2024. It
takes about a second, needs no credentials and no network, and asserts three
things that this README would otherwise only claim:

- the index ensemble recovers 140 of the 144 cleared pixels and flags nothing
  outside them; the four missing ones are the corners eroded by the 3x3 median
  filter, and 144 are recovered with `apply_median_filter=False`;
- of the 144 pixels that pass the median test, zero are blocked by the vote at
  the default thresholds (the redundancy documented above);
- the embedding detector at the notebook's `EMBEDDING_THRESHOLD = 0.15` flags
  exactly the 144 cleared pixels, with no bleed outside them.

That is a smoke test on a scene with no clouds, no terrain, no seasonality and
no mixed pixels. It shows the code does what it says on the easiest possible
input. It says nothing about accuracy on real imagery.

**No validation against reference data.** This is the most important gap. The
detectors have never been compared against Hansen Global Forest Change, JRC
Tropical Moist Forest, PRODES/DETER, RADD alerts or any field survey. There is
no confusion matrix, no producer's or user's accuracy, no F1 score, no
uncertainty estimate. Nobody knows the false-positive rate. Numbers this
pipeline produces should be read as "the algorithm flagged N pixels", never as
"N hectares were deforested".

**Thresholds are heuristic.** `change_threshold=0.15`, `deforest_threshold=0.25`
and `min_indices_agree=2` were chosen because they produced plausible-looking
maps over the case-study areas. They are not calibrated, not derived from any
optimisation, and not transferable: a threshold tuned on Amazon clear-cut will
be wrong for West African cocoa understory. Every threshold is a constructor
argument precisely because there is no defensible default.

**The embedding detector leaks across edges, and how far depends entirely on
the threshold.** Its spatial-context block averages over windows up to 21
pixels, which is 420 m at 20 m resolution, so a clearing raises the cosine
distance of its neighbours too. Measured on the synthetic scene: mean cosine
distance is 0.212 inside the clearing, 0.031 one pixel outside, and still
0.008 ten pixels outside. At the notebook's threshold of 0.15 that leakage is
far below the cut and nothing outside the clearing is flagged; at 0.05 one
neighbouring pixel is flagged; at 0.02 the detection spreads to 191 pixels
outside a 144-pixel clearing. So this is a property to be aware of when
lowering the threshold, not an unconditional over-segmentation. Use the index
ensemble when you care about boundaries, since its 3x3 filter errs the other
way and erodes corners.

**Annual granularity against a daily legal deadline.** The regulation's cutoff
is 31 December 2020. The pipeline works on one annual dry-season observation
per year - a single scene in the index path, a five-scene median of feature
vectors in the embedding path - and attributes a change to the later year of a
pair. A clearing in late 2020 or
early 2021 cannot be placed on the correct side of the line by this method.

**Gaps in the time series are silent.** Change detection runs between
*consecutive available* years. If 2022 yields no cloud-free scenes, the 2021-2023
comparison happens anyway and is reported as a 2023 change, with no flag that
the interval was two years wide.

**Only the strongest change per pixel is kept.** A pixel that was cleared,
regrew and was cleared again reports one year: whichever transition had the
largest magnitude. Repeat disturbance and degradation-then-clearing sequences are
not represented.

**Optical only.** No Sentinel-1 radar, so persistently cloudy regions and
seasons are simply not observable. In parts of the wet tropics this is not a
detail; it is the difference between monitoring and not monitoring. Operational
systems such as RADD use SAR for exactly this reason - see
`docs/deforestation_detection_sota.md`.

**No forest mask, no land-cover context.** `forest_ndvi_min`, `forest_nbr_min`
and `forest_ndmi_min` are accepted by the `RobustDeforestationDetector`
constructor and stored, but are not applied anywhere in `detect_changes()`.
They are the only accepted-but-unused parameters left in the package: an audit
of this release also found `spatial_window`, `embedding_dim` and a silently
ignored `max_results`, and those three were removed or wired up rather than
documented. Every pixel is analysed, including water, roads and existing
cropland. Interpreting the output requires knowing what was there in the first
place.

**Two silent gaps that are now loud.** `detect_changes()` used to return an
all-zero result without comment when fewer indices were available than
`min_indices_agree` required — download only B04 and B08 and nothing could ever
be flagged. It now raises a `RuntimeWarning` naming the missing bands. And
`compute_stats()` used to report `mean_confidence` as 0.00 whenever all
detected clearing predated the cutoff, because it averaged over one mask and
guarded on another; it now averages over exactly the mask it guards on.

**Not a compliance instrument.** To be unambiguous about this: no legal review
has been performed, the author is not a lawyer, and this software has no status
under Regulation (EU) 2023/1115. It does not constitute due diligence within the
meaning of Article 8, it does not produce evidence for a due diligence statement
under Article 4, and its output cannot substitute for the risk assessment
required by Article 10. A due diligence statement asserting deforestation-free
status on the basis of an uncalibrated, unvalidated heuristic would be a bad
idea for reasons that go well beyond the technical. Treat this as a screening
and prioritisation aid: it can suggest where to look harder. It cannot tell you
that you are compliant.

**Design decision, recorded.** The original code was a single 2,238-line module.
It was split into `api.py` / `detector.py` / `embeddings.py` for this release
after verifying that the three sections share no symbols in either direction -
the dependency graph is acyclic with the API layer at the top and the two
detectors fully independent - so the split is mechanical and lossless rather
than a rewrite. Internals were otherwise left alone.

**Second decision, also recorded.** This release was read by two independent
reviewers before publication, and a second pass worked off their
findings: a wrong article number for the EUDR cutoff, a sign error
in one of two copies of the Tasseled Cap greenness coefficients, download-size
arithmetic that was out by 2x and 6x, a coordinate written as "-63.50 W", a
composite that the README described and the index path did not perform, a
`mean_confidence` averaged over a different mask than it was guarded on, an
inverted figure legend, three dead links and a DOI pointing at an unrelated
paper. The memory figures above and the smoke test came out of the same pass.

**Third pass.** A re-read of that work found four things it had missed or only
half-fixed: the legal-status paragraphs still
described the regulation's obligations as if they already applied, when the
application date had been postponed twice and is now written as a mechanism
rather than as a claim; `create_false_color()` in the before/after cell divided
reflectance by a digital-number stretch of 3000, which rendered every pixel of
that figure black and dimmed the false-colour background of the progression
figure — the scale is now detected the way `compute_indices()` detects it, and
the fix was checked by rendering the cell and reading the pixels back, not by
observing that it did not crash; four `print()` calls in `api.py` still bypassed
the `_safe_print()` guard and could abort a running download on a cp1252
console; and the memory table said "the shipped configuration" while measuring
only the detection call.

## Deutsch

**Worum es geht.** Die EU-Entwaldungsverordnung (EUDR, Verordnung (EU)
2023/1115) knüpft den Marktzugang für sieben Rohstoffe an einen Stichtag: Die
Erzeugerfläche darf nach dem 31. Dezember 2020 nicht entwaldet worden sein
(Artikel 2 Nummer 13 definiert „entwaldungsfrei“ gegen dieses Datum, Artikel 3
macht daraus eine Marktzugangsvoraussetzung). Damit wird aus einer Rechtsfrage
eine Fernerkundungsfrage – stand auf dieser Fläche 2020 Wald, und steht dort
heute noch Wald? Dieses Repository beantwortet sie pixelgenau aus
Sentinel-2-Zeitreihen und trennt die Flächen nach Stichtag.

**Geltungsbeginn: beweglich. Stichtag: nicht.** Die Verordnung ist seit dem
29. Juni 2023 in Kraft, ihre Sorgfaltspflichten gelten aber noch nicht: Der
Anwendungsbeginn wurde zweimal verschoben, zuerst durch [Verordnung (EU)
2024/3234](https://eur-lex.europa.eu/eli/reg/2024/3234/oj), dann durch
[Verordnung (EU) 2025/2650](https://eur-lex.europa.eu/eli/reg/2025/2650/oj) vom
19. Dezember 2025, die ihn nach Prüfung im August 2026 auf den 30. Dezember 2026
für Marktteilnehmer und Händler allgemein und auf den 30. Juni 2027 für
natürliche Personen sowie Kleinst- und Kleinunternehmen setzt. Bitte jedes Datum
in dieser Datei als Hinweis lesen, nicht als Rechtsstand: Der Anwendungsbeginn
steht in Artikel 38 und lässt sich durch eine weitere Änderungsverordnung
verschieben, ohne dass sich sonst etwas ändert. Maßgeblich ist die [konsolidierte
Fassung auf EUR-Lex](https://eur-lex.europa.eu/eli/reg/2023/1115); den jeweils
aktuellen Zeitplan führt die [EUDR-Seite der
Kommission](https://environment.ec.europa.eu/topics/forests/deforestation/regulation-deforestation-free-products_en).
Unberührt von allen Verschiebungen bleibt der Stichtag 31. Dezember 2020 selbst –
er steht in der Definition von „entwaldungsfrei“ in Artikel 2 Nummer 13 und hat
jede Änderung überstanden. Eine 2022 gerodete Fläche wird nicht dadurch
konform, dass sich eine Meldefrist verschiebt; die fernerkundliche Frage, um die
es hier geht, ändert sich durch die Terminlage also nicht.

**Der fachliche Kern.** Ein einzelner Vegetationsindex ist zu leichtgläubig.
Dürre, Dunst, Ernte oder ein anderer Sonnenstand sehen darin aus wie
Entwaldung. Deshalb rechnet `RobustDeforestationDetector` vier physikalisch
unterschiedliche Indizes pro Jahr: NDVI (Grünheit), NBR (Vegetationsverlust
über SWIR2, reagiert stark auf Boden und Asche), NDMI (Blattfeuchte, sinkt oft
vor der Grünheit) und EVI (Grünheit mit Boden- und Aerosolkorrektur). Aus den
jährlichen Differenzen wird der **Median** gebildet: Ein einzelner entgleister
Index kann den Median von vier Werten nicht verschieben. Genau darin liegt der
Gewinn gegenüber Einzelindex-Verfahren – ein echter Kahlschlag bewegt alle vier
Indizes gleichgerichtet, ein atmosphärisches oder phänologisches Artefakt meist
nur einen.

**Ehrlich zur zweiten Prüfung.** Der Code verlangt zusätzlich, dass mindestens
zwei Indizes einzeln die Schwelle `change_threshold` (0,15) überschreiten. Bei
den ausgelieferten Standardwerten ist das **keine unabhängige zweite Prüfung**:
Wenn der Median von vier Differenzen über 0,25 liegt, liegen zwangsläufig
mindestens zwei Einzelwerte über 0,25 und damit auch über 0,15. Die Abstimmung
kann also nie ablehnen, was der Median annimmt, und die ausgewiesene Konfidenz
ist entsprechend gesättigt. Bindend wird sie erst mit `min_indices_agree = 3`
oder wenn nur zwei Indizes verfügbar sind. `tests/test_smoke.py` prüft das
nach, statt es zu behaupten.

**Datenbezug und Kosten.** Die Bilddaten kommen über die Process API des
Copernicus Data Space Ecosystem. Statt ganzer Kacheln von rund 1 GB werden nur
die Pixel des Untersuchungsgebiets angefordert – bei 20 × 20 km und 20 m
Auflösung sind das 985 × 999 Pixel, also 985 · 999 · 5 Bänder · 4 Byte ≈ 20 MB
pro Aufnahmedatum. Die ausgelieferte Konfiguration lädt 30 solche Aufnahmen,
zusammen etwa 600 MB, und braucht im Embedding-Pfad rund 6 GB Arbeitsspeicher
allein für die Detektion; die Messwerte und die Zusatzkosten der
Visualisierungszellen stehen im englischen Abschnitt „Quick start“. Dafür wird ein
kostenloser CDSE-Zugang mit OAuth-Client benötigt; jede Anfrage verbraucht
Prozessierungseinheiten aus dem monatlichen Kontingent, was dieser Code weder
abschätzt noch begrenzt. **Im Repository liegen keinerlei Zugangsdaten.** Die
Vorlage `.env.example` beschreibt Schritt für Schritt, wie man sich einen
eigenen OAuth-Client anlegt.

**Namensklarstellung.** Die Klasse `PixelFeatureEmbeddings` erzeugt zwar wie das
TESSERA-Foundation-Model der University of Cambridge 128 Werte pro Pixel, hat
damit aber sonst nichts gemein. Sie enthält keinerlei gelernte Parameter,
sondern ausschließlich fest programmierte Spektralindizes, Bandverhältnisse,
Textur- und Nachbarschaftsstatistiken sowie Tasseled-Cap-Komponenten. Dieses
Repository enthält das Cambridge-Modell nicht und bildet es auch nicht nach.
Die Klasse hieß früher `TesseraEmbeddings` und wurde genau deshalb umbenannt.
Wer echte TESSERA-Embeddings braucht, findet sie unter `geotessera`.

**Grenzen – bitte ernst nehmen.** Es gibt genau einen synthetischen Rauchtest
(`tests/test_smoke.py`) und keine Validierung gegen Referenzdaten (weder Hansen
GFC noch JRC TMF, PRODES oder RADD), folglich auch keine Genauigkeitsangaben
und keine bekannte Falschpositivrate. Die Schwellwerte sind heuristisch gewählt
und nicht übertragbar. Wolken und Saisonalität begrenzen die Aussagekraft
grundsätzlich, da nur optische Daten verwendet werden. Die zeitliche Auflösung
ist ein Jahr, der Stichtag der Verordnung aber ein Tag – Rodungen um den
Jahreswechsel 2020/2021 lassen sich damit nicht sauber zuordnen. Vor allem: Es
liegt **kein Rechtsgutachten** vor, und die Ergebnisse sind **kein Nachweis im
Sinne der Verordnung**. Sie taugen weder als Sorgfaltserklärung nach Artikel 4
noch als Risikobewertung nach Artikel 10 und ersetzen auch nicht die
Sorgfaltspflicht nach Artikel 8. Das Werkzeug kann zeigen, wo man genauer
hinsehen sollte – mehr nicht.

## License

Code in this repository: MIT, see [`LICENSE`](LICENSE). Copyright (c) 2026
Robert Rettig.

Satellite imagery is not redistributed here. Copernicus Sentinel data retrieved
at run time are governed by the Copernicus Sentinel Data Legal Notice and
require the attribution *"Contains modified Copernicus Sentinel data [Year]"* in
any derived publication. Map tiles loaded by the notebook (OpenStreetMap, Esri
World Imagery, OpenTopoMap) carry their own separate terms.
