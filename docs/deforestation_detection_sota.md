# State-of-the-Art Deforestation Detection Approaches

A comprehensive summary of cutting-edge methods for monitoring and detecting deforestation using satellite imagery and machine learning.

---

## Table of Contents
1. [Deep Learning-Based Approaches](#deep-learning-based-approaches)
2. [Change Detection Methods](#change-detection-methods)
3. [Time Series Analysis](#time-series-analysis)
4. [Foundation Models & Self-Supervised Learning](#foundation-models--self-supervised-learning)
5. [Benchmark Datasets](#benchmark-datasets)
6. [Operational Systems](#operational-systems)

---

## Deep Learning-Based Approaches

### 1. U-Net and Variants for Forest Segmentation

**Description:** U-Net architecture with encoder-decoder structure for semantic segmentation of forest cover and deforestation detection.

- **GitHub:** [https://github.com/zhixuhao/unet](https://github.com/zhixuhao/unet)
- **Publication:** Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)

### 2. DeepForest

**Description:** Python package for tree crown detection using deep learning. Pre-trained models for aerial imagery analysis.

- **GitHub:** [https://github.com/weecology/DeepForest](https://github.com/weecology/DeepForest)
- **Publication:** Weinstein, B. G., et al. (2020). DeepForest: A Python package for RGB deep learning tree crown delineation. *Methods in Ecology and Evolution*. [DOI:10.1111/2041-210X.13472](https://doi.org/10.1111/2041-210X.13472)

### 3. ResUNet-a

**Description:** Deep multi-scale architecture combining residual learning with U-Net for land cover mapping including forest classification.

- **GitHub:** [https://github.com/feevos/resuneta](https://github.com/feevos/resuneta)
- **Publication:** Diakogiannis, F. I., et al. (2020). ResUNet-a: A deep learning framework for semantic segmentation of remotely sensed data. *ISPRS Journal*. [DOI:10.1016/j.isprsjprs.2020.01.013](https://doi.org/10.1016/j.isprsjprs.2020.01.013)

### 4. Tropical Moist Forest Mapping (TMF)

**Description:** EU Joint Research Centre's methodology for mapping tropical forest changes at 30m resolution since 1990.

- **Publication:** Vancutsem, C., et al. (2021). Long-term (1990–2019) monitoring of forest cover changes in the humid tropics. *Science Advances*. [DOI:10.1126/sciadv.abe1603](https://doi.org/10.1126/sciadv.abe1603)
- **Data Portal:** [https://forobs.jrc.ec.europa.eu/TMF](https://forobs.jrc.ec.europa.eu/TMF)

---

## Change Detection Methods

### 5. BFAST (Breaks For Additive Season and Trend)

**Description:** Time series decomposition method for detecting structural changes in satellite data, widely used for forest disturbance detection.

- **GitHub:** [https://github.com/bfast2/bfast](https://github.com/bfast2/bfast)
- **Publication:** Verbesselt, J., et al. (2010). Detecting trend and seasonal changes in satellite image time series. *Remote Sensing of Environment*. [DOI:10.1016/j.rse.2009.08.014](https://doi.org/10.1016/j.rse.2009.08.014)

### 6. CCDC (Continuous Change Detection and Classification)

**Description:** Algorithm for continuous monitoring of land surface changes using all available Landsat data.

- **GitHub:** [https://github.com/GERSL/CCDC](https://github.com/GERSL/CCDC)
- **Publication:** Zhu, Z., & Woodcock, C. E. (2014). Continuous change detection and classification of land cover using all available Landsat data. *Remote Sensing of Environment*. [DOI:10.1016/j.rse.2014.01.011](https://doi.org/10.1016/j.rse.2014.01.011)

### 7. LandTrendr

**Description:** Algorithms for extracting spectral trajectories of land surface change from yearly Landsat time-series stacks.

- **GitHub:** [https://github.com/eMapR/LT-GEE](https://github.com/eMapR/LT-GEE)
- **Publication:** Kennedy, R. E., et al. (2010). Detecting trends in forest disturbance and recovery using yearly Landsat time series. *Remote Sensing of Environment*. [DOI:10.1016/j.rse.2010.07.008](https://doi.org/10.1016/j.rse.2010.07.008)

### 8. CODED (COntinuous Degradation Detection)

**Description:** Algorithm specifically designed for detecting forest degradation and deforestation in tropical forests.

- **GitHub:** [https://github.com/bullocke/coded](https://github.com/bullocke/coded)
- **Publication:** Bullock, E. L., et al. (2020). Satellite-based estimates reveal widespread forest degradation in the Amazon. *Global Change Biology*. [DOI:10.1111/gcb.15029](https://doi.org/10.1111/gcb.15029)

---

## Time Series Analysis

### 9. SITS (Satellite Image Time Series)

**Description:** R package for satellite image time series analysis using machine learning. Supports classification and change detection.

- **GitHub:** [https://github.com/e-sensing/sits](https://github.com/e-sensing/sits)
- **Publication:** Simoes, R., et al. (2021). Satellite Image Time Series Analysis on Earth Observation Data Cubes. [DOI:10.3390/rs13132428](https://doi.org/10.3390/rs13132428)

### 10. TempCNN (Temporal Convolutional Neural Networks)

**Description:** Deep learning approach using temporal convolutions for land cover classification from satellite time series.

- **GitHub:** [https://github.com/charlotte-pel/temporalCNN](https://github.com/charlotte-pel/temporalCNN)
- **Publication:** Pelletier, C., et al. (2019). Temporal Convolutional Neural Network for the Classification of Satellite Image Time Series. *Remote Sensing*. [DOI:10.3390/rs11050523](https://doi.org/10.3390/rs11050523)

### 11. TSViT (Temporal-Spatial Vision Transformer)

**Description:** Vision Transformer adapted for satellite image time series classification with temporal and spatial attention mechanisms.

- **GitHub:** [https://github.com/michaeltrs/DeepSatModels](https://github.com/michaeltrs/DeepSatModels)
- **Publication:** Tarasiou, M., et al. (2023). ViTs for SITS: Vision Transformers for Satellite Image Time Series. *CVPR 2023*. [arXiv:2301.04944](https://arxiv.org/abs/2301.04944)

---

## Foundation Models & Self-Supervised Learning

### 12. Prithvi (NASA-IBM Geospatial Foundation Model)

**Description:** Foundation model for Earth observation trained on HLS (Harmonized Landsat-Sentinel) data. Pre-trained for various downstream tasks including land cover mapping.

- **GitHub:** [https://github.com/NASA-IMPACT/hls-foundation-os](https://github.com/NASA-IMPACT/hls-foundation-os) (fine-tuning examples for Prithvi-100M; the successor model is at [Prithvi-EO-2.0](https://github.com/NASA-IMPACT/Prithvi-EO-2.0))
- **Weights:** [https://huggingface.co/ibm-nasa-geospatial](https://huggingface.co/ibm-nasa-geospatial)
- **Publication:** Jakubik, J., et al. (2023). Foundation Models for Generalist Geospatial Artificial Intelligence. [arXiv:2310.18660](https://arxiv.org/abs/2310.18660)

### 13. SatMAE (Satellite Masked Autoencoder)

**Description:** Self-supervised pre-training for temporal and multi-spectral satellite imagery using masked autoencoders.

- **GitHub:** [https://github.com/sustainlab-group/SatMAE](https://github.com/sustainlab-group/SatMAE)
- **Publication:** Cong, Y., et al. (2022). SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery. *NeurIPS 2022*. [arXiv:2207.08051](https://arxiv.org/abs/2207.08051)

### 14. SSL4EO-S12 (Self-Supervised Learning for Earth Observation)

**Description:** Large-scale dataset and benchmark for self-supervised learning on Sentinel-1/2 imagery.

- **GitHub:** [https://github.com/zhu-xlab/SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12)
- **Publication:** Wang, Y., et al. (2023). SSL4EO-S12: A Large-Scale Multi-Modal, Multi-Temporal Dataset for Self-Supervised Learning in Earth Observation. *IEEE GRSM*. [arXiv:2211.07044](https://arxiv.org/abs/2211.07044)

### 15. Clay Foundation Model

**Description:** Open-source foundation model for Earth observation with support for multiple sensors.

- **GitHub:** [https://github.com/Clay-foundation/model](https://github.com/Clay-foundation/model)
- **Website:** [https://clay.earth](https://clay.earth)

### 16. Satlas

**Description:** Large-scale dataset and foundation models for satellite imagery from Allen AI.

- **GitHub:** [https://github.com/allenai/satlas](https://github.com/allenai/satlas)
- **Publication:** Bastani, F., et al. (2023). Satlas: A Large-Scale, Multi-Task Dataset for Remote Sensing Image Understanding. [arXiv:2211.15660](https://arxiv.org/abs/2211.15660)

---

## Benchmark Datasets

### 17. ForestNet

**Description:** Dataset for classifying drivers of deforestation in Indonesia from Landsat imagery.

- **Project page and dataset:** [https://stanfordmlgroup.github.io/projects/forestnet/](https://stanfordmlgroup.github.io/projects/forestnet/)
- **Publication:** Irvin, J., et al. (2020). ForestNet: Classifying Drivers of Deforestation in Indonesia Using Deep Learning on Satellite Imagery. *NeurIPS 2020 Workshop*. [arXiv:2011.05479](https://arxiv.org/abs/2011.05479)

### 18. Amazon Deforestation Dataset (DETER/PRODES)

**Description:** Official Brazilian government datasets for monitoring deforestation in the Amazon.

- **PRODES Data:** [http://terrabrasilis.dpi.inpe.br/](http://terrabrasilis.dpi.inpe.br/)
- **Publication:** INPE (Brazilian National Institute for Space Research)

### 19. Sen12MS

**Description:** Multi-modal dataset with Sentinel-1, Sentinel-2, and MODIS land cover labels.

- **GitHub:** [https://github.com/schmitt-muc/SEN12MS](https://github.com/schmitt-muc/SEN12MS)
- **Publication:** Schmitt, M., et al. (2019). SEN12MS – A Curated Dataset of Georeferenced Multi-Spectral Sentinel-1/2 Imagery. *ISPRS Annals*. [DOI:10.5194/isprs-annals-IV-2-W7-153-2019](https://doi.org/10.5194/isprs-annals-IV-2-W7-153-2019)

### 20. BigEarthNet

**Description:** Large-scale Sentinel-2 benchmark archive for deep learning in land cover classification.

- **Website and download:** [https://bigearth.net/](https://bigearth.net/)
- **Publication:** Sumbul, G., et al. (2019). BigEarthNet: A Large-Scale Benchmark Archive For Remote Sensing Image Understanding. *IGARSS 2019*. [arXiv:1902.06148](https://arxiv.org/abs/1902.06148)

---

## Operational Systems

### 21. Global Forest Watch (GFW)

**Description:** Online platform for monitoring forests worldwide using satellite data and algorithms.

- **GitHub:** [https://github.com/wri/gfw](https://github.com/wri/gfw)
- **Website:** [https://www.globalforestwatch.org/](https://www.globalforestwatch.org/)
- **Publication:** Hansen, M. C., et al. (2013). High-Resolution Global Maps of 21st-Century Forest Cover Change. *Science*. [DOI:10.1126/science.1244693](https://doi.org/10.1126/science.1244693)

### 22. RADD (RAdar for Detecting Deforestation)

**Description:** Near real-time deforestation alerts using Sentinel-1 radar data, effective in cloudy tropical regions.

- **Publication:** Reiche, J., et al. (2021). Forest disturbance alerts for the Congo Basin using Sentinel-1. *Environmental Research Letters*. [DOI:10.1088/1748-9326/abd0a8](https://doi.org/10.1088/1748-9326/abd0a8)
- **Data:** Available on Global Forest Watch

### 23. GLAD (Global Land Analysis and Discovery) Alerts

**Description:** Weekly alerts for tree cover loss based on Landsat and Sentinel-2 data.

- **Website:** [https://glad.umd.edu/](https://glad.umd.edu/)
- **Publication:** Hansen, M. C., et al. (2016). Humid tropical forest disturbance alerts using Landsat data. *Environmental Research Letters*. [DOI:10.1088/1748-9326/11/3/034008](https://doi.org/10.1088/1748-9326/11/3/034008)

### 24. JJ-FAST (JAXA's Forest Early Warning System)

**Description:** JAXA's forest change detection system using ALOS-2 PALSAR-2 SAR data.

- **Website:** [https://www.eorc.jaxa.jp/jjfast/](https://www.eorc.jaxa.jp/jjfast/)

---

## Python Libraries & Tools

### 25. TorchGeo

**Description:** PyTorch library for geospatial data, including datasets and models for remote sensing.

- **GitHub:** [https://github.com/microsoft/torchgeo](https://github.com/microsoft/torchgeo)
- **Publication:** Stewart, A. J., et al. (2022). TorchGeo: Deep Learning with Geospatial Data. *ACM SIGSPATIAL*. [arXiv:2111.08872](https://arxiv.org/abs/2111.08872)

### 26. Rasterio

**Description:** Python library for reading and writing geospatial raster data.

- **GitHub:** [https://github.com/rasterio/rasterio](https://github.com/rasterio/rasterio)

### 27. eo-learn

**Description:** Earth observation processing framework by Sinergise for analysis-ready data.

- **GitHub:** [https://github.com/sentinel-hub/eo-learn](https://github.com/sentinel-hub/eo-learn)

### 28. geemap

**Description:** Python package for interactive mapping with Google Earth Engine.

- **GitHub:** [https://github.com/gee-community/geemap](https://github.com/gee-community/geemap)

---

## Emerging Approaches (2024-2026)

### 29. Segment Anything Model (SAM) for Remote Sensing

**Description:** Adapting Meta's SAM for Earth observation tasks including forest boundary delineation.

- **GitHub (RSPrompter):** [https://github.com/KyanChen/RSPrompter](https://github.com/KyanChen/RSPrompter)
- **GitHub (Segment-Geospatial):** [https://github.com/opengeos/segment-geospatial](https://github.com/opengeos/segment-geospatial)

### 30. SpectralGPT

**Description:** Spectral remote sensing foundation model trained on diverse spectral data.

- **GitHub:** [https://github.com/danfenghong/IEEE_TPAMI_SpectralGPT](https://github.com/danfenghong/IEEE_TPAMI_SpectralGPT)
- **Publication:** Hong, D., et al. (2024). SpectralGPT: Spectral Remote Sensing Foundation Model. *IEEE TPAMI*. [arXiv:2311.07113](https://arxiv.org/abs/2311.07113)

---

## Key Considerations for EUDR Compliance

For EU Deforestation Regulation (EUDR) compliance, the following approaches are particularly relevant:

| Approach | Strengths | Best For |
|----------|-----------|----------|
| **Prithvi/Foundation Models** | Pre-trained, adaptable | General forest monitoring |
| **BFAST/CCDC** | Proven accuracy, interpretable | Historical change detection |
| **RADD Alerts** | Works through clouds (SAR) | Near-real-time monitoring |
| **TMF Dataset** | EU official methodology | Baseline reference |
| **DeepForest** | Tree-level detection | High-resolution analysis |

---

## References

1. Hansen, M. C., et al. (2013). High-Resolution Global Maps of 21st-Century Forest Cover Change. Science, 342(6160), 850-853.
2. Zhu, Z., & Woodcock, C. E. (2014). Continuous change detection and classification of land cover using all available Landsat data. Remote Sensing of Environment, 144, 152-171.
3. Jakubik, J., et al. (2023). Foundation Models for Generalist Geospatial Artificial Intelligence. arXiv:2310.18660.
4. Reiche, J., et al. (2021). Forest disturbance alerts for the Congo Basin using Sentinel-1. Environmental Research Letters, 16(2), 024005.

---

*Last updated: August 2026. Every DOI and URL in this file was resolved on that date; entries whose repository had moved or disappeared were repointed to the target that could be verified, or the link was dropped rather than guessed.*
