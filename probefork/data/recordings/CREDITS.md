# Measured data and attribution

These two data files retain the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) stated by the UCI Machine Learning Repository. The repository's Apache software license does not replace those terms. The downstream panel and trajectory archives for these sources use the same attribution and license. No endorsement is implied.

## Airfoil

Thomas Brooks, D. Pope and Michael Marcolini (1989), [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C), UCI Machine Learning Repository, [dataset 291](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise). See also the [NASA technical report](https://ntrs.nasa.gov/citations/19890016302).

`airfoil.dat` is a verbatim copy of [this tab-separated mirror](https://github.com/rupakc/UCI-Data-Analysis/blob/b2937bc0f36f570b5a6bb4049656f5239a1f334c/Airfoil%20Dataset/airfoil_self_noise.dat). SHA-256 `10ee06e6cfb27dae6b44213d421d217012fb1f9b697592e73a4e4016b52d425f`. All 1,503 records match [a second CSV copy](https://github.com/ucsdidea/data_analysis_machine_learning/blob/5fc75978cde17961a5e3a88f7c4708a2fb786c17/airfoil_self_noise.csv) after normalizing delimiters and line endings. The CSV hash is `a0b1302001a543f86dfe6020a7e93d9b59c701d53402b532830d1679f2dac621`.

The experiment groups records by angle of attack, chord length, free-stream velocity and suction-side displacement thickness. It keeps 80 configurations with all ten selected frequencies and expresses scaled sound pressure in thousandths of a dB. No imputation.

## IRAS

Infra-Red Astronomy Satellite project, donated by John Stutz, [Low Resolution Spectrometer](https://doi.org/10.24432/C5B02R) (1988), UCI Machine Learning Repository, [dataset 93](https://archive.ics.uci.edu/dataset/93/low+resolution+spectrometer).

`iras.csv` is the [OpenML 313 CSV mirror](https://github.com/datasets/openml-datasets/blob/fb9026901dc935d653c24e561ab6fbf4bb2b5b4c/data/spectrometer/spectrometer.csv). SHA-256 `76683f33f450be3f092ffcf14cb312e9bfb80ba38efccc7dfe9a300c16a704ae`. The 49,383 channel values match the [corresponding ARFF](https://github.com/datasets/openml-datasets/blob/fb9026901dc935d653c24e561ab6fbf4bb2b5b4c/data/spectrometer/spectrometer.arff) numerically. The ARFF hash is `cdac23db943fd497788848360a92f3672b5053995e071e1be75201f2bf0f8229`. These are two formats of the same source.

The two bands overlap. UCI describes normalization to mean intensity 5,000 across each spectrum. A test accesses the normalized historical record. The experiment takes the 44 blue and 49 red flux columns in their archived order. It multiplies by one million for exact integer comparison. Negative measurements stay in place. Catalog names are provenance only. We do not use labels, sky coordinates, scale factors or rescaling coefficients to select probes or estimate diagnoses.

The UCI landing pages supplied the metadata, citations and licensing. This environment returned HTTP 403 for the UCI ZIP files. An additional audit matched all 1,503 airfoil rows after whitespace normalization against the [legacy UCI text file](https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat). The IRAS comparison remains between two formats of a single mirror. It does not establish identity to an independent UCI copy. Public comparisons of values and differences are new derived experiments. They are deterministic replays of historical readings.
