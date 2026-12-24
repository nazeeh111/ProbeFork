# Supplemental transfer to archived measurements

This exploratory analysis was added after the first selection results. It checks the frozen circuit policies on two measured-data sources. No policy training, numerical fine-tuning or choice of training seed uses these recordings. The hidden state is a specific member of a finite catalog. The result cannot establish causal mechanism identification on a previously unrecorded object.

## Measurements

See [sources, credit and processing](../probefork/data/recordings/CREDITS.md). The airfoil archive has ten shared frequencies in 80 of its 106 configurations. The ordinary band spans 800 through 2,500 Hz and the added instrument reads 3,150 through 6,300 Hz. The 531 IRAS spectra have 44 blue and 49 red channels in overlapping bands with a shared normalization. An added test reads from the red array of the normalized historical record.

For each channel or within-band difference, take all distinct readings in the current library and put one binary comparator halfway between each two consecutive levels. Represent readings and twice the threshold as integers. Use a single thresholded difference as one measurement, assuming a two-channel comparator. In aeroacoustics use all within-band pairs of frequencies. In spectroscopy use adjacent channels in each band. An earlier pilot with only absolute tests failed to construct a matched airfoil pair in 128 draws. The pilot reused the 80 configurations eligible for the main study. Groups were redrawn for the final analysis. The additional difference tests produced matches with the same matching criteria. Retain absolute measurements in an unfiltered comparison.

## Selection and analysis

Shuffle each source once with its own deterministic random seed, 472131 and 472132 respectively. Use successive disjoint groups of 16, dropping only the incomplete final group of three IRAS objects. Keep these groups fixed for three analyses.

1. Draw four ordinary seven-test menus with one added-band absolute reading.
2. Draw four ordinary seven-test menus with one added-band differential reading.
3. Try to construct four matched families from differential instruments with one extra test, six ordinary tests and the main study's constraints. Use up to 128 candidate passes per group. Retain failures in the screening log. Do not force different optimal starts.

Each draw excludes duplicate table invariants from the training, main and replication studies and other retained recording panels from different families. Measure both budgets, both refined arms when applicable and all 16 truths. Use all 12 main numerical training seeds and classical controls. Average within group before averaging across groups. Report ranks and raw per-group scores. Intervals for descriptive comparisons resample entire source groups and training seeds independently. There are only five groups for airfoils. This uncertainty analysis is conditional on one archive, grouping and query design. The four menus in a group share exactly the same hidden library. Neither these variants nor the rows within them are independent experimental replicates. Do not pool the archives into the main test.
