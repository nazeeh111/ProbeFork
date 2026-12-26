# What Can a Measurement Prove?

*Adaptive diagnosis with an uncalibrated sensor in ProbeFork*

[Read the paper](../output/pdf/probefork.pdf) · [Submission source](../output/probefork-arxiv.tar.gz) · [Plain abstract](abstract.txt) · [Evidence](../results/README.md) · [Reproduction](../docs/reproduce.md) · [Technical companion](../paper/README.md)

A technician can look up the instrument setting after the last test. A public reader cannot. Does an experiment designed for the technician still collect evidence that the public can use? The paper starts with two masks, two readings and a detector whose interpretation depends on the setup. [Run that example](../demo/evidence.html).

## Read by question

| Question | Source | Check |
| --- | --- | --- |
| How are the hidden circuits, masks and verdicts defined? | [Game and payoffs](game.tex) | [Python API](../docs/api.md) |
| How much can an independently reset sensor help? | [Three regimes](reset.tex) and [optimal gain](reset-proof.tex) | [Exact ratios](../tools/resetlp/README.md), [independent audit](../tools/packcheck/README.md) and [four purchases](../tools/retestbound/README.md) |
| How large must a menu or population be? | [Available tests](width.tex) and [near optima](population.tex), [exact lower bound](saturation.tex) and [attaining populations](specimens.tex) | [Finite constructions and checks](../tools/compactreset/README.md) |
| Could artificial training tables replace the circuits? | [Training sources](transfer.tex) | [Measured comparison](../experiments/structure/README.md) |
| Can an unchanged training score transfer differently? | [Fixed settings](transfer.tex) | [Six comparisons and diagnostic](../experiments/extension/README.md) |
| Can identical training scores lead to opposite experiments? | [Result](transfer.tex) and [proof](unseen.tex) | [Analytic bounds and finite checks](../tools/fixedscore/README.md) |
| Can every optimal assisted policy fail publicly? | [Sharp losses](loss.tex) | [Witnesses and limits](../tools/readergap/README.md) |
| How often does this occur without screening for a conflict? | [First experiment](natural.tex) | [Earlier study](../docs/unknown.md) |
| Can every reading law stay fixed and the best opening change? | [Two swaps](pairs.tex) | [Matched apparatuses](../docs/placement.md) |
| What does a terminal score certify? | [Sign and reward theorems](learn.tex) | [Lean development](../tools/leafproof/README.md) and [objective check](../tools/terminalreward/README.md) |
| What transfers from circuits to diffraction? | [Main comparisons](comparison.tex) | [Rebuild the policies](../tools/placementfit/README.md) and [replay decisions](../tools/placementreplay/README.md) |
| What if the calibration labels are copied? | [Change the labels](../demo/copies.html) | [Aggregate test](../experiments/refinement/README.md) and [two strict examples](../tools/labelwitness/README.md) |
| Which results hold on archived measurements? | [Evidence and limits](limits.tex) | [Archival study](../experiments/archival/README.md) |

The body is followed by [proofs](arguments.tex), [training and comparison details](implementation.tex), [extended results](records.tex) and [computational checks](replay.tex). The companion, [When Every Fixed Batch Agrees](../output/pdf/fixed-batches.pdf), develops the known-instrument theory and additional studies. It has its own submission bundle.

## Rebuild

From the full repository root, with Python 3.11+, pdfLaTeX and BibTeX installed, run

~~~sh
python -m pip install '.[paper]'
make paper PYTHON=python
make check-paper PYTHON=python
~~~

Use `python -BS -m article.build --out work/paper-copy` for a separate build with the existing figures. [Programmatic tables](tables.py) use the original records and numerical summaries. [Vector figures](plots.py) come from the device geometry and evidence. The [reference generator](../paper/references.py) selects cited entries from the [shared source file](../paper/sources.bib). The [builder](build.py) compiles both the modular project and a fresh extraction of the combined source archive. It disables shell escape, checks for overflows and missing references, and requires identical PDF bytes in both builds. Other TeX installations can produce different bytes from the reference TeX Live 2026 build.

## Submission checklist

Use `main.tex` with pdfLaTeX. The archive includes `main.bbl` and four vector figures. This follows [arXiv's TeX instructions](https://info.arxiv.org/help/submit_tex.html). The plain-text abstract is checked for the [metadata requirements](https://info.arxiv.org/help/prep.html#abstracts). The editable source remains in [main.tex](main.tex) and its includes.

The draft byline is **Nazeeh Abdul-Hadi**. Confirm it, review the analysis, check rights and license choices, and inspect the portal preview before submitting. The [availability statement](replay.tex) discloses the contributions of AI assistants. See [arXiv's authorship guidance](https://info.arxiv.org/help/moderation/index.html). There is no assigned identifier or public release URL in the manuscript.
