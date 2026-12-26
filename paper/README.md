# When Every Fixed Batch Agrees

*Adaptive diagnosis and verifiable uncertainty in ProbeFork*

[Focused paper](../article/README.md) · [Read the technical companion](../output/pdf/fixed-batches.pdf) · [Download the submission sources](../output/fixed-batches-source.tar.gz) · [Read the plain abstract](abstract.txt) · [See the evidence](../docs/claims.md)

The [opening figure](../demo/starts.html) compares two diffraction instruments on the same 38 masks. The 16-mask example in Figure 2 changes which optimization objective benefits from adaptation. The [opening section](opening.tex) distinguishes three information conditions. The [main result](halfgap.tex) asks how far apart optimal adaptive diagnosis can be if the same named cases are identifiable on every fixed batch. The [experimental section](findings.tex) asks what the trained policies actually do. The [appendix guide](guide.tex) links each finite witness, proof, implementation check and secondary analysis to its location in the PDF.

The [first unmatched budget](first-horizon.tex) has a sharp supremum of one sixth over growing orders. The [proof of sharpness](deadline-tight.tex) uses a different construction from the unrestricted half-gap result. See the [finite checks](../tools/tightdeadline/README.md) and [executable strategies](../tools/limitfamily/README.md) for what was tested computationally. The [population calculation](density.tex) separates the change in probability from the [number of diagnoses](dense.tex) and leaves a small interval between the bounds at intermediate densities. The [calibration result](calibration.tex) separates the information in raw readings from access to exact conditional counts. [Try the interactive comparison](../demo/calibration.html).

The [policy switching experiment](handoff.tex) uses 512 new positive-aperture systems, 256 phase plates and 256 adders. The [size-transfer study](strict.tex) uses the complete five-test challenge, with its own training and test populations. The [64-seed follow-up](confirmation.tex) did not reproduce the earlier credit advantage. The [one-bit result](incidence.tex) characterizes a limitation of ranking each test individually. The [six-test evaluation](six-transfer.tex) requires even the names identified by each fixed subset to agree. The [threshold experiment](scale.tex) evaluates policies on 48 to 242 residual names after a common 29-test prefix. The transfer claim concerns policies supplied with finite candidate libraries.

The [value of a forecast](feedback.tex) and [two gains from disclosing information](masks.tex) concern a hidden setting at deployment. The [catalog comparison](catalog.tex) reports all four observation regimes. Its measurements reuse the original paired and stress collections and the later response-table study. The known-setting comparisons in the transfer experiments have a different information contract.

## Build from the repository root

Use Python 3.11+, the `paper` optional dependencies, a TeX distribution with pdfLaTeX and BibTeX, and the packages in [main.tex](main.tex). The reference build uses TeX Live 2026. All inputs except those software dependencies are in the source repository.

~~~sh
python -m pip install '.[paper]'
make companion PYTHON=python
make check-companion PYTHON=python
~~~

The [table generator](tabulate.py) uses the released CSVs and exact JSON summaries. [Plot generation](plots.py) uses the source data, without downloading images. The [reference builder](references.py) selects the cited records from the [source audit](../docs/research/novelty.md) and [manuscript entries](sources.bib). Use `python -BS -m paper.bundle --out work/local-paper` to compile a separate copy using the released figures and tables.

The [bundler](bundle.py) builds a modular copy in a clean directory, assembles the submission archive, unpacks it into a second directory, and compiles that file set independently. It rejects unresolved references, overfull boxes, build failures and a difference in PDF bytes. It disables shell escape and fixes the build epoch. A different TeX release can change fonts, line breaks or bytes.

## Submission materials

The tarball has one root source, `main.tex`, a compiled `main.bbl` and the referenced vector figures. The corresponding [arXiv TeX guide](https://info.arxiv.org/help/submit_tex.html) covers precompiled bibliographies. Select pdfLaTeX for this source set. The full checkout retains the modular sources, BibTeX records, software, trained parameters and data.

The [submission abstract](abstract.txt) is regenerated from [the manuscript](abstract.tex). It contains a single ASCII paragraph with expanded project name and numerical interval. The [metadata check](metadata.py) enforces the [1,920-character limit](https://info.arxiv.org/help/prep.html#abstracts). The displayed author is **Nazeeh Abdul-Hadi**. The [disclosure](discussion.tex) covers AI assistance with analysis, code and writing. See [arXiv's authorship guidance](https://info.arxiv.org/help/moderation/index.html). Authors are responsible for the content, byline, rights and final portal preview. No affiliation, submission identifier, public repository URL or endorsement is asserted.
