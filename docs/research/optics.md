# Optical prior art and scope

A coherent diffraction simulator provides a second source of hidden mechanisms. Its ambiguities follow from wave interference. The controlled comparison is which reading an agent buys first when one phase setting changes. Each setting reveals a single threshold bit about one Fourier coefficient.

## Relevant primary work

| Prior result | Implication for the study |
| --- | --- |
| [Levenson, Viswanathan and Simpson, 1982](https://doi.org/10.1109/T-ED.1982.21037) demonstrated how opposite phases in neighboring apertures alter interference. | Signed coefficients are a plausible idealization of a phase plate. There are no wafer, manufacturing or resolution claims here. |
| [Yamaguchi and Zhang, 1997, Eq. 2](https://doi.org/10.1364/OL.22.001268) combined a wave and a phase-stepped reference, recording their squared summed amplitude. | The single-pixel reference term has a standard interferometric interpretation. The paper recorded a sequence of full images for reconstruction. |
| [Grimm and Baake, 2008](https://doi.org/10.1524/zkri.2008.1043) studied homometry through equality of autocorrelation measures. [Averkov and Langfeld, 2016](https://arxiv.org/abs/1412.7676) analyzed direct-sum constructions of homometric sets. | Inversion pairs and direct sums produce identically diffracting masks. A tie among a few thresholded readings alone does not establish homometry. |
| [Barmherzig et al., 2019](https://doi.org/10.1088/1361-6420/ab23d1) analyzed Fourier recovery with known spatial references and compared their error under Poisson noise. | Reference choice as experimental design is established. Here an additive detector-plane field is set for a single comparator reading. |
| [Chen and Yuan](https://arxiv.org/abs/2405.04733) derived recovery rates and algorithms for one-bit phaseless measurements with Gaussian sensing. | One-bit phase retrieval has its own theory. Those guarantees do not transfer to finitely many highly structured Fourier samples. |

The public [PhaseRetrieval code at revision 48fad34](https://github.com/sungyun98/PhaseRetrieval/tree/48fad344316cca049169153061bc53f238e8819f) illustrates how reconstruction and orientation scoring interact. Its [reconstruction operator](https://github.com/sungyun98/PhaseRetrieval/blob/48fad344316cca049169153061bc53f238e8819f/phaseretrieval/algorithms.py#L345-L351) applies a Fourier projection between forward and inverse transforms. Its [evaluation alignment](https://github.com/sungyun98/PhaseRetrieval/blob/48fad344316cca049169153061bc53f238e8819f/phaseretrieval/eval.py#L87-L98) tries a 180-degree image rotation. In the present experiment the mask has a fixed mount, so that orientation physically identifies which candidate was installed. A physically possible reflected companion remains in the answer set until an allowed measurement rules it out.

## What the comparison can establish

Let a signed mask have field $F$ at the sampled frequency. The inverted mask has conjugate field. With no reference, every intensity agrees at every frequency. With reference $ib$, the two intensities differ by $4b\operatorname{Im} F$. That difference changes the returned bit only when the threshold lies between the two values. A real reference preserves every inversion tie, although it can separate other masks.

An additional query may create a new resolution requirement while supplying one more way to solve the problem. Matching the new resolutions across two arms controls the first effect. A still stronger control requires both the same number of positive readings and the same intersection count with each original query's positive readings. Under a uniform prior these constraints fix every one- and two-query joint distribution. They do not fix the higher-order intersections that control adaptive search. An instance with disjoint optimal initial choices is a constructive test of that distinction, even when the first experiment in either arm uses only the original apparatus.

The real gain in this comparison is the ability to vary measured higher-order structure at equal low-order observables inside a recognizable physical forward model. The established wave physics, direct-sum trick, comparator and inversion ambiguity carry no novelty claim. The study is a closed finite inverse problem with calibrated deterministic readouts, no detector noise, no experimental hardware and no continuous-image recovery guarantee.

## Search boundaries

The targeted search on 19 December 2026 covered primary papers, publisher metadata, arXiv and public source code with terms including holographic phase retrieval, reference design, phase shifting digital holography, homometric point sets, direct sums, one-bit phase retrieval and twin-image alignment. Scope was limited to the mechanics and evaluation of this optical example. Absence of a match in this search cannot establish priority.
