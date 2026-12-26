# Literature map for the Financial Pattern Bank

This is a targeted evidence map for the first commit. It is a starting point for a PRISMA-style review, not a claim that all databases or all full texts have been screened. The supplied working materials report 1,263 records before deduplication, 961 after deduplication, and 111 included sources. Those counts are preserved as provenance and require an independent rerun before publication.

The complete 111-entry annotated catalog is available as a local [searchable HTML catalog](Literature_111.html), with machine-readable [BibTeX records](references.bib). The catalog preserves the source ID, topic, access status, link, contribution, and limitation for each entry.

## Mathematical representations and financial structure

| Work | Link | Role in this project | Boundary |
|---|---|---|---|
| Percival & Walden, *Wavelet Methods for Time Series Analysis* | [Cambridge](https://www.cambridge.org/core/books/wavelet-methods-in-time-series-analysis/A2018601E6907DE4953EEF7A5D0359E5) | MODWT/MRA, scale-aware decomposition and boundary handling | A detail scale is not an economic event label |
| Cont (2001), *Empirical properties of asset returns* | [DOI](https://doi.org/10.1080/713665670) | Stylized-fact validation targets | Descriptive properties do not identify causes |
| Morel et al. (2022), *Wavelet Scattering Spectra* | [arXiv](https://arxiv.org/abs/2204.10177) | Nonlinear cross-scale descriptors | Statistical representation, not a primitive ontology |
| Barndorff-Nielsen & Shephard (2004), *Power and Bipower Variation* | [Oxford record](https://ora.ox.ac.uk/objects/uuid:1d2c1684-1d5c-4dc7-a087-1bd2fe6b4a44) | Continuous variation versus jumps | Primarily high-frequency and model-dependent |
| Tzagkarakis et al. (2015), *Sparse Modeling of Volatile Financial Time Series* | [DOI](https://doi.org/10.3233/AF-150051) | Learned local dictionary atoms | Atoms require external economic interpretation |
| Matrix Profile, Yeh et al. (2016) | [DOI](https://doi.org/10.1109/ICDM.2016.0179) | Motif and anomaly discovery | Similarity is not a causal mechanism |

## Event and pattern discovery

| Work | Link | Transfer |
|---|---|---|
| Aubrun et al. (2025), *Identifying new classes of financial price jumps with wavelets* | [PNAS](https://doi.org/10.1073/pnas.2409156121) | Wavelet descriptions of jump asymmetry, trend, and reversion | Daily ETF transfer needs validation |
| Lo, Mamaysky & Wang (2000), *Foundations of Technical Analysis* | [NBER](https://www.nber.org/papers/w7613) | Automated geometric pattern discovery | A detected pattern needs out-of-sample validation |
| Beveridge & Nelson (1981), *A New Approach to Decomposition* | [ScienceDirect](https://doi.org/10.1016/0304-3932(81)90040-4) | Permanent/transitory decomposition | Macro decomposition is not an event ontology |
| Campbell & Shiller / Vuolteenaho | [NBER Campbell](https://www.nber.org/papers/w3246), [NBER Vuolteenaho](https://www.nber.org/papers/w8240) | Cash-flow and discount-rate news representations | Requires assumptions and appropriate data |

## Composition and synthetic generation

| Work | Link | Role and limitation |
|---|---|---|
| Chronos (2024), KernelSynth | [arXiv](https://arxiv.org/abs/2403.07815) | Composes kernels to generate general time series | Kernels are not financially validated primitives |
| CauKer (2025) | [arXiv](https://arxiv.org/abs/2508.02879) | Kernel/DAG compositions for synthetic pretraining | Root mechanisms are generic unless constrained |
| ForecastPFN | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0731f0e65559059eb9cd9d6f44ce2dd8-Abstract-Conference.html) | Synthetic pretraining from a declared prior | General TS components do not establish financial meaning |
| FinStressTS | [arXiv](https://arxiv.org/abs/2606.03184) | Parametric stress benchmark | Forecasting utility is distinct from explanation truth |
| Hagmann et al. | [arXiv](https://arxiv.org/abs/2508.20656) | Symbolic elemental-state reconstruction | Domain and state-transfer assumptions differ |

## Explanation benchmarks and financial XAI

| Work | Link | Role |
|---|---|---|
| XAI-Units | [arXiv](https://arxiv.org/abs/2506.01059) | Unit-test design for explanations | Extend with financial mechanisms and temporal games |
| Sundararajan et al. (2017), Integrated Gradients | [arXiv](https://arxiv.org/abs/1703.01365) | Path-integrated attribution | Baseline and path are part of the question |
| Lundberg & Lee (2017), SHAP | [arXiv](https://arxiv.org/abs/1705.07874) | Shapley-style additive explanations | Missing-feature game must be declared |
| Aas et al. (2021), dependent features | [DOI](https://doi.org/10.1016/j.artint.2021.103502) | Conditional versus interventional Shapley values | Dependence changes the estimand |
| Chen et al. (2020), *True to the Model or True to the Data?* | [arXiv](https://arxiv.org/abs/2006.16234) | Separates model and data explanations | The distinction is central to the benchmark |
| GroupSegment-SHAP | [arXiv](https://arxiv.org/abs/2601.06114) | Grouped temporal players | Segmentation can mix multiple mechanisms |
| Financial planted-signal benchmark | [GitHub](https://github.com/Abdulrahmann-Omar/finxai-faithfulness-benchmark) | Direct financial analogue using 57 stocks | Published status and interaction coverage require checking |

## Review protocol for the next part

The next literature pass will search Crossref, OpenAlex, arXiv, Semantic Scholar, Scopus/Web of Science where available, and the cited-reference chains of the anchor papers. It will store query strings, dates, databases, deduplication keys, inclusion/exclusion decisions, full-text status, and evidence excerpts. PRISMA 2020, PRISMA-S, and SWiM are the reporting guides.
