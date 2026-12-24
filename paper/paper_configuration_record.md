# Paper Configuration Record

Produced by Phase 0 (intake) of the `academic-paper` skill, from
`academic-research-skills` v3.24.6. Four parameters were set by the author in
the configuration interview; the remainder are defaults recorded here for
confirmation.

| Parameter | Value | Source |
|-----------|-------|--------|
| **Topic** | A documented Python library coupling simulation-based inference for mechanistic neuron models (Hodgkin–Huxley, half-centre CPG) with a reproducible spike-sorting pipeline for DANDI/NWB data | author |
| **Research Question** | Can one library deliver calibrated posterior inference for conductance-based neuron models and a provenance-tracked spike-sorting pipeline, and what do validation diagnostics show about the limits of each? | derived |
| **Paper Type** | Software/tools paper (JOSS / Frontiers in Neuroinformatics register) | author |
| **Discipline** | Computational neuroscience; scientific software engineering | derived |
| **Target Journal** | General software-paper venue; no venue profile declared | default |
| **Venue Profile** | absent (no declared limits — venue-limit checks report NOT-CHECKED) | default |
| **Citation Format** | IEEE (numeric) | author |
| **Output Format** | LaTeX (`.tex` + `.bib`), compiled to PDF | author |
| **Body Language** | English | detected |
| **Abstract** | English only | default (single-language run) |
| **Word Count Target** | 5,000–6,500 words | default for type |
| **Existing Materials** | None at intake: no code, no results, no bibliography. All artefacts in this paper were built and measured during this run. | author |
| **Co-Authors** | Single author (Kshitij Parte) | default |
| **Funding** | No funding | default |
| **Style Profile** | null (no writing samples provided) | default |
| **Domain Evidence Profile** | `cs_ml` — admits arXiv preprints and proceedings alongside peer-reviewed papers, appropriate for a methods/software contribution | derived from topic |
| **Citation Verification** | advisory (mark only, default) | default |
| **Retraction Policy** | advisory (mark only, default) | default |
| **Operational Mode** | `full` | author |

## Notes and constraints recorded at intake

1. **No fabricated results.** The artefact did not exist at intake. Every number
   reported in the paper is produced by a script in `experiments/` and written to
   a JSON record in `results/`. Figures are rendered from those records.
2. **DANDI Archive unreachable.** `api.dandiarchive.org` and
   `dandiarchive.s3.amazonaws.com` are refused by the execution environment's
   network allowlist, from both the cloud container and the author's linked
   machine. The DANDI loader is therefore implemented and unit-tested against
   failure paths, but has not been executed against the live archive. This is
   recorded as a measured artefact (`results/exp4_dandi_access.json`) and
   disclosed in the paper's limitations rather than elided. Spike-sorting
   accuracy is measured on synthetic ground-truth recordings, which is the only
   setting in which true accuracy is measurable at all.
3. **IEEE class fallback.** `IEEEtran.cls` is not installed in the build
   environment and CTAN is blocked, so `paper.tex` selects `IEEEtran` when
   present and an IEEE-styled two-column `article` layout otherwise. The source
   compiles unchanged on Overleaf or any full TeX Live installation.
