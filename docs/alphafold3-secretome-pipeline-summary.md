# AlphaFold 3 Secretome Pipeline Summary

This is the short version of the full methods note in [`alphafold3-secretome-pipeline.md`](./alphafold3-secretome-pipeline.md).

## One-sentence summary

We predicted structures for a 1,619-protein human secretome panel with AlphaFold 3 by separating MSA generation from inference, using ColabFold/mmseqs2 for scalable precomputed MSAs and a dedicated 49 GB GPU node for AF3 inference.

## Core setup

- **AF3 version:** v3.0.1
- **Target panel:** 1,619 human secretome proteins
- **Hardware:** two AutoDL servers, including one 49 GB GPU node
- **Total runtime:** ~3–4 days

## Final workflow

### 1. Smoke-test the full pipeline

- First validated the setup on **ABL1**
- Confirmed:
  - full sequence coverage
  - strong kinase-domain pLDDT
  - TM-score ~0.82 against known crystal structures

### 2. Generate MSAs outside AF3

- Replaced AF3 built-in `jackhmmer/nhmmer` searches with **ColabFold mmseqs2 API**
- Reason:
  - AF3 built-in MSA was too slow for 1,619 proteins
  - mmseqs2 was roughly **20× faster**

### 3. Run AF3 inference only

- Supplied prebuilt MSAs in the JSON inputs
- Ran AF3 with:
  - `--run_data_pipeline=False`
  - `--run_inference=True`

### 4. Use a resumable batch runner

- skipped completed proteins
- logged each protein separately
- tracked ETA and GPU status
- wrote failures to a retry list

## Final outcome

| Result class | Count |
| --- | ---: |
| Total proteins | 1,619 |
| Full-length AF3 predictions | 1,613 |
| Domain-split rescue cases | 4 |
| Too large for local 49 GB GPU inference | 2 |

## Large-protein rule of thumb

- **≤ 3,000 aa:** generally feasible
- **~3,500 aa:** near the limit on 49 GB VRAM
- **> 4,000 aa:** OOM risk is high
- **Very large proteins** such as **MUC16** and **TTN** should be retrieved from the AlphaFold DB or handled with alternative strategies

## Main lessons

1. Decouple **MSA generation** from **AF3 inference**
2. Run a **smoke test** before large-scale jobs
3. Interpret **pLDDT by domain**, not only by full-length average
4. Validate **TM-score comparisons** carefully for partial experimental structures
5. Pre-screen long proteins and plan **domain splitting** early

