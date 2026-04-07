# AlphaFold 3 Pipeline for the Human Secretome

## Detailed Methods and Decision Log

This document summarizes the end-to-end pipeline used to generate AlphaFold 3 (AF3) structure predictions for a human secretome panel of 1,619 proteins. It records both the final production workflow and the key decisions that made the large-scale run practical.

## Project overview

- **Target set:** 1,619 human secretome proteins from UniProt
- **Goal:** Proteome-scale 3D structure prediction with AlphaFold 3
- **AF3 version:** AlphaFold 3 v3.0.1
- **Compute setup:** AutoDL cloud across two servers, including a 49 GB GPU node
- **Total wall time:** Approximately 3–4 days

## Phase 1: Environment setup and smoke test

### Installation

The initial setup included:

- Installing **AlphaFold 3 v3.0.1** in a Conda environment
- Downloading the **AF3 model weights** (`af3.bin`) from compressed parts
- Downloading the required **AF3 databases** (for example mmCIF and UniRef resources)
- Installing **tmtools** for TM-score-based structural validation

### Smoke test on ABL1

Before launching a large batch job, the full AF3 pipeline was validated on **ABL1** (1,130 residues). The purpose of this test was to confirm that the environment, databases, inference path, and downstream validation were all behaving as expected.

Example AF3 input JSON:

```json
{
  "name": "ABL1",
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "..."
      }
    }
  ],
  "modelSeeds": [42],
  "dialect": "alphafold3",
  "version": 1
}
```

Initial run settings:

- `--run_data_pipeline=True`
- `--run_inference=True`

### Smoke test results

- **Sequence coverage:** 100% (1,130 / 1,130 residues)
- **Kinase domain pLDDT:** 86.8
- **TM-score vs 2HYY:** 0.826
- **TM-score vs 1IEP:** 0.820

These results were strong enough to justify scaling the pipeline to the full secretome set.

### Important validation lesson: the first TM-score was misleading

An early TM-score appeared to be only **0.11**, which initially suggested a serious prediction failure. This turned out to be a validation artifact rather than a model problem.

**Root cause**

- The AF3 model was **full length** (1,130 aa)
- The crystal reference used for comparison covered only **263 aa**
- The first comparison used the **first 263 residues** of the AF3 model
- That region corresponds largely to the **SH3/SH2 region**, not the kinase domain

**Fix**

- Performed a **sliding-window search**
- Matched the comparison region using **auth_seq_id-aware alignment**

**Correct result**

- Corrected TM-score: **~0.82**

This became a key procedural lesson: for multidomain or partially resolved proteins, full-length-versus-partial-structure comparisons must be mapped carefully before interpreting TM-scores.

### ABL1 pLDDT interpretation

The ABL1 smoke test also reinforced that **global mean pLDDT is not always the right summary statistic**, especially for proteins with large intrinsically disordered regions.

| Region | Residues | Mean pLDDT | Interpretation |
| --- | ---: | ---: | --- |
| N-cap | 1–67 | 38.0 | Expected low confidence for disordered sequence |
| SH3 | 68–129 | 87.4 | High-confidence folded domain |
| SH2 | 131–225 | 87.0 | High-confidence folded domain |
| Kinase | 242–492 | 86.8 | High-confidence functional core |
| C-terminus | 535+ | 33.4 | Expected low confidence for disordered tail |
| Full-length mean | all | 54.3 | Depressed by disordered regions; not a failure signal |

The correct interpretation was therefore **domain-specific**, not based on the full-chain average alone.

## Phase 2: MSA strategy and why the workflow changed

### Original approach: AF3 built-in MSA search

The initial plan was to use AlphaFold 3's built-in data pipeline:

```bash
run_alphafold.py \
  --run_data_pipeline=True \
  --jackhmmer_binary_path=... \
  --nhmmer_binary_path=... \
  --db_dir=af3_databases/
```

This approach was rejected for full proteome-scale work for two reasons.

#### Problem 1: runtime

- `jackhmmer` searches UniRef90 and related resources per protein
- Estimated runtime was roughly **30–60 minutes per protein**
- For 1,619 proteins, this implied roughly **33–67 days**

That made the approach impractical.

#### Problem 2: resource use

- MSA generation is **CPU-heavy**
- It also demands substantial RAM and disk I/O
- This phase runs **before GPU inference**
- As a result, the GPU sits idle during the most time-consuming part of the workflow

### New approach: ColabFold mmseqs2 API for precomputed MSAs

The workflow was redesigned to use **ColabFold batch MSA generation** via the **mmseqs2 API**. This replaced AF3's built-in jackhmmer/nhmmer search during production.

#### Why this was faster

- `jackhmmer` performs iterative HMM-based searches and is relatively slow at this scale
- `mmseqs2` uses fast indexed search and scales much better in practice
- Typical time dropped to roughly **1–3 minutes per protein** through the API

In practical terms, this yielded about a **20× speedup** for the MSA stage.

#### MSA quality tradeoff

The mmseqs2-derived alignments were slightly shallower than the AF3 built-in search in some cases, but still sufficiently informative for AF3 inference at this project scale. For the production goal—high-throughput structure generation over a large panel—the speed/quality tradeoff was favorable.

#### ColabFold MSA output

The ColabFold stage produced enriched JSON inputs containing fields such as:

- `unpairedMsa` in A3M format
- `pairedMsa` for complex-aware paired alignments when relevant

Across the 1,619 proteins, total MSA JSON output was about **8.8 GB**.

#### Observed timing

- Nominal rate: **~2–3 min/protein**
- Parallelized wall time: **~24 hours**

### Decoupled pipeline design

The final production workflow split the job across two server roles:

| Server role | Main workload | AF3 setting | Typical time |
| --- | --- | --- | --- |
| Server A | ColabFold MSA generation | external to AF3 | ~2–3 min/protein |
| Server B | AF3 inference only | `--run_data_pipeline=False` | ~70–145 s/protein |

Key transition:

- **Before:** `--run_data_pipeline=True` and `--run_inference=True`
- **After:** `--run_data_pipeline=False` and `--run_inference=True`

This separation prevented expensive GPU time from being wasted during CPU-bound MSA generation, and it made the workflow easier to parallelize.

## Phase 3: Post-change validation on a small sample

After switching to the ColabFold MSA + AF3 inference-only workflow, a second validation pass was run before launching the full 1,619-protein batch.

### Test set

- **ABL1** — well-characterized multidomain kinase with known structures
- **CX3CL1** — smaller secreted chemokine

### What was confirmed

- CIF models were generated successfully
- Confidence metrics such as pLDDT were extracted correctly
- TM-scores against known structures remained **> 0.8**
- Inference time dropped to about **70–145 seconds per protein**
- GPU utilization was active during the inference phase rather than idling during MSA search

### MSA embedding check

The JSON inputs were also explicitly checked to confirm that:

- `unpairedMsa` was present
- MSA depth was on the order of **16,000–18,000 lines** for sampled proteins
- `--run_data_pipeline=False` correctly used the prebuilt MSA content

### Configuration and path debugging

Several infrastructure issues were caught and corrected during this stage:

1. **Incorrect AF3 script path**
   - Wrong: `/root/alphafold3/run_alphafold.py`
   - Correct: `/root/alphafold3/.alphafold3-3.0.1/run_alphafold.py`

2. **Incorrect model weight path**
   - Wrong: `/root/alphafold3/models/`
   - Correct: `/root/autodl-tmp/af3_weights/af3.bin`

3. **Overly strict batch shell settings**
   - The script originally used `set -euo pipefail`
   - A single protein failure could terminate the entire run
   - This was replaced with **per-protein error handling**
   - Resume support was added via **skip-if-output-exists** logic

## Phase 4: Full batch execution

### MSA transfer

Once the MSA JSONs were generated, they were transferred from the MSA node to the GPU node:

```bash
rsync -avzP -e "ssh -p 47511" \
  Server_A:/root/autodl-tmp/af3_output/batch_msa/ \
  Server_B:/root/autodl-tmp/af3_output/batch_msa/
```

- **Transfer size:** ~8.8 GB
- **Transfer time:** ~5–10 minutes between servers

### Batch inference script design

The production batch runner included:

- automatic skipping of already completed proteins
- per-protein log files
- a global `master.log`
- rolling-average ETA estimates
- GPU status reporting after each protein
- a `failed_list.txt` file for retries

### Runtime settings

Key execution parameters included:

- `--flash_attention_implementation=triton`
- `XLA_CLIENT_MEM_FRACTION=0.95`
- `XLA_PYTHON_CLIENT_PREALLOCATE=true`
- `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`

These settings improved throughput and helped stabilize GPU memory usage during long-running batch execution.

### Batch performance

- **Proteins predicted full length:** 1,613 / 1,619
- **Average inference time:** ~70–145 s/protein
- **Total inference time:** ~40–60 hours
- **GPU memory:** 49 GB VRAM
- **Output per protein:** 6 CIF models + confidence JSON files
- **Total result size:** ~464 MB

## Phase 5: Large-protein failures and mitigation

### OOM failures

After the main batch finished, a consistency check identified **6 missing proteins** caused by GPU memory limits.

| Protein | Length (aa) | Estimated VRAM need | Status |
| --- | ---: | ---: | --- |
| HSPG2 | 4,391 | ~61 GB | OOM |
| LRP1 | 4,544 | ~64 GB | OOM |
| LRP2 | 4,655 | ~65 GB | OOM |
| TNXB | 4,244 | ~59 GB | OOM |
| MUC16 | 14,507 | ~200 GB | Not feasible on 49 GB GPU |
| TTN | 34,350 | ~480 GB | Not feasible on 49 GB GPU |

Representative error:

```text
jaxlib.xla_extension.XlaRuntimeError:
RESOURCE_EXHAUSTED: Out of memory while trying to allocate 64061483904 bytes
```

### Domain-based splitting strategy

For **HSPG2, LRP1, LRP2, and TNXB**, the solution was to split the proteins into independently predicted segments:

- segment size target: **≤ 1,400 aa**
- boundaries chosen using **UniProt domain annotations**
- segments predicted independently
- segment runs used **empty `unpairedMsa`** when needed for practicality

This made the predictions feasible on the available hardware, with the caveat that some segments may show slightly reduced confidence without full MSA support.

### Proteins too large for practical local inference

For **MUC16** and **TTN**, local AF3 inference on a 49 GB GPU was not realistic. The recommended fallback was to retrieve structures from the **AlphaFold Protein Structure Database**:

- <https://alphafold.ebi.ac.uk/>

### Practical VRAM rules of thumb

| Sequence length | Approximate VRAM need | Practical status on 49 GB GPU |
| --- | ---: | --- |
| ≤ 1,400 aa | ~20 GB | Safe |
| ≤ 2,000 aa | ~28 GB | Safe |
| ≤ 3,000 aa | ~42 GB | Usually safe |
| ≤ 3,500 aa | ~49 GB | Near limit |
| > 4,000 aa | > 56 GB | OOM likely |

## Phase 6: Final results

| Category | Count |
| --- | ---: |
| Total proteins | 1,619 |
| Full-length completed | 1,613 |
| Domain-split rescue cases | 4 |
| Retrieve from AlphaFold DB | 2 |

### Output locations

- **Per-protein results:** `/root/autodl-tmp/af3_output/batch_results/{PROTEIN}/`
- **Summary table:** `/root/autodl-tmp/af3_output/results_summary.csv`

## Timeline summary

### Day 1

- 2–4 h: environment setup and ABL1 smoke test
- ~2 h: smoke-test debugging and validation
  - TM-score correction
  - domain-aware pLDDT interpretation

### Day 1–2

- ~24 h: ColabFold MSA generation for all 1,619 proteins

### Day 2

- ~1 h: MSA transfer between servers
- ~2 h: batch script setup, path debugging, and small-sample validation

### Day 2–4

- ~40–60 h: AF3 batch inference for 1,613 full-length proteins

### Day 4

- ~1 h: consistency check and failure identification
- ~2 h: domain splitting and rescue predictions for 4 proteins
- ~0.5 h: QC and summary generation

### Total

- **Total wall time:** ~3–4 days
- **Compute footprint:** one CPU/MSA node + one 49 GB GPU inference node

## Key lessons learned

1. **Decouple MSA generation from inference for proteome-scale AF3 work.**  
   This was the single biggest throughput improvement.

2. **Always run a smoke test before a full batch.**  
   It catches path, weight, database, and validation issues early.

3. **Validate TM-score methodology carefully.**  
   Full-length predictions must be mapped properly when the experimental structure covers only one domain.

4. **Do not treat low global pLDDT as automatic failure.**  
   Disordered tails and linkers can lower the average while leaving structured domains highly reliable.

5. **Screen protein lengths before submitting a full batch.**  
   Proteins above ~3,500 aa are high risk on a 49 GB GPU, and proteins above ~4,000 aa often require special handling.

6. **Build resumability into the batch runner.**  
   Skip-completed logic and per-protein failure isolation are essential for long production runs.

## Recommended default workflow for future runs

For future large-scale AF3 jobs of similar scope:

1. validate the environment with a smoke test on one well-characterized protein
2. generate MSAs externally with a fast, scalable pipeline
3. embed MSA content into AF3-ready JSON inputs
4. run AF3 with `--run_data_pipeline=False`
5. use resumable batch execution with per-protein logging
6. pre-screen very long proteins and plan domain splitting in advance

