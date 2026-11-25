# Experiment: SpecSched++ vs. Theorem 12 fan-out

## Question

After tuning each policy's budget on disjoint prompts, does SpecSched++ achieve
higher end-to-end throughput at its best operating point than the static
geometric fan-out derived by Theorem 12 and the best constant grid? The
matched-budget comparison is a secondary analysis that isolates the allocation
shape from total speculation budget, kernel speed, and benchmark noise.

The comparison is between two ways to place a fixed budget:

- **Theorem 12:** a static geometric fan-out by depth, derived from the
  theorem's acceptance-rate/power-law model and fixed before evaluation.
- **SpecSched++ (`intra_seq`):** each round, rank branch slots using estimated
  stopping-position probabilities and candidate probabilities, then place the
  same per-request budget on the highest-value slots.

The best-operating-point comparison tests the practical result after budget
tuning. The matched-budget comparison tests allocation policy at a fixed total
branch budget.

## Model and batch-size matrix

Run every arm at batch sizes `B=1, 2, 4, 8, 16`. This covers the low-batch
latency regime and the batch range reported in the original paper. Keep every
`(model pair, batch size, temperature, budget, arm)` cell separate in the
manifest and analysis.

Use one representative pair from each family that fits the available hardware
and a larger pair when the hardware permits:

| Tier | Target and draft | Purpose |
|---|---|---|
| Qwen 3 primary | Qwen3-14B target, TP=2; Qwen3-0.6B draft | Full five-batch sweep on the repository's characterized A100 setup |
| Qwen 3 scale check | Qwen3-32B target, TP=4; Qwen3-0.6B draft | Repeat on the target family and scale used by the original paper |
| Llama 3 primary | Llama-3.1-8B target, TP=1; Llama-3.2-1B draft | Add a second model family with a pair compatible with the available A100 setup |
| Llama 3 paper-scale check | Llama-3.1-70B target with a declared Llama-family draft | Run only on hardware that can support the target, draft, and serving topology; the repository audit says this does not fit its 4×A100 async setup |

The primary confirmatory comparison is Qwen3-14B and Llama-3.1-8B across all
five batch sizes. Run the two larger pairs as scale checks where hardware is
available. Record exact model names, revisions, tokenizer, tensor/pipeline
parallelism, GPU placement, and draft pair. Do not treat different target/draft
pairs as interchangeable: report results by pair.

Use the same async SSD engine, code revision, CUDA/runtime stack, Flash-SSD
settings, and policy flags within each pair. Use the repository's 131k-token
instrument where it is compatible with both model families: 512 prompts across
HumanEval, Alpaca, C4, and UltraFeedback, with 256 generated tokens per prompt.
If a dataset, prompt format, or tokenizer is incompatible with a model family,
predeclare the adjusted instrument and report that family separately. Run T=0
and T=0.7 as separate strata. Use `fast` backup at B≥2; at B=1, use the same
backup for both arms and document it, since the existing protocol notes that
the best backup can differ in that regime.

Use the same 4×A100-SXM4-40GB placement for the primary Qwen3-14B and
Llama-3.1-8B pairs. The Qwen3-32B TP=4 plus draft configuration requires five
GPUs, and the Llama-3.1-70B async configuration also exceeds the four-GPU
machine; run those only on a larger compatible node. Keep any different GPU
count or type as a separate hardware stratum and compare paired arms only
within that stratum.

## Primary configuration

For each model pair, use its target/draft configuration from the matrix above:

| Control | Fixed setting |
|---|---|
| Target and draft | The selected target/draft pair from the model matrix |
| Hardware | Same machine, GPU type/count, and placement for every arm within a model-pair stratum |
| Engine | Same async SSD engine, same code revision, same CUDA/runtime stack |
| Batch size | B=1, 2, 4, 8, 16 |
| Workload | Existing 131k-token instrument, subject to per-family tokenizer/prompt compatibility |
| Sampling | Run T=0 and T=0.7 as separate strata; same sampling settings within each pair |
| Backup | `fast` for both arms (the appropriate throughput comparison at B≥2) |
| Draft attention | Flash-SSD enabled in both arms; same Stage-1 dispatch and kernel settings |
| Other policy knobs | Same confidence prior (`rawc` for SpecSched), same max fan-out, bypass/fallback settings, and all other flags |

Record the exact model revisions, tokenizer, commit SHA, GPU mapping, command
line, and environment variables with every run. If the full 131k instrument is
too expensive for an initial pilot, use a smaller fixed prompt subset only to
debug the harness; do not mix pilot results into the confirmatory result.

## Budget and baseline construction

Evaluate a predeclared budget grid broad enough to include shallow and deep
operating points. At minimum include the repository's adjacent budgets
`K=4,F=3`, `K=4,F=4`, and `K=6,F=3`, plus additional feasible budgets needed
to cover the range supported by each model pair. State the exact grid before
evaluation. For each budget:

1. Define the per-request budget as the exact number of branch rows in the
   static tree: `(K+1) × F` for constant fan-out, or `sum(f_k)` for a
   depth-varying list. State explicitly whether the implementation counts
   shared/root rows; use the same convention for both arms.
2. Give SpecSched exactly that many allocated rows per request per round.
   Keep the same depth `K` and the same per-position cap `f_max`. Do not let
   `batch_global` move rows between requests in the primary experiment; that
   would add a second policy difference. Evaluate it separately if desired.
3. Derive the Theorem 12 geometric fan-out from the theorem's stated model and
   its acceptance-rate/power-law parameters. Fix the derivation procedure and
   parameter source before looking at evaluation results. Do not select the
   best geometric list from test-set throughput or hit rate.
4. If parameters must be estimated from data, use a disjoint calibration split
   (or a separate pilot workload). Report the estimator, fit procedure, and
   resulting integer fan-out list. Freeze that list for all evaluation prompts
   and batches. A historical constant-F control should be included as a
   reference, not substituted for Theorem 12.
5. Check the integer schedule sums to the same branch budget as SpecSched. If
   rounding makes an exact match impossible, adjust the final depth using a
   predeclared deterministic rule and report the resulting list.

### Best-operating-point comparison

The matched-budget analysis isolates allocation shape. The primary operating-
point question is different: after budget tuning, which policy delivers the
highest throughput?

1. Use a disjoint tuning split or pilot prompts to select each policy's
   operating budget independently for each model pair, batch size, and
   temperature. Do not use confirmatory evaluation throughput to choose the
   budget.
2. Tune the static constant policy and Theorem 12 geometric policy over the
   same predeclared budget grid. Tune SpecSched++ over that grid as well, with
   the same budget accounting and depth/cap constraints. Freeze each selected
   budget and fan-out list before evaluation.
3. On the held-out confirmatory prompts, compare the frozen best-operating
   configurations for SpecSched++, Theorem 12, and constant fan-out. Report
   both absolute throughput and paired differences. Also show each policy's
   full throughput-versus-budget curve so the selected maximum is auditable.
4. Report the matched-budget result alongside this operating-point result;
   keep the conclusions distinct. If tuning and evaluation data cannot be
   separated, label the maxima exploratory and do not call them independently
   optimized operating points.

The repo has previously documented candidate geometric lists such as
`[6,4,2,2,1]` for a K=4-budget comparison and `[8,5,3,2,1,1,1]` for K=6.
Treat these as historical configurations, not automatically as the canonical
Theorem 12 baseline: the original paper does not prescribe released-code
fan-out lists. Verify the theorem's parameterization and derive the primary
list using the frozen procedure above. If reproducing the historical result,
label it explicitly as such.

## Arms

For each `(model pair, batch size, temperature, budget)` cell, compare:

1. **Static Theorem 12 geometric** — `--flh <f1> <f2> ...`, allocator off.
2. **Dynamic SpecSched++** — `--dynamic-mode intra_seq`, geometric list off,
   with equal per-request total branch count.
3. **Static constant fan-out reference** — allocator off; same total budget.
4. **No-Flash-SSD control (optional factorial)** — repeat arms 1–3 with
   Flash-SSD disabled. This determines whether any policy difference depends
   on the new kernels. Keep these runs separate from the primary full-stack
   claim.

Do not compare SpecSched on Flash-SSD against a geometric baseline on the
vanilla mask path: that would confound allocation with attention-kernel speed.

## Procedure and repeatability

- Run at least 5 measured repetitions per cell after identical warmup. Use
  paired prompt order and alternate/randomize arm order within each repetition
  to reduce thermal, clock, and shared-machine drift.
- Keep prompt set, prompt order, output length, EOS handling, and seed policy
  identical within a pair. For T=0.7, use matched per-request random seeds
  where supported; if asynchronous scheduling prevents exact RNG alignment,
  state that limitation and rely on repeated paired runs.
- Do not change GPU clocks, process placement, cache state, or concurrent
  workloads between the paired arms. Fail and rerun a pair if either arm has
  an OOM, scheduler anomaly, incomplete prompt count, or non-finite metrics.
- Verify greedy output equivalence for the lossless paths using the existing
  byte-identity gate. For T>0, verify that both arms use the same exact
  speculative-sampling acceptance/residual path; compare distributional
  correctness using the project's existing audit/gates rather than requiring
  identical sampled text.
- Store raw logs and per-run metadata, not only aggregated means.

## Measurements

Report metrics separately; a higher hit rate alone is not proof of higher
serving throughput.

- End-to-end throughput (tokens/s) and wall-clock time.
- Cache-hit rate and accepted tokens per verification round.
- Draft-round GPU time, target verification GPU time, and end-to-end step time.
- Actual branch rows allocated per request/round and any padding or unused
  capacity.
- Allocator CPU/GPU time and synchronization overhead for SpecSched.
- Peak GPU memory and failed/incomplete runs.

For each paired cell, report mean, standard deviation, and a 95% confidence
interval for the paired difference and relative throughput change. Use a
paired bootstrap over prompts or paired run-level differences, and specify
which one is used. Show the individual repetitions or a distribution plot;
do not report only the best run.

## Analysis and interpretation

- **Primary outcome:** paired throughput difference between independently
  tuned best operating points on held-out evaluation prompts, for SpecSched++
  versus Theorem 12 and versus the best constant grid.
- **Secondary outcome:** paired end-to-end tokens/s difference between
  SpecSched++ and Theorem 12 at each matched budget.
- **Mechanism outcomes:** hit rate and accepted tokens/round explain whether a
  policy changes useful coverage; draft and allocator timings explain the
  cost of obtaining it.
- Plot throughput versus exact branch budget, with separate curves for
  SpecSched, Theorem 12, and constant fan-out. Mark the independently selected
  operating point for each policy. Include hit rate as a second panel or encode
  it distinctly. Facet or separate plots by model pair, batch size, and
  temperature.
- Keep matched-budget and operating-point conclusions distinct. For the
  operating-point result, select budgets on tuning prompts and evaluate the
  frozen choices on held-out prompts.
- Interpret a hit-rate gain without a throughput gain as a coverage benefit
  that did not pay for itself in this system. This is especially relevant
  because SpecSched's current objective maximizes hit probability, not
  expected accepted tokens or throughput.
- Limit conclusions to the evaluated model pairs, hardware strata, batch
  sizes, temperatures, and workload. Report model-family results separately
  before making a generality claim.

## Reproduction commands (starting point)

From `bench/`, adapt these to the frozen geometric list and budget under test:

```bash
# SpecSched++ (example: K=4, F=3 budget; full stack; repeat across B and models)
python -O bench.py --qwen --size 14 --gpus 3 --spec --async \
  --k 4 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq \
  --b 8 --numseqs 128 --output_len 256 --all

# Theorem 12 static geometric baseline (replace list with the prederived list)
python -O bench.py --qwen --size 14 --gpus 3 --spec --async \
  --k 4 --backup fast --flash-ssd --flh 6 4 2 2 1 \
  --b 8 --numseqs 128 --output_len 256 --all
```

Add the repository's temperature option for the T=0.7 stratum, and record its
exact spelling/value in the run manifest. Confirm the actual branch-row count
from runtime logs before accepting a run into the matched-budget analysis.

## Existing evidence to reconcile

The repository already reports a 12-cell budget matrix and a geometric-static
baseline sweep in `bench/RESULTS_QUICK.md`. Before presenting this as a new
experiment, reconcile those results against this protocol: in particular,
confirm identical branch-row accounting, frozen Theorem 12 parameter fitting,
the same evaluation instrument, repeated-run uncertainty, and kernel parity.
If those records do not contain the necessary details, rerun the missing cells
and describe earlier numbers as exploratory measurements.
