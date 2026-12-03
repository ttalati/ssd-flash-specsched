# Custom engine AR/SD matrix without the BF16 GEMV extension

Same workload, prompts and command as `../tp4-custom-matrix-qwen32b-128x256-20261202/`
(Qwen3-32B TP=4, SD draft Qwen3-0.6B K=5, 128 prompts x 256 tokens, greedy,
GPUs 3-6, one repetition), with `SSD_FAST_GEMV=0` (disables the M<=2 GEMV and
`advance_decode_state`). Summary in `summary_qwen.json`; comparison table in
`COMPARISON_BASELINES_ALL_RUNS.md`.

    SSD_FAST_GEMV=0 SSD_HF_CACHE=/dev/shm/ssd-engine-models \
    SSD_DATASET_DIR=/tmp/specsched-datasets/processed_datasets \
    /tmp/specsched-env/bin/python bench/run_tp4_comparison.py --model qwen \
      --batches 1 2 4 8 16 --reps 1 --numseqs 32 --output_len 256 --k 5 \
      --max_model_len 4096 --gpus 3,4,5,6 --arms ssd:ar ssd:sd --out_dir <this directory>

`orchestrator-attempt1.log` is the first launch, which ran the B=1 AR cell but
wrote its JSON to a stray relative path; the JSON was moved here and the
orchestrator was relaunched (it skips completed cells).
