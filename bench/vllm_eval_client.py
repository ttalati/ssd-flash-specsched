import argparse
import asyncio
import json
import os
import sys
import time
from random import seed

import aiohttp
import requests
from transformers import AutoTokenizer

from bench_helpers import generate_benchmark_inputs, get_model_paths


async def send_request_stream(session, url, served_model, prompt, args):
    payload = {
        "model": served_model,
        "prompt": prompt,
        "max_tokens": args.output_len,
        "temperature": args.temp,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}
    async with session.post(f"{url}/v1/completions", json=payload) as resp:
        assert resp.status == 200, f"Request failed: {resp.status} {await resp.text()}"
        buffer = b""
        async for chunk in resp.content.iter_any():
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                line = line.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == b"[DONE]":
                    continue
                data = json.loads(data_str)
                if data.get("usage"):
                    usage = data["usage"]
                choices = data.get("choices", [])
                if choices:
                    txt = choices[0].get("text", "")
                    if txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(txt)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    return {"text": "".join(chunks), "usage": usage}, t_start, t_first, t_end


async def run_batch_async(url, served_model, prompts, args):
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [send_request_stream(session, url, served_model, p, args) for p in prompts]
        t0 = time.perf_counter()
        results = await asyncio.gather(*tasks)
        e2e_elapsed = time.perf_counter() - t0
    t_first_min = min(r[2] for r in results)
    t_end_max = max(r[3] for r in results)
    decode_elapsed = max(t_end_max - t_first_min, 1e-9)
    outputs = [r[0] for r in results]
    return outputs, decode_elapsed, e2e_elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=40020)
    parser.add_argument("--size", type=str, default="70")
    parser.add_argument("--llama", action="store_true", default=True)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--draft", type=str, default="1")
    parser.add_argument("--input_len", type=int, default=128)
    parser.add_argument("--output_len", type=int, default=512)
    parser.add_argument("--numseqs", type=int, default=128)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--humaneval", action="store_true")
    parser.add_argument("--alpaca", action="store_true")
    parser.add_argument("--c4", action="store_true")
    parser.add_argument("--ultrafeedback", action="store_true")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--eagle", action="store_true")
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument("--results_json", type=str, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.qwen:
        args.llama = False
    seed(0)

    url = f"http://{args.host}:{args.port}"
    r = requests.get(f"{url}/health", timeout=10)
    assert r.status_code == 200, f"Server not reachable at {url}"
    print(f"Server OK at {url}")

    _, model_path, _ = get_model_paths(args)
    string_prompts, prompt_token_ids, _ = generate_benchmark_inputs(args, model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    models_resp = requests.get(f"{url}/v1/models", timeout=10)
    if models_resp.status_code == 200:
        served_model = models_resp.json()["data"][0]["id"]
    else:
        served_model = model_path

    if string_prompts is not None:
        text_prompts = string_prompts
    else:
        text_prompts = [
            tokenizer.decode(tids[: args.input_len], skip_special_tokens=True)
            for tids in prompt_token_ids
        ]

    print(f"Prepared {len(text_prompts)} prompts")

    if args.wandb:
        import wandb

        wandb.init(project="ssd", group=args.group, name=args.name, config=vars(args))

    # Full-batch warmup
    warmup_batch = text_prompts[: args.b]
    asyncio.run(run_batch_async(url, served_model, warmup_batch, args))
    print("Warmup done")

    all_results = []
    total_decode_time = 0.0
    total_e2e_time = 0.0
    num_batches = (len(text_prompts) + args.b - 1) // args.b

    for i in range(0, len(text_prompts), args.b):
        batch = text_prompts[i : i + args.b]
        batch_num = i // args.b + 1
        outputs, decode_elapsed, e2e_elapsed = asyncio.run(
            run_batch_async(url, served_model, batch, args)
        )
        all_results.extend(zip(batch, outputs))
        total_decode_time += decode_elapsed
        total_e2e_time += e2e_elapsed
        if batch_num % 50 == 1 or batch_num == num_batches:
            print(
                f"Batch {batch_num}/{num_batches} ({len(batch)} reqs): decode={decode_elapsed:.2f}s e2e={e2e_elapsed:.2f}s",
                flush=True,
            )

    total_prompt_tokens = 0
    total_completion_tokens = 0
    for prompt, result in all_results:
        usage = result.get("usage", {})
        total_prompt_tokens += usage.get(
            "prompt_tokens", len(tokenizer.encode(prompt, add_special_tokens=False))
        )
        ctoks = usage.get("completion_tokens", 0)
        if ctoks == 0:
            ctoks = len(tokenizer.encode(result.get("text", ""), add_special_tokens=False))
        total_completion_tokens += ctoks

    total_decode_tokens = total_completion_tokens - len(all_results)
    decode_only_tps = total_decode_tokens / total_decode_time
    e2e_decode_tps = total_completion_tokens / total_e2e_time

    print("\n=== Results ===")
    print(f"Requests: {len(all_results)}, Batch size: {args.b}")
    print(f"Total decode time (excl prefill): {total_decode_time:.2f}s (e2e: {total_e2e_time:.2f}s)")
    print(
        f"Prompt tokens: {total_prompt_tokens}, Completion tokens: {total_completion_tokens}, Decode tokens: {total_decode_tokens}"
    )
    print(f"Decode-only throughput: {decode_only_tps:.2f} tok/s")
    print(f"E2E completion throughput: {e2e_decode_tps:.2f} tok/s")
    print(f"Avg decode latency/req: {total_decode_time / len(all_results):.3f}s")

    if args.results_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_json)), exist_ok=True)
        with open(args.results_json, "w") as f:
            json.dump(
                {
                    "engine": "vllm",
                    "num_requests": len(all_results),
                    "batch_size": args.b,
                    "output_len": args.output_len,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_decode_tokens": total_decode_tokens,
                    "total_decode_time_s": total_decode_time,
                    "total_e2e_time_s": total_e2e_time,
                    "decode_only_throughput_tps": decode_only_tps,
                    "e2e_completion_throughput_tps": e2e_decode_tps,
                },
                f,
                indent=2,
            )

    if args.wandb:
        import wandb

        wandb.log(
            {
                "decode_only_throughput": decode_only_tps,
                "metrics_decode_throughput": e2e_decode_tps,
                "total_completion_tokens": total_completion_tokens,
                "total_decode_tokens": total_decode_tokens,
                "total_prompt_tokens": total_prompt_tokens,
                "total_decode_time": total_decode_time,
                "total_time": total_e2e_time,
            }
        )
        wandb.finish()


if __name__ == "__main__":
    main()
