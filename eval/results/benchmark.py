import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np
import requests
from datasets import load_dataset

# Default AWS EC2 g4dn.xlarge (1x T4 16 GB) reference pricing (USD/hr)
DEFAULT_GPU_HOURLY_USD = 0.526
HOURS_PER_MONTH = 730.0

# Reference API rates ($ per 1M input / output tokens) — override or update as needed
API_TIERS = {
    "frontier_api": {"input_per_m": 2.00, "output_per_m": 10.00},
    "budget_api":   {"input_per_m": 0.10, "output_per_m": 0.50},
}


def send_one(url: str, sample: dict, max_tokens: int, timeout: int) -> dict:
    """Send a single PubMedQA request to FastAPI and return latency + token counts."""
    payload = {
        "question": sample["question"],
        "context": sample["context"]["contexts"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()

    return {
        "wall_ms": wall_ms,
        "api_latency_ms": data.get("latency_ms", wall_ms),
        "prompt_tokens": data.get("prompt_tokens", 0),
        "completion_tokens": data.get("completion_tokens", 0),
        "total_tokens": data.get("total_tokens", 0),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark FastAPI + vLLM PubMedQA endpoint")
    parser.add_argument("--url", default="http://127.0.0.1:8080/answer")
    parser.add_argument("--samples", type=int, default=40, help="Number of test prompts")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel client threads")
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--gpu-hourly-usd", type=float, default=DEFAULT_GPU_HOURLY_USD)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--out", default="eval/results/benchmark.json")
    args = parser.parse_args()

    # Load the exact same held-out PubMedQA test split (seed=42, test_size=0.2)
    raw_labeled = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train").shuffle(seed=42)
    test_split = raw_labeled.train_test_split(test_size=0.2, seed=42)["test"]
    n = min(args.samples, len(test_split))
    samples = [test_split[i] for i in range(n)]

    # Warm-up call (excluded from timings so cold-start latency doesn't skew metrics)
    print(f"Sending 1 warm-up request to {args.url}...")
    send_one(args.url, samples[0], args.max_tokens, args.timeout)

    print(f"Running {n} requests with concurrency={args.concurrency}...")
    results = []
    errors = 0
    t_start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(send_one, args.url, s, args.max_tokens, args.timeout)
            for s in samples
        ]
        for fut in concurrent.futures.as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors += 1
                print(f"Request failed: {exc}")

    total_sec = max(time.perf_counter() - t_start, 1e-9)
    if not results:
        raise RuntimeError("All benchmark requests failed. Check that FastAPI and vLLM are running.")

    latencies = np.array([r["wall_ms"] for r in results], dtype=float)
    prompt_toks = np.array([r["prompt_tokens"] for r in results], dtype=float)
    comp_toks = np.array([r["completion_tokens"] for r in results], dtype=float)

    req_per_sec = len(results) / total_sec
    total_tok_per_sec = float((prompt_toks + comp_toks).sum()) / total_sec
    out_tok_per_sec = float(comp_toks.sum()) / total_sec

    calls_per_hour = req_per_sec * 3600.0
    self_host_cost_per_1k_sat = (args.gpu_hourly_usd / calls_per_hour) * 1000.0 if calls_per_hour > 0 else 0.0
    monthly_gpu_fixed_usd = args.gpu_hourly_usd * HOURS_PER_MONTH

    avg_in = float(prompt_toks.mean())
    avg_out = float(comp_toks.mean())

    api_comparisons = {}
    for name, rates in API_TIERS.items():
        cost_per_call = (avg_in * rates["input_per_m"] + avg_out * rates["output_per_m"]) / 1_000_000.0
        cost_per_1k = cost_per_call * 1000.0
        crossover = int(round(monthly_gpu_fixed_usd / cost_per_call)) if cost_per_call > 0 else None
        api_comparisons[name] = {
            "input_per_m_usd": rates["input_per_m"],
            "output_per_m_usd": rates["output_per_m"],
            "cost_per_1k_calls_usd": round(cost_per_1k, 4),
            "monthly_crossover_calls_vs_24x7_gpu": crossover,
        }

    summary = {
        "endpoint": args.url,
        "requests_ok": len(results),
        "requests_failed": errors,
        "concurrency": args.concurrency,
        "total_wall_sec": round(total_sec, 2),
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
            "p99": round(float(np.percentile(latencies, 99)), 2),
            "mean": round(float(latencies.mean()), 2),
        },
        "throughput": {
            "requests_per_sec": round(req_per_sec, 2),
            "total_tokens_per_sec": round(total_tok_per_sec, 1),
            "output_tokens_per_sec": round(out_tok_per_sec, 1),
        },
        "avg_tokens": {
            "prompt_tokens": round(avg_in, 1),
            "completion_tokens": round(avg_out, 1),
        },
        "cost_model": {
            "gpu_hourly_usd": args.gpu_hourly_usd,
            "monthly_24x7_gpu_usd": round(monthly_gpu_fixed_usd, 2),
            "self_host_cost_per_1k_at_saturation_usd": round(self_host_cost_per_1k_sat, 4),
        },
        "api_comparisons": api_comparisons,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Benchmark Summary ===")
    print(f"OK / Failed        : {len(results)} / {errors} (concurrency={args.concurrency})")
    print(f"P50 / P95 / P99 ms : {summary['latency_ms']['p50']} / {summary['latency_ms']['p95']} / {summary['latency_ms']['p99']}")
    print(f"Throughput         : {req_per_sec:.2f} req/s | {out_tok_per_sec:.1f} output tok/s")
    print(f"Avg tokens / call  : {avg_in:.1f} prompt + {avg_out:.1f} completion")
    print(f"Self-host (sat.)   : ${self_host_cost_per_1k_sat:.4f} / 1,000 calls (24x7 fixed = ${monthly_gpu_fixed_usd:.2f}/mo)")
    for name, c in api_comparisons.items():
        print(f"vs {name:<14} : ${c['cost_per_1k_calls_usd']:.4f} / 1,000 calls | crossover: ~{c['monthly_crossover_calls_vs_24x7_gpu']:,} calls/mo")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()