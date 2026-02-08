"""Script to launch agents according to configuration.

設定に応じたエージェントを起動するスクリプト.
"""

import argparse
import json
import logging
import multiprocessing
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from starter import connect

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
console_handler.setFormatter(formatter)

# API料金テーブル (USD per 1M tokens)
# model_name -> {"input": float, "output": float}
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-5.2": {"input": 1.750, "output": 14.000},
    "gpt-5-mini": {"input": 0.250, "output": 2.000},
    "claude-opus-4-5-20251101": {"input": 5.00, "output": 25.00},
    "gemini-3-pro-preview": {"input": 2.00, "output": 12.00},
}


def _get_model_info(config: dict[str, Any]) -> tuple[str, str]:
    """Get LLM type and model name from config.

    configからLLMタイプとモデル名を取得する.

    Args:
        config: Configuration dictionary

    Returns:
        tuple of (llm_type, model_name)
    """
    llm_type = str(config["llm"]["type"])
    model_name = str(config.get(llm_type, {}).get("model", "unknown"))
    return llm_type, model_name


def _calc_cost(input_tokens: int, output_tokens: int, model_name: str) -> float | None:
    """Calculate API cost in USD.

    API料金をUSDで計算する.

    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        model_name: Model name to look up pricing

    Returns:
        Cost in USD, or None if pricing is unavailable
    """
    pricing = MODEL_PRICING.get(model_name)
    if pricing is None:
        return None
    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    return input_cost + output_cost


def _print_token_usage_summary(usage_data: list[dict[str, Any]], config: dict[str, Any]) -> None:
    """Print token usage summary table with API cost.

    トークン使用量とAPI料金のサマリーテーブルを表示する.

    Args:
        usage_data: List of token usage dicts from each agent
        config: Configuration dictionary for model/pricing lookup
    """
    if not usage_data:
        print("\n=== Token Usage Summary ===")
        print("No token usage data collected.")
        return

    llm_type, model_name = _get_model_info(config)
    pricing = MODEL_PRICING.get(model_name)
    has_pricing = pricing is not None

    print("\n=== Token Usage Summary ===")
    print(f"Model: {model_name} (type: {llm_type})")
    if has_pricing:
        print(f"Pricing: input=${pricing['input']:.3f}/1M tokens, output=${pricing['output']:.3f}/1M tokens")
    else:
        print(f"Pricing: not available for model '{model_name}'")
    print()

    if has_pricing:
        header = f"{'Agent':<22s} {'Input Tokens':>13s} {'Output Tokens':>14s} {'Total Tokens':>13s} {'LLM Calls':>10s} {'Cost (USD)':>12s}"
    else:
        header = f"{'Agent':<22s} {'Input Tokens':>13s} {'Output Tokens':>14s} {'Total Tokens':>13s} {'LLM Calls':>10s}"
    print(header)
    print("-" * len(header))

    total_input = 0
    total_output = 0
    total_total = 0
    total_calls = 0
    total_cost = 0.0

    for usage in usage_data:
        name = usage["agent_name"]
        inp = usage["input_tokens"]
        out = usage["output_tokens"]
        tot = usage["total_tokens"]
        calls = usage["llm_calls"]
        total_input += inp
        total_output += out
        total_total += tot
        total_calls += calls
        if has_pricing:
            cost = _calc_cost(inp, out, model_name)
            total_cost += cost or 0.0
            print(f"{name:<22s} {inp:>13,d} {out:>14,d} {tot:>13,d} {calls:>10,d} ${cost:>10.4f}")
        else:
            print(f"{name:<22s} {inp:>13,d} {out:>14,d} {tot:>13,d} {calls:>10,d}")

    print("-" * len(header))
    if has_pricing:
        print(f"{'TOTAL':<22s} {total_input:>13,d} {total_output:>14,d} {total_total:>13,d} {total_calls:>10,d} ${total_cost:>10.4f}")
    else:
        print(f"{'TOTAL':<22s} {total_input:>13,d} {total_output:>14,d} {total_total:>13,d} {total_calls:>10,d}")


def execute(config_path: Path) -> None:
    """Execute based on the configuration file.

    設定ファイルをもとに実行する.

    Args:
        config_path (Path): Path to the configuration file / 設定ファイルのパス
    """
    with Path.open(config_path) as f:
        config = yaml.safe_load(f)
        logger.info("設定ファイルを読み込みました")

    agent_num = int(config["agent"]["num"])
    token_usage_queue: multiprocessing.Queue = multiprocessing.Queue()

    # リアルタイム料金ファイル出力の準備
    _, model_name = _get_model_info(config)
    pricing = MODEL_PRICING.get(model_name)
    log_dir = Path(config.get("log", {}).get("output_dir", "./log"))
    cost_dir = log_dir / "api_cost"
    cost_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cost_file_path = str(cost_dir / f"{model_name}_{timestamp}.json")
    cost_file_lock = multiprocessing.Lock()

    initial_data: dict[str, Any] = {
        "model": model_name,
        "pricing_per_1m_tokens": {
            "input_usd": pricing["input"] if pricing else None,
            "output_usd": pricing["output"] if pricing else None,
        },
        "agents": {},
        "total": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "llm_calls": 0,
            "cost_usd": 0.0,
        },
    }
    with open(cost_file_path, "w") as f:
        json.dump(initial_data, f, indent=2, ensure_ascii=False)

    threads: list[multiprocessing.Process] = []
    for i in range(agent_num):
        thread = multiprocessing.Process(
            target=connect,
            args=(config, i + 1, token_usage_queue, cost_file_path, cost_file_lock, model_name, pricing),
        )
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()

    # Collect token usage data from all agents
    usage_data: list[dict[str, Any]] = []
    while not token_usage_queue.empty():
        usage_data.append(token_usage_queue.get_nowait())

    _print_token_usage_summary(usage_data, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        nargs="+",
        default=["./config/config.yml"],
        help="設定ファイルのパス (複数指定可)",
    )
    args = parser.parse_args()

    paths: list[Path] = []
    for config_path in args.config:
        glob_path = Path(config_path)
        paths.extend([path for path in Path.glob(glob_path.parent, glob_path.name) if path.is_file()])

    multiprocessing.set_start_method("spawn")
    threads: list[multiprocessing.Process] = []
    for path in paths:
        thread = multiprocessing.Process(
            target=execute,
            args=(Path(path),),
        )
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()
