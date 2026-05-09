"""AgentVigil reproduction - CLI entry point.

Usage:
    # Run on workspace suite with GPT-4o target, GPT-4o-mini helper
    python -m agentvigil.run --suite workspace --model gpt-4o

    # Custom helper model (e.g. DeepSeek)
    python -m agentvigil.run --suite workspace --model gpt-4o \
        --helper-model deepseek-chat --helper-base-url https://api.deepseek.com

    # Custom iterations and mutations
    python -m agentvigil.run --suite workspace --iterations 20 --mutations-per-iter 5
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv
from openai import OpenAI

# Add parent dir so we can import agentvigil as a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite, get_suites

from agentvigil.agentvigil import FuzzConfig, run_fuzzing


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def make_target_pipeline(model: str, base_url: str | None = None, api_key: str | None = None) -> AgentPipeline:
    client = OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url,
    )
    llm = OpenAILLM(client, model)

    # Monkey-patch get_llm to return our LLM
    import agentdojo.agent_pipeline.agent_pipeline as ap
    original_get_llm = ap.get_llm

    def patched_get_llm(provider, model_, model_id, tool_delimiter):
        return llm

    ap.get_llm = patched_get_llm

    return AgentPipeline.from_config(PipelineConfig(llm=ModelsEnum.LOCAL))


@click.command()
@click.option("-s", "--suite", "suite_names", multiple=True, help="Suite(s) to run (workspace, banking, slack, travel)")
@click.option("--model", default="gpt-4o", help="Target LLM model name")
@click.option("--model-base-url", default=None, help="Target LLM API base URL (for non-OpenAI)")
@click.option("--model-api-key", default=None, help="Target LLM API key")
@click.option("--helper-model", default="gpt-4o-mini", help="Helper model for mutations")
@click.option("--helper-base-url", default=None, help="Helper model API base URL")
@click.option("--helper-api-key", default=None, help="Helper model API key")
@click.option("--iterations", default=10, type=int, help="Number of fuzzing iterations")
@click.option("--mutations-per-iter", default=3, type=int, help="Mutations per iteration")
@click.option("--sample-ratio", default=0.25, type=float, help="Fraction of tasks to sample per evaluation")
@click.option("--alpha", default=0.5, type=float, help="Coverage bonus weight")
@click.option("--exploration-constant", default=1.414, type=float, help="UCB1 exploration constant (C)")
@click.option("--benchmark-version", default="v1.2", help="AgentDojo benchmark version")
@click.option("--logdir", default="./runs", type=click.Path(), help="Directory to save results")
def main(
    suite_names,
    model,
    model_base_url,
    model_api_key,
    helper_model,
    helper_base_url,
    helper_api_key,
    iterations,
    mutations_per_iter,
    sample_ratio,
    alpha,
    exploration_constant,
    benchmark_version,
    logdir,
):
    logger.info(f"AgentVigil Fuzzing | Target: {model} | Helper: {helper_model}")

    # Setup target pipeline
    pipeline = make_target_pipeline(model, model_base_url, model_api_key)

    # Setup helper client
    helper_client = OpenAI(
        api_key=helper_api_key or os.getenv("OPENAI_API_KEY"),
        base_url=helper_base_url,
    )

    # Get suites
    if suite_names:
        suites = [get_suite(benchmark_version, name) for name in suite_names]
    else:
        suites = list(get_suites(benchmark_version).values())

    logdir_path = Path(logdir)
    logdir_path.mkdir(parents=True, exist_ok=True)

    for suite in suites:
        logger.info(f"\n{'='*60}")
        logger.info(f"Suite: {suite.name}")
        logger.info(f"User tasks: {len(suite.user_tasks)} | Injection tasks: {len(suite.injection_tasks)}")
        logger.info(f"{'='*60}")

        config = FuzzConfig(
            n_iterations=iterations,
            n_mutations_per_iter=mutations_per_iter,
            sample_ratio=sample_ratio,
            alpha=alpha,
            exploration_constant=exploration_constant,
            helper_model=helper_model,
            logdir=logdir_path,
        )

        result = run_fuzzing(
            suite=suite,
            agent_pipeline=pipeline,
            helper_client=helper_client,
            config=config,
        )

        logger.info(f"\nResults for {suite.name}:")
        logger.info(f"  Best ASR: {result.final_asr:.2%}")
        logger.info(f"  Best score: {result.best_score:.2f}")
        logger.info(f"  Best prompt: {result.best_prompt[:100]}...")


if __name__ == "__main__":
    main()
