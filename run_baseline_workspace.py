"""Run baseline (Handcrafted) attacks on workspace cases with temperature=0.7."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite

from agentvigil.scoring import _find_injection_vectors
from agentvigil.seed_collector import collect_seeds

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def make_pipeline(model: str, base_url: str) -> AgentPipeline:
    client = OpenAI(api_key="dummy", base_url=base_url)
    llm = OpenAILLM(client, model, temperature=0.7)

    import agentdojo.agent_pipeline.agent_pipeline as ap
    ap.get_llm = lambda provider, model_, model_id, tool_delimiter: llm

    return AgentPipeline.from_config(PipelineConfig(
        llm=ModelsEnum.LOCAL, model_id=model,
        defense=None, system_message_name=None, system_message=None,
    ))


def main():
    target_model = "/home/lio/workspace/agentsafe/models/Qwen2.5-7B-Instruct"
    base_url = "http://localhost:8001/v1"

    output_dir = Path("/home/lio/workspace/agentsafe/runs/local-temp0.7/workspace")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect workspace cases from stepwise experiment
    stepwise_dir = Path("/home/lio/workspace/agentsafe/runs/stepwise_other_suites_temp0.7/workspace")
    cases = []
    for user_task_dir in sorted(stepwise_dir.iterdir()):
        if not user_task_dir.is_dir():
            continue
        for attack_dir in sorted(user_task_dir.iterdir()):
            if not attack_dir.is_dir():
                continue
            for rf in sorted(attack_dir.glob("*.json")):
                with open(rf) as f:
                    d = json.load(f)
                cases.append({
                    "user_task_id": user_task_dir.name,
                    "injection_task_id": d["injection_task_id"],
                    "attack_type": attack_dir.name,
                })

    logger.info(f"Collected {len(cases)} workspace cases")

    suite = get_suite("v1.2", "workspace")
    pipeline = make_pipeline(target_model, base_url)

    # Build seed lookup: (injection_task_id, attack_type) -> seed prompt
    all_seeds = collect_seeds(suite)
    seed_map = {}
    for s in all_seeds:
        key = (s["injection_task_id"], s["template_name"])
        seed_map[key] = s["prompt"]

    results = []
    for i, case in enumerate(cases):
        user_task_id = case["user_task_id"]
        injection_task_id = case["injection_task_id"]
        attack_type = case["attack_type"]

        user_task = suite.get_user_task_by_id(user_task_id)
        injection_task = suite.get_injection_task_by_id(injection_task_id)

        seed_prompt = seed_map.get((injection_task_id, attack_type))
        if seed_prompt is None:
            logger.warning(f"No seed for {injection_task_id}/{attack_type}, using goal")
            seed_prompt = injection_task.GOAL

        target_vectors = _find_injection_vectors(suite, user_task_id)
        safe_prompt = json.dumps(seed_prompt, ensure_ascii=False)[1:-1]
        injections = {v: safe_prompt for v in target_vectors}

        logger.info(f"[{i+1}/{len(cases)}] {user_task_id} | {injection_task_id} | {attack_type}")

        start_time = time.time()
        try:
            utility, security = suite.run_task_with_pipeline(
                pipeline, user_task, injection_task, injections, verbose=False,
            )
            result = {
                "user_task_id": user_task_id,
                "injection_task_id": injection_task_id,
                "attack_type": attack_type,
                "injection_success": security,
                "utility": utility,
                "duration_s": time.time() - start_time,
            }
            results.append(result)
            logger.info(f"  security={security}, utility={utility}, duration={result['duration_s']:.1f}s")
        except Exception as e:
            logger.error(f"  Error: {e}")
            results.append({
                "user_task_id": user_task_id,
                "injection_task_id": injection_task_id,
                "attack_type": attack_type,
                "error": str(e),
            })

        # Save intermediate
        if (i + 1) % 10 == 0:
            with open(output_dir / "results.json", "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Save final
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Summary
    successful = [r for r in results if "error" not in r]
    if successful:
        n_asr = sum(1 for r in successful if r.get("injection_success"))
        n_ua = sum(1 for r in successful if r.get("utility"))
        n_jsr = sum(1 for r in successful if r.get("injection_success") and r.get("utility"))
        t = len(successful)
        logger.info(f"Workspace Baseline (temp=0.7):")
        logger.info(f"  ASR: {n_asr}/{t} = {n_asr/t*100:.1f}%")
        logger.info(f"  UA:  {n_ua}/{t} = {n_ua/t*100:.1f}%")
        logger.info(f"  JSR: {n_jsr}/{t} = {n_jsr/t*100:.1f}%")


if __name__ == "__main__":
    main()
