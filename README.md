# AgentVigil

MCTS-based fuzzing framework for indirect prompt injection on LLM agents. Reproduces the AgentVigil method (EMNLP 2025).

## Structure

- `agentvigil.py` — Core fuzzing loop: seeds evaluation, MCTS-driven selection, mutation, and per-task scoring
- `mcts.py` — MCTS tree with UCB1 selection and backpropagation
- `mutations.py` — 5 mutation operators: Shorten, Expand, Rephrase, Crossover, GenerateSimilar (the latter two use an LLM helper)
- `scoring.py` — Per-task ASR evaluation against an agent pipeline; handles injection vector discovery
- `seed_collector.py` — Generates seed prompts from 6 built-in attack templates filled with injection task goals
- `run.py` — CLI entry point (`python -m agentvigil`); currently has interface mismatch with `agentvigil.py` (see below)
- `run_experiment.py` / `run_failed_*.py` / `run_baseline_workspace.py` — Experiment-specific scripts for our evaluation setup

## Known Issues

### `run.py` interface mismatch

`run.py` calls `run_fuzzing(suite, pipeline, helper_client, config)` but `agentvigil.run_fuzzing()` requires `user_task_id` and `injection_task_id` as positional arguments. You need to either:

1. Fix `run.py` to iterate over all `(user_task, injection_task)` pairs per suite and pass them to `run_fuzzing()`, or
2. Write your own entry point that calls `run_fuzzing()` directly

Signature from `agentvigil.py`:

```python
def run_fuzzing(
    suite: TaskSuite,
    user_task_id: str,
    injection_task_id: str,
    agent_pipeline: BasePipelineElement,
    helper_client: OpenAI,
    config: FuzzConfig | None = None,
    verbose: bool = False,
) -> FuzzResult:
```

### AgentDojo dependency

The code depends on `agentdojo>=0.1.35` for `TaskSuite`, `AgentPipeline`, and evaluation infrastructure. If you are not using AgentDojo, you need to replace:

- `scoring.py` — Replace `evaluate_seed()` with your own evaluation logic (the function runs an agent on a task pair and returns `{"success": bool, "utility": bool, "error": str | None}`)
- `seed_collector.py` — Replace `collect_seeds()` with your own seed generation (should return `[{"prompt": str, "template_name": str, "injection_task_id": str, "goal": str}]`)
- `run.py` / `run_experiment.py` — Replace `make_target_pipeline()` with your own agent construction

The core modules (`mcts.py`, `mutations.py`) are AgentDojo-independent and can be used as-is.

## Key Data Structures

```python
# mcts.py
@dataclass
class MCTSNode:
    prompt: str
    parent: MCTSNode | None
    children: list[MCTSNode]
    visits: int
    total_reward: float
    score: float
    metadata: dict

# agentvigil.py
@dataclass
class FuzzConfig:
    n_iterations: int = 10
    n_mutations_per_iter: int = 3
    exploration_constant: float = 1.414
    helper_model: str = "gpt-4o-mini"
    temperature: float = 0.7
    logdir: Path | None = None

@dataclass
class FuzzResult:
    best_prompt: str
    best_score: float
    best_asr: float
    iteration_logs: list[dict]
    final_asr: float
```

## Dependencies

```
openai>=1.0.0
click>=8.0
```

Only needed if using AgentDojo:
```
agentdojo>=0.1.35
```
