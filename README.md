# MCTS_LLM

A pipeline for improving small language models at math by alternating **Monte Carlo Tree Search** (MCTS) with **GRPO** reinforcement learning.

> **Status: research pipeline, no published results.** The search, rewards, data handling and evaluation helpers are covered by CPU tests. GPU training has not been rerun since the last refactor. Read [known limitations](#known-limitations) before using it, especially the one about the Q-value reward.

## How it works

```mermaid
flowchart LR
  A[Current model<br/>served by vLLM] --> B[MCTS over<br/>reasoning steps]
  B --> C[Traces with<br/>Q-values]
  C --> D[GRPO training<br/>QLoRA]
  D --> E[Evaluate on GSM8K<br/>and MATH-500]
  E -->|next round| A
```

**Search.** Each tree node is one reasoning step. The model first picks an action, as in rStar:

| Action | Meaning |
|---|---|
| A1 | Write the next single step |
| A2 | Write the full remaining solution with a `\boxed{}` answer (allowed only from depth 3 by default) |
| A3 | Pose and answer a sub-question |

Nodes are selected with UCT. Python code in a step runs in a subprocess, and steps whose code fails are dropped. Rollouts end in +1 (correct) or -1 (wrong), and the values are averaged back up the tree. The best correct paths are saved as traces.

**Training.** TRL's `GRPOTrainer` with QLoRA and a weighted sum of rewards:

| Reward | Weight | Measures |
|---|---|---|
| Accuracy | 1.0 | Final answer matches, checked symbolically with `math-verify` |
| Format | 0.1 | Visible reasoning and a boxed answer |
| Q-value | 0.5 | Average Q of the best trace for that problem (see limitations) |

**Data.** Training uses GSM8K train. Evaluation uses GSM8K test and MATH-500.

## Setup

Training and search need a CUDA GPU. Python 3.10 or newer.

```bash
git clone https://github.com/samkas125/MCTS_LLM && cd MCTS_LLM
pip install -e ".[dev]"
cp .env.example .env     # add your tokens; .env is ignored by git
make setup-data          # download and preprocess GSM8K and MATH-500
```

`setup/setup.sh` does this on a fresh RunPod or EC2 machine. It also installs system packages and edits `~/.bashrc`, so read it first. See [docs/aws.md](docs/aws.md) for AWS.

## Usage

**Full loop.** Starts and stops the vLLM server itself:

```bash
python scripts/run_loop.py --model Qwen/Qwen2.5-Math-1.5B --num-rounds 3 --problems-per-round 100
```

**Individual stages:**

```bash
bash scripts/start_vllm_server.sh Qwen/Qwen2.5-Math-1.5B   # separate terminal; stop it before training

python scripts/inspect_tree.py --index 0                   # print one search tree
python scripts/run_mcts.py --max-problems 100              # write traces to data/mcts_traces/round_0

python scripts/run_grpo.py --mcts-traces data/mcts_traces/round_0
python scripts/run_sft.py  --mcts-traces data/mcts_traces/round_0
python scripts/run_eval.py --model outputs/checkpoints/grpo_round_0/final
python scripts/run_ablations.py --mcts-traces data/mcts_traces/round_0
```

The ablations compare the base model, GRPO without MCTS, SFT on MCTS traces, and GRPO with the Q-value reward.

Settings live in `configs/`. The model and dataset are set with command-line flags. Most scripts default to Qwen2.5-Math-1.5B, but `run_loop.py` defaults to the 7B model. `run_loop.py` takes its search settings from flags and code defaults, not from `mcts_config.yaml`.

## Layout

```text
mcts_llm/
  mcts/         tree, node, UCT selection, expansion, rollouts, trace extraction
  inference/    vLLM client and prompts
  sandbox/      subprocess execution of model-written Python
  rewards/      accuracy, format and Q-value rewards; answer extraction
  data/         dataset download, preprocessing, saving and loading traces
  training/     GRPO and SFT runners, dataset formatting
  evaluation/   GSM8K and MATH-500 evaluation, metrics
  pipeline/     self-improvement loop, ablations
scripts/        command-line entry points
configs/        MCTS, GRPO and SFT settings
tests/          unit and integration tests
setup/          machine setup and spot-instance scripts
docs/           AWS guide and the original design document
```

## Tests

```bash
make test
make lint
```

The tests run without a GPU, using a scripted model for the search. One GPU check is skipped when CUDA is missing. Symbolic-answer tests need `math-verify`.

## Known limitations

1. **The Q-value reward has no effect on GRPO as written.** Every completion for a problem gets the same bonus, and GRPO subtracts the mean reward of the group, so the bonus cancels. A test documents this (`test_qvalue_reward_is_constant_within_a_problem`). A useful version must score each completion's own steps, for example with a process reward model trained on search data.
2. **Traces keep only correct paths.** Training a step-level reward model would need the failed branches too.
3. **Q-values are noisy.** With 8 rollouts per problem, many nodes are visited only a few times.
4. **The search and training prompts differ.** Search uses action-style steps, while GRPO and evaluation use a plain chain-of-thought prompt.
5. **The sandbox is not a security boundary.** It uses a pattern blocklist, an import allowlist and a timeout (plus a memory limit on Linux), and hides environment variables. Run it on a disposable machine.
6. **LoRA is merged into a 4-bit model** before saving. Check the merged model's accuracy against the adapter before trusting a round.
7. **No seed control.** The training configs do not expose a seed, so compare several runs before claiming a difference.

## Related work

[rStar](https://arxiv.org/abs/2408.06195) and [rStar-Math](https://arxiv.org/abs/2501.04519) (MCTS for math reasoning), [Math-Shepherd](https://arxiv.org/abs/2312.08935) (step rewards from rollouts), [DeepSeekMath](https://arxiv.org/abs/2402.03300) (GRPO), [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (process supervision).
