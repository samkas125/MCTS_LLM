# Experiment plan: does a step-level reward from MCTS help GRPO?

## Question

Does adding a step-level reward built from MCTS search data to GRPO improve math accuracy over GRPO with a correctness reward alone, at the same training budget?

The current pipeline can't answer this. Its Q-value reward gives every completion of a problem the same bonus, and GRPO subtracts the group mean, so the bonus cancels (see README, known limitation 1). The new reward has to score **each completion's own steps**. The plan does that with a process reward model (PRM) trained on MCTS Q-values.

## Setups

All setups start from the same base model, train on the same problems for the same number of steps, and are evaluated the same way.

| ID | Setup | Purpose | Seeds |
|---|---|---|---|
| A0 | Base model, no training | Starting point | n/a |
| A1 | GRPO, correctness + format reward | Main baseline | 3 |
| A2 | A1 + current constant Q-value bonus | Confirms the cancellation. A 20-step run only; the logged advantages should match A1's | 1 (short) |
| A3 | GRPO with a random reward | Control. Qwen2.5-Math models are known to improve under RL even with spurious rewards ([Shao et al., 2025](https://arxiv.org/abs/2506.10947)), so any gain has to beat this | 1 |
| A4 | A1 + reward from our MCTS-trained PRM | **Main test** | 3 |
| A5 | A1 + reward from [Qwen2.5-Math-PRM-7B](https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B) | Reference: does a strong, existing PRM help at all? If it doesn't, ours is unlikely to | 1 |
| A6 (optional) | A1 + PRM trained on Math-Shepherd-style labels (plain rollouts from each step, no tree) at the same sampling cost as A4 | Does the tree search itself add anything over simple rollouts? | 1 |

The core comparison is **A4 vs A1**. A3 and A5 are what make the result interpretable.

## Fixed settings

- **Policy:** Qwen2.5-Math-1.5B.
- **LoRA in bf16, not QLoRA.** A 1.5B model fits easily on one 80 GB GPU. This avoids the untested merge into a 4-bit model (README, limitation 6).
- **Training problems:** a fixed set of 4,000 problems: 2,000 from GSM8K train and 2,000 from MATH train, levels 3–5. GSM8K alone is close to saturated for this model, so MATH is where differences will show. MATH train doesn't overlap MATH-500 (which comes from the MATH test split), but check by exact problem-text match anyway.
- **PRM data problems:** a separate 2,000 problems from the same pools, not used for GRPO, so the PRM is not graded on problems it was trained on.
- **GRPO:** G = 8 completions per prompt, 16 prompts per step (128 completions), max completion 1,024 tokens, learning rate 1e-6 to 5e-6 (pick in the timing run), β = 0 and Dr. GRPO loss as in the current config, for a fixed number of steps (target 300). The current config sends only 2 prompts per step, which is too few.
- **Seeds:** set and log seeds for data order, sampling and LoRA init. The code doesn't do this yet.

## The step-level reward (A4)

### 1. Collect search data in the same format as GRPO

The search currently uses rStar-style prompts (`ACTION: A1` and so on). GRPO and evaluation use a plain chain-of-thought prompt, so a PRM trained on search steps would be scoring text in a different format. Add a **CoT search mode**:

- Build the prompt with the GRPO system prompt and chat template, then generate each step as a continuation that stops at `\n\n`. One step is one paragraph, which is how the PRM will split GRPO completions too.
- A step that contains `\boxed{}` ends the path.
- Keep UCT selection, rollouts and backpropagation as they are.

### 2. Save whole trees, not only the best correct paths

`extract_top_trajectories` keeps the top 2 correct paths per problem, so the PRM would never see a bad step. Save every node instead: the text up to and including the step, Q-value, visit count, depth, and whether its subtree ever reached a correct answer.

### 3. Turn nodes into PRM labels

- Label = (Q + 1) / 2, so values fall in [0, 1].
- Drop nodes with fewer than 2 visits, since their Q is too noisy.
- Weight each example by visit count, capped so that the root-adjacent nodes don't dominate.
- Report the label distribution. If almost all labels are near 1 (easy problems) or near 0 (hopeless ones), change the problem mix before training.

### 4. Train the PRM

- Qwen2.5-Math-1.5B with LoRA and a scalar head that reads the hidden state at the last token of each step, trained with binary cross-entropy on soft labels.
- Use a small custom loop. TRL's PRM trainer has moved between versions, so check the installed version before relying on it.
- Hold out 10% of the PRM problems for validation.

### 5. Use it as a GRPO reward

- Split each completion at `\n\n` and score all steps in one forward pass.
- Reward = correctness + format + λ · min(step scores). The minimum is the usual choice, since a single bad step usually breaks a solution.
- Try λ ∈ {0.2, 0.5} in a short run and keep one value for the full runs.
- The PRM is loaded in bf16, in eval mode, on the same GPU. A5 uses the 7B PRM in the same way.

## Gates before spending more compute

1. **Timing.** Run 20 GRPO steps for A1 and for A4. If a full run (300 steps) won't fit the budget below, cut steps or problems now, not halfway through.
2. **A1 must beat A0.** If plain GRPO doesn't improve the base model, the training setup is broken, and a step reward won't fix that.
3. **The PRM must be useful before it's used for RL.** On 200 held-out problems (100 GSM8K, 100 MATH), sample 8 solutions each and compare picking one by:
   - the PRM's minimum step score,
   - majority vote,
   - random choice.

   The PRM should beat random clearly and come close to majority vote. Optionally, also report its F1 on [ProcessBench](https://arxiv.org/abs/2412.06559) (GSM8K and MATH subsets) next to Qwen2.5-Math-PRM-7B's. If the PRM fails this gate, skip A4 and run A5 to learn whether a step reward helps at all.

## Evaluation

- GSM8K test (1,319) and MATH-500, with the GRPO prompt.
- Two numbers per model:
  - greedy accuracy;
  - mean accuracy over 4 samples at temperature 0.6, which is less noisy.
- Save per-problem results so models can be compared on the same problems.
- **Uncertainty:**
  - Paired bootstrap over problems for each pair of models.
  - Seed spread for A1 and A4.
  - On MATH-500 at around 50% accuracy, one model's standard error is about 2.2 points. Differences under about 3 points between A1 and A4 won't be distinguishable with 3 seeds, so say so rather than calling them wins.
- **Decide before the runs** that "A4 helps" means: A4's mean over 3 seeds is above A1's on MATH-500, the pooled paired bootstrap interval excludes zero, and A4 also beats A3.

## Reward-hacking checks

PRM rewards can be gamed. Track these for A4 and A5, and compare with A1:

- **Length and number of steps.** With min aggregation, fewer steps means fewer chances of a low score, so watch for collapsing into one long paragraph.
- **PRM score vs accuracy on the eval set.** If the PRM score rises while accuracy stays flat or falls, the policy is optimizing the PRM, not the math.
- **Read 20 completions** from each final model, including some that the PRM scores highly but get the answer wrong.
- **Formatting tricks,** such as many tiny steps or repeated restatements of the problem.

## Code changes needed

1. CoT search mode: step generation as a continuation stopped at `\n\n`, which needs the completions endpoint or an assistant-prefill chat request. The client currently uses chat completions only.
2. Save full trees (`mcts/extract.py`, `data/traces.py`).
3. PRM dataset builder, training script and reward function (`rewards/prm_reward.py`).
4. Random-reward function for A3.
5. Seeds in the configs and runners. Switch GRPO from QLoRA to bf16 LoRA.
6. MATH train download and preprocessing, plus the overlap check against MATH-500.
7. Evaluation: sampled accuracy, per-problem outputs, paired bootstrap.
8. Logging of the reward-hacking metrics above.

Each item needs CPU tests where possible. The search tests already use a scripted model and can be extended to cover the CoT mode.

## Compute estimate

These are rough guesses for one A100 80 GB. Replace them with the timing-run numbers.

| Item | GPU hours |
|---|---|
| MCTS data on 2,000 problems | 3–5 |
| PRM training + gate 3 | 1–2 |
| A1 × 3, A4 × 3 (about 4 h each) | 24 |
| A3, A5 (A5 is slower: 7B PRM) | 9 |
| A2 short check, λ trial, timing runs | 2 |
| Evaluation (about 15 min per model) | 3 |
| **Total** | **about 42–45** |

**Smaller version, about 15 hours:** one seed each of A1 and A4, plus the A2 check and A3. This shows whether a difference is worth chasing, but it can't support a claim, since seed noise could explain any gap.

## Out of scope

- Several rounds of the self-improvement loop. Answer the single-round question first.
- Models larger than 1.5B.
- Running the PRM at evaluation time (best-of-N with the PRM). That is a different question from whether it helps training, apart from its use in gate 3.

## What to write up either way

A negative result is still a result: "a step-level reward from MCTS did not beat correctness-only GRPO at this scale". Report all the setups, including A3, with the same tables and intervals.
