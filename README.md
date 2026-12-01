# Build order in hierarchical code generation

Code and run record for **Where Did the Tokens Go? Build Order in Hierarchical Code Generation, and a Blind Spot in
Token-Budget Evaluation** (Animesh Ratna, BITS Pilani, 2026). Paper: [`paper/main.pdf`](paper/main.pdf); arXiv link
to follow.

On the benchmark, model and metric of DecompRL (Meta FAIR, arXiv 2607.02390), with no training, the paper compares
three ways for Qwen2.5-7B-Instruct to spend a token budget on 279 LiveCodeBench problems: sampling whole programs,
DecompRL's inference (split the problem into functions, write each one independently from stubs), and an ordered
variant (build the simplest functions first and show each later function the finished code of the ones it calls).
The code uses shorter names than the paper:

| paper | code (`arms.py`) |
|---|---|
| Plain | `plain` |
| Independent (DecompRL's inference) | `decomp` |
| Ordered (ours) | `idea` |

## What's here

- `prompts.py`, `decomp.py`, `arms.py`: the three methods (DecompRL's prompts are verbatim from its Appendix I).
- `llm.py`: the vLLM wrapper. `lcb_data.py`, `lcb_exec.py`: the problems and the sandboxed grader.
- `run_stage_a.py`, `report.py`, `rescore.py`: the main run and its analysis.
- `kaggle_prep_job.py`, `kaggle_stage_a_job.py`: the Kaggle notebook jobs (2x T4).
- `tests_qwen.py`: tests, with hand-written programs only.
- `results/stage_a/`: the main run. `state.json` holds every attempt's token counts, generation time and test
  results (not the program text); `report.md` is the pre-registered report written at the end of the run.
- `paper/`: LaTeX source, figures and PDF.

`python3 rescore.py results/stage_a/state.json` recomputes the paper's re-scoring and GPU-time tables.

The rest of this README is the lab log, written as the work went: each dated decision was fixed before the runs it governs.

## Lab log: Qwen2.5-7B, ordered decomposition against DecompRL

The base is Qwen/Qwen2.5-7B-Instruct, the model DecompRL reports on.

## Why "equal compute"

One DecompRL RL run took 80 H100s for 2-3 days (Appendix H), about 4,000-6,000 H100-hours, and the method needs
two (decomposer, then implementer). Kaggle gives about 30 T4-hours a week, roughly 3 H100-hours. Comparing an
untrained method with their trained numbers would only measure who had more compute. So all three methods run on
the same base, the same problems, the same metric and the same budget, with no training ("Stage A" below): plain
sampling vs DecompRL's hierarchical inference vs the idea, at matched generated tokens. Their Table 4 has the
untrained point for two of these (standard 14.0%, hierarchical no-RL 11.0% at about 4k tokens), and Table 1 has the
untrained instruct curve, so our harness can be checked against theirs.

## Protocol (DecompRL's, where they state it)

| | DecompRL paper | here |
|---|---|---|
| problems | LiveCodeBench 2024-08-01..2025-02-01, 279 | the same window from `livecodebench/code_generation_lite` |
| sampling | temperature 1.0, top-p 1.0 | the same |
| metric | pass@tokens, generated tokens | the same; prompt tokens reported too |
| decomposition | ≤ 6 functions, 8 implementations each | the same; > 6 fails the attempt (both arms) |
| evaluations | up to 4,096 combinations per decomposition | **128** (4 CPUs here vs their CPU cluster), same cap both arms |
| time limit | 2T+1 s for T tests | 2T+1 **CPU** s (vLLM shares the 4 vCPUs) + wall caps 4 s/public test, 12 s/private test |
| grading | sandbox like Li et al. 2022 | lcb_runner's comparison rules, forked sandboxed child per program |
| prompts | Appendix I | verbatim; `{context}` gets the LeetCode starter code or a stdin note (not stated in the paper) |
| precision | not stated (H100, likely bf16) | fp16 (T4 has no bf16), vLLM 0.8.5.post1 V0, tensor parallel 2 |
| max tokens | not stated | 2,048 plain and decomposition, 1,024 per implementation |

## The three arms (`arms.py`)

- **plain:** LCB's own prompt, sampled up to what a 10k-token budget buys (the paper's 1k-10k points and the
  4k comparison; going to 50k would cost about 4 more GPU-hours).
- **decomp:** DecompRL's prompts. Every function is implemented independently from the stubs, 8 each. Programs are
  random combinations.
- **idea:** the same prompts plus the idea's parts. Each docstring gets a `Uses:` line and functions come basics
  first. Functions are built level by level. Each of a function's 8 samples sees one random already-built
  implementation of each function it uses. It may reply `MISSING: def …`; that helper is built first and then the
  function is asked again. A checker also builds helpers for calls to functions nobody defined. Programs: first the
  8 coherent ones (the top function with exactly what it was shown), then random combinations, the same 128 cap.

## Budget rule and schedule

pass@tokens follows Appendix K: a budget B buys k = max(1, floor(B / c)) attempts, c being the arm's mean generated
tokens per attempt, and a problem scores the unbiased pass@k of its graded attempts. The paper doesn't state the
rounding; floor with at least one attempt fits Table 1, whose DecompRL row (4,000 tokens per attempt) is flat at
0.18 from 1k to 5k. The stricter exact-token rule (an attempt counts once all its tokens fit) is reported beside it
as a check.

Rounds raise the budget per problem: 5k, 10k, 20k, 30k, 40k, 50k. In each round every 48-problem chunk is topped up,
arm by arm, to the k that budget buys at the tokens per attempt measured so far, plain only up to 10k. After the
last round, coverage passes top up any problem left short when that mean moved. At the pilot's costs (plain 207,
decomp 14.0k, idea 5.8k) each problem gets 48 plain, 3 decomp and 8 idea attempts, about 98k generated tokens, so
27M for the 279 problems: 10 GPU-hours at 750 tok/s, 15 at the pilot's 512. A session that runs out stops before a
chunk-round whose predicted time doesn't fit, so every problem stays at the same budget, give or take one chunk.

## Decisions fixed before the full run

Set on 2026-11-11, after the 12-problem pilot and before any full-run sample. Two changes from the first version,
both made to follow the paper's protocol and give each arm the same tokens, not because of which arm led: the budget
rule is Appendix K's (the exact-token rule had read DecompRL as 0 below 14k), and plain stops at 10k. The pilot's
samples are not pooled with the full run.

1. **Harness check:** plain within 0.05 of Table 1's instruct row at 5k and 10k tokens (0.16, 0.21). If it fails,
   the absolute numbers aren't comparable with the paper's; the paired comparisons below still stand.
2. **Primary:** idea − decomp at the largest budget both decomposition arms cover (≥ 95% of problems have the k
   attempts it buys, graded), paired bootstrap over problems, 95% CI. The idea's inference beats DecompRL's
   inference only if the CI is above 0. The schedule aims at 50k.
3. **Secondary:** idea − plain and decomp − plain at the largest budget all three cover (at most 10k); decomp −
   plain at 4k against Table 4's −3 points. The same idea − decomp under the exact-token rule, as a check.
4. A run cut by time is reported at the budget it covers. Nothing is re-run to change a result.

**Change on 2026-11-18, after session 1's report and before session 2's:** session 1 generated at 456 tok/s, not
the 512-750 planned for. It covered 30k for decomp and idea, and the 13.5 h cap would have stopped the run short of
40k. We added a session 3 and raised `PLAN_HOURS` from 13.5 to 21, so the run reaches the 40k and 50k rounds
the schedule aims at. Nothing else changed. Rule 2 still picks the budget: if 40k or 50k gets covered, the primary
is reported there, whatever it shows, and the 30k number from session 1 is not the result.

## Stage A result (2026-11-18)

Three sessions: 9.67 + 2.61 + 3.78 h, every round done, all 279 problems paired, grader left nothing pending.
24.7M generated and 101.4M prompt tokens. Tokens per attempt: plain 260, decomp 17,032, idea 5,573 generated
(prompt: 33, 5,980, 43,779). Decomp and idea cover 50k; all three arms cover 10k. Report:
`results/stage_a/report.md`.

| tokens | plain | decomp | idea | k plain/decomp/idea |
|---|---|---|---|---|
| 1k-10k | 0.183-0.312 | 0.113 | 0.095 | 3-38 / 1 / 1 |
| 20k | | 0.113 | 0.173 | - / 1 / 3 |
| 30k | | 0.113 | 0.208 | - / 1 / 5 |
| 40k | | 0.165 | 0.229 | - / 2 / 7 |
| 50k | | 0.165 | 0.237 | - / 2 / 8 |

1. **Harness check fails.** Plain is 0.183 / 0.283 / 0.312 at 1k / 5k / 10k against Table 1's 0.06 / 0.16 / 0.21.
   The absolute numbers aren't comparable with the paper's. The gap is in plain: one decomp attempt scores 0.113
   against Table 4's 11.0% for untrained hierarchical inference.
2. **Primary passes.** idea − decomp at 50k = **+0.072 [+0.032, +0.111]** (8 idea attempts against 2 decomp).
3. **Secondary.** At 10k, idea − plain = −0.217 [−0.261, −0.173] and decomp − plain = −0.199 [−0.247, −0.152].
   decomp − plain at 4k is −0.159 [−0.202, −0.119], not Table 4's −3 points, because plain is higher here.
   Exact-token check: idea − decomp at 10k = +0.115 [+0.085, +0.147].

Read with it, none of it changing the rules above:

- One attempt each, the idea is no better than decomp: −0.018 [−0.041, +0.004] at ≤10k. The win at 50k comes from
  attempts costing a third of the generated tokens, so the idea gets 8 where decomp gets 2. Both write about 29
  implementations per attempt; the idea's are about 190 tokens against decomp's 580, because each one sees the
  bodies it uses instead of re-writing them. That moves the cost into the prompt: 43.8k prompt tokens per idea
  attempt against 6.0k. Counting prompt and generated tokens together (49.4k against 23.0k), a 50k budget buys 1
  idea attempt (0.095) and 2 decomp (0.165), and the order flips. The paper's metric, used here, counts only
  generated tokens.
- Plain at 10k (0.312) beats both decomposition arms at 50k. Untrained, decomposing is a worse use of tokens than
  sampling whole programs.
- 197 of the idea's 212 passing attempts passed with one of their 8 coherent programs, the first program built in
  the median; random combinations added little.
- At 50k by difficulty, idea against decomp: easy 0.731 vs 0.537 (67), medium 0.157 vs 0.112 (89), hard 0.024 vs 0
  (123).
- Failed decompositions: idea 287 of 2,232 attempts (149 over 6 functions, 138 with none), decomp 45 of 558.
  The idea wrote `Uses:` lines in 97% of its decompositions, with 2.4 levels on average.

## After Stage A: harness and compute checks (2026-11-18, exploratory)

`python3 -I rescore.py <state.json>` re-scores the saved attempts. None of this was fixed before the run, and none of
it changes the result above. Its "ours" row and its k=2 / k=3 cells reproduce `report.md`.

**Why the harness check fails.** The paper never says how its instruct row was computed, and no code is out. Plain
re-scored under other rules:

| plain | 1k | 5k | 10k | 50k |
|---|---|---|---|---|
| ours, 260 generated tokens per attempt | 0.183 | 0.283 | 0.312 | 0.312* |
| Table 3's 387 tokens per attempt | 0.160 | 0.260 | 0.295 | 0.312* |
| prompt counted in every attempt (1,496 per attempt) | 0.122 | 0.183 | 0.223 | 0.306 |
| LeetCode problems all failed | 0.117 | 0.176 | 0.194 | 0.194* |
| paper instruct | 0.06 | 0.16 | 0.21 | 0.30 |
| paper GRPO | 0.18 | 0.29 | 0.32 | 0.38 |

- The paper's stated rule (generated tokens, 387 per attempt) doesn't reproduce its row: our attempts pass more often.
  LeetCode (104) and AtCoder (175) problems score alike, so platform doesn't explain it.
- Counting the prompt in every attempt fits within 0.05 at 5k, 10k and 50k but not at 1k, and the paper says it
  counts generated tokens. Only the authors can settle it.
- Our untrained plain sits on their GRPO row at 1k-10k. Without their prompt and accounting, Table 1's absolute
  numbers can't be targeted; Table 4's untrained decomposition (11.0% for one attempt, ours 11.3%) is the one
  number that lines up.
- Table 4's standard 14.0% is the score at a 4k-token budget, not one attempt.

**GPU time instead of generated tokens.** Generation wall time per arm, prefill included (`timing` in `state.json`):
plain 0.4 s, decomp 26.8 s, idea 16.4 s per attempt. The idea generates at 340 tok/s against decomp's 636, because
it reads 7x the prompt and builds level by level in smaller batches. By GPU time an idea attempt is 1.6x cheaper,
not 3x.

| GPU-s per problem | plain | decomp | idea |
|---|---|---|---|
| 10 | 0.297 (k=26) | 0.113 (1) | 0.095 (1) |
| 40 | | 0.113 (1) | 0.143 (2) |
| 60 | | 0.165 (2) | 0.173 (3) |
| 80 | | 0.165 (2) | 0.193 (4) |

At 80 GPU-s, the most both decomposition arms cover: idea − decomp = +0.028 [−0.006, +0.062], a CI that spans 0.
Plain at 10 GPU-s beats both at 80. The idea's Stage A win holds on generated tokens, the paper's metric, but not
clearly on compute. Its batching is this code's; a better scheduler could close part of the speed gap.

## Running

- `python tests_qwen.py`: everything, with hand-written programs only (the grader refuses model output outside Kaggle).
- Kaggle: `kaggle_prep_job.py` (CPU, internet on) builds `lcb/` and runs the tests. Then
  `kaggle_stage_a_job.py` (2×T4, internet on) installs vLLM, downloads the model and runs `run_stage_a.py`.
  The hours and chunk size are set by `GEN_HOURS` / `TOTAL_HOURS` / `CHUNK` in the job; a run still going
  0.1 h past `TOTAL_HOURS` is killed and the report is rebuilt from `state.json`.
- Full run (2026-11-17 to 2026-11-18), three sessions: session 1 is notebook
  `qwen7b-stage-a` (10 h of generation, hard stop at 10.7 h; Kaggle's GPU limit is 12 h). Session 2 is notebook
  `qwen7b-stage-a-s2`, the same job with session 1's output as an input. The job sees that input's `state.json`,
  copies it in and passes `--resume`: finished chunk-rounds need nothing, ungraded attempts are sampled again, and
  the session number seeds vLLM so session 2 doesn't repeat session 1's samples. All sessions together stop at
  `PLAN_HOURS`: 13.5 for sessions 1 and 2, then 21 when session 3 (`qwen7b-stage-a-s3`, input: session 2's output
  only, so it sees one `state.json`) was added. A session whose input already finished every round exits before
  installing anything.
  `stage_a/job_status.json` says how each session ended.
- Pilot (2026-11-10): 12 problems with `CHUNK` 12, to check vLLM on T4, throughput and the harness; its numbers
  are not the result and its samples are not pooled with the full run. One chunk-round took 14.1 min at 512
  generated tokens/s on average (600-800 in large batches), and grading kept up.

  Pilot findings, 12 problems, not the result:
  * Tokens per attempt: plain 207 (paper 387), decomp 14.0k (paper's RL-trained DecompRL 4.0k), idea 5.8k
    generated plus 47.6k prompt (dependency bodies in context). 2 of 12 decomp attempts had no decomposition.
  * Solved: plain 4 problems, decomp 1 (abc373_a), idea 0. No assembly bug found: the idea's abc373_a decomposition
    specified the wrong count (any string of length i, not the i-th), and its abc382_b `parse_input` dropped D, so
    every combination inherited the error. One decomposition per attempt makes these all-or-nothing.
  * The report's budget rule differs from the paper's. Appendix K converts a budget into attempts with each method's
    mean tokens per attempt, and Table 1's flat DecompRL 0.18 at 1k and 5k fits at least one whole attempt; this
    report counts an attempt only once its tokens fit, so decomp reads 0 below 14k. Rescored the paper's way: plain
    0.149 / 0.256 / 0.247 at 1k / 5k / 10k (paper 0.06 / 0.16 / 0.21), decomp 0.083, idea 0.
  * One attempt per arm per round gives the idea about 40% of decomp's tokens, so the idea's covered budget grows
    slowest and caps the primary comparison.
- Outputs: `state.json` (every attempt), `raw_*.jsonl.gz` (all replies, first two programs), `report.md/json`.
