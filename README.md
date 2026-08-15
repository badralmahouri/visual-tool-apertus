# Tool-Augmented RL for Visual Perception on Apertus

**Status:** Supervised project (EPFL), supervisor: Prof. Martin Jaggi
(Machine Learning and Optimization Laboratory, EPFL; Steering Committee, Swiss AI
Initiative). Pending integration into the official swiss-ai GitHub organization.

We study whether letting a vision-language model (Apertus-8B) "think with images" —
calling visual tools mid-reasoning and learning when to call them with reinforcement learning —
improves fine-grained visual perception (counting, spatial relations, small or distant detail).

The pipeline has two stages: **cold-start SFT** (distilled from a Qwen3-VL teacher) followed by
**tool-augmented GRPO**, evaluated with the same tool-enabled agent loop on five vision benchmarks.
Our main finding is negative: a controlled ablation attributes the in-domain gains to the cold-start
reasoning format and RL rather than to the tools themselves.

## Layout
- `configs/`     — training/eval and tool configs (SFT, GRPO, tool-ablation variants)
- `data_prep/`   — build the SAT + GQA multiple-choice pool, difficulty filter, cold-start distillation
- `tools/`       — the visual tools (zoom-in, line-drawing, rotate/flip) and the agent loop
- `rewards/`     — the rule-based +/-1 reward
- `inference/`   — generation and rollout helpers
- `evaluation/`  — benchmark scoring and trajectory parsing
- `utils/`       — shared helpers
- `experiments/rotation_robustness/` — the rotation-robustness probe
- `slurm/`       — cluster job scripts

The full report is in `report.pdf` and the presentation slides are in `slides.pdf`.
