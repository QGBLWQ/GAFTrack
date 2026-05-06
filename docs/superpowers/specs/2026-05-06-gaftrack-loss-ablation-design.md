# GAFTrack Loss Ablation Design

Date: 2026-05-06

## Summary

This spec defines a focused loss-function ablation for the GAFTrack training pipeline in `MPLT`. The purpose is to isolate the contribution of the three gate-related auxiliary losses already present in the current implementation:

- gate contrastive loss
- gate entropy loss
- gate balance loss

The ablation must stay paper-ready and fair. It will reuse the existing `ablation_1_full_gafm` experiment as the control, and add four new configs that differ only in the three auxiliary loss weights. No architecture, dataset, optimizer, schedule, pretrain checkpoint, or test-time setting will change.

## Context

The current code already computes the total training objective as:

- localization loss terms
- `+ GATE_CONTRAST_WEIGHT * loss_gate_contrast`
- `+ GATE_ENTROPY_WEIGHT * loss_gate_entropy`
- `+ GATE_BALANCE_WEIGHT * loss_gate_balance`

The relevant implementation is in `lib/train/actors/gaftrack.py`, and the current full model reference config is `experiments/gaftrack/ablation_1_full_gafm.yaml`.

One important detail from config inspection: `ablation_1_full_gafm.yaml` does not currently spell out the three auxiliary-loss weights. The effective full-model values are inherited from `lib/config/gaftrack/config.py`:

- `TRAIN.GATE_CONTRAST_WEIGHT = 0.5`
- `TRAIN.GATE_ENTROPY_WEIGHT = 0.05`
- `TRAIN.GATE_BALANCE_WEIGHT = 0.5`

The user identified a paper gap: the current thesis draft discusses the gate mechanism and its auxiliary objectives, but there is no dedicated ablation showing whether each auxiliary loss is actually helping. The design below fills that gap with the smallest experiment matrix that still supports defensible writing in the paper.

## User-Approved Requirements

The following decisions were confirmed during brainstorming:

- The ablation should be minimal and paper-oriented rather than exhaustive.
- The baseline control is the existing `ablation_1_full_gafm` setup.
- New experiments should use a leave-one-out structure around the current full objective.
- All non-loss settings must remain identical to the control for fairness.
- The new configs should be launched on the remote training server after the written spec is approved.

## Approaches Considered

### Recommended: leave-one-out auxiliary-loss ablation

Keep the current full model as the control, then run:

- main task only
- full model without entropy loss
- full model without balance loss
- full model without contrastive loss

Why this is recommended:

- It directly answers the paper question with only four extra runs.
- The results are easy to interpret in a table.
- The comparison is fair because only one loss weight changes per row.
- It fits the current project stage and compute budget better than a large grid search.

### Alternative: cumulative-addition ablation

Start from the main loss only and add the three auxiliary losses one by one in stages.

Advantages:

- Shows how performance builds up step by step.

Why it is not preferred:

- The ordering of addition becomes a confounder.
- It answers a slightly different question from "what does each existing auxiliary loss contribute in the final design?"

### Alternative: full factorial loss grid

Run every on/off combination of the three auxiliary losses.

Advantages:

- Can expose interaction effects.

Why it is not preferred:

- Requires eight total experiments instead of five.
- Produces more variance and explanation burden than needed for the thesis.
- Not necessary unless the initial leave-one-out results look contradictory.

## Final Experiment Design

The experiment matrix is:

| Config | Contrast | Entropy | Balance | Purpose |
| --- | --- | --- | --- | --- |
| `ablation_1_full_gafm` | `0.5` | `0.05` | `0.5` | full reference |
| `ablation_6_main_only` | `0.0` | `0.0` | `0.0` | remove all auxiliary gate losses |
| `ablation_7_no_entropy` | `0.5` | `0.0` | `0.5` | isolate entropy contribution |
| `ablation_8_no_balance` | `0.5` | `0.05` | `0.0` | isolate balance contribution |
| `ablation_9_no_contrast` | `0.0` | `0.05` | `0.5` | isolate contrastive contribution |

The numbering starts at `6` to stay consistent with the existing repo naming pattern, where `ablation_1` through `ablation_5` already exist.

## Fairness and Control Variables

To keep the ablation publishable and interpretable, each new config must preserve every setting from `ablation_1_full_gafm.yaml` except the three auxiliary-loss weights.

The fixed settings include:

- `LasHeR_train` for training
- `LasHeR_test` for validation and test epoch selection
- `BATCH_SIZE: 24`
- `EPOCH: 15`
- `AMP: True`
- `MODEL.PRETRAIN_FILE: OSTrack_ep0300.pth.tar`
- the same backbone, head, GAFM, optimizer, LR, scheduler, and data augmentation settings

This ensures that any measured difference is attributable to the removal of a specific auxiliary loss rather than to unrelated training changes.

## File-Level Design

The work after approval will modify or create the following project artifacts:

- `experiments/gaftrack/ablation_6_main_only.yaml`
- `experiments/gaftrack/ablation_7_no_entropy.yaml`
- `experiments/gaftrack/ablation_8_no_balance.yaml`
- `experiments/gaftrack/ablation_9_no_contrast.yaml`

Each file will be copied from `experiments/gaftrack/ablation_1_full_gafm.yaml` and then edited only at the relevant loss-weight keys:

- `TRAIN.GATE_CONTRAST_WEIGHT`
- `TRAIN.GATE_ENTROPY_WEIGHT`
- `TRAIN.GATE_BALANCE_WEIGHT`

Because the current control YAML relies on config defaults for these fields, the new ablation YAMLs should write the three weight keys explicitly under `TRAIN`. This avoids hidden dependence on defaults and makes each ablation row self-describing.

No code changes are currently required because the actor already reads these weights from config and applies them in the total loss computation.

## Execution Plan

After this spec is approved, the implementation phase will:

1. create the four YAML files
2. verify each file differs from the control only in the intended weight fields
3. launch one training job per config on the remote server under the `MPLT` project path
4. record the launch commands and output directories for later paper writing

The expected command pattern is the existing project convention:

```bash
python tracking/train.py --script gaftrack --config <config_name> --save_dir output --mode multiple --nproc_per_node 4
```

If the remote environment uses a wrapper such as `nohup`, a conda environment activation step, or output redirection, that will be preserved from the server's current working practice rather than invented here.

## Result Collection Expectations

The paper-facing output for this ablation should be a compact table that includes at least:

- config name
- whether each auxiliary loss is enabled
- primary tracking metrics used elsewhere in the thesis

Interpretation guidance:

- If `main_only` drops noticeably relative to `full_gafm`, the combined auxiliary design is justified.
- If removing one specific auxiliary loss causes a clear drop, that loss can be discussed as a meaningful contributor.
- If one loss has little or no effect, the thesis can state that its impact is limited under the current setup.

## Risks and Fallbacks

The main risks are operational rather than architectural:

- remote server scheduling or environment issues may delay launches
- long training time may require the jobs to be detached and monitored asynchronously
- if one run fails for infrastructure reasons, it must be relaunched with the same config rather than silently omitted

If the leave-one-out results are noisy or inconclusive, the next step would be a second-round experiment such as repeated seeds or a fuller factorial matrix. That is explicitly out of scope for this first ablation pass.

## Out of Scope

This spec does not include:

- changing the loss formulas themselves
- tuning new weight magnitudes beyond on/off ablation
- adding new evaluation metrics
- modifying the model architecture
- running multi-seed statistical experiments in this round

## Success Criteria

This design is successful when:

- the repo contains four new loss-ablation YAMLs with the intended weight toggles
- each YAML preserves all non-loss settings from `ablation_1_full_gafm`
- the remote server launches all four jobs successfully
- the resulting runs can be summarized in a thesis-ready ablation table with unambiguous interpretation
