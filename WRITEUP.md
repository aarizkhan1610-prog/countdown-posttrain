# Countdown post-training: results

## Goal
<!-- One sentence: what behaviour, measured how. -->

## Setup
- Base model:
- Hardware / provider and total cost:
- Data: train N, val N, test N, OOD N (preset: standard / ood)

## Results

| Model | Test acc | OOD acc | Format % | Avg length | GSM8K | IFEval |
|---|---|---|---|---|---|---|
| Base | | | | | | |
| SFT | | | | | | |
| RL (v1 naive reward) | | | | | | |
| RL (v2 strict reward) | | | | | | |

## Baseline error analysis
<!-- Your hand-tagged failure categories from 50 samples, with counts. -->

## SFT
<!-- Teacher acceptance rate, examples kept, data-size ablation. -->

## RL and reward hacking
<!-- Plot: training reward vs strict_val/accuracy for v1 and v2.
     When did the curves diverge? Which hacks appeared first? -->

### Failure gallery
<!-- 3–5 real completions, one per hack type, with a one-line comment each. -->

## Ablations
<!-- KL, group size, base-vs-SFT start, etc. -->

## What I'd do next
