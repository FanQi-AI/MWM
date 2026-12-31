# Music World Model

Music World Model generates symbolic music through action-conditioned phrase planning, recursive segment execution, and boundary history correction. `MidiGuidedPlanner` adds multi-track MIDI guidance to local member-plan coordinates. Evaluation covers eight-, 32-, and 64-bar continuations with seven objective metrics.

This distribution contains source code, configuration files, dataset manifests, and tests. Supply pretrained codec weights through `--codec`; model weights and source music are external inputs.

## Installation

```bash
python -m pip install -e '.[dev]'
mwm --help
pytest -q tests evaluation/music_structure/test_protocol.py
```

Commands can also be invoked with `python -m music_world_model.workflows.cli`. Use `--device cuda:0` for GPU execution. Each run writes to a separate output directory and records its configuration and input hashes.

## Data preparation

Provide a local Slakh2100 Redux dataset with `train/` and `test/` directories. Fixed manifests preserve song membership, phrase boundaries, and sample IDs.

| Manifest | Split | Windows | Songs | Context / continuation |
| --- | --- | ---: | ---: | --- |
| `manifests/train.json` | train | 9,847 | 1,160 | Six-phrase history and supervised targets |
| `manifests/test_native8.json` | test | 102 | 102 | 8 / 8 bars |
| `manifests/test_32bar.json` | test | 1,024 | 102 | 48 / 32 bars |
| `manifests/test_64bar.json` | test | 396 | 44 | 48 / 64 bars |

The test phrase index contains 3,662 phrases from 150 songs. The eight-bar context occupies the newest planner entry, with earlier entries zero padded. Longer continuations use six complete observed phrases.

```bash
mwm prepare-train \
  --input-root /path/to/slakh2100_flac_redux --codec /path/to/codec.pt \
  --manifest manifests/train.json --output data/train_cache --device cuda:0

mwm prepare-test-midi \
  --input-root /path/to/slakh2100_flac_redux --codec /path/to/codec.pt \
  --index manifests/test_phrases.json --output data/test_cache --device cuda:0

mwm verify \
  --cache data/test_cache --manifest manifests/test_64bar.json --split test --decoded
```

For existing symbolic phrase and segment payloads, `prepare-test` accepts `--phrase-root`, `--segment-root`, `--index`, `--codec`, and `--output`. It encodes the grids with the supplied codec. Cache files contain `latents [P,4,D]`, `controls [P,4,8]`, `segments [P,4,6,32,128,3]`, and `start_bars [P]`. Float grids use `[0,1]`; uint8 grids are divided by 127. Codec hashes bind cached latents to the corresponding model coordinates.

## Predictor training

```bash
mwm statistics \
  --cache data/train_cache --manifest manifests/train.json \
  --output data/training_statistics.json

mwm train \
  --cache data/train_cache --manifest manifests/train.json \
  --statistics data/training_statistics.json --codec /path/to/codec.pt \
  --config configs/train.json --output runs/predictor --device cuda:0
```

`WorldConfig.action_conditioned=true` enables the planner's action token and its gradient. The observed training action is the difference between consecutive phrases' mean eight-dimensional control vectors. The planner receives history and the action; the executor receives the resulting plan and segment controls. Targets enter the supervised losses.

The configuration specifies 3,500 AdamW updates, 32 distinct windows per update, two microbatches of 16, a constant learning rate of `1e-4`, and gradient clipping at 1.0. Training statistics are computed only from training songs. The output directory contains the predictor checkpoint, optimizer state, configuration, sampling coverage, and hashes of the data manifest and codec. Checkpoint directories use relative codec references and can be moved together.

## MIDI-guided planning

```bash
mwm train-guide \
  --cache data/train_cache --manifest manifests/train.json \
  --parent runs/predictor/model.pt --examples data/guide_training.jsonl \
  --config configs/guide.json --output runs/guided --device cuda:0

mwm infer \
  --checkpoint runs/guided/guided.pt --prefix data/prefix.npz \
  --command data/command.json --bhc --output outputs/guided --device cuda:0
```

The guidance branch freezes the action-conditioned predictor. Four-head attention at width 128 reads observed MIDI history and supplied guide stems. Member, role, and time queries update the `6 × 8 × 192` local coordinates of each member plan. Event visibility follows interval overlap; centered residuals give zero correction for absent guide coverage. Updated plans pass through slow-trajectory construction, BHC, adaptation, and recursive execution.

The guide configuration provides a separate 80-update training schedule. Its objectives are local plan error, generated-state error, note reconstruction, supplied-onset likelihood, and background agreement, weighted `1 / 0.5 / 0.1 / 0.1 / 5`. Each training JSONL row contains a training `sample_id`, `history_tracks`, and `guide_tracks`. Full arrangement targets are read separately from the cache.

`prefix.npz` contains `latents [6,4,10496]` and `controls [6,4,8]`. `command.json` contains `actions [H,8]`, optional `controls [H,4,8]`, `history_tracks`, and `guide_tracks`. Times are sixteenth-note indices relative to generation start; observed history uses negative times. A guide can span multiple phrases and expires at its coverage boundary.

Each track includes a unique `slot` in 0–63, MIDI `program`, `is_drum`, and note records with `pitch`, `onset_step`, `offset_step`, `velocity`, and optional `carry_in` and `open_end`. Guide tracks also include `scope_steps: [start,end]` and a canonical supervision `role`: melody, bass, chords, drums, accompaniment, and other map to 0–5. Multiple stems share guide attention; role queries coordinate the arrangement. `examples/command_schema.json` illustrates a joint chord and percussion input. Generation writes latent/grid arrays and MIDI with segment-aligned tempo events.

## Paired continuation evaluation

```bash
mwm evaluate \
  --checkpoint runs/predictor/model.pt --cache data/test_cache \
  --manifest manifests/test_32bar.json --config configs/evaluation.json \
  --mode long --output results/32bar --device cuda:0

mwm evaluate \
  --checkpoint runs/predictor/model.pt --cache data/test_cache \
  --manifest manifests/test_64bar.json --config configs/evaluation.json \
  --mode long --output results/64bar --device cuda:0

mwm evaluate \
  --checkpoint runs/predictor/model.pt --cache data/test_cache \
  --manifest manifests/test_native8.json --config configs/evaluation.json \
  --mode native --output results/native8 --device cuda:0
```

Long continuations compare predicted planning (PP), boundary history correction (BHC), and target-derived slow conditioning (TT). All paths share a fixed external control schedule and maintain independent generated histories. TT replaces only the slow trajectory with target segment global latents; its fast states remain recursively generated. The native eight-bar comparison uses zero actions and predicted member controls.

Use `--schedule` to supply a JSON mapping from exact sample IDs to `actions [H,8]` and `controls [H,4,8]`. Otherwise, long-rollout commands are derived from the aligned observed descriptors. Each command runs the explicit configuration in `configs/evaluation.json`.

Records include window, path, phrase, seven objective scores, activity F1, and latent/logit RMS distance to TT. Terminal F1 uses the final phrase. Aggregation averages phrases within windows and windows within songs, then weights songs equally. Paired confidence intervals use 10,000 song-bootstrap samples.

## Objective metrics for external predictions

The evaluator returns RBDE, Chroma JSD, SC, Rhythm JSD, GC, RSE, and TSSE. SC and GC are higher-is-better; the other five are lower-is-better. SC combines scale coverage with reference-relative pitch diversity. GC measures chance-corrected adjacent-bar onset agreement. Carry-in notes count once for SC and do not create GC onsets. Scores remain in their original units, with reference eligibility and valid-song counts recorded.

```bash
mwm score \
  --predictions data/predictions.json --manifest manifests/test_native8.json \
  --config configs/evaluation.json --output results/comparison
```

Each predictions entry contains `method`, `setting`, `sample_id`, and `file`. The referenced NPZ contains aligned `prediction` and `reference` arrays: `[4,6,32,128,3]` for eight bars or `[H,4,6,32,128,3]` for longer continuations. Relative paths resolve against the predictions JSON. Every method and setting must cover the complete cohort, and corresponding methods must use identical reference grids.
