# LHUC content embedding 28+1 offline experiment (2026-12-18)

This directory archives the exact v3 offline experiment runner and evaluation code for review.
The experiment uses `inner_watch_lhuc_m512_e16_t64_new` from base revision
`e100540d27ce0886af93217e8bda1f84888acbc2`. The original production training and serving code
and daily configuration are outside the scope of this experiment.

## Experimental design

| Arm | Additional input |
| --- | --- |
| A | Existing LHUC features |
| B | Prepared 4 + content-understanding 9 fields, joint 1,024-dimensional embedding |
| C | Prepared 4 + content-understanding 9 + episode-outline 5 fields, joint 1,024-dimensional embedding |

B and C look up the frozen drama vector by `i_drama_id`, apply a trainable Dense(16, ReLU)
projection with 16,400 parameters, and concatenate the projected vector and availability flag
with the original DNN inputs. The projection is trained jointly with the existing LHUC network
(512 and 256 shared hidden units, 64 task hidden units, eight original tasks). See
`add_projection` in `train_experiment.py`. The experiment adapter extends `scalar_features`
and sets `dnn_inputs` at runtime. A future reusable implementation should expose this layer
through the model configuration schema and YAML, and validate the online feature contract.

| Split (UTC) | Dates | Eligible exposures | Vector hits |
| --- | --- | ---: | ---: |
| Train | 2026-11-18 through 2026-12-15 | 10,793,569 | 10,766,565 |
| Validation | 2026-12-16 | 268,837 | 257,673 |
| Independent test | 2026-12-17 | 234,398 | 225,395 |

All arms use the same paired sample selection, seed 42, batch size 2,048 and maximum 15 epochs.
The checkpoint is selected on validation by the existing weighted-sum task loss. The shared
vector dictionaries use the fixed 2026-12-15 snapshot from doku-rec-offline PR #196. Applying
this snapshot to earlier training exposures is a retrospective backfill (`point_in_time=false`).
The test window is later than the validation window and the vector publication. The manifest
check excludes the known missing slices on 2026-12-02 in all arms.

The independent evaluation computes AUC/GAUC for completion, fast swipe and immersive click,
MAE/RMSE for outer, inner and total watch duration, and NDCG@3 and first-ranked watch duration
for the common historical exposed items. The ranking results are offline replay metrics.

## Frozen inputs and jobs

- `train_experiment.py` and `eval_metrics.py` are byte-identical to the uploaded v3 scripts.
- `base.review.json` and `test-config-source.review.json` are pretty-printed copies of the
  two frozen JSON configurations for review, with identical parsed content. Execution requires
  the original `base.json` and `test-config-source.json` bytes to satisfy input checksums.
  The runner sets the test split to December 17 before reading it.
- `input-sha256.json` records the original input checksums. The source manifests, selection,
  delivery manifest and vector Parquet dictionaries are retained in S3.

The complete frozen input bundle is located at
`s3://prod-data-lake-20260901071345278900000001/ml/model-management/environment=prod/data/fypdramav2/work/juanjuan-content-pair-20261218-v3/input/`. To reproduce the input locally, retrieve the original bundle with
an authorized S3 identity to an isolated run directory and verify its checksums before execution.
The review JSON files are for inspection; the frozen bundle is the training input.

SageMaker job names: `doku-daily-jj-cu-pair-281-20261218-a-v3`,
`doku-daily-jj-cu-pair-281-20261218-b-v3`, and `doku-daily-jj-cu-pair-281-20261218-c-v3`.
Each uses one `ml.m5.4xlarge` and the frozen FYP model-worker image digest
`sha256:8cb9930719eda6c5cd5abc518b65bc2c039eaddfbf5e1d83cad43d48f57ad4b6`.
Results are written to the run-specific `runs/{A,B,C}/` directories under the parent prefix.
The original jobs used the daily-training role. This conflicts with the current repository
role separation rule for offline experiments; future submissions need the designated offline
experiment role and separately authorized input/output access. No submission utility is included.

## Verification and review items

- Local SHA-256 verification matched both archived scripts against the frozen input manifest;
  parsed configuration equality passed for both review JSONs.
- A synthetic TensorFlow graph check confirmed the A arm leaves the original feature function
  intact and B/C create the expected 1,024×16 kernel, 16-element bias and 17-element feature
  group. Unmatched nonzero drama IDs yield zero projected features and zero availability.
- **Review issue:** in TF v1 graph mode `raw != 0` can evaluate as a Python boolean, causing
  the reserved zero ID to be marked available when the dictionary contains its zero row.
  The actual v3 behavior was reproduced with synthetic IDs. Using `tf.not_equal(raw, 0)`
  instead passed the same graph check for all arms. The archived source retains the original
  behavior for traceability; check zero-ID exposure counts before interpreting the v3 results,
  and fix this expression before using the adapter for a new run. The existing training jobs
  have not been modified by this archive.
- Metric smoke checks passed for tied-score AUC, perfect AUC, single-class AUC, and simple
  NDCG@3/first-ranked duration. The full 28+1 training results are pending separately.
