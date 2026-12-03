# FYP model controller release

`runtime-release.json` pins the worker revision, immutable training image and source/lock digests. Package it with `scripts/package_model_management.py --runtime-release model-manager-fyp/runtime-release.json --sdk-directory <locked-sdk> --output <new-zip>`, then upload the content-addressed ZIP and pin its S3 key and object version in `deploy/prod/lambda.yml`. Release through DKD plan/apply after main merge.

The platform binding continues to own accounts, roles, networks, storage and inference resources. A packaged runtime cannot change the task group, account, region or worker family. Requests already queued retain their original runtime snapshot. The deployment declaration owns Lambda code only; model recipes and daily enablement use the model-management API.

S3 upload must supply the full-object `ChecksumSHA256` and verify it with `HeadObject(ChecksumMode="ENABLED")`. Object metadata or a client-side readback hash alone does not satisfy the DKD Lambda plan. Pin the verified object version.

`source_sha256` must use the `cloud_train` startup digest: all `train/**/*.py` files in the built image, including tests, keyed relative to `recommend_tf/`. The training lineage digest intentionally excludes tests and must not be used as this startup pin.
