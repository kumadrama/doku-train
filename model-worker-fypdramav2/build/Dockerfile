ARG RUNTIME_IMAGE
FROM ${RUNTIME_IMAGE} AS runtime
COPY requirements.txt /tmp/managed-requirements.txt
RUN python -m pip install --no-cache-dir --require-hashes -r /tmp/managed-requirements.txt
RUN rm -rf /workspace/recommend_tf
COPY recommend_tf /workspace/recommend_tf
WORKDIR /workspace
ENTRYPOINT []
CMD ["python", "-m", "recommend_tf.platforms.model_management.worker"]

FROM runtime AS verification
COPY inference-tests /workspace/recommend_tf/inference/tests
RUN python -m pip install --no-cache-dir pytest==8.4.2
ENV TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
RUN python -m pytest recommend_tf/train/tests/test_struct_export.py recommend_tf/train/tests/test_inference_contract.py recommend_tf/train/tests/test_json_input.py recommend_tf/train/tests/test_model_management.py recommend_tf/train/tests/test_ready_event.py -q -p no:cacheprovider --disable-warnings --tb=short
