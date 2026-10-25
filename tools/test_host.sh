#!/usr/bin/env bash
# Unit/contract/fake-workflow coverage only, never real GPU acceptance.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHON=${PYTHON:-$PWD/.venv/bin/python}
bash tools/test_runtime_host.sh
bash tools/test_vision_host.sh
bash tools/test_image_sequence_host.sh
bash tools/test_cuda_preprocess_host.sh
bash tools/test_raw_quality_host.sh
"$PYTHON" tests/visdrone_contract_test.py
"$PYTHON" tests/visdrone_metrics_test.py
"$PYTHON" tests/visdrone_quality_workflow_test.py
"$PYTHON" tests/visdrone_official_metrics_test.py
"$PYTHON" tests/visdrone_official_workflow_test.py
"$PYTHON" tests/trt_quality_workflow_test.py
"$PYTHON" tests/trt_quality_full_runner_test.py
"$PYTHON" tests/trt_fp16_runner_test.py
"$PYTHON" tests/precision_benchmark_test.py
"$PYTHON" tests/benchmark_environment_test.py
"$PYTHON" tests/fp16_project_analysis_test.py
"$PYTHON" tests/fp16_engine_profile_test.py
"$PYTHON" tests/pipeline_benchmark_test.py
"$PYTHON" tests/pipeline_runner_test.py
"$PYTHON" tests/python_pipeline_diagnosis_test.py
"$PYTHON" tests/opencv_candidate_test.py
"$PYTHON" tests/jetson_gpu_python_test.py
"$PYTHON" tests/github_reset_test.py
for suite in multi_image_workflow cuda_preprocess_workflow cuda_benchmark_analysis cuda_benchmark_workflow; do
    "$PYTHON" "tests/${suite}_test.py"
done
