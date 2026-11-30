# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for SimpleNet model benchmarks."""

import os
import socket
from unittest import mock

from tests.helper import decorator
from superbench.benchmarks import BenchmarkRegistry, Platform, Framework, BenchmarkType, ReturnCode
from superbench.benchmarks.model_benchmarks.pytorch_simplenet import PytorchSimpleNet


def _free_port():
    """Get a free local TCP port.

    Return:
        int: Port number.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('localhost', 0))
        return sock.getsockname()[1]


def run_pytorch_simplenet(parameters='', check_metrics=None):
    """Run pytorch simplenet benchmark and check its results.

    Args:
        parameters (str): Benchmark parameters.
        check_metrics (list): Metrics which should be reported for every step.

    Return:
        PytorchSimpleNet: The benchmark after running.
    """
    context = BenchmarkRegistry.create_benchmark_context(
        'simplenet', platform=Platform.CUDA, parameters=parameters, framework=Framework.PYTORCH
    )
    assert (BenchmarkRegistry.is_benchmark_context_valid(context))

    benchmark = BenchmarkRegistry.launch_benchmark(context)

    # Check basic information.
    assert (benchmark)
    assert (isinstance(benchmark, PytorchSimpleNet))
    assert (benchmark.name == 'pytorch-simplenet')
    assert (benchmark.type == BenchmarkType.MODEL)

    # Check predefined parameters.
    assert (benchmark._args.model_type == 'simplenet')
    assert (benchmark._args.image_size == 32)
    assert (benchmark._args.num_classes == 10)

    # Check results and metrics.
    assert (benchmark.run_count == 1)
    assert (benchmark.return_code == ReturnCode.SUCCESS)
    for metric in check_metrics or []:
        assert (len(benchmark.raw_data[metric]) == benchmark.run_count)
        assert (len(benchmark.raw_data[metric][0]) == benchmark._args.num_steps)
        assert (len(benchmark.result[metric]) == benchmark.run_count)
    return benchmark


@decorator.cuda_test
@decorator.pytorch_test
def test_pytorch_simplenet_with_gpu():
    """Test pytorch simplenet benchmark with GPU."""
    run_pytorch_simplenet(
        parameters='--batch_size 4 --num_warmup 2 --num_steps 4 --model_action train inference',
        check_metrics=[
            'fp32_train_step_time', 'fp32_train_throughput', 'fp16_train_step_time', 'fp16_train_throughput',
            'fp32_inference_step_time', 'fp32_inference_throughput', 'fp16_inference_step_time',
            'fp16_inference_throughput'
        ]
    )


@decorator.pytorch_test
def test_pytorch_simplenet_no_gpu():
    """Test pytorch simplenet benchmark with CPU."""
    benchmark = run_pytorch_simplenet(
        parameters='--batch_size 4 --num_warmup 2 --num_steps 4 --model_action train inference '
        '--precision float32 --no_gpu',
        check_metrics=[
            'fp32_train_step_time', 'fp32_train_throughput', 'fp32_inference_step_time', 'fp32_inference_throughput'
        ]
    )
    # Check Dataset.
    assert (len(benchmark._dataset) == benchmark._args.sample_count * benchmark._world_size)


@decorator.pytorch_test
def test_pytorch_simplenet_ddp_gloo_no_gpu():
    """Test pytorch simplenet benchmark with CPU-only DDP over gloo."""
    env = {
        'MASTER_ADDR': 'localhost',
        'MASTER_PORT': str(_free_port()),
        'WORLD_SIZE': '1',
        'RANK': '0',
        'LOCAL_RANK': '0',
    }
    with mock.patch.dict(os.environ, env):
        run_pytorch_simplenet(
            parameters='--batch_size 4 --num_warmup 2 --num_steps 4 --model_action train --precision float32 '
            '--no_gpu --distributed_impl ddp --distributed_backend gloo',
            check_metrics=['fp32_train_step_time', 'fp32_train_throughput']
        )


@decorator.pytorch_test
def test_pytorch_simplenet_invalid_image_size():
    """Test pytorch simplenet benchmark with an unsupported image size."""
    context = BenchmarkRegistry.create_benchmark_context(
        'simplenet',
        platform=Platform.CUDA,
        parameters='--image_size 64 --num_steps 2 --precision float32 --no_gpu',
        framework=Framework.PYTORCH
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert (benchmark)
    assert (benchmark.return_code == ReturnCode.MODEL_CREATION_FAILURE)
