# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for cudnn-functions benchmark."""

import math
import numbers
from unittest import mock

from tests.helper import decorator
from superbench.benchmarks import BenchmarkRegistry, BenchmarkType, ReturnCode, Platform


@decorator.cuda_test
def test_cudnn_functions():
    """Test cudnn-function benchmark."""
    # Test for default configuration
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function', platform=Platform.CUDA, parameters='--num_warmup 10 --num_steps 10 --num_in_step 100'
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert benchmark.return_code == ReturnCode.SUCCESS

    timings = {metric: values for metric, values in benchmark.result.items() if metric.endswith('_time')}
    assert len(timings) == 18
    for metric, values in timings.items():
        # Unsupported convolutions still emit a timing metric with value -1.
        assert len(values) == 1 and 0 < values[0] < math.inf, metric
        assert len(benchmark.raw_data[metric][0]) == benchmark._args.num_steps, metric
    raw_blob = str(benchmark.raw_data)
    assert raw_blob.count('[resolved_types]: inputType=0,convType=0') == 9
    assert raw_blob.count('[resolved_types]: inputType=2,convType=0') == 9

    # Test for custom configuration
    custom_config_str = '{"algo":0,"arrayLength":2,"convType":0,"dilationA":[1,1],"filterStrideA":[1,1],' \
        + '"filterDims":[32,128,3,3],"inputDims":[32,128,14,14],"inputStride":[25088,196,14,1],"inputType":0,'\
        + '"mode":1,"name":"cudnnConvolutionBackwardFilter","outputDims":[32,32,14,14],'\
        + '"outputStride":[6272,196,14,1],"padA":[1,1],"tensorOp":false}'

    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters=f"--num_warmup 10 --num_steps 10 --num_in_step 100 --config_json_str '{custom_config_str}'"
    )

    assert (BenchmarkRegistry.is_benchmark_context_valid(context))

    benchmark = BenchmarkRegistry.launch_benchmark(context)

    # Check basic information.
    assert (benchmark)
    assert (benchmark.name == 'cudnn-function')
    assert (benchmark.type == BenchmarkType.MICRO)

    # Check parameters specified in BenchmarkContext.
    assert (benchmark._args.num_warmup == 10)
    assert (benchmark._args.num_steps == 10)
    assert (benchmark._args.num_in_step == 100)

    # Check results and metrics.
    assert (benchmark.run_count == 1)
    assert (benchmark.return_code == ReturnCode.SUCCESS)
    assert ('raw_output_0' in benchmark.raw_data)
    assert (len(benchmark.raw_data['raw_output_0']) == 1)
    assert (isinstance(benchmark.raw_data['raw_output_0'][0], str))

    assert (1 + benchmark.default_metric_count == len(benchmark.result))
    for metric in list(benchmark.result.keys()):
        assert (len(benchmark.result[metric]) == 1)
        assert (isinstance(benchmark.result[metric][0], numbers.Number))
        if metric != 'return_code':
            assert (len(benchmark.raw_data[metric][0]) == benchmark._args.num_steps)

    # Test for custom list configuration
    custom_config_str2 = '{"algo":1,"arrayLength":2,"convType":0,"dilationA":[1,1],"filterStrideA":[1,1],' \
        + '"filterDims":[32,128,3,3],"inputDims":[32,32,14,14],"inputStride":[6272, 196, 14, 1],"inputType":2,'\
        + '"mode":1,"name":"cudnnConvolutionBackwardData","outputDims":[32, 128, 14, 14],'\
        + '"outputStride":[25088, 196, 14, 1],"padA":[1,1],"tensorOp":true}'

    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters='--num_warmup 10 --num_steps 10 --num_in_step 100 --config_json_str ' +
        f"'{custom_config_str}' '{custom_config_str2}'"
    )

    assert (BenchmarkRegistry.is_benchmark_context_valid(context))

    benchmark = BenchmarkRegistry.launch_benchmark(context)

    # Check basic information.
    assert (benchmark)
    assert (benchmark.name == 'cudnn-function')
    assert (benchmark.type == BenchmarkType.MICRO)

    # Check parameters specified in BenchmarkContext.
    assert (benchmark._args.num_warmup == 10)
    assert (benchmark._args.num_steps == 10)
    assert (benchmark._args.num_in_step == 100)

    # Check results and metrics.
    assert (benchmark.run_count == 1)
    assert (benchmark.return_code == ReturnCode.SUCCESS)
    assert ('raw_output_0' in benchmark.raw_data)
    assert (len(benchmark.raw_data['raw_output_0']) == 1)
    assert (isinstance(benchmark.raw_data['raw_output_0'][0], str))
    assert '[resolved_types]: inputType=0,convType=0' in benchmark.raw_data['raw_output_0'][0]
    assert '[resolved_types]: inputType=2,convType=0' in benchmark.raw_data['raw_output_1'][0]

    assert (2 + benchmark.default_metric_count == len(benchmark.result))
    for metric in list(benchmark.result.keys()):
        assert (len(benchmark.result[metric]) == 1)
        assert (isinstance(benchmark.result[metric][0], numbers.Number))
        if metric != 'return_code':
            assert 0 < benchmark.result[metric][0] < math.inf
            assert (len(benchmark.raw_data[metric][0]) == benchmark._args.num_steps)

    # Test for auto_algo parameter
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters='--num_warmup 10 --num_steps 10 --num_in_step 100 --enable_auto_algo'
    )

    assert (BenchmarkRegistry.is_benchmark_context_valid(context))
    benchmark = BenchmarkRegistry.launch_benchmark(context)

    # Check basic information.
    assert (benchmark)
    assert (benchmark._args.enable_auto_algo is True)

    assert (benchmark.return_code == ReturnCode.SUCCESS)

    assert (18 + benchmark.default_metric_count == len(benchmark.result))
    for metric in list(benchmark.result.keys()):
        assert (len(benchmark.result[metric]) == 1)
        assert (isinstance(benchmark.result[metric][0], numbers.Number))
        if metric != 'return_code':
            assert (len(benchmark.raw_data[metric][0]) == benchmark._args.num_steps)


@decorator.cuda_test
def test_cudnn_function_data_types():
    """Test cudnn-function <half, half> execution and invalid config diagnostics."""
    half_half_config = (
        '{"algo":1,"arrayLength":2,"convType":2,"dilationA":[1,1],"filterStrideA":[1,1],'
        '"filterDims":[32,128,3,3],"inputDims":[32,128,14,14],"inputStride":[25088,196,14,1],"inputType":2,'
        '"mode":1,"name":"cudnnConvolutionForward","outputDims":[32,32,14,14],'
        '"outputStride":[6272,196,14,1],"padA":[1,1],"tensorOp":true}'
    )
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters=f"--num_warmup 2 --num_steps 2 --num_in_step 10 --config_json_str '{half_half_config}'"
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert benchmark.return_code == ReturnCode.SUCCESS
    assert '[resolved_types]: inputType=2,convType=2' in benchmark.raw_data['raw_output_0'][0]
    half_timings = [values[0] for metric, values in benchmark.result.items() if metric.endswith('_time')]
    assert len(half_timings) == 1 and 0 < half_timings[0] < math.inf

    invalid_type_config = half_half_config.replace('"inputType":2', '"inputType":0')
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters=f"--num_warmup 1 --num_steps 1 --num_in_step 1 --config_json_str '{invalid_type_config}'"
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert benchmark.return_code == ReturnCode.MICROBENCHMARK_RESULT_PARSING_FAILURE
    assert 'Error: invalid inputType (0) and convType (2)' in benchmark.raw_data['raw_output_0'][0]

    invalid_name_config = half_half_config.replace('cudnnConvolutionForward', 'cudnnConvolutionInvalid')
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters=f"--num_warmup 1 --num_steps 1 --num_in_step 1 --config_json_str '{invalid_name_config}'"
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert benchmark.return_code == ReturnCode.MICROBENCHMARK_RESULT_PARSING_FAILURE
    assert 'Error: invalid input function name: cudnnConvolutionInvalid' in benchmark.raw_data['raw_output_0'][0]


@decorator.cuda_test
def test_cudnn_function_cuda_graph():
    """Test cudnn-function opt-in CUDA Graph execution."""
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters='--num_warmup 2 --num_steps 2 --num_in_step 10 --enable_cuda_graph'
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert benchmark.return_code == ReturnCode.SUCCESS

    timings = {metric: values for metric, values in benchmark.result.items() if metric.endswith('_time')}
    assert len(timings) == 18
    for metric, values in timings.items():
        assert len(values) == 1 and 0 < values[0] < math.inf, metric
        assert len(benchmark.raw_data[metric][0]) == benchmark._args.num_steps, metric
    assert str(benchmark.raw_data).count('[cuda_graph]: 1') == 18

    auto_graph_config = (
        '{"algo":4,"arrayLength":2,"convType":0,"dilationA":[2,2],"filterStrideA":[1,1],'
        '"filterDims":[32,128,3,3],"inputDims":[32,128,14,14],"inputStride":[25088,196,14,1],"inputType":2,'
        '"mode":1,"name":"cudnnConvolutionForward","outputDims":[32,32,14,14],'
        '"outputStride":[6272,196,14,1],"padA":[2,2],"tensorOp":true}'
    )
    context = BenchmarkRegistry.create_benchmark_context(
        'cudnn-function',
        platform=Platform.CUDA,
        parameters='--num_warmup 2 --num_steps 2 --num_in_step 10 --enable_auto_algo --enable_cuda_graph '
        f"--config_json_str '{auto_graph_config}'"
    )
    benchmark = BenchmarkRegistry.launch_benchmark(context)
    assert benchmark.return_code == ReturnCode.SUCCESS
    assert '[cuda_graph]: 1' in benchmark.raw_data['raw_output_0'][0]


def test_cudnn_function_cuda_graph_output_validation():
    """Verify _process_raw_result validates CUDA Graph marker without requiring cudnn_benchmark."""
    (benchmark_cls, _) = BenchmarkRegistry._BenchmarkRegistry__select_benchmark('cudnn-function', Platform.CUDA)
    benchmark = benchmark_cls('cudnn-function', parameters='--enable_cuda_graph')
    with mock.patch('shutil.which', return_value='/tmp/cudnn_benchmark'):
        assert benchmark._preprocess() is True
    assert '--enable_cuda_graph' in benchmark._commands[0]
    raw_out = '[function config]: test\n[resolved_types]: inputType=2,convType=0\n[raw_data]: 0.02,0.03,\n'
    assert benchmark._process_raw_result(0, raw_out) is False
    assert [values for metric, values in benchmark.result.items() if metric.endswith('_time')] == [[-1]]

    benchmark_ok = benchmark_cls('cudnn-function', parameters='--enable_cuda_graph')
    with mock.patch('shutil.which', return_value='/tmp/cudnn_benchmark'):
        assert benchmark_ok._preprocess() is True
    assert benchmark_ok._process_raw_result(0, raw_out + '[cuda_graph]: 1\n') is True
    ok_timings = [values for metric, values in benchmark_ok.result.items() if metric.endswith('_time')]
    assert len(ok_timings) == 1 and math.isclose(ok_timings[0][0], 25.0)
