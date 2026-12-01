# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Module of the FLOPs performance benchmarks."""

import fnmatch
import os
import re

from superbench.common.utils import logger
from superbench.common.utils import device_manager as dm
from superbench.benchmarks import BenchmarkRegistry, Platform, ReturnCode
from superbench.benchmarks.micro_benchmarks import GemmFlopsBenchmark


class CudaGemmFlopsBenchmark(GemmFlopsBenchmark):
    """The GEMM FLOPs performance benchmark class."""
    def __init__(self, name, parameters=''):
        """Constructor.

        Args:
            name (str): benchmark name.
            parameters (str): benchmark parameters.
        """
        super().__init__(name, parameters)

        self._bin_name = 'cutlass_profiler'

        # TODO - To support more architectures
        # Currently only support compute capability = 7.0, 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 10.7
        self.__kernel_map = {
            7.0: {
                'fp64': 'cutlass_simt_dgemm_128x128_8x2_*',
                'fp32': 'cutlass_simt_sgemm_128x128_8x2_*',
                'fp16': 'cutlass_simt_hgemm_256x128_8x2_*',
                'fp16_tc': 'cutlass_tensorop_h884gemm_256x128_32x2_*',
            },
            8.0: {
                'fp64': 'cutlass_simt_dgemm_128x128_8x2_*',
                'fp32': 'cutlass_simt_sgemm_128x128_8x2_*',
                'fp16': 'cutlass_simt_hgemm_256x128_8x2_*',
                'fp64_tc': 'cutlass_tensorop_d884gemm_128x128_16x3_*',
                'tf32_tc': 'cutlass_tensorop_tf32_s1688gemm_tf32_256x128_16x3_*',
                'bf16_tc': 'cutlass_tensorop_bf16_s16816gemm_bf16_256x128_32x3_*',
                'fp16_tc': 'cutlass_tensorop_h16816gemm_256x128_32x3_*',
                'int8_tc': 'cutlass_tensorop_s8_i16832gemm_s8_256x128_64x3_*',
                'int4_tc': 'cutlass_tensorop_s4_i16864gemm_s4_256x128_128x3_*',
            }
        }
        # Skip FP64 for RTX Turing/Ampere and Tesla T4/GA10x due to very limited FP64 TFLOP rate
        self.__kernel_map[7.5] = {k: self.__kernel_map[7.0][k] for k in self.__kernel_map[7.0] if 'fp64' not in k}
        self.__kernel_map[8.6] = {k: self.__kernel_map[8.0][k] for k in self.__kernel_map[8.0] if 'fp64' not in k}
        # Skip FP64 for Ada Lovelace L4/L40 due to no native CUDA/Tensor Cores
        self.__kernel_map[8.9] = {k: self.__kernel_map[8.0][k] for k in self.__kernel_map[8.0] if 'fp64' not in k}
        # Skip INT4 for Hopper due to no native CUDA/Tensor Cores
        self.__kernel_map[9.0] = {k: self.__kernel_map[8.0][k] for k in self.__kernel_map[8.0] if 'int4_tc' not in k}
        # FP8 (e4m3) on Hopper SM90a: CUTLASS 3x WGMMA kernels; v3.x names put the MMA shape before "gemm".
        self.__kernel_map[9.0]['fp8_tc'] = 'cutlass3x_sm90_tensorop_*gemm_e4m3_e4m3_f32_f32_f32_*'
        # Blackwell (SM100/SM103): CUTLASS v4.3.5 (v4.8.0 with CUDA 13.4+) UMMA TensorOp kernels.
        # Runtime --kernels patterns select stream_k + 2sm kernels for peak FLOPS.
        # TF32/FP16/BF16: 256x256 tiles only (best for 32/64-byte K-tiles).
        # INT8/FP8: include 128x256 + 256x256 because their larger K-tile (128)
        #   changes optimal tile shape; 256x256 non-epi_tma may fail at runtime.
        # FP4: all ~49 kernels (small enough).
        # Trailing * after stream_k_2sm matches both _2sm and _2sm_epi_tma.
        self.__kernel_map[10.0] = {
            'tf32_tc': 'cutlass3x_sm100_tensorop_tf32gemm*256x256x*stream_k_2sm*',
            'bf16_tc': 'cutlass3x_sm100_tensorop_gemm_bf16_bf16_f32_bf16_bf16*256x256x*stream_k_2sm*',
            'fp16_tc': 'cutlass3x_sm100_tensorop_gemm_f16_f16_f32_f16_f16*256x256x*stream_k_2sm*',
            'int8_tc': 'cutlass3x_sm100_tensorop_gemm_s8_s8_s32_s8_s8*256x*stream_k_2sm*',
            'fp8_tc': 'cutlass3x_sm100_tensorop_gemm_e4m3_e4m3_f32_f32_f32*256x*stream_k_2sm*',
        }
        # SM103a (GB300 "Blackwell Ultra"):
        #   - Lacks INT8 UMMA (tcgen05.mma.kind::i8); CuTe's config.hpp only
        #     defines CUTE_ARCH_TCGEN05_S8_MMA_ENABLED for SM100a/SM101a.
        #   - Adds NVFP4 (block-scaled FP4) via the BlockScaledGemm operation.
        #     The FP4 Ultra path uses sm103-specific bstensorop kernels with
        #     ue4m3 scale factor and vs16 block size (NVFP4 spec).
        # nvfp4_tc kernels are profiled with --operation=block_scaled_gemm
        # (auto-detected from the kernel name prefix in _preprocess).
        self.__kernel_map[10.3] = {k: v for k, v in self.__kernel_map[10.0].items() if k != 'int8_tc'}
        self.__kernel_map[10.3]['nvfp4_tc'] = \
            'cutlass3x_sm103_bstensorop_gemm_ue4m3xe2m1_ue4m3xe2m1_f32_void_f32*256x*ultra_2sm*'
        # Rubin SM107a: CUTLASS v4.8.0 kernels from the separate cutlass_sm107 install (third_party/cutlass.mk).
        #   - TF32/FP16/BF16: SM100 generators retargeted to Sm107, selected like SM100.
        #   - FP8, NVFP4 (UE4M3 or UE5M3 scales, 16-element blocks) and MXFP8/MXFP4 (UE8M0 scales, 32-element
        #     blocks): native SM107 kernels (B-reuse schedules, no stream-K), N=256 2SM tiles.
        #   - No INT8: CuTe enables tcgen05 kind::i8 only for SM100a/SM101a/SM110.
        self.__kernel_map[10.7] = {
            'tf32_tc': 'cutlass3x_sm107_tensorop_tf32gemm*256x256x*stream_k_2sm*',
            'bf16_tc': 'cutlass3x_sm107_tensorop_gemm_bf16_bf16_f32_bf16_bf16*256x256x*stream_k_2sm*',
            'fp16_tc': 'cutlass3x_sm107_tensorop_gemm_f16_f16_f32_f16_f16*256x256x*stream_k_2sm*',
            'fp8_tc': 'cutlass3x_sm107_tensorop_gemm_f8_f8_f32_f32_f32*x256x128_*breuse_2sm*',
            'nvfp4_tc':
            'cutlass3x_sm107_bstensorop_gemm_ue4m3xe2m1_ue4m3xe2m1_f32_void_f32*x256x256_*o_vs16_*breuse_2sm*',
            'nvfp4_ue5m3_tc':
            'cutlass3x_sm107_bstensorop_gemm_ue5m3xe2m1_ue5m3xe2m1_f32_void_f32*x256x256_*o_vs16_*breuse_2sm*',
            'mxfp8_tc': 'cutlass3x_sm107_bstensorop_gemm_ue8m0xf8_ue8m0xf8_f32_void_f32*x256x128_*breuse_2sm*',
            'mxfp4_tc':
            'cutlass3x_sm107_bstensorop_gemm_ue8m0xe2m1_ue8m0xe2m1_f32_void_f32*x256x256_*o_vs32_*breuse_2sm*',
        }
        # Compute capabilities whose CUTLASS build lives in its own SB_MICRO_PATH subfolder.
        self.__cutlass_subdir = {10.7: 'cutlass_sm107'}
        self.__capability = None
        # Install prefix of the selected cutlass_profiler, i.e. the parent of its real bin folder.
        self.__install_prefix = None
        # '<OperationKind>,<kernel name prefix>' of CSV rows to parse: legacy SM70/SM80, SM90, SM100, SM103, SM107.
        # Block-scaled kernels report OperationKind 'gemm' (substring matching also accepts 'block_scaled_gemm').
        self.__parse_logline = [
            'gemm,cutlass_simt_dgemm_128x128_8x2', 'gemm,cutlass_simt_sgemm_128x128_8x2',
            'gemm,cutlass_simt_hgemm_256x128_8x2', 'gemm,cutlass_tensorop_d884gemm_128x128_16x3',
            'gemm,cutlass_tensorop_tf32_s1688gemm_tf32_256x128_16x3',
            'gemm,cutlass_tensorop_bf16_s16816gemm_bf16_256x128_32x3', 'gemm,cutlass_tensorop_h16816gemm_256x128_32x3',
            'gemm,cutlass_tensorop_h884gemm_256x128_32x2', 'gemm,cutlass_tensorop_s8_i16832gemm_s8_256x128_64x3',
            'gemm,cutlass_tensorop_s4_i16864gemm_s4_256x128_128x3', 'gemm,cutlass3x_sm90_tensorop_',
            'gemm,cutlass3x_sm100_tensorop_tf32gemm_', 'gemm,cutlass3x_sm100_tensorop_gemm_f16_',
            'gemm,cutlass3x_sm100_tensorop_gemm_bf16_', 'gemm,cutlass3x_sm100_tensorop_gemm_s8_',
            'gemm,cutlass3x_sm100_tensorop_gemm_e4m3_e4m3_', 'gemm,cutlass3x_sm103_bstensorop_gemm_ue4m3xe2m1_',
            'gemm,cutlass3x_sm103_bstensorop_gemm_ue4m3xf4_', 'gemm,cutlass3x_sm107_tensorop_tf32gemm_',
            'gemm,cutlass3x_sm107_tensorop_gemm_f16_', 'gemm,cutlass3x_sm107_tensorop_gemm_bf16_',
            'gemm,cutlass3x_sm107_tensorop_gemm_f8_f8_', 'gemm,cutlass3x_sm107_bstensorop_'
        ]

    def add_parser_arguments(self):
        """Add the specified arguments."""
        super().add_parser_arguments()

    def _preprocess(self):
        """Preprocess/preparation operations before the benchmarking.

        Return:
            True if _preprocess() succeed.
        """
        # Reset kernels according to the compute capability of the GPU visible to this process.
        capability = dm.device_manager.get_visible_device_compute_capability()
        if capability not in self.__kernel_map:
            # After preprocess() self._result.return_code can be generated
            super()._preprocess()
            self._result.set_return_code(ReturnCode.MICROBENCHMARK_UNSUPPORTED_ARCHITECTURE)
            logger.error(
                'Unsupported architecture - benchmark: {}, compute capability: {}, supports {}'.format(
                    self._name, capability, ' '.join(sorted([str(k) for k in self.__kernel_map]))
                )
            )
            return False

        self.__capability = capability
        self._support_precisions = list(self.__kernel_map[capability].keys())
        # 'support_precisions' are precise only after getting capability,
        #  and then using super.preprocess() to check if the precision in arguments are supported to run
        if not super()._preprocess():
            return False

        if not self.__filter_installed_precisions():
            return False

        for p in self._precision_need_to_run:
            kernels = self.__kernel_map[capability][p]
            command = os.path.join(self._args.bin_dir, self._bin_name)
            command += (' --warmup-iterations=' + str(self._args.num_warmup))
            # Block-scaled kernels (bstensorop) are only listed under the block_scaled_gemm operation.
            operation = 'block_scaled_gemm' if '_bstensorop_' in kernels else 'gemm'
            command += (' --operation=' + operation)
            command += (' --n=' + str(self._args.n))
            command += (' --k=' + str(self._args.k))
            command += (' --m=' + str(self._args.m))
            command += (' --kernels=' + kernels)
            # Runtime-typed FP8 kernels ("f8" elements: gemm_f8_f8, ue8m0xf8) take the A/B type at launch.
            if re.search(r'[_x]f8_', kernels):
                command += ' --runtime_input_datatype_a=e4m3 --runtime_input_datatype_b=e4m3'
            # cutlass_profiler verifies block-scaled kernels only against a host (CPU) reference, which is impractically
            # slow at the default problem size, so skip verification for these throughput runs.
            if operation == 'block_scaled_gemm':
                command += ' --verification-enabled=false'
            self._commands.append(command)

        return True

    def __filter_installed_precisions(self):
        """Skip precisions whose kernels are not in the installed CUTLASS kernel list.

        CUTLASS v3.x and later install the list of generated kernels to <prefix>/share/cutlass/generated_kernels.txt
        (third_party/cutlass.mk). Without that list, e.g. for CUTLASS v2.x, all precisions are kept.

        Return:
            True if at least one precision remains to run.
        """
        kernel_list = os.path.join(self.__install_prefix, 'share', 'cutlass', 'generated_kernels.txt')
        if not os.path.isfile(kernel_list):
            return True
        with open(kernel_list) as f:
            installed = [line.strip() for line in f if line.strip()]

        precisions = list()
        for p in self._precision_need_to_run:
            # cutlass_profiler matches --kernels patterns anywhere in the kernel name.
            pattern = '*' + self.__kernel_map[self.__capability][p] + '*'
            if any(fnmatch.fnmatchcase(name, pattern) for name in installed):
                precisions.append(p)
            else:
                logger.warning(
                    'No installed CUTLASS kernels - benchmark: {}, precision: {}, kernel list: {}.'.format(
                        self._name, p, kernel_list
                    )
                )
        self._precision_need_to_run = precisions

        if len(self._precision_need_to_run) == 0:
            self._result.set_return_code(ReturnCode.NO_SUPPORTED_PRECISION)
            return False
        return True

    def _set_binary_path(self):
        """Search cutlass_profiler in the per-architecture CUTLASS install unless --bin_dir is given.

        Return:
            True if the binary exists.
        """
        subdir = self.__cutlass_subdir.get(self.__capability)
        if subdir and self._args.bin_dir is None and os.getenv('SB_MICRO_PATH'):
            self._args.bin_dir = os.path.join(os.getenv('SB_MICRO_PATH'), subdir, 'bin')
        if not super()._set_binary_path():
            return False
        self._args.bin_dir = os.path.abspath(self._args.bin_dir)
        self.__install_prefix = os.path.dirname(
            os.path.dirname(os.path.realpath(os.path.join(self._args.bin_dir, self._bin_name)))
        )
        # cutlass_profiler only runs kernels from its own build's libcutlass*.so, and LD_LIBRARY_PATH outranks RUNPATH,
        # so put the lib folder of the selected install ahead of SB_MICRO_PATH/lib.
        lib_dir = os.path.join(self.__install_prefix, 'lib')
        if os.path.isdir(lib_dir):
            os.environ['LD_LIBRARY_PATH'] = lib_dir + os.pathsep + os.getenv('LD_LIBRARY_PATH', '')
        return True

    def _process_raw_result(self, cmd_idx, raw_output):
        """Function to parse raw results and save the summarized results.

          self._result.add_raw_data() and self._result.add_result() need to be called to save the results.

        Args:
            cmd_idx (int): the index of command corresponding with the raw_output.
            raw_output (str): raw output string of the micro-benchmark.

        Return:
            True if the raw output string is valid and result can be extracted.
        """
        precision = self._precision_need_to_run[cmd_idx]
        self._result.add_raw_data('raw_output_' + precision, raw_output, self._args.log_raw_data)

        valid = True
        flops = list()
        content = raw_output.splitlines()
        try:
            for line in content:
                for item in self.__parse_logline:
                    if item in line:
                        flops.append(float(line.split(',')[-1]))
        except BaseException:
            valid = False
        finally:
            if valid is False or len(flops) == 0:
                logger.error(
                    'The result format is invalid - round: {}, benchmark: {}, raw output: {}.'.format(
                        self._curr_run_index, self._name, raw_output
                    )
                )
                return False

        self._result.add_result(self._metric_map[precision], max(flops))

        return True


BenchmarkRegistry.register_benchmark('gemm-flops', CudaGemmFlopsBenchmark, platform=Platform.CUDA)
