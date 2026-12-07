# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Module of the hipBlasLt GEMM benchmark."""

import math
import os
import re
import shlex
from typing import Dict, List, Optional

from superbench.common.utils import LazyImport, logger, run_command
from superbench.benchmarks import BenchmarkRegistry, Platform, ReturnCode
from superbench.benchmarks.micro_benchmarks import BlasLtBaseBenchmark

torch = LazyImport('torch')

_MXFP4_ARCH = 'gfx1250'
_MXFP4_BLOCK_SIZE = 32
_MXFP4_LARGE_GEMM_ELEMENTS = 2048**3
_MXFP4_GFLOPS_REL_TOL = 0.01
_MXFP4_MAX_NORM_ERROR = 0.3
_MXFP4_CASE = (
    ('a_type', 'f4_r'),
    ('b_type', 'f4_r'),
    ('c_type', 'f32_r'),
    ('d_type', 'f32_r'),
    ('compute_type', 'f32_r'),
    ('scaleA', '3'),
    ('scaleB', '3'),
)
_MXFP4_ARGS = ' '.join(
    [f'--{col} {val}' for col, val in _MXFP4_CASE] + [
        '--alpha 1 --beta 0 --algo_method heuristic --requested_solution 1',
        '--verify --use_gpu_timer --print_kernel_info',
    ]
)


class HipBlasLtBenchmark(BlasLtBaseBenchmark):
    """The hipBlasLt GEMM benchmark class."""
    def __init__(self, name, parameters=''):
        """Constructor.

        Args:
            name (str): benchmark name.
            parameters (str): benchmark parameters.
        """
        super().__init__(name, parameters)

        self._bin_name = 'hipblaslt-bench'
        self._in_types = ['fp32', 'fp16', 'bf16', 'fp8', 'mxfp4']
        self._in_type_map = {
            'fp16': '--a_type f16_r --b_type f16_r --c_type f16_r --d_type f16_r --compute_type f32_r',
            'fp32': '--a_type f32_r --b_type f32_r --c_type f32_r --d_type f32_r --compute_type f32_r',
            'bf16': '--a_type bf16_r --b_type bf16_r --c_type bf16_r --d_type bf16_r --compute_type f32_r',
            'fp8': '--a_type f8_r --b_type f8_r --c_type f8_r --d_type f8_r --compute_type f32_r',
            'mxfp4': _MXFP4_ARGS,
        }

    def add_parser_arguments(self):
        """Add the specified arguments."""
        super().add_parser_arguments()

        self._parser.add_argument(
            '--in_types',
            type=str,
            nargs='+',
            default=['fp16'],
            required=False,
            help='List of input data types, support {}.'.format(' '.join(self._in_types)),
        )
        self._parser.add_argument(
            '--initialization',
            type=str,
            default='rand_int',
            choices=['trig_float', 'rand_int', 'hpl', 'maf2_0'],
            required=False,
            help='Initialize matrix data.',
        )
        self._parser.add_argument(
            '--transA',
            type=str,
            default='N',
            choices=['N', 'T', 'C'],
            required=False,
            help='Transpose matrix A.',
        )
        self._parser.add_argument(
            '--transB',
            type=str,
            default='N',
            choices=['N', 'T', 'C'],
            required=False,
            help='Transpose matrix B.',
        )
        self._parser.add_argument(
            '--mxfp4_max_norm_error',
            type=float,
            default=None,
            required=False,
            help=f'Upper bound on MXFP4 relative Frobenius norm_error (default: {_MXFP4_MAX_NORM_ERROR}).',
        )

    def _mxfp4_argument_error(self) -> Optional[str]:
        """Return the first MXFP4 argument error, or None for a supported case."""
        args = self._args
        limit = args.mxfp4_max_norm_error
        checks = (
            (
                any(t != 'mxfp4' for t in args.in_types),
                'MXFP4 options require a dedicated mxfp4 benchmark instance.',
            ),
            ((args.transA, args.transB) != ('T', 'N'), 'MXFP4 currently requires --transA T --transB N.'),
            (
                args.initialization not in ('hpl', 'trig_float', 'maf2_0'),
                'MXFP4 requires --initialization hpl, trig_float or maf2_0.',
            ),
            (
                args.num_warmup < 0 or args.num_steps < 1,
                'MXFP4 requires non-negative warmup and positive measurement iterations.',
            ),
            (
                limit is not None and not (0 < limit < math.inf),
                'MXFP4 requires a finite positive --mxfp4_max_norm_error.',
            ),
            (
                any(b != 0 or min(m, n, k) <= 0 or k % _MXFP4_BLOCK_SIZE != 0 for m, n, k, b, _ in self._shapes_to_run),
                f'MXFP4 requires --batch 0, positive dimensions, and K divisible by {_MXFP4_BLOCK_SIZE}.',
            ),
        )
        return next((message for failed, message in checks if failed), None)

    def _check_mxfp4_support(self) -> bool:
        """Check the selected ROCm device and the client's block-scaling options."""
        try:
            arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
        except (AssertionError, AttributeError, ImportError, RuntimeError) as e:
            self._result.set_return_code(ReturnCode.MICROBENCHMARK_DEVICE_GETTING_FAILURE)
            logger.error('Cannot identify the MXFP4 device - benchmark: {}, message: {}.'.format(self._name, str(e)))
            return False

        if arch != _MXFP4_ARCH:
            self._result.set_return_code(ReturnCode.MICROBENCHMARK_UNSUPPORTED_ARCHITECTURE)
            logger.error(
                'MI455X MXFP4 requires {} - benchmark: {}, architecture: {}.'.format(_MXFP4_ARCH, self._name, arch)
            )
            return False

        output = run_command(f'{shlex.quote(self.__bin_path)} --help', quiet=True)
        b32e8 = r'.*\b3[ \t]*=[ \t]*(?i:B32E8)\b'
        required_options = (
            ('--scaleA', b32e8),
            ('--scaleB', b32e8),
            ('--initialization', rf'.*\b{self._args.initialization}\b'),
            ('--verify', ''),
            ('--use_gpu_timer', ''),
            ('--print_kernel_info', ''),
        )
        missing = [
            option for option, value in required_options
            if not re.search(rf'^[ \t]*{option}\b{value}', output.stdout, re.MULTILINE)
        ]
        if output.returncode != 0 or missing or self._args.log_raw_data:
            self._result.add_raw_data('mxfp4_client_help', output.stdout, self._args.log_raw_data)
        if output.returncode != 0:
            self._result.set_return_code(ReturnCode.MICROBENCHMARK_EXECUTION_FAILURE)
            logger.error(
                'Cannot query MXFP4 client options - benchmark: {}, output: {}.'.format(self._name, output.stdout)
            )
            return False
        if missing:
            self._result.set_return_code(ReturnCode.INVALID_ARGUMENT)
            logger.error(
                'Client lacks required MXFP4 options {} (initialization: {}) - benchmark: {}.'.format(
                    missing, self._args.initialization, self._name
                )
            )
            return False
        self._result.add_raw_data('mxfp4_gpu_arch', arch, self._args.log_raw_data)
        return True

    def _preprocess(self):
        """Preprocess/preparation operations before the benchmarking.

        Return:
            True if _preprocess() succeed.
        """
        if not super()._preprocess():
            return False

        self.__bin_path = os.path.join(self._args.bin_dir, self._bin_name)

        self._commands = []
        self._precision_in_commands = []
        if (
            'mxfp4' in self._args.in_types or self._args.initialization == 'maf2_0'
            or self._args.mxfp4_max_norm_error is not None
        ):
            error = self._mxfp4_argument_error()
            if error:
                self._result.set_return_code(ReturnCode.INVALID_ARGUMENT)
                logger.error('Invalid MXFP4 arguments - benchmark: {}, message: {}'.format(self._name, error))
                return False
            if not self._check_mxfp4_support():
                return False
            if any(m * n * k >= _MXFP4_LARGE_GEMM_ELEMENTS for m, n, k, _, _ in self._shapes_to_run):
                logger.warning(
                    'MXFP4 runs CPU reference verification (--verify) - benchmark: {}; '
                    'large shapes may run slowly.'.format(self._name)
                )

        quoted_bin = shlex.quote(self.__bin_path)
        for (_m, _n, _k, _b, _in_type) in self._shapes_to_run:
            command = f'{quoted_bin} -m {_m} -n {_n} -k {_k} -j {self._args.num_warmup}' + \
                f' -i {self._args.num_steps} {self._in_type_map[_in_type]}' + \
                f' --transA {self._args.transA} --transB {self._args.transB}' + \
                f' --initialization {self._args.initialization}'
            command = command + f' -b {str(_b)}' if _b > 0 else command
            logger.info(command)
            self._commands.append(command)
            self._precision_in_commands.append(_in_type)

        return True

    def _parse_mxfp4_row(
        self, cmd_idx: int, columns: Dict[str, int], fields: List[str], trailer: List[str], header_count: int
    ) -> Dict[str, str]:
        """Validate a single MXFP4 result row, kernel output, and echoed problem columns."""
        if header_count != 1 or len(columns) != len(fields):
            raise ValueError('MXFP4 requires one result row with unique columns.')
        if not any(re.match(r'^\s*--kernel name:\s*\S', line) for line in trailer):
            raise ValueError('MXFP4 requires the client to report the selected kernel.')
        row = {col: fields[i].strip() for col, i in columns.items()}
        m, n, k, _, _ = self._shapes_to_run[cmd_idx]
        expected = (
            ('transA', 'T'), ('transB', 'N'), ('batch_count', '1'), ('m', str(m)), ('n', str(n)), ('k', str(k))
        ) + _MXFP4_CASE
        for column, value in expected:
            if row.get(column) != value:
                raise ValueError(f'MXFP4 column {column} must be {value}, got {row.get(column)}.')
        return row

    @staticmethod
    def _check_mxfp4_allclose(atol_text: str, rtol_text: str) -> bool:
        """Return False when hipblaslt-bench reports 'failed'; raise ValueError on malformed tolerances."""
        for text in (atol_text, rtol_text):
            if text != 'failed' and not (0 <= float(text) < math.inf):
                raise ValueError('MXFP4 verification tolerance must be finite and non-negative.')
        return 'failed' not in (atol_text, rtol_text)

    def _record_mxfp4_result(self, cmd_idx: int, row: Dict[str, str]) -> bool:
        """Record MXFP4 metrics; emit correctness=0 without performance metrics on verification miss."""
        m, n, k, _, _ = self._shapes_to_run[cmd_idx]
        gflops, latency, norm_error = float(row['hipblaslt-Gflops']), float(row['us']), float(row['norm_error'])
        if not (0 < gflops < math.inf and 0 < latency < math.inf):
            raise ValueError('MXFP4 throughput and latency must be finite and positive.')
        if not math.isclose(gflops, 2 * m * n * k / latency / 1000, rel_tol=_MXFP4_GFLOPS_REL_TOL):
            raise ValueError('MXFP4 throughput does not match 2*M*N*K and the reported latency.')
        if not (0 <= norm_error < math.inf):
            raise ValueError('MXFP4 norm_error must be finite and non-negative.')
        allclose_ok = self._check_mxfp4_allclose(row['atol'], row['rtol'])

        metric = f'mxfp4_{row["batch_count"]}_{m}_{n}_{k}'
        limit = getattr(self._args, 'mxfp4_max_norm_error', None)
        max_norm_error = _MXFP4_MAX_NORM_ERROR if limit is None else limit
        if not allclose_ok or norm_error >= max_norm_error:
            self._result.add_result(f'{metric}_norm_error', norm_error)
            self._result.add_result(f'{metric}_correctness', 0)
            self._result.set_return_code(ReturnCode.MICROBENCHMARK_RESULT_PARSING_FAILURE)
            logger.error(
                'MXFP4 verification failed - round: {}, benchmark: {}, shape: {},{},{}, '
                'norm_error: {}, max_norm_error: {}, atol: {}, rtol: {}.'.format(
                    self._curr_run_index, self._name, m, n, k, norm_error, max_norm_error, row['atol'], row['rtol']
                )
            )
            return False

        self._result.add_result(f'{metric}_time', latency)
        self._result.add_result(f'{metric}_norm_error', norm_error)
        self._result.add_result(f'{metric}_correctness', 1)
        self._result.add_result(f'{metric}_flops', gflops / 1000)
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
        self._result.add_raw_data(f'raw_output_{cmd_idx}', raw_output, self._args.log_raw_data)

        try:
            lines = raw_output.splitlines()
            headers = [i for i, line in enumerate(lines) if 'hipblaslt-Gflops' in line]
            if not headers:
                raise ValueError('Line with "hipblaslt-Gflops" not found in the log.')
            index = headers[0]

            # Parse the header and resolve every key column (batch_count/m/n/k/hipblaslt-Gflops)
            # by name. This keeps the parser forward-compatible across known and future
            # hipBLASLt output formats (v600: 23 columns; v1500: 34 columns with extra
            # a_type/b_type/c_type/scaleA-D/amaxD/bias_type/aux_type/hipblaslt-GB/s),
            # without relying on any fixed column position.
            header_fields = lines[index].strip().split(',')
            # Strip leading rank markers like '[0]' or '[0]:' from the first header field.
            # Use a regex anchored at the start so a column name that legitimately contains
            # ']' (unlikely, but defensive) is not truncated.
            header_fields[0] = re.sub(r'^\s*\[\d+\]:?', '', header_fields[0])

            # Build a name -> column-index map (first occurrence wins for any duplicates).
            col_idx_by_name = {}
            for col_idx, col_name in enumerate(header_fields):
                col_idx_by_name.setdefault(col_name.strip(), col_idx)

            required_columns = ['batch_count', 'm', 'n', 'k', 'hipblaslt-Gflops']
            missing_columns = [c for c in required_columns if c not in col_idx_by_name]
            if missing_columns:
                raise ValueError(f'Required column(s) not found in header: {missing_columns}.')

            # Ensure a data line follows the header (e.g., hipblaslt-bench may have
            # crashed after printing the header).
            if index + 1 >= len(lines):
                raise ValueError('Data line missing after "hipblaslt-Gflops" header.')

            # Split the data line into fields using a comma as the delimiter
            fields = lines[index + 1].strip().split(',')

            # Validate that the data line has the same number of columns as the header
            if len(fields) != len(header_fields):
                raise ValueError(
                    f'Field count mismatch: header has {len(header_fields)} columns '
                    f'but data has {len(fields)} columns'
                )

            if self._precision_in_commands[cmd_idx] == 'mxfp4':
                row = self._parse_mxfp4_row(cmd_idx, col_idx_by_name, fields, lines[index + 2:], len(headers))
                return self._record_mxfp4_result(cmd_idx, row)

            # Resolve every key value by header name and strip whitespace from each, so
            # any padding around CSV values does not bleed into the metric key.
            batch_count = fields[col_idx_by_name['batch_count']].strip()
            m_val = fields[col_idx_by_name['m']].strip()
            n_val = fields[col_idx_by_name['n']].strip()
            k_val = fields[col_idx_by_name['k']].strip()
            gflops_col = col_idx_by_name['hipblaslt-Gflops']

            self._result.add_result(
                f'{self._precision_in_commands[cmd_idx]}_{batch_count}_{m_val}_{n_val}_{k_val}_flops',
                float(fields[gflops_col]) / 1000
            )
        except (KeyError, ValueError) as e:
            self._result.set_return_code(ReturnCode.MICROBENCHMARK_RESULT_PARSING_FAILURE)
            logger.error(
                'The result format is invalid - round: {}, benchmark: {}, raw output: {}, message: {}.'.format(
                    self._curr_run_index, self._name, raw_output, str(e)
                )
            )
            return False

        return True


BenchmarkRegistry.register_benchmark('hipblaslt-gemm', HipBlasLtBenchmark, platform=Platform.ROCM)
