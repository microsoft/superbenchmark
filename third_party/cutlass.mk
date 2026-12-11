# Copyright (c) Microsoft Corporation - All rights reserved
# Licensed under the MIT License
#
# CUTLASS build configuration for SuperBench.
#
# This sub-makefile is included by the main Makefile and provides the
# cuda_cutlass target.  Moving CUTLASS here keeps the growing per-arch
# complexity (kernel filters, generator patches, naming conventions)
# isolated from the rest of the third-party build.
#
# ---------------------------------------------------------------------------
# Kernel naming conventions
# ---------------------------------------------------------------------------
#   SM70/80 legacy  : cutlass_simt_* / cutlass_tensorop_* (no arch prefix)
#   SM90/100+ (3x)  : cutlass3x_sm{arch}_tensorop_{core_name}_{dtype}_*
#     Note: TF32 kernels use "tf32gemm" (intermediate type before "gemm"),
#     e.g. cutlass3x_sm100_tensorop_tf32gemm_f32_f32_*
#   "f8"/"f4" element names mark runtime-typed kernels; the profiler takes the
#     actual type from --runtime_input_datatype_a/b.
#
# ---------------------------------------------------------------------------
# Shared kernel lists (reusable fragments)
# ---------------------------------------------------------------------------
# SM70–90 legacy SIMT + TensorOp kernels
CUTLASS_KERNELS_LEGACY := \
	cutlass_simt_dgemm_128x128_8x2_*,\
	cutlass_simt_sgemm_128x128_8x2_*,\
	cutlass_simt_hgemm_256x128_8x2_*,\
	cutlass_tensorop_h884gemm_256x128_32x2_*,\
	cutlass_tensorop_d884gemm_128x128_16x3_*,\
	cutlass_tensorop_tf32_s1688gemm_tf32_256x128_16x3_*,\
	cutlass_tensorop_bf16_s16816gemm_bf16_256x128_32x3_*,\
	cutlass_tensorop_h16816gemm_256x128_32x3_*,\
	cutlass_tensorop_s8_i16832gemm_s8_256x128_64x3_*,\
	cutlass_tensorop_s4_i16864gemm_s4_256x128_128x3_*

# SM90 Hopper FP8 WGMMA kernels (e4m3 in, f32 out); they need the "90a" arch.
# CUTLASS v3.x names put the MMA shape before "gemm" (s64x256x32gemm), v4.x
# names do not, hence the "*" before "gemm".
CUTLASS_KERNELS_SM90 := cutlass3x_sm90_tensorop_*gemm_e4m3_e4m3_f32_f32_f32_*

# SM100 Blackwell 3x UMMA GEMM kernels
# Optimized for peak-FLOPS benchmarking on GB200/GB300:
#   - Only large tiles (128x256, 256x128, 256x256) that are competitive at 16K³
#   - Only the canonical output type per precision (FP32-accum preferred)
#   - FP4 kept in full (~49 kernels, small enough)
#   - Block-scaled NVFP4 (true FP4 peak) added separately for SM103a (GB300)
#     via the BlockScaledGemm operation kind.  The FP4 Ultra path uses
#     cutlass3x_sm103_bstensorop_gemm_ue4m3x*_ultra_* kernels (ue4m3 scale,
#     vs16 = NVFP4 16-element block).  They have no f32 C operand, so the
#     f32-output variant is named f32_void_f32 (accumulator_C_D).
#   - Keeps all cluster/layout/schedule variants per tile so the profiler
#     can find the actual peak; runtime --kernels filtering in
#     cuda_gemm_flops_performance.py further narrows to ~36/precision.
# On aarch64, each sub-group must stay under ~1000 objects to avoid
# R_AARCH64_PREL32 relocation overflow in per-family shared libraries.
CUTLASS_KERNELS_SM100 := \
	cutlass3x_sm100_tensorop_tf32gemm_f32_f32_f32_f32_f32_*,\
	cutlass3x_sm100_tensorop_gemm_f16_f16_f32_f16_f16_*,\
	cutlass3x_sm100_tensorop_gemm_bf16_bf16_f32_bf16_bf16_*,\
	cutlass3x_sm100_tensorop_gemm_s8_s8_s32_s8_s8_*,\
	cutlass3x_sm100_tensorop_gemm_e4m3_e4m3_f32_f32_f32_*,\
	cutlass3x_sm103_bstensorop_gemm_ue4m3xe2m1_ue4m3xe2m1_f32_void_f32_*ultra_2sm*,\
	cutlass3x_sm103_bstensorop_gemm_ue4m3xf4_ue4m3xf4_f32_void_f32_*ultra_2sm*

# SM107 Rubin 3x UMMA GEMM kernels (CUTLASS v4.8.1, "107a" build only)
#   - TF32/FP16/BF16: CUTLASS has no native SM107 generator; it retargets the
#     SM100 generators to Sm107 when a 107 arch is built, so the names match
#     the SM100 list with sm107.
#   - FP8 and NVFP4: native SM107 kernels (Rubin MMA shapes with B-matrix
#     reuse schedules).  Only native names contain "breuse" (or "no_breuse").
#     The FP8 ones are runtime-typed (f8_f8).  NVFP4 = e2m1 with ue4m3 scale
#     and 16-element blocks (vs16).
#   - NVFP4 with UE5M3 scales (vs16), MXFP4 (e2m1, ue8m0, vs32) and MXFP8
#     (runtime-typed f8, ue8m0): native 2SM kernels only, to bound build time.
#   - No INT8: CuTe enables tcgen05 kind::i8 only for SM100a/SM101a/SM110.
CUTLASS_KERNELS_SM107 := \
	cutlass3x_sm107_tensorop_tf32gemm_f32_f32_f32_f32_f32_*,\
	cutlass3x_sm107_tensorop_gemm_f16_f16_f32_f16_f16_*,\
	cutlass3x_sm107_tensorop_gemm_bf16_bf16_f32_bf16_bf16_*,\
	cutlass3x_sm107_tensorop_gemm_f8_f8_f32_f32_f32_*breuse_*,\
	cutlass3x_sm107_bstensorop_gemm_ue4m3xe2m1_ue4m3xe2m1_f32_void_f32_*_o_vs16_*breuse_*,\
	cutlass3x_sm107_bstensorop_gemm_ue5m3xe2m1_ue5m3xe2m1_f32_void_f32_*_o_vs16_*breuse_2sm*,\
	cutlass3x_sm107_bstensorop_gemm_ue8m0xe2m1_ue8m0xe2m1_f32_void_f32_*_o_vs32_*breuse_2sm*,\
	cutlass3x_sm107_bstensorop_gemm_ue8m0xf8_ue8m0xf8_f32_void_f32_*breuse_2sm*

# Install prefix of the Rubin build; cuda_gemm_flops_performance.py uses it for CC 10.7.
CUTLASS_SM107_PREFIX = $(SB_MICRO_PATH)/cutlass_sm107

# Strip spaces that Make inserts from the line-continuation backslashes.
# Without this, cmake receives "cutlass_simt_dgemm..., cutlass_simt_sgemm..."
# (note the space after each comma) which breaks CUTLASS's kernel filter.
_strip_spaces = $(subst $(space),,$1)
space := $(subst ,, )

CUTLASS_MK_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# CUTLASS v4.8.0 and v4.8.1 generate SM107 MXFP8 (ue8m0xf8) as runtime-typed
# MXF8F6F4Format kernels, but BlockScaledGemmUniversal3xOperationBase's
# mapping() in tools/library/src/block_scaled_gemm_operation_3x.hpp omitted
# kE4M3/kE5M2 and fell into CUTE_GCC_UNREACHABLE (host SIGSEGV in
# can_implement()).  Backport NVIDIA/cutlass commit 555a0474 to map
# kE5M2/kE4M3 and reject unsupported runtime datatypes with kErrorInvalidProblem.
CUTLASS_V481_MXFP8_PATCH = git -C cutlass apply --check $(CUTLASS_MK_DIR)cutlass_v4.8.1_mxfp8.patch && \
	git -C cutlass apply $(CUTLASS_MK_DIR)cutlass_v4.8.1_mxfp8.patch && \
	grep -q "MXF8F6F4Format::E4M3" cutlass/tools/library/src/block_scaled_gemm_operation_3x.hpp && \
	grep -q "is_supported(arguments->runtime_input_datatype_a)" cutlass/tools/library/src/block_scaled_gemm_operation_3x.hpp

# CUTLASS v4.3.5 generates the GB300 (SM103) FP4 Ultra kernels only for CUDA 13.0+,
# but CUTLASS enables SM103 from CUDA 12.9 and they compile to real UTCOMMA kernels
# with it.  Lower only that generator's gate; the grep fails if it no longer applies.
CUTLASS_SM103_ULTRA_PATCH = sed -i "/^def GenerateSM103_TensorOp_fp4_ultra_UMMA_gemm_with_block_scaled/,/return/s/(cuda_version, 13, 0)/(cuda_version, 12, 9)/" cutlass/python/cutlass_library/generator.py && grep -A3 "^def GenerateSM103_TensorOp_fp4_ultra_UMMA_gemm_with_block_scaled" cutlass/python/cutlass_library/generator.py | grep -q "(cuda_version, 12, 9)"

# $(call cutlass_build,<NVCC archs>,<kernel filter>,<install prefix>,<build dir>)
# Configures, builds and installs ./cutlass into <install prefix>/{bin,lib}.  CUTLASS v3.x+ also installs the
# generated kernel list to <install prefix>/share/cutlass/generated_kernels.txt; cuda_gemm_flops_performance.py
# skips precisions that have no kernel in it.
cutlass_build = cmake -DCMAKE_INSTALL_BINDIR=$(3)/bin \
		-DCMAKE_INSTALL_LIBDIR=$(3)/lib \
		-DCMAKE_INSTALL_INFODIR=$(3)/share \
		-DCMAKE_BUILD_TYPE=Release \
		-DCUTLASS_NVCC_ARCHS=$(1) \
		-DCUTLASS_ENABLE_EXAMPLES=OFF \
		-DCUTLASS_ENABLE_TESTS=OFF \
		-DCUTLASS_BUILD_SHARED_LIBS=ON \
		-DCUTLASS_BUILD_STATIC_LIBS=OFF \
		-DCMAKE_CXX_FLAGS="-fno-asynchronous-unwind-tables -fno-unwind-tables" \
		-DCMAKE_CUDA_FLAGS="-Xcompiler=-fno-asynchronous-unwind-tables -Xcompiler=-fno-unwind-tables" \
		-S ./cutlass \
		-B $(4) \
		"-DCUTLASS_LIBRARY_KERNELS=$(2)" && \
	cmake --build $(4) -j $(NUM_MAKE_JOBS) --target install && \
	rm -rf $(4)

# ---------------------------------------------------------------------------
# cuda_cutlass target
# ---------------------------------------------------------------------------
# Each CUDA version tier selects:
#   CUTLASS_TAG     — git tag to clone; must have an entry in CUTLASS_COMMIT_<tag>
#   CUTLASS_ARCHS   — semicolon-separated NVCC arch list
#   CUTLASS_KERNS   — comma-separated kernel filter patterns
#   CUTLASS_PATCHES — optional post-clone fixups (sed commands, etc.)
#   CUTLASS_SM107_KERNS — optional Rubin kernel filter; when set, a second
#                     "107a" build is installed into $(CUTLASS_SM107_PREFIX)
#
# After the version-specific block, a shared section clones, patches,
# configures, builds, and installs.

# Expected commit of each CUTLASS tag; the clone fails if a tag has moved.
CUTLASS_COMMIT_v2.4.0 := ccb697bac77fcc898e9c897b2c90aa5b60ac72fb
CUTLASS_COMMIT_v3.9.2 := ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
CUTLASS_COMMIT_v4.3.5 := 4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b
CUTLASS_COMMIT_v4.8.1 := 2c85f497547eb441f0fe80bfb0fb2e6f9add1719

.PHONY: cuda_cutlass

cuda_cutlass:
ifeq ($(shell echo $(CUDA_VER)">=13.4" | bc -l), 1)
	# -----------------------------------------------------------------------
	# Blackwell GB200/GB300 + Rubin (SM107a) — CUTLASS v4.8.1, two folders
	# -----------------------------------------------------------------------
	# v4.8.0 is the first release with SM107.  With any 107 arch in the list,
	# it retargets the SM100 generators to SM107 (generator.py
	# resolve_sm10x_arch_range), so the SM100 kernels disappear from that build.
	# cutlass_profiler only runs kernels from its own libcutlass.so, so one
	# clone is built twice into separate folders:
	#   - "100a;103a" -> $(SB_MICRO_PATH)/{bin,lib}         (GB200, GB300)
	#   - "107a"      -> $(CUTLASS_SM107_PREFIX)/{bin,lib}  (Rubin)
	# v4.8.0 extended the INT8 gate to ['100f', '101f', '103a', '107f'].
	# Dropping '103a' keeps SM100a INT8 as in the 12.9 tier; the grep stops
	# the build if the patch no longer applies.  CUTLASS_V481_MXFP8_PATCH
	# fixes the v4.8.1 runtime-typed MXFP8 (ue8m0xf8) SIGSEGV in can_implement().
	$(eval CUTLASS_TAG     := v4.8.1)
	$(eval CUTLASS_ARCHS   := "100a;103a")
	$(eval CUTLASS_KERNS   := $(call _strip_spaces,$(CUTLASS_KERNELS_SM100)))
	$(eval CUTLASS_PATCHES := sed -i "s/arch_family_cc = \['100f', '101f', '103a', '107f'\]/arch_family_cc = ['100f', '101f', '107f']/" cutlass/python/cutlass_library/generator.py && grep -q "arch_family_cc = \['100f', '101f', '107f'\]" cutlass/python/cutlass_library/generator.py && $(CUTLASS_V481_MXFP8_PATCH))
	$(eval CUTLASS_SM107_KERNS := $(call _strip_spaces,$(CUTLASS_KERNELS_SM107)))

else ifeq ($(shell echo $(CUDA_VER)">=12.9" | bc -l), 1)
	# -----------------------------------------------------------------------
	# Blackwell GB200 (SM100a) + GB300 (SM103a) — CUTLASS v4.3.5
	# -----------------------------------------------------------------------
	# Arch tokens must use the "a" suffix; bare "100"/"103" do not trigger
	# Blackwell code generation in CUTLASS v4.3.5's generator.py.
	#
	# SM103a (GB300 "Blackwell Ultra") does NOT support INT8 UMMA
	# (tcgen05.mma.kind::i8) — CuTe's config.hpp only defines
	# CUTE_ARCH_TCGEN05_S8_MMA_ENABLED for SM100a/SM101a.
	# However, CUTLASS's generator.py gates INT8 generation when ANY
	# of ['100f','101f','103a'] is in the arch list.  Since we build
	# with "100a;103a", the gate fires and skips INT8 for ALL archs
	# — including SM100a (GB200) which DOES support INT8.
	# Fix: remove only '103a' from the gate so INT8 is generated for
	# SM100a.  The SM103a cubin will compile INT8 with a runtime trap
	# (CUTE_INVALID_CONTROL_PATH) but the SM100a cubin will work.
	# On a GB300 the profiler will load the SM103a cubin and correctly
	# report the kernel as "failed"; cuda_gemm_flops_performance.py
	# excludes int8_tc from the SM10.3 kernel map so it is never run.
	# CUTLASS_SM103_ULTRA_PATCH lets CUDA 12.9 generate the GB300 NVFP4 kernels.
	$(eval CUTLASS_TAG     := v4.3.5)
	$(eval CUTLASS_ARCHS   := "100a;103a")
	$(eval CUTLASS_KERNS   := $(call _strip_spaces,$(CUTLASS_KERNELS_SM100)))
	$(eval CUTLASS_PATCHES := sed -i "s/arch_family_cc = \['100f', '101f', '103a'\]/arch_family_cc = ['100f', '101f']/" cutlass/python/cutlass_library/generator.py && grep -q "arch_family_cc = \['100f', '101f'\]" cutlass/python/cutlass_library/generator.py && $(CUTLASS_SM103_ULTRA_PATCH))

else ifeq ($(shell echo $(CUDA_VER)">=12.8" | bc -l), 1)
	# -----------------------------------------------------------------------
	# Ampere SM80 + Hopper SM90a + Blackwell SM100a — CUTLASS v4.3.5
	# -----------------------------------------------------------------------
	# SM90 non-FP8 precisions use legacy SM80 kernel names (SIMT + TensorOp)
	# which are backward-compatible on Hopper.  SM90 FP8 and SM100 use 3x naming.
	# v4.3.5 gives the same SM100 names as the 12.9 tier; v3.9.2 puts the MMA
	# shape before "gemm" (s128x256x8tf32gemm), which the SM100 filters and
	# gemm-flops patterns do not match.  The "a" archs are required: plain "90"
	# builds the WGMMA kernels as stubs and plain "100" generates no SM100
	# kernels.  Without 103a the INT8 gate does not fire, so no patch is needed.
	$(eval CUTLASS_TAG     := v4.3.5)
	$(eval CUTLASS_ARCHS   := "80;90a;100a")
	$(eval CUTLASS_KERNS   := $(call _strip_spaces,$(CUTLASS_KERNELS_LEGACY)),$(CUTLASS_KERNELS_SM90),$(call _strip_spaces,$(CUTLASS_KERNELS_SM100)))
	$(eval CUTLASS_PATCHES := @true)

else ifeq ($(shell echo $(CUDA_VER)">=12.0" | bc -l), 1)
	# -----------------------------------------------------------------------
	# Volta through Hopper (SM70–SM90a) — CUTLASS v3.9.2
	# -----------------------------------------------------------------------
	# "90a" is needed for the Hopper FP8 WGMMA kernels (plain "90" builds stubs).
	$(eval CUTLASS_TAG     := v3.9.2)
	$(eval CUTLASS_ARCHS   := "70;75;80;86;89;90a")
	$(eval CUTLASS_KERNS   := $(call _strip_spaces,$(CUTLASS_KERNELS_LEGACY)),$(CUTLASS_KERNELS_SM90))
	$(eval CUTLASS_PATCHES := @true)

else ifeq ($(shell echo $(CUDA_VER)">=11.8" | bc -l), 1)
	# -----------------------------------------------------------------------
	# Volta through Ada (SM70–SM90) — CUTLASS v3.9.2
	# -----------------------------------------------------------------------
	# CUDA 11.8 has no sm_90a, so there are no Hopper FP8 kernels here.
	$(eval CUTLASS_TAG     := v3.9.2)
	$(eval CUTLASS_ARCHS   := "70;75;80;86;89;90")
	$(eval CUTLASS_KERNS   := $(call _strip_spaces,$(CUTLASS_KERNELS_LEGACY)))
	$(eval CUTLASS_PATCHES := @true)

else
	# -----------------------------------------------------------------------
	# Volta through Ampere (SM70–SM86) — CUTLASS v2.4.0
	# -----------------------------------------------------------------------
	# v2.4.0 is the third_party/cutlass submodule commit; CUTLASS 3.x needs
	# CUDA 11.4+ and CMake 3.19+.
	$(eval CUTLASS_TAG     := v2.4.0)
	$(eval CUTLASS_ARCHS   := "70;75;80;86")
	$(eval CUTLASS_KERNS   := $(call _strip_spaces,$(CUTLASS_KERNELS_LEGACY)))
	$(eval CUTLASS_PATCHES := @true)

endif
	# -----------------------------------------------------------------------
	# Shared clone → patch → build → install pipeline
	# -----------------------------------------------------------------------
	# With the narrowed kernel filters (Blackwell ~3,800 objects, Rubin ~3,400;
	# max ~840 per sub-group), shared per-family libraries stay under the
	# R_AARCH64_PREL32 ±2 GB limit on aarch64.  Unwind table suppression
	# further reduces .eh_frame pressure.
	if [ -d cutlass ]; then rm -rf cutlass; fi
	git clone --branch $(CUTLASS_TAG) --depth 1 https://github.com/NVIDIA/cutlass.git && \
		test -n "$(CUTLASS_COMMIT_$(CUTLASS_TAG))" && \
		test "$$(git -C cutlass rev-parse HEAD)" = "$(CUTLASS_COMMIT_$(CUTLASS_TAG))"
	$(CUTLASS_PATCHES)
	$(call cutlass_build,$(CUTLASS_ARCHS),$(CUTLASS_KERNS),$(SB_MICRO_PATH),./cutlass/build)
	$(if $(CUTLASS_SM107_KERNS),$(call cutlass_build,"107a",$(CUTLASS_SM107_KERNS),$(CUTLASS_SM107_PREFIX),./cutlass/build_sm107))
	rm -rf ./cutlass
