add_library(dsmodel STATIC glp.cu model.cu ops.cu fused.cu sample.cu prefill.cu state.cu spec.cu wave_probe.cu spill.cpp)
target_include_directories(dsmodel PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark)

add_executable(test_glp EXCLUDE_FROM_ALL tests/test_glp.cu)
target_link_libraries(test_glp dsmodel)

add_executable(coll_tests tests/coll_tests.cu)
target_include_directories(coll_tests PRIVATE ${CMAKE_SOURCE_DIR}/attn/tests)
target_link_libraries(coll_tests dsmodel)

# B3: the batch spec step's layout and verdicts (spec_batch.h) against a host reference; host only, no GPU
add_executable(spec_batch_test tests/spec_batch_test.cu)
target_include_directories(spec_batch_test PRIVATE ${CMAKE_SOURCE_DIR})

# SpillFile io_uring vs pwrite/pread byte-exact verification & NVMe throughput microbench
add_executable(spill_test tests/spill_test.cu)
target_link_libraries(spill_test dsmodel)

# Phase 1 lossless invariants: Gumbel-max finiteness, FastDiv exactness, Engram OOB guard, bcast_host
add_executable(phase1_invariants_test tests/phase1_invariants_test.cu)
target_include_directories(phase1_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase1_invariants_test engram dsgb10_comm)

# Phase 2A lossless invariants: CopySam, hardware e4m3x2_to_f2, dspark Gumbel parity, fused CfStat
add_executable(phase2a_invariants_test tests/phase2a_invariants_test.cu)
target_include_directories(phase2a_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase2a_invariants_test engram)

# Phase 2B lossless invariants: attn_wide + fused FP8, wide SMEM512/overflow indexer, cert_fp8 norm, Pure-FP8 woa
add_executable(phase2b_invariants_test tests/phase2b_invariants_test.cu)
target_include_directories(phase2b_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase2b_invariants_test dsattn dsk_kernels)

# Phase 2C lossless invariants: Wave 4C sub-linear 1M indexer (0/N bit-exact) + mHC L2 discard parity
add_executable(phase2c_invariants_test tests/phase2c_invariants_test.cu)
target_include_directories(phase2c_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase2c_invariants_test dsattn dsk_kernels)

# Stage 3A lossless invariants: rmsnorm 5120/1280, router_topk 384, gemv_fp8/norm_p, gemv16/quant_norm_chunks, hc_post_pre
add_executable(phase3a_invariants_test tests/phase3a_invariants_test.cu)
target_include_directories(phase3a_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase3a_invariants_test dsattn dsk_kernels)

# Phase 3B decode MoE + Batch/Spec 0-ULP invariants (<220 MiB VRAM)
add_executable(phase3b_decode_test tests/phase3b_decode_test.cu)
target_include_directories(phase3b_decode_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase3b_decode_test dsmodel)

# Phase 3B Prefill Super-Engine invariants: mHC V2=6 discard, 1M idx V3 cuts, attn_p64, woa_fp8_pq, up_96x192, down_p24a + DMR
add_executable(phase3b_prefill_test tests/phase3b_prefill_test.cu)
target_include_directories(phase3b_prefill_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase3b_prefill_test dsattn dsk_kernels dsgb10_comm)

# Phase 3C lossless invariants: gemv_fp8_r16_mt2 + skip_seg1 + l2pf, HC_RES_EARLY + AR_FUSE_RS + bulk discard,
# gemv_bf16x_masked + Mode-2 Certified Top-p (CERT_DELTA=8.5) + CompactCand + CUDA Graph h_fb switch fallback
add_executable(phase3c_invariants_test tests/phase3c_invariants_test.cu)
target_include_directories(phase3c_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase3c_invariants_test dsmodel)

# Phase 3D decode algorithmic & long-context invariants: attn_kernel V2 + ATTN_ELIDE, Higham CSA2 0-ULP indexer, MoE-TETRIS GPU
add_executable(phase3d_algo_test tests/phase3d_algo_test.cu)
target_include_directories(phase3d_algo_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase3d_algo_test dsattn)

# Phase 4A lossless Agentic GPU Hybrid Copy+DSpark PLD v13, Batch GPU PLD (S=8/16), & Multi-User Copy / COPY_TAILFILL
add_executable(phase4a_agent_pld_test tests/phase4a_agent_pld_test.cu)
target_include_directories(phase4a_agent_pld_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase4a_agent_pld_test dsmodel)

# Phase 4B DDTree 100% lossless dynamic 2-branch micro-tree verification (R <= 6) 0-ULP parity suite
add_executable(phase4b_ddtree_test tests/phase4b_ddtree_test.cu)
target_include_directories(phase4b_ddtree_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(phase4b_ddtree_test dsmodel)

# Phase 4C lossless bubble eliminator: 1-launch fused state_snap/restore (86/172/94 segs, alignment torture, CUDA Graph, timing)
add_executable(phase4c_bubble_test tests/phase4c_bubble_test.cu)
target_include_directories(phase4c_bubble_test PRIVATE ${CMAKE_SOURCE_DIR})

# Profiling builds (-DDSGB10_NVTX=ON): NVTX ranges per turn, chunk, layer and part for nsys (model/nvtx.h),
# and DSGB10_ROUTE_DUMP (model/prefill.cu). The ranges cost nothing without a profiler attached.
option(DSGB10_NVTX "NVTX ranges in the model and the server, for nsys" OFF)
if(DSGB10_NVTX)
  target_compile_definitions(dsmodel PUBLIC DSGB10_NVTX)
endif()
