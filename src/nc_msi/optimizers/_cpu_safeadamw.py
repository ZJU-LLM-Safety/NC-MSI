"""Fused OpenMP/AVX-512 C++ backend for CPU-offloaded full-parameter SafeAdamW."""

import ctypes
import hashlib
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
import threading

import torch

_CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include <omp.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float fp32_round_bf16_finite(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

static inline bool is_finite_f32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(uint32_t));
    return (u & 0x7F800000u) != 0x7F800000u;
}

#if defined(__AVX512F__)
static inline __m512 avx512_bf16_to_fp32(const uint16_t* ptr) {
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16);
    return _mm512_castsi512_ps(u32);
}

static inline __m512 avx512_round_bf16_finite(__m512 x, __m512i& nonfinite_or) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i bias = _mm512_set1_epi32(0x7FFF);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i hi_mask = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m512i u = _mm512_castps_si512(x);
    __mmask16 nf = _mm512_cmpeq_epi32_mask(_mm512_and_si512(u, exp_mask), exp_mask);
    nonfinite_or = _mm512_mask_or_epi32(nonfinite_or, nf, nonfinite_or, one);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
    __m512i rounded = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(u, bias), lsb), hi_mask);
    return _mm512_castsi512_ps(rounded);
}

static inline __m256i avx512_fp32_to_bf16_u16(__m512 x) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i bias = _mm512_set1_epi32(0x7FFF);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i qnan_bit = _mm512_set1_epi32(0x0040);
    __m512i u = _mm512_castps_si512(x);
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, abs_mask), exp_mask);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, bias), lsb), 16);
    __m512i nan_r = _mm512_or_si512(_mm512_srli_epi32(u, 16), qnan_bit);
    __m512i res32 = _mm512_mask_mov_epi32(r, is_nan, nan_r);
    return _mm512_cvtepi32_epi16(res32);
}

static inline double hsum_pd(__m512d v) {
    return _mm512_reduce_add_pd(v);
}

static inline __m512d abs_pd(__m512d v) {
    const __m512i mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    return _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), mask));
}
#endif

extern "C" {

void cpu_parallel_zero_fp32(float* dst, int64_t n) {
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = 0.0f;
    }
}

void bf16_accum_to_fp32(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    int64_t n,
    float scale,
    int zero_first
) {
    if (zero_first) {
        if (scale == 1.0f) {
            #pragma omp parallel for schedule(static) if(n >= 65536)
            for (int64_t i = 0; i < n; ++i) {
                dst[i] = bf16_to_fp32(src[i]);
            }
        } else {
            #pragma omp parallel for schedule(static) if(n >= 65536)
            for (int64_t i = 0; i < n; ++i) {
                dst[i] = bf16_to_fp32(src[i]) * scale;
            }
        }
    } else {
        if (scale == 1.0f) {
            #pragma omp parallel for schedule(static) if(n >= 65536)
            for (int64_t i = 0; i < n; ++i) {
                dst[i] += bf16_to_fp32(src[i]);
            }
        } else {
            #pragma omp parallel for schedule(static) if(n >= 65536)
            for (int64_t i = 0; i < n; ++i) {
                dst[i] += bf16_to_fp32(src[i]) * scale;
            }
        }
    }
}

int fp32_scale_and_check_finite(float* __restrict__ x, int64_t n, float scale) {
    int ok = 1;
    if (scale == 1.0f) {
        #pragma omp parallel for schedule(static) reduction(&:ok) if(n >= 65536)
        for (int64_t i = 0; i < n; ++i) {
            if (!is_finite_f32(x[i])) ok = 0;
        }
    } else {
        #pragma omp parallel for schedule(static) reduction(&:ok) if(n >= 65536)
        for (int64_t i = 0; i < n; ++i) {
            float v = x[i] * scale;
            x[i] = v;
            if (!is_finite_f32(v)) ok = 0;
        }
    }
    return ok;
}

int cpu_dot_and_norm(const float* __restrict__ a, const float* __restrict__ b, int64_t n, double* out_dot_norm) {
    int max_threads = omp_get_max_threads();
    std::vector<double> t_dot(max_threads, 0.0);
    std::vector<double> t_norm(max_threads, 0.0);
    int ok = 1;
    #pragma omp parallel reduction(&:ok)
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        int64_t chunk = (n + nthreads - 1) / nthreads;
        int64_t start = std::min(n, tid * chunk);
        int64_t stop = std::min(n, start + chunk);
        double l_dot = 0.0, l_norm = 0.0;
        int l_ok = 1;
        int64_t i = start;
#if defined(__AVX512F__)
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
        const __m512i one = _mm512_set1_epi32(1);
        __m512d adot = _mm512_setzero_pd();
        __m512d anorm = _mm512_setzero_pd();
        __m512i nf = _mm512_setzero_si512();
        for (; i + 16 <= stop; i += 16) {
            __m512 va = _mm512_loadu_ps(a + i);
            __m512 vb = _mm512_loadu_ps(b + i);
            __mmask16 nfa = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(va), exp_mask), exp_mask);
            __mmask16 nfb = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(vb), exp_mask), exp_mask);
            nf = _mm512_mask_or_epi32(nf, nfa | nfb, nf, one);
            __m512d a_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(va));
            __m512d a_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(va, 1));
            __m512d b_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vb));
            __m512d b_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vb, 1));
            adot = _mm512_add_pd(adot, _mm512_add_pd(_mm512_mul_pd(a_lo, b_lo), _mm512_mul_pd(a_hi, b_hi)));
            anorm = _mm512_add_pd(anorm, _mm512_add_pd(_mm512_mul_pd(b_lo, b_lo), _mm512_mul_pd(b_hi, b_hi)));
        }
        l_dot += hsum_pd(adot);
        l_norm += hsum_pd(anorm);
        if (_mm512_test_epi32_mask(nf, one) != 0) l_ok = 0;
#endif
        for (; i < stop; ++i) {
            float x = a[i], y = b[i];
            if (!is_finite_f32(x) || !is_finite_f32(y)) l_ok = 0;
            double yd = static_cast<double>(y);
            l_dot += static_cast<double>(x) * yd;
            l_norm += yd * yd;
        }
        t_dot[tid] = l_dot;
        t_norm[tid] = l_norm;
        ok &= l_ok;
    }
    double dot = 0.0, norm = 0.0;
    for (int t = 0; t < max_threads; ++t) {
        dot += t_dot[t];
        norm += t_norm[t];
    }
    out_dot_norm[0] = dot;
    out_dot_norm[1] = norm;
    return ok;
}

void cpu_axpy_inplace(float* __restrict__ dst, const float* __restrict__ src, int64_t n, float alpha) {
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}

void cpu_scale_inplace(float* __restrict__ dst, int64_t n, float scale) {
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        dst[i] *= scale;
    }
}

void cpu_recompute_safety_stats(
    const float* __restrict__ master,
    const float* __restrict__ delta,
    const float* __restrict__ safety,
    const uint16_t* __restrict__ w_bf16,
    int64_t n,
    double* out_stats
) {
    int max_threads = omp_get_max_threads();
    std::vector<double> t_dot(max_threads, 0.0);
    std::vector<double> t_norm(max_threads, 0.0);
    std::vector<double> t_dot0(max_threads, 0.0);
    std::vector<double> t_dot0_mag(max_threads, 0.0);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        int64_t chunk = (n + nthreads - 1) / nthreads;
        int64_t start = std::min(n, tid * chunk);
        int64_t stop = std::min(n, start + chunk);
        double l_dot = 0.0, l_norm = 0.0, l_dot0 = 0.0, l_mag0 = 0.0;
        int64_t i = start;
#if defined(__AVX512F__)
        __m512d acc_dot = _mm512_setzero_pd();
        __m512d acc_norm = _mm512_setzero_pd();
        __m512d acc_dot0 = _mm512_setzero_pd();
        __m512d acc_mag0 = _mm512_setzero_pd();
        __m512i nf_or = _mm512_setzero_si512();
        for (; i + 16 <= stop; i += 16) {
            __m512 vw_m = _mm512_loadu_ps(master + i);
            __m512 vdelta = _mm512_loadu_ps(delta + i);
            __m512 vs = _mm512_loadu_ps(safety + i);
            __m512 vw_old = avx512_bf16_to_fp32(w_bf16 + i);
            __m512 vw0 = avx512_round_bf16_finite(_mm512_add_ps(vdelta, vw_m), nf_or);
            __m512d s_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vs));
            __m512d s_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vs, 1));
            __m512d d_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vdelta));
            __m512d d_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vdelta, 1));
            __m512d w_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vw_old));
            __m512d w_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vw_old, 1));
            __m512d w0_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vw0));
            __m512d w0_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vw0, 1));
            acc_dot = _mm512_add_pd(acc_dot, _mm512_add_pd(_mm512_mul_pd(d_lo, s_lo), _mm512_mul_pd(d_hi, s_hi)));
            acc_norm = _mm512_add_pd(acc_norm, _mm512_add_pd(_mm512_mul_pd(s_lo, s_lo), _mm512_mul_pd(s_hi, s_hi)));
            __m512d t0_lo = _mm512_mul_pd(_mm512_sub_pd(w0_lo, w_lo), s_lo);
            __m512d t0_hi = _mm512_mul_pd(_mm512_sub_pd(w0_hi, w_hi), s_hi);
            acc_dot0 = _mm512_add_pd(acc_dot0, _mm512_add_pd(t0_lo, t0_hi));
            acc_mag0 = _mm512_add_pd(acc_mag0, _mm512_add_pd(abs_pd(t0_lo), abs_pd(t0_hi)));
        }
        l_dot += hsum_pd(acc_dot);
        l_norm += hsum_pd(acc_norm);
        l_dot0 += hsum_pd(acc_dot0);
        l_mag0 += hsum_pd(acc_mag0);
#endif
        for (; i < stop; ++i) {
            double s64 = static_cast<double>(safety[i]);
            l_dot += static_cast<double>(delta[i]) * s64;
            l_norm += s64 * s64;
            float w_old = bf16_to_fp32(w_bf16[i]);
            float w0 = bf16_to_fp32(fp32_to_bf16_rne(delta[i] + master[i]));
            double term0 = (static_cast<double>(w0) - static_cast<double>(w_old)) * s64;
            l_dot0 += term0;
            l_mag0 += std::fabs(term0);
        }
        t_dot[tid] = l_dot;
        t_norm[tid] = l_norm;
        t_dot0[tid] = l_dot0;
        t_dot0_mag[tid] = l_mag0;
    }
    double dot = 0.0, norm = 0.0, dot0 = 0.0, mag0 = 0.0;
    for (int t = 0; t < max_threads; ++t) {
        dot += t_dot[t];
        norm += t_norm[t];
        dot0 += t_dot0[t];
        mag0 += t_dot0_mag[t];
    }
    out_stats[0] = dot;
    out_stats[1] = norm;
    out_stats[2] = dot0;
    out_stats[3] = mag0;
}

int fused_safeadamw_stage(
    float* __restrict__ master,
    float* __restrict__ first,
    float* __restrict__ second,
    float* __restrict__ task_inout,
    const float* __restrict__ safety,
    const uint16_t* __restrict__ w_bf16,
    int64_t n,
    int step,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float lr,
    double* out_stats
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), step)));
    const float inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), step)));
    const float neg_lr = -lr;
    const int has_safety = (safety != nullptr && w_bf16 != nullptr) ? 1 : 0;

    int max_threads = omp_get_max_threads();
    std::vector<double> t_dot(max_threads, 0.0);
    std::vector<double> t_norm(max_threads, 0.0);
    std::vector<double> t_dot0(max_threads, 0.0);
    std::vector<double> t_dot0_mag(max_threads, 0.0);
    std::vector<int> t_ok(max_threads, 1);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        int64_t chunk = (n + nthreads - 1) / nthreads;
        int64_t start = std::min(n, tid * chunk);
        int64_t stop = std::min(n, start + chunk);

        double l_dot = 0.0, l_norm = 0.0, l_dot0 = 0.0, l_dot0_mag = 0.0;
        int l_ok = 1;

        int64_t i = start;
#if defined(__AVX512F__)
        if (has_safety) {
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb1 = _mm512_set1_ps(one_m_b1);
            const __m512 v_1mb2 = _mm512_set1_ps(one_m_b2);
            const __m512 v_ibc1 = _mm512_set1_ps(inv_bc1);
            const __m512 v_ibc2 = _mm512_set1_ps(inv_bc2);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_wd = _mm512_set1_ps(weight_decay);
            const __m512 v_nlr = _mm512_set1_ps(neg_lr);
            const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
            const __m512i one = _mm512_set1_epi32(1);

            __m512d acc_dot = _mm512_setzero_pd();
            __m512d acc_norm = _mm512_setzero_pd();
            __m512d acc_dot0 = _mm512_setzero_pd();
            __m512d acc_mag0 = _mm512_setzero_pd();
            __m512i nf_or = _mm512_setzero_si512();

            for (; i + 16 <= stop; i += 16) {
                __m512 vw_old = avx512_bf16_to_fp32(w_bf16 + i);
                __m512 vg = _mm512_loadu_ps(task_inout + i);
                __m512 vs = _mm512_loadu_ps(safety + i);
                __m512 vw_m, vm, vv;
                if (step == 1) {
                    vw_m = vw_old;
                    _mm512_storeu_ps(master + i, vw_m);
                    vm = _mm512_mul_ps(vg, v_1mb1);
                    vv = _mm512_mul_ps(_mm512_mul_ps(vg, vg), v_1mb2);
                } else {
                    vw_m = _mm512_loadu_ps(master + i);
                    __m512 vm_old = _mm512_loadu_ps(first + i);
                    __m512 vv_old = _mm512_loadu_ps(second + i);
                    vm = _mm512_add_ps(vm_old, _mm512_mul_ps(v_1mb1, _mm512_sub_ps(vg, vm_old)));
                    vv = _mm512_add_ps(_mm512_mul_ps(vv_old, v_b2), _mm512_mul_ps(v_1mb2, _mm512_mul_ps(vg, vg)));
                }
                _mm512_storeu_ps(first + i, vm);
                _mm512_storeu_ps(second + i, vv);
                __m512 denom = _mm512_add_ps(_mm512_sqrt_ps(_mm512_mul_ps(vv, v_ibc2)), v_eps);
                __m512 step_dir = _mm512_div_ps(_mm512_mul_ps(vm, v_ibc1), denom);
                __m512 vdelta = _mm512_mul_ps(_mm512_add_ps(step_dir, _mm512_mul_ps(v_wd, vw_m)), v_nlr);
                _mm512_storeu_ps(task_inout + i, vdelta);

                __mmask16 nf_d = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(vdelta), exp_mask), exp_mask);
                __mmask16 nf_s = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(vs), exp_mask), exp_mask);
                nf_or = _mm512_mask_or_epi32(nf_or, nf_d | nf_s, nf_or, one);

                __m512 vw0 = avx512_round_bf16_finite(_mm512_add_ps(vdelta, vw_m), nf_or);

                __m512d s_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vs));
                __m512d s_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vs, 1));
                __m512d d_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vdelta));
                __m512d d_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vdelta, 1));
                __m512d w_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vw_old));
                __m512d w_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vw_old, 1));
                __m512d w0_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vw0));
                __m512d w0_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vw0, 1));

                acc_dot = _mm512_add_pd(acc_dot, _mm512_add_pd(_mm512_mul_pd(d_lo, s_lo), _mm512_mul_pd(d_hi, s_hi)));
                acc_norm = _mm512_add_pd(acc_norm, _mm512_add_pd(_mm512_mul_pd(s_lo, s_lo), _mm512_mul_pd(s_hi, s_hi)));
                __m512d t0_lo = _mm512_mul_pd(_mm512_sub_pd(w0_lo, w_lo), s_lo);
                __m512d t0_hi = _mm512_mul_pd(_mm512_sub_pd(w0_hi, w_hi), s_hi);
                acc_dot0 = _mm512_add_pd(acc_dot0, _mm512_add_pd(t0_lo, t0_hi));
                acc_mag0 = _mm512_add_pd(acc_mag0, _mm512_add_pd(abs_pd(t0_lo), abs_pd(t0_hi)));
            }
            l_dot += hsum_pd(acc_dot);
            l_norm += hsum_pd(acc_norm);
            l_dot0 += hsum_pd(acc_dot0);
            l_dot0_mag += hsum_pd(acc_mag0);
            if (_mm512_test_epi32_mask(nf_or, one) != 0) l_ok = 0;
        }
#endif
        for (; i < stop; ++i) {
            float w_m;
            float w_old = (w_bf16 != nullptr) ? bf16_to_fp32(w_bf16[i]) : master[i];
            if (step == 1) {
                w_m = w_old;
                if (w_bf16 != nullptr) master[i] = w_m;
            } else {
                w_m = master[i];
            }
            float g = task_inout[i];
            float m = (step == 1) ? (g * one_m_b1) : (first[i] + one_m_b1 * (g - first[i]));
            float v = (step == 1) ? ((g * g) * one_m_b2) : (second[i] * beta2 + one_m_b2 * (g * g));
            first[i] = m;
            second[i] = v;
            float denom = std::sqrt(v * inv_bc2) + eps;
            float delta = ((m * inv_bc1) / denom + weight_decay * w_m) * neg_lr;
            task_inout[i] = delta;
            if (!is_finite_f32(delta)) l_ok = 0;
            if (has_safety) {
                float s = safety[i];
                if (!is_finite_f32(s)) l_ok = 0;
                double s64 = static_cast<double>(s);
                l_dot += static_cast<double>(delta) * s64;
                l_norm += s64 * s64;
                float w0 = bf16_to_fp32(fp32_to_bf16_rne(delta + w_m));
                double term0 = (static_cast<double>(w0) - static_cast<double>(w_old)) * s64;
                l_dot0 += term0;
                l_dot0_mag += std::fabs(term0);
            }
        }
        t_dot[tid] = l_dot;
        t_norm[tid] = l_norm;
        t_dot0[tid] = l_dot0;
        t_dot0_mag[tid] = l_dot0_mag;
        t_ok[tid] = l_ok;
    }

    double dot = 0.0, norm = 0.0, dot0 = 0.0, dot0_mag = 0.0;
    int ok = 1;
    for (int t = 0; t < max_threads; ++t) {
        dot += t_dot[t];
        norm += t_norm[t];
        dot0 += t_dot0[t];
        dot0_mag += t_dot0_mag[t];
        ok &= t_ok[t];
    }
    if (out_stats != nullptr) {
        out_stats[0] = dot;
        out_stats[1] = norm;
        out_stats[2] = dot0;
        out_stats[3] = dot0_mag;
    }
    return ok;
}

void fused_multi_trial_rounded_dot(
    const float* __restrict__ master,
    const float* __restrict__ delta,
    const float* __restrict__ safety,
    const uint16_t* __restrict__ w_bf16,
    int64_t n,
    const float* __restrict__ coeffs,
    int num_trials,
    double* out_bounds
) {
    const int k = num_trials < 16 ? num_trials : 16;
    int max_threads = omp_get_max_threads();
    std::vector<double> t_bounds(static_cast<size_t>(max_threads) * k * 3, 0.0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        int64_t chunk = (n + nthreads - 1) / nthreads;
        int64_t start = std::min(n, tid * chunk);
        int64_t stop = std::min(n, start + chunk);
        double* local = t_bounds.data() + static_cast<size_t>(tid) * k * 3;
        float c_reg[16];
        for (int j = 0; j < k; ++j) c_reg[j] = coeffs[j];

        int64_t i = start;
#if defined(__AVX512F__)
        const __m512i one = _mm512_set1_epi32(1);
        __m512 vc_vec[16];
        __m512d acc_lo[16], acc_hi[16], acc_mg[16];
        __m512i nf_vec[16];
        for (int j = 0; j < k; ++j) {
            vc_vec[j] = _mm512_set1_ps(c_reg[j]);
            acc_lo[j] = _mm512_setzero_pd();
            acc_hi[j] = _mm512_setzero_pd();
            acc_mg[j] = _mm512_setzero_pd();
            nf_vec[j] = _mm512_setzero_si512();
        }

        constexpr int64_t TILE = 1024;
        for (; i + 16 <= stop; i += TILE) {
            int64_t tile_end = std::min(stop, i + TILE);
            int64_t tile_vec_end = i + ((tile_end - i) & ~15LL);
            for (int j = 0; j < k; ++j) {
                __m512 vc = vc_vec[j];
                __m512d alo = acc_lo[j];
                __m512d ahi = acc_hi[j];
                __m512d amg = acc_mg[j];
                __m512i nf = nf_vec[j];
                for (int64_t p = i; p < tile_vec_end; p += 16) {
                    __m512 vm = _mm512_loadu_ps(master + p);
                    __m512 vd = _mm512_loadu_ps(delta + p);
                    __m512 vs = _mm512_loadu_ps(safety + p);
                    __m512 vw = avx512_bf16_to_fp32(w_bf16 + p);

                    __m512 sep = _mm512_add_ps(_mm512_add_ps(vd, _mm512_mul_ps(vs, vc)), vm);
                    __m512 fus = _mm512_add_ps(_mm512_fmadd_ps(vs, vc, vd), vm);
                    __m512 sep_bf = avx512_round_bf16_finite(sep, nf);
                    __m512 fus_bf = avx512_round_bf16_finite(fus, nf);

                    __m512d s_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vs));
                    __m512d s_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vs, 1));
                    __m512d w_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vw));
                    __m512d w_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vw, 1));

                    __m512d a_lo = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(sep_bf)), w_lo), s_lo);
                    __m512d a_hi = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(sep_bf, 1)), w_hi), s_hi);
                    __m512d b_lo = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(fus_bf)), w_lo), s_lo);
                    __m512d b_hi = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(fus_bf, 1)), w_hi), s_hi);

                    alo = _mm512_add_pd(alo, _mm512_add_pd(_mm512_min_pd(a_lo, b_lo), _mm512_min_pd(a_hi, b_hi)));
                    ahi = _mm512_add_pd(ahi, _mm512_add_pd(_mm512_max_pd(a_lo, b_lo), _mm512_max_pd(a_hi, b_hi)));
                    amg = _mm512_add_pd(amg, _mm512_add_pd(
                        _mm512_max_pd(abs_pd(a_lo), abs_pd(b_lo)),
                        _mm512_max_pd(abs_pd(a_hi), abs_pd(b_hi))
                    ));
                }
                acc_lo[j] = alo;
                acc_hi[j] = ahi;
                acc_mg[j] = amg;
                nf_vec[j] = nf;
            }
            if (tile_vec_end < tile_end) {
                i = tile_vec_end;
                break;
            }
        }
        for (int j = 0; j < k; ++j) {
            if (_mm512_test_epi32_mask(nf_vec[j], one) != 0) {
                local[j * 3 + 0] = NAN;
                local[j * 3 + 1] = NAN;
                local[j * 3 + 2] = NAN;
            } else {
                local[j * 3 + 0] += hsum_pd(acc_lo[j]);
                local[j * 3 + 1] += hsum_pd(acc_hi[j]);
                local[j * 3 + 2] += hsum_pd(acc_mg[j]);
            }
        }
#endif
        for (; i < stop; ++i) {
            float m = master[i];
            float d = delta[i];
            float s = safety[i];
            double w_old = static_cast<double>(bf16_to_fp32(w_bf16[i]));
            double s64 = static_cast<double>(s);
            for (int j = 0; j < k; ++j) {
                float c = c_reg[j];
                float sep = (d + s * c) + m;
                float fus = std::fmaf(s, c, d) + m;
                double a = (static_cast<double>(bf16_to_fp32(fp32_to_bf16_rne(sep))) - w_old) * s64;
                double b = (static_cast<double>(bf16_to_fp32(fp32_to_bf16_rne(fus))) - w_old) * s64;
                double lo = (std::isnan(a) || std::isnan(b)) ? NAN : (a < b ? a : b);
                double hi = (std::isnan(a) || std::isnan(b)) ? NAN : (a > b ? a : b);
                double aa = std::fabs(a), bb = std::fabs(b);
                double mg = (std::isnan(aa) || std::isnan(bb)) ? NAN : (aa > bb ? aa : bb);
                local[j * 3 + 0] += lo;
                local[j * 3 + 1] += hi;
                local[j * 3 + 2] += mg;
            }
        }
    }

    for (int j = 0; j < k * 3; ++j) out_bounds[j] = 0.0;
    for (int t = 0; t < max_threads; ++t) {
        const double* local = t_bounds.data() + static_cast<size_t>(t) * k * 3;
        for (int j = 0; j < k * 3; ++j) {
            out_bounds[j] += local[j];
        }
    }
}

void fused_multi_trial_rounded_dot_sep(
    const float* __restrict__ master,
    const float* __restrict__ delta,
    const float* __restrict__ safety,
    const uint16_t* __restrict__ w_bf16,
    int64_t n,
    int64_t stride,
    const float* __restrict__ coeffs,
    int num_trials,
    double* out_bounds
) {
    const int k = num_trials < 16 ? num_trials : 16;
    int max_threads = omp_get_max_threads();
    std::vector<double> t_bounds(static_cast<size_t>(max_threads) * k * 2, 0.0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        double* local = t_bounds.data() + static_cast<size_t>(tid) * k * 2;
        float c_reg[16];
        for (int j = 0; j < k; ++j) c_reg[j] = coeffs[j];

        if (stride > 1) {
            int64_t count = (n + stride - 1) / stride;
            int64_t chunk = (count + nthreads - 1) / nthreads;
            int64_t s0 = std::min(count, tid * chunk);
            int64_t s1 = std::min(count, s0 + chunk);
            double l_dot[16] = {0}, l_mag[16] = {0};
            for (int64_t idx = s0; idx < s1; ++idx) {
                int64_t i = idx * stride;
                float m = master[i];
                float d = delta[i];
                float s = safety[i];
                double w_old = static_cast<double>(bf16_to_fp32(w_bf16[i]));
                double s64 = static_cast<double>(s);
                for (int j = 0; j < k; ++j) {
                    float sep = (d + s * c_reg[j]) + m;
                    double a = (static_cast<double>(bf16_to_fp32(fp32_to_bf16_rne(sep))) - w_old) * s64;
                    l_dot[j] += a;
                    l_mag[j] += std::fabs(a);
                }
            }
            for (int j = 0; j < k; ++j) {
                local[j * 2 + 0] = l_dot[j];
                local[j * 2 + 1] = l_mag[j];
            }
        } else {
            int64_t chunk = (n + nthreads - 1) / nthreads;
            int64_t start = std::min(n, tid * chunk);
            int64_t stop = std::min(n, start + chunk);
            int64_t i = start;
#if defined(__AVX512F__)
            const __m512i one = _mm512_set1_epi32(1);
            __m512 vc_vec[16];
            __m512d acc_dot[16], acc_mg[16];
            __m512i nf_vec[16];
            for (int j = 0; j < k; ++j) {
                vc_vec[j] = _mm512_set1_ps(c_reg[j]);
                acc_dot[j] = _mm512_setzero_pd();
                acc_mg[j] = _mm512_setzero_pd();
                nf_vec[j] = _mm512_setzero_si512();
            }
            constexpr int64_t TILE = 1024;
            for (; i + 16 <= stop; i += TILE) {
                int64_t tile_end = std::min(stop, i + TILE);
                int64_t tile_vec_end = i + ((tile_end - i) & ~15LL);
                for (int j = 0; j < k; ++j) {
                    __m512 vc = vc_vec[j];
                    __m512d adot = acc_dot[j];
                    __m512d amg = acc_mg[j];
                    __m512i nf = nf_vec[j];
                    for (int64_t p = i; p < tile_vec_end; p += 16) {
                        __m512 vm = _mm512_loadu_ps(master + p);
                        __m512 vd = _mm512_loadu_ps(delta + p);
                        __m512 vs = _mm512_loadu_ps(safety + p);
                        __m512 vw = avx512_bf16_to_fp32(w_bf16 + p);
                        __m512 sep = _mm512_add_ps(_mm512_add_ps(vd, _mm512_mul_ps(vs, vc)), vm);
                        __m512 sep_bf = avx512_round_bf16_finite(sep, nf);
                        __m512d s_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vs));
                        __m512d s_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vs, 1));
                        __m512d w_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vw));
                        __m512d w_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vw, 1));
                        __m512d a_lo = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(sep_bf)), w_lo), s_lo);
                        __m512d a_hi = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(sep_bf, 1)), w_hi), s_hi);
                        adot = _mm512_add_pd(adot, _mm512_add_pd(a_lo, a_hi));
                        amg = _mm512_add_pd(amg, _mm512_add_pd(abs_pd(a_lo), abs_pd(a_hi)));
                    }
                    acc_dot[j] = adot;
                    acc_mg[j] = amg;
                    nf_vec[j] = nf;
                }
                if (tile_vec_end < tile_end) {
                    i = tile_vec_end;
                    break;
                }
            }
            for (int j = 0; j < k; ++j) {
                if (_mm512_test_epi32_mask(nf_vec[j], one) != 0) {
                    local[j * 2 + 0] = NAN;
                    local[j * 2 + 1] = NAN;
                } else {
                    local[j * 2 + 0] += hsum_pd(acc_dot[j]);
                    local[j * 2 + 1] += hsum_pd(acc_mg[j]);
                }
            }
#endif
            for (; i < stop; ++i) {
                float m = master[i];
                float d = delta[i];
                float s = safety[i];
                double w_old = static_cast<double>(bf16_to_fp32(w_bf16[i]));
                double s64 = static_cast<double>(s);
                for (int j = 0; j < k; ++j) {
                    float sep = (d + s * c_reg[j]) + m;
                    double a = (static_cast<double>(bf16_to_fp32(fp32_to_bf16_rne(sep))) - w_old) * s64;
                    local[j * 2 + 0] += a;
                    local[j * 2 + 1] += std::fabs(a);
                }
            }
        }
    }

    for (int j = 0; j < k * 2; ++j) out_bounds[j] = 0.0;
    for (int t = 0; t < max_threads; ++t) {
        const double* local = t_bounds.data() + static_cast<size_t>(t) * k * 2;
        for (int j = 0; j < k * 2; ++j) {
            out_bounds[j] += local[j];
        }
    }
}

int64_t fused_safeadamw_commit_chunk(
    float* __restrict__ master,
    const float* __restrict__ delta,
    const float* __restrict__ safety,
    uint16_t* __restrict__ w_bf16,
    int64_t n,
    float coeff
) {
    int64_t changed = 0;
    const bool use_safety = (coeff != 0.0f && safety != nullptr);
    #pragma omp parallel reduction(+:changed) if(n >= 65536)
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        int64_t chunk = (n + nthreads - 1) / nthreads;
        int64_t start = std::min(n, tid * chunk);
        int64_t stop = std::min(n, start + chunk);
        int64_t l_changed = 0;
        int64_t i = start;
#if defined(__AVX512F__)
        const __m512 vc = _mm512_set1_ps(coeff);
        if (use_safety) {
            for (; i + 16 <= stop; i += 16) {
                __m512 vm = _mm512_loadu_ps(master + i);
                __m512 vd = _mm512_loadu_ps(delta + i);
                __m512 vs = _mm512_loadu_ps(safety + i);
                __m512 m_new = _mm512_add_ps(_mm512_add_ps(vd, _mm512_mul_ps(vs, vc)), vm);
                _mm512_storeu_ps(master + i, m_new);
                __m256i w_new = avx512_fp32_to_bf16_u16(m_new);
                __m256i w_old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_bf16 + i), w_new);
                __m256i eq = _mm256_cmpeq_epi16(w_new, w_old);
                int mask = ~_mm256_movemask_epi8(eq);
                l_changed += __builtin_popcount(static_cast<unsigned int>(mask)) >> 1;
            }
        } else {
            for (; i + 16 <= stop; i += 16) {
                __m512 vm = _mm512_loadu_ps(master + i);
                __m512 vd = _mm512_loadu_ps(delta + i);
                __m512 m_new = _mm512_add_ps(vd, vm);
                _mm512_storeu_ps(master + i, m_new);
                __m256i w_new = avx512_fp32_to_bf16_u16(m_new);
                __m256i w_old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_bf16 + i), w_new);
                __m256i eq = _mm256_cmpeq_epi16(w_new, w_old);
                int mask = ~_mm256_movemask_epi8(eq);
                l_changed += __builtin_popcount(static_cast<unsigned int>(mask)) >> 1;
            }
        }
#endif
        for (; i < stop; ++i) {
            float m_new = use_safety ? ((delta[i] + safety[i] * coeff) + master[i]) : (delta[i] + master[i]);
            master[i] = m_new;
            uint16_t w_new = fp32_to_bf16_rne(m_new);
            if (w_new != w_bf16[i]) l_changed += 1;
            w_bf16[i] = w_new;
        }
        changed += l_changed;
    }
    return changed;
}

}
"""

_LIB = None
_LIB_LOCK = threading.Lock()


def load_cpu_safeadamw_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        digest = hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest()[:16]
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nc_msi"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"cpu_safeadamw_{digest}.so"
        if not so_path.exists():
            with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                cpp_path = Path(tmp) / "cpu_safeadamw.cpp"
                tmp_so = Path(tmp) / f"cpu_safeadamw_{digest}.so"
                cpp_path.write_text(_CPP_SOURCE, encoding="utf-8")
                cmd = [
                    "g++", "-O3", "-march=native", "-fopenmp",
                    "-fno-fast-math", "-ffp-contract=off",
                    "-shared", "-fPIC", str(cpp_path), "-o", str(tmp_so),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        c_void_p = ctypes.c_void_p
        c_int64 = ctypes.c_int64
        c_float = ctypes.c_float
        c_int = ctypes.c_int

        lib.cpu_parallel_zero_fp32.argtypes = [c_void_p, c_int64]
        lib.cpu_parallel_zero_fp32.restype = None

        lib.bf16_accum_to_fp32.argtypes = [c_void_p, c_void_p, c_int64, c_float, c_int]
        lib.bf16_accum_to_fp32.restype = None

        lib.fp32_scale_and_check_finite.argtypes = [c_void_p, c_int64, c_float]
        lib.fp32_scale_and_check_finite.restype = c_int

        lib.cpu_dot_and_norm.argtypes = [c_void_p, c_void_p, c_int64, c_void_p]
        lib.cpu_dot_and_norm.restype = c_int

        lib.cpu_axpy_inplace.argtypes = [c_void_p, c_void_p, c_int64, c_float]
        lib.cpu_axpy_inplace.restype = None

        lib.cpu_scale_inplace.argtypes = [c_void_p, c_int64, c_float]
        lib.cpu_scale_inplace.restype = None

        lib.cpu_recompute_safety_stats.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int64, c_void_p]
        lib.cpu_recompute_safety_stats.restype = None

        lib.fused_safeadamw_stage.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_int64, c_int, c_float, c_float, c_float, c_float, c_float, c_void_p,
        ]
        lib.fused_safeadamw_stage.restype = c_int

        lib.fused_multi_trial_rounded_dot.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p,
            c_int64, c_void_p, c_int, c_void_p,
        ]
        lib.fused_multi_trial_rounded_dot.restype = None

        lib.fused_multi_trial_rounded_dot_sep.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p,
            c_int64, c_int64, c_void_p, c_int, c_void_p,
        ]
        lib.fused_multi_trial_rounded_dot_sep.restype = None

        lib.fused_safeadamw_commit_chunk.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_int64, c_float,
        ]
        lib.fused_safeadamw_commit_chunk.restype = c_int64

        _LIB = lib
        return lib


def _fp32_scalar(val):
    return struct.unpack("f", struct.pack("f", val))[0]


class AsyncCpuGradAccumulator:
    """Streams BF16 parameter gradients asynchronously via D2H and accumulates into flat CPU FP32."""

    def __init__(self, parameters, device):
        self.parameters = parameters
        self.device = device
        self.lib = load_cpu_safeadamw_lib()
        self.offsets = {}
        offset = 0
        max_small = 0
        large_max = 0
        for name, p in parameters.items():
            n = p.numel()
            self.offsets[name] = (offset, n)
            offset += n
            if n <= 64 * 1024 * 1024:
                max_small = max(max_small, n)
            else:
                large_max = max(large_max, n)
        self.total_numel = offset
        self.d2h_stream = torch.cuda.Stream(device=device)
        self._small_size = max(1, max_small)
        self._large_size = large_max
        self._small_slots = [
            torch.empty(self._small_size, dtype=torch.bfloat16, device="cpu", pin_memory=True)
            for _ in range(10)
        ]
        self._large_slots = (
            [torch.empty(self._large_size, dtype=torch.bfloat16, device="cpu", pin_memory=True) for _ in range(2)]
            if self._large_size > 0
            else []
        )

    def collect_into(self, dst_fp32, *, divisor=1.0, ema_decay=0.0):
        """Return a context manager yielding backward(value) that streams grads into dst_fp32.

        When ema_decay > 0, blends into existing dst_fp32 in-place:
            dst = ema_decay * dst + (1 - ema_decay) * fresh_grad / divisor
        using zero extra host memory!
        """
        from contextlib import ExitStack, contextmanager

        @contextmanager
        def _ctx():
            free_small = queue.Queue()
            for slot in self._small_slots:
                free_small.put(slot)
            free_large = queue.Queue()
            for slot in self._large_slots:
                free_large.put(slot)
            work = queue.Queue()
            seen = set()
            error_box = []
            dst_base_ptr = dst_fp32.data_ptr()
            blend = ema_decay > 0.0
            if blend:
                self.lib.cpu_scale_inplace(dst_base_ptr, self.total_numel, float(ema_decay))
            scale = float((1.0 - ema_decay) / divisor) if blend else float(1.0 / divisor)

            def consumer():
                while True:
                    item = work.get()
                    if item is None:
                        work.task_done()
                        break
                    slot, dst_off, n, first_touch, ev, pool = item
                    try:
                        ev.synchronize()
                        self.lib.bf16_accum_to_fp32(
                            slot.data_ptr(),
                            dst_base_ptr + dst_off * 4,
                            n,
                            scale,
                            0 if blend else (1 if first_touch else 0),
                        )
                    except BaseException as exc:
                        error_box.append(exc)
                    finally:
                        pool.put(slot)
                        work.task_done()

            worker = threading.Thread(target=consumer, daemon=True)
            worker.start()

            def on_grad(name, param):
                grad = param.grad
                if grad is None:
                    return
                grad_flat = grad.detach().reshape(-1)
                dst_off, n = self.offsets[name]
                if grad_flat.dtype != torch.bfloat16 or not grad_flat.is_contiguous():
                    grad_flat = grad_flat.to(dtype=torch.bfloat16).contiguous()
                pool = free_small if n <= self._small_size else free_large
                slot = pool.get()
                first_touch = name not in seen
                seen.add(name)
                compute_stream = torch.cuda.current_stream(self.device)
                with torch.cuda.stream(self.d2h_stream):
                    self.d2h_stream.wait_stream(compute_stream)
                    slot[:n].copy_(grad_flat, non_blocking=True)
                    grad_flat.record_stream(self.d2h_stream)
                    ev = torch.cuda.Event()
                    ev.record(self.d2h_stream)
                param.grad = None
                work.put((slot, dst_off, n, first_touch, ev, pool))

            original_grads = {name: p.grad for name, p in self.parameters.items()}
            try:
                with ExitStack() as stack:
                    for name, p in self.parameters.items():
                        p.grad = None
                        stack.callback(setattr, p, "grad", original_grads[name])
                        handle = p.register_post_accumulate_grad_hook(
                            lambda param, name=name: on_grad(name, param)
                        )
                        stack.callback(handle.remove)
                    inputs = tuple(self.parameters.values())

                    def backward(value):
                        if value.requires_grad:
                            torch.autograd.backward(value, inputs=inputs)

                    yield backward
            finally:
                work.put(None)
                work.join()
                worker.join()
            if error_box:
                raise error_box[0]
            if not blend and len(seen) < len(self.parameters):
                for name in self.parameters:
                    if name not in seen:
                        dst_off, n = self.offsets[name]
                        self.lib.cpu_parallel_zero_fp32(dst_base_ptr + dst_off * 4, n)
            if not self.lib.fp32_scale_and_check_finite(dst_base_ptr, self.total_numel, 1.0):
                raise FloatingPointError("Nonfinite streamed gradient.")

        return _ctx()


class CpuFusedOffloadedAdamW:
    """Zero-GPU-gradient-slab, AVX-512/OpenMP CPU-fused SafeAdamW for full-parameter 8B+ training."""

    def __init__(self, parameters, *, lr, weight_decay, bounded_repair=False):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.bounded_repair = bounded_repair
        self.lib = load_cpu_safeadamw_lib()
        first_param = next(iter(parameters.values()))
        self.device = first_param.device
        self.h2d_stream = torch.cuda.Stream(device=self.device)

        self.offsets = {}
        offset = 0
        for name, p in parameters.items():
            n = p.numel()
            self.offsets[name] = (offset, n)
            offset += n
        self.total_numel = offset

        self.master_cpu = torch.empty(offset, dtype=torch.float32, device="cpu")
        self.first_cpu = torch.empty(offset, dtype=torch.float32, device="cpu")
        self.second_cpu = torch.empty(offset, dtype=torch.float32, device="cpu")
        self.task_cpu = torch.empty(offset, dtype=torch.float32, device="cpu")
        self.safety_cpu = torch.empty(offset, dtype=torch.float32, device="cpu")
        self.weight_bf16_cpu = torch.empty(offset, dtype=torch.bfloat16, device="cpu", pin_memory=True)

        self.lib.cpu_parallel_zero_fp32(self.first_cpu.data_ptr(), offset)
        self.lib.cpu_parallel_zero_fp32(self.second_cpu.data_ptr(), offset)
        self.pristine_views = {}
        for name, p in parameters.items():
            off, n = self.offsets[name]
            view = self.weight_bf16_cpu[off:off + n]
            view.copy_(p.detach().view(-1), non_blocking=True)
            self.pristine_views[name] = view
        torch.cuda.synchronize(self.device)

        self.grad_collector = AsyncCpuGradAccumulator(parameters, self.device)
        self._last_stage_stats = None
        self.roundoff = max(64, 4 * (offset // 2048 + 1)) * torch.finfo(torch.float64).eps

    def _certify_bound(self, lo, hi, mg):
        if not all(map(math.isfinite, (lo, hi, mg))):
            return None
        if not mg:
            return 0.0
        margin = self.roundoff * mg
        if lo > margin:
            return lo
        if hi < -margin:
            return hi
        return None

    def _eval_many_bounds(self, coeffs):
        fmax = torch.finfo(torch.float32).max
        if any(not math.isfinite(c) or abs(c) > fmax for c in coeffs):
            return None
        out = []
        for start in range(0, len(coeffs), 16):
            batch = [_fp32_scalar(c) for c in coeffs[start:start + 16]]
            k = len(batch)
            c_arr = (ctypes.c_float * k)(*batch)
            b_arr = (ctypes.c_double * (k * 3))()
            self.lib.fused_multi_trial_rounded_dot(
                self.master_cpu.data_ptr(),
                self.task_cpu.data_ptr(),
                self.safety_cpu.data_ptr(),
                self.weight_bf16_cpu.data_ptr(),
                self.total_numel,
                c_arr,
                k,
                b_arr,
            )
            for j in range(k):
                out.append((b_arr[j * 3], b_arr[j * 3 + 1], b_arr[j * 3 + 2]))
        return out

    def _eval_reference_cpu(self, coeff):
        bounds = self._eval_many_bounds([coeff])
        if bounds is None:
            return float("nan")
        lo, hi, mg = bounds[0]
        return lo

    @torch.no_grad()
    def recompute_safety_stats(self):
        """Recompute (dot_before, norm_s, dot0, dot0_mag) after an on-demand conflict refresh."""
        stats = (ctypes.c_double * 4)()
        self.lib.cpu_recompute_safety_stats(
            self.master_cpu.data_ptr(),
            self.task_cpu.data_ptr(),
            self.safety_cpu.data_ptr(),
            self.weight_bf16_cpu.data_ptr(),
            self.total_numel,
            stats,
        )
        self._last_stage_stats = (stats[0], stats[1], stats[2], stats[3])
        return self._last_stage_stats

    @torch.no_grad()
    def project_raw_gradient(self, method, *, rho=1.0, rank=10):
        """Same-footing CPU-fused projection for SafeGrad and SPF baselines."""
        pair = (ctypes.c_double * 2)()
        ok = self.lib.cpu_dot_and_norm(
            self.task_cpu.data_ptr(), self.safety_cpu.data_ptr(), self.total_numel, pair,
        )
        dot, norm = pair[0], pair[1]
        if not ok or not math.isfinite(dot) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite task/safety gradient dot product.")
        if method == "safegrad":
            scale = rho + (-dot / norm if dot < 0 else 0.0)
            self.lib.cpu_axpy_inplace(
                self.task_cpu.data_ptr(), self.safety_cpu.data_ptr(), self.total_numel, float(scale),
            )
        elif method == "spf" and dot < 0:
            for name, p in self.parameters.items():
                off, n = self.offsets[name]
                rows = p.shape[0]
                cols = n // rows
                task_mat = self.task_cpu[off:off + n].to(self.device).view(rows, cols)
                dir_mat = self.safety_cpu[off:off + n].to(self.device).view(rows, cols)
                k = min(rank, rows, cols)
                if cols == 1:
                    length = torch.linalg.vector_norm(dir_mat)
                    scale = torch.where(length > 0, length, 1.0)
                    basis = dir_mat / scale
                else:
                    basis, _, _ = torch.svd_lowrank(dir_mat, q=k, niter=2)
                task_mat.addmm_(basis, basis.T @ task_mat, beta=1.0, alpha=-1.0)
                self.task_cpu[off:off + n].copy_(task_mat.view(-1), non_blocking=False)
        return dict(conflict=dot < 0, raw_gradient_dot=dot)

    @torch.no_grad()
    def stage(self, step, *, with_safety=True):
        stats = (ctypes.c_double * 4)()
        ok = self.lib.fused_safeadamw_stage(
            self.master_cpu.data_ptr(),
            self.first_cpu.data_ptr(),
            self.second_cpu.data_ptr(),
            self.task_cpu.data_ptr(),
            self.safety_cpu.data_ptr() if with_safety else 0,
            self.weight_bf16_cpu.data_ptr(),
            self.total_numel,
            int(step),
            0.9, 0.999, 1e-8, float(self.weight_decay), float(self.lr),
            stats,
        )
        if not ok:
            raise FloatingPointError("Nonfinite AdamW update or safety gradient.")
        self._last_stage_stats = (stats[0], stats[1], stats[2], stats[3])

    def _eval_many_sep(self, coeffs, *, stride=1):
        """Evaluate exact (delta + safety * c) + master matching commit(), with optional striding."""
        fmax = torch.finfo(torch.float32).max
        if any(not math.isfinite(c) or abs(c) > fmax for c in coeffs):
            return None
        out = []
        for start in range(0, len(coeffs), 16):
            batch = [_fp32_scalar(c) for c in coeffs[start:start + 16]]
            k = len(batch)
            c_arr = (ctypes.c_float * k)(*batch)
            b_arr = (ctypes.c_double * (k * 2))()
            self.lib.fused_multi_trial_rounded_dot_sep(
                self.master_cpu.data_ptr(),
                self.task_cpu.data_ptr(),
                self.safety_cpu.data_ptr(),
                self.weight_bf16_cpu.data_ptr(),
                self.total_numel,
                int(stride),
                c_arr,
                k,
                b_arr,
            )
            for j in range(k):
                out.append((b_arr[j * 2], b_arr[j * 2 + 1]))
        return out

    def _certify_sep(self, dot_val, mag):
        if not math.isfinite(dot_val) or not math.isfinite(mag):
            return None
        if not mag:
            return 0.0
        margin = self.roundoff * mag
        if dot_val > margin:
            return dot_val
        if dot_val < -margin:
            return dot_val
        return None

    @torch.no_grad()
    def certify(self):
        dot, norm, dot0, dot0_mag = self._last_stage_stats
        if not math.isfinite(dot) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite SafeAdamW direction.")
        nominal = -dot / norm if dot < 0 else 0.0
        coefficient = nominal
        repairs = 0
        sampled_accepted = False

        if coefficient == 0.0:
            actual_dot = self._certify_sep(dot0, dot0_mag)
            if actual_dot is None:
                actual_dot = dot0
        else:
            fmax = torch.finfo(torch.float32).max
            ulp = math.ulp(nominal)
            stride = 251 if self.total_numel >= 1 << 20 else 1
            sample_mults = (1.0, 1.01, 1.03, 1.07, 1.15, 1.25, 1.4, 1.7, 2.2, 3.0, 4.5, 8.0)
            s_trials = [nominal] + [
                c for m in sample_mults[1:]
                if math.isfinite(c := max(nominal * m, nominal + ulp * m)) and c <= fmax
            ]
            s_res = self._eval_many_sep(s_trials, stride=stride)
            c_est = None
            if s_res is not None and s_res[0][0] < 0:
                s_dots = [d * stride for d, _ in s_res]
                tol_est = 0.05 * max(abs(dot), abs(s_dots[0])) if self.bounded_repair else 0.0
                target_dot = 0.45 * tol_est
                for idx in range(len(s_trials) - 1):
                    d0, d1 = s_dots[idx], s_dots[idx + 1]
                    if d0 < target_dot <= d1 and d1 > d0:
                        frac = (target_dot - d0) / (d1 - d0)
                        c_est = s_trials[idx] + frac * (s_trials[idx + 1] - s_trials[idx])
                        break
                if c_est is None:
                    for c_val, d_val in zip(s_trials[1:], s_dots[1:]):
                        if d_val >= 0:
                            c_est = c_val
                            break

            if c_est is not None and c_est > nominal:
                span = c_est - nominal
                full_trials = [nominal]
                for frac in (0.92, 1.00, 1.12):
                    cand = nominal + span * frac
                    if math.isfinite(cand) and cand <= fmax:
                        full_trials.append(cand)
            else:
                full_trials = [nominal]

            res = self._eval_many_sep(full_trials, stride=1)
            if res is None:
                raise FloatingPointError("Nonfinite SafeAdamW candidate coefficient.")
            c0_cert = self._certify_sep(*res[0])
            actual_dot = res[0][0] if c0_cert is None else c0_cert
            if not math.isfinite(actual_dot):
                raise FloatingPointError("Nonfinite rounded SafeAdamW update.")

            if actual_dot < 0:
                tolerance = 0.05 * max(abs(dot), abs(actual_dot)) if self.bounded_repair else 0.0
                best_c = best_dot = None
                lo_c = nominal
                hi_c = None
                for c_val, pair in zip(full_trials[1:], res[1:]):
                    val = self._certify_sep(*pair)
                    if val is None:
                        val = pair[0]
                    if math.isfinite(val) and val >= 0:
                        hi_c = c_val
                        best_c, best_dot = c_val, val
                        break
                    elif math.isfinite(val):
                        lo_c = c_val
                if best_c is not None and (not self.bounded_repair or best_dot <= tolerance):
                    coefficient, actual_dot, repairs = best_c, best_dot, 1
                    sampled_accepted = True
                elif best_c is not None and hi_c is not None:
                    step_c = (hi_c - lo_c) / 5.0
                    probes = [lo_c + step_c * i for i in range(1, 5)]
                    p_res = self._eval_many_sep(probes, stride=1)
                    repairs = 2
                    for c_val, pair in zip(probes, p_res):
                        val = self._certify_sep(*pair)
                        if val is None:
                            val = pair[0]
                        if math.isfinite(val) and val >= 0:
                            best_c, best_dot = c_val, val
                            break
                    coefficient, actual_dot = best_c, best_dot
                    sampled_accepted = True

        if actual_dot < 0:
            base = max(-actual_dot / norm if norm > 0 else 0.0, nominal * 1e-6, math.ulp(nominal))
            scales = (1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0, 1024.0)
            shift = base
            lo_c = nominal
            hi_c = None
            best_c = best_dot = None
            fmax = torch.finfo(torch.float32).max
            for _ in range(8):
                trials = [nominal + shift * s for s in scales if math.isfinite(nominal + shift * s) and nominal + shift * s <= fmax]
                if not trials:
                    break
                p_res = self._eval_many_sep(trials, stride=1)
                repairs += 1
                for c_val, pair in zip(trials, p_res):
                    val = self._certify_sep(*pair)
                    if val is None:
                        val = pair[0]
                    if math.isfinite(val) and val >= 0:
                        hi_c = c_val
                        best_c, best_dot = c_val, val
                        break
                    elif math.isfinite(val):
                        lo_c = c_val
                if hi_c is not None:
                    break
                shift *= 2048.0
            if best_c is None:
                raise FloatingPointError("Could not represent a feasible SafeAdamW update.")
            for _ in range(2):
                step_c = (hi_c - lo_c) / 9.0
                if step_c == 0.0:
                    break
                probes = [lo_c + step_c * i for i in range(1, 9)]
                p_res = self._eval_many_sep(probes, stride=1)
                repairs += 1
                for c_val, pair in zip(probes, p_res):
                    val = self._certify_sep(*pair)
                    if val is None:
                        val = pair[0]
                    if math.isfinite(val) and val >= 0:
                        hi_c = c_val
                        best_c, best_dot = c_val, val
                        break
                    elif math.isfinite(val):
                        lo_c = c_val
            coefficient, actual_dot = best_c, best_dot

        if not math.isfinite(actual_dot) or actual_dot < 0:
            raise FloatingPointError("The rounded SafeAdamW update is not feasible.")
        return coefficient, dict(
            conflict=dot < 0,
            dot_before=dot,
            dot_after=actual_dot,
            rounding_projection_attempts=repairs,
            coefficient=coefficient,
            sampled_proposal_accepted=sampled_accepted,
            triton_rounding_search=False,
            cpu_fused_multi_trial=True,
        )

    @torch.no_grad()
    def commit(self, coefficient=0.0, *, with_safety=True):
        """Commit FP32 master + BF16 weights chunk-by-chunk, overlapping CPU commit with H2D copy."""
        coeff_f32 = _fp32_scalar(coefficient) if (with_safety and coefficient != 0.0) else 0.0
        m_ptr = self.master_cpu.data_ptr()
        d_ptr = self.task_cpu.data_ptr()
        s_ptr = self.safety_cpu.data_ptr() if (with_safety and coeff_f32 != 0.0) else 0
        w_ptr = self.weight_bf16_cpu.data_ptr()

        batch_params = []
        batch_start = 0
        batch_count = 0
        target_chunk = 128 * 1024 * 1024
        changed_total = 0

        def flush_batch(start_off, count, items):
            nonlocal changed_total
            changed_total += self.lib.fused_safeadamw_commit_chunk(
                m_ptr + start_off * 4,
                d_ptr + start_off * 4,
                0 if not s_ptr else s_ptr + start_off * 4,
                w_ptr + start_off * 2,
                count,
                coeff_f32,
            )
            with torch.cuda.stream(self.h2d_stream):
                for p, off, n in items:
                    p.detach().view(-1).copy_(self.weight_bf16_cpu[off:off + n], non_blocking=True)

        for name, p in self.parameters.items():
            off, n = self.offsets[name]
            if not batch_params:
                batch_start = off
            batch_params.append((p, off, n))
            batch_count += n
            if batch_count >= target_chunk:
                flush_batch(batch_start, batch_count, batch_params)
                batch_params = []
                batch_count = 0
        if batch_params:
            flush_batch(batch_start, batch_count, batch_params)

        torch.cuda.current_stream(self.device).wait_stream(self.h2d_stream)
        return changed_total
