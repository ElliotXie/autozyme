"""Lazy-imported top-level Numba kernels and AVX-512 intrinsics for Pertpy E-distance.

Keeping `@intrinsic` and `@njit(cache=True)` definitions at module top level in a
lazy-imported submodule ensures deterministic Numba disk-cache hits across fresh
processes without importing NumPy/Numba/SciPy at `autozyme` import time.
"""
from __future__ import annotations

import ctypes
import functools
import os

import llvmlite.binding as _llvm
from llvmlite import ir
import numpy as np
from numba import config, njit, prange, types
from numba.extending import intrinsic

def _supports_avx512f():
    # LLVM aborts (before Python can catch an error) if the target cannot
    # lower rsqrt14. Treat custom targets conservatively, including .numba_config.
    if not _llvm.get_host_cpu_features().get("avx512f", False):
        return False
    if config.CPU_NAME or os.environ.get("NUMBA_CPU_NAME"):
        return False
    return all(not features or "-avx512f" not in features.lower()
               for features in (config.CPU_FEATURES, os.environ.get("NUMBA_CPU_FEATURES")))


HAS_AVX512F = _supports_avx512f()


@functools.lru_cache(maxsize=4)
def get_blas_addr(name: str) -> int:
    from scipy.linalg import cython_blas

    capsule = cython_blas.__pyx_capi__[name]
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype = ctypes.c_char_p
    get_name.argtypes = [ctypes.py_object]
    return int(get_ptr(capsule, get_name(capsule)))


@intrinsic
def _call_dgemm(typingctx, fn_addr_t, m_t, n_t, k_t, alpha_t, a_ptr_t, b_ptr_t, c_ptr_t):
    sig = types.void(
        types.int64, types.int32, types.int32, types.int32,
        types.float64, types.intp, types.intp, types.intp,
    )

    def codegen(context, builder, signature, args):
        fn_addr, m_val, n_val, k_val, alpha_val, a_ptr, b_ptr, c_ptr = args
        i8 = ir.IntType(8)
        i32 = ir.IntType(32)
        f64 = ir.DoubleType()
        i8p = ir.PointerType(i8)
        fn_ty = ir.FunctionType(ir.VoidType(), [i8p] * 13)
        fn_ptr = builder.inttoptr(fn_addr, ir.PointerType(fn_ty))

        def box(ty, val):
            p = builder.alloca(ty)
            builder.store(val, p)
            return builder.bitcast(p, i8p)

        ta_p = box(i8, ir.Constant(i8, 84))   # 'T'
        tb_p = box(i8, ir.Constant(i8, 78))   # 'N'
        m_p = box(i32, m_val)
        n_p = box(i32, n_val)
        k_p = box(i32, k_val)
        alpha_p = box(f64, alpha_val)
        beta_p = box(f64, ir.Constant(f64, 0.0))
        builder.call(fn_ptr, [
            ta_p, tb_p, m_p, n_p, k_p, alpha_p,
            builder.inttoptr(a_ptr, i8p), k_p,
            builder.inttoptr(b_ptr, i8p), k_p,
            beta_p,
            builder.inttoptr(c_ptr, i8p), m_p,
        ])
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _rect_rsqrt_f64(typingctx, c_ptr_t, na_ptr_t, nb_ptr_t, nrows_t, ncols_t, stride_t, cutoff_t):
    sig = types.Tuple((types.float64, types.float64))(
        types.intp, types.intp, types.intp, types.int64, types.int64, types.int64, types.float64
    )

    def codegen(context, builder, signature, args):
        c_ptr_i, na_ptr_i, nb_ptr_i, nrows_val, ncols_val, stride_val, cutoff_val = args
        f64 = ir.DoubleType()
        v8f64 = ir.VectorType(f64, 8)
        i64 = ir.IntType(64)
        i32 = ir.IntType(32)
        p_f64 = ir.PointerType(f64)
        p_v8 = ir.PointerType(v8f64)

        c_base = builder.inttoptr(c_ptr_i, p_f64)
        na_ptr = builder.inttoptr(na_ptr_i, p_f64)
        nb_ptr = builder.inttoptr(nb_ptr_i, p_f64)

        mod = builder.module
        rsqrt_fn = mod.globals.get("llvm.x86.avx512.rsqrt14.pd.512")
        if rsqrt_fn is None:
            rsqrt_fn = ir.Function(
                mod, ir.FunctionType(v8f64, [v8f64, v8f64, ir.IntType(8)]),
                name="llvm.x86.avx512.rsqrt14.pd.512",
            )
        fma_fn = mod.globals.get("llvm.fma.v8f64")
        if fma_fn is None:
            fma_fn = ir.Function(
                mod, ir.FunctionType(v8f64, [v8f64, v8f64, v8f64]),
                name="llvm.fma.v8f64",
            )

        def splat(val):
            v = ir.Constant(v8f64, ir.Undefined)
            v = builder.insert_element(v, val, ir.Constant(i32, 0))
            return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, 8), [0] * 8))

        safe_cut = builder.select(
            builder.fcmp_ordered(">", cutoff_val, ir.Constant(f64, 1e-300)),
            cutoff_val,
            ir.Constant(f64, 1e-300),
        )
        v_cut = splat(safe_cut)
        v_zero = ir.Constant(v8f64, [0.0] * 8)
        v_half = ir.Constant(v8f64, [-0.5] * 8)
        v_1p5 = ir.Constant(v8f64, [1.5] * 8)
        v_big = ir.Constant(v8f64, [1e300] * 8)
        all_mask = ir.Constant(ir.IntType(8), -1)

        r_p = builder.alloca(i64)
        c_p = builder.alloca(i64)
        acc0_p = builder.alloca(v8f64)
        acc1_p = builder.alloca(v8f64)
        min0_p = builder.alloca(v8f64)
        min1_p = builder.alloca(v8f64)
        builder.store(ir.Constant(i64, 0), r_p)
        builder.store(v_zero, acc0_p)
        builder.store(v_zero, acc1_p)
        builder.store(v_big, min0_p)
        builder.store(v_big, min1_p)

        n16 = builder.and_(ncols_val, ir.Constant(i64, ~15))
        n8 = builder.and_(ncols_val, ir.Constant(i64, ~7))

        bb_r_cond = builder.append_basic_block("r_cond")
        bb_r_body = builder.append_basic_block("r_body")
        bb_l16_cond = builder.append_basic_block("l16_cond")
        bb_l16_body = builder.append_basic_block("l16_body")
        bb_l8_cond = builder.append_basic_block("l8_cond")
        bb_l8_body = builder.append_basic_block("l8_body")
        bb_r_next = builder.append_basic_block("r_next")
        bb_done = builder.append_basic_block("done")

        v_na_p = builder.alloca(v8f64)
        row_c_p = builder.alloca(p_f64)

        builder.branch(bb_r_cond)

        builder.position_at_end(bb_r_cond)
        r_cur = builder.load(r_p)
        builder.cbranch(builder.icmp_signed("<", r_cur, nrows_val), bb_r_body, bb_done)

        builder.position_at_end(bb_r_body)
        na_val = builder.load(builder.gep(na_ptr, [r_cur]))
        builder.store(splat(na_val), v_na_p)
        builder.store(builder.gep(c_base, [builder.mul(r_cur, stride_val)]), row_c_p)
        builder.store(ir.Constant(i64, 0), c_p)
        builder.branch(bb_l16_cond)

        def emit_8(row_c, v_na, base_c, acc_p, m_p):
            p_c = builder.bitcast(builder.gep(row_c, [base_c]), p_v8)
            p_nb = builder.bitcast(builder.gep(nb_ptr, [base_c]), p_v8)
            sq = builder.fadd(builder.fadd(v_na, builder.load(p_nb, align=8)), builder.load(p_c, align=8))
            cur_m = builder.load(m_p)
            builder.store(builder.select(builder.fcmp_ordered("<", sq, cur_m), sq, cur_m), m_p)
            s = builder.select(builder.fcmp_ordered(">", sq, v_cut), sq, v_cut)
            r0 = builder.call(rsqrt_fn, [s, v_zero, all_mask])
            mh_s = builder.fmul(v_half, s)
            t1 = builder.call(fma_fn, [mh_s, builder.fmul(r0, r0), v_1p5])
            r1 = builder.fmul(r0, t1)
            t2 = builder.call(fma_fn, [mh_s, builder.fmul(r1, r1), v_1p5])
            r2 = builder.fmul(r1, t2)
            builder.store(builder.call(fma_fn, [s, r2, builder.load(acc_p)]), acc_p)

        builder.position_at_end(bb_l16_cond)
        c_cur = builder.load(c_p)
        builder.cbranch(builder.icmp_signed("<", c_cur, n16), bb_l16_body, bb_l8_cond)

        builder.position_at_end(bb_l16_body)
        rc = builder.load(row_c_p)
        vna = builder.load(v_na_p)
        emit_8(rc, vna, c_cur, acc0_p, min0_p)
        emit_8(rc, vna, builder.add(c_cur, ir.Constant(i64, 8)), acc1_p, min1_p)
        builder.store(builder.add(c_cur, ir.Constant(i64, 16)), c_p)
        builder.branch(bb_l16_cond)

        builder.position_at_end(bb_l8_cond)
        c_cur = builder.load(c_p)
        builder.cbranch(builder.icmp_signed("<", c_cur, n8), bb_l8_body, bb_r_next)

        builder.position_at_end(bb_l8_body)
        emit_8(builder.load(row_c_p), builder.load(v_na_p), c_cur, acc0_p, min0_p)
        builder.branch(bb_r_next)

        builder.position_at_end(bb_r_next)
        builder.store(builder.add(builder.load(r_p), ir.Constant(i64, 1)), r_p)
        builder.branch(bb_r_cond)

        builder.position_at_end(bb_done)
        v_tot = builder.fadd(builder.load(acc0_p), builder.load(acc1_p))
        vm0 = builder.load(min0_p)
        vm1 = builder.load(min1_p)
        v_min = builder.select(builder.fcmp_ordered("<", vm0, vm1), vm0, vm1)
        s_sum = ir.Constant(f64, 0.0)
        s_min = ir.Constant(f64, 1e300)
        for lane in range(8):
            li = ir.Constant(i32, lane)
            s_sum = builder.fadd(s_sum, builder.extract_element(v_tot, li))
            em = builder.extract_element(v_min, li)
            s_min = builder.select(builder.fcmp_ordered("<", em, s_min), em, s_min)

        return context.make_tuple(builder, sig.return_type, [s_sum, s_min])

    return sig, codegen


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def _reduce_rect_avx512(xa, xb, na_arr, nb_arr, c_buf, c_ptr, na_base, nb_base, i0, j0, n, r0, r1, c0, c1, cutoff):
    nr = r1 - r0
    nc = c1 - c0
    sub, min_sq = _rect_rsqrt_f64(
        c_ptr + (r0 * n + c0) * 8,
        na_base + (i0 + r0) * 8,
        nb_base + (j0 + c0) * 8,
        nr, nc, n, cutoff,
    )
    tail = c0 + (nc & ~7)
    if tail < c1:
        for r in range(r0, r1):
            na = na_arr[i0 + r]
            base = r * n
            for c in range(tail, c1):
                sq = na + nb_arr[j0 + c] + c_buf[base + c]
                if sq < min_sq:
                    min_sq = sq
                sub += np.sqrt(sq if sq > 0.0 else 0.0)
    if min_sq <= cutoff:
        k = xa.shape[1]
        sub = 0.0
        for r in range(r0, r1):
            na = na_arr[i0 + r]
            base = r * n
            row = 0.0
            for c in range(c0, c1):
                sq = na + nb_arr[j0 + c] + c_buf[base + c]
                if sq > cutoff:
                    row += np.sqrt(sq)
                else:
                    direct = 0.0
                    for d in range(k):
                        delta = xa[i0 + r, d] - xb[j0 + c, d]
                        direct += delta * delta
                    row += np.sqrt(direct)
            sub += row
    return sub


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def compute_worker_avx512(
    x, norms, width, cutoff, dgemm_addr,
    n_blocks, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, bi_start, bi_end, local_sums,
):
    n_total = x.shape[0]
    k = x.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 8
    x_base = x.ctypes.data
    norms_base = norms.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float64)
    c_ptr = c_buf.ctypes.data

    use_paired = (n_threads > 1 and bi_start == 0 and bi_end == n_blocks and n_blocks >= 2 * n_threads)
    half_b = n_blocks // 2
    n_paired_full = (half_b // n_threads) * n_threads if use_paired else 0

    task = 0
    for bi in range(bi_start, bi_end):
        row_mode = 3
        if n_threads == 1:
            row_mode = 1
        elif use_paired:
            if bi < n_paired_full:
                if bi % n_threads != tid:
                    continue
                row_mode = 1
            elif bi >= n_blocks - n_paired_full:
                mirror = n_blocks - 1 - bi
                if mirror % n_threads != tid:
                    continue
                row_mode = 1
            else:
                row_mode = 2

        i0 = bi * width
        i1 = i0 + width
        if i1 > n_total:
            i1 = n_total
        m = i1 - i0
        a_ptr = x_base + i0 * row_bytes
        is0 = blk_s0[bi]
        is1 = blk_s1[bi]
        for bj in range(bi, n_blocks):
            run_tile = (
                row_mode == 1
                or (row_mode == 2 and (bj - bi) % n_threads == tid)
                or (row_mode == 3 and task % n_threads == tid)
            )
            if run_tile:
                j0 = bj * width
                j1 = j0 + width
                if j1 > n_total:
                    j1 = n_total
                n = j1 - j0
                b_ptr = x_base + j0 * row_bytes
                _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
                js0 = blk_s0[bj]
                js1 = blk_s1[bj]
                if bi < bj and is1 - is0 == 1 and js1 - js0 == 1:
                    u = span_grp[is0]
                    v = span_grp[js0]
                    sub = _reduce_rect_avx512(
                        x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base, i0, j0, n, 0, m, 0, n, cutoff,
                    )
                    local_sums[u, v] += (2.0 if u == v else 1.0) * sub
                else:
                    for si in range(is0, is1):
                        u = span_grp[si]
                        r0 = span_lo[si]
                        r1 = span_hi[si]
                        for sj in range(js0, js1):
                            v = span_grp[sj]
                            if bi == bj and v < u:
                                continue
                            c0 = span_lo[sj]
                            c1 = span_hi[sj]
                            if bi == bj and u == v:
                                sub = 0.0
                                for r in range(r0, r1):
                                    cs = r + 1
                                    if cs < c1:
                                        sub += _reduce_rect_avx512(
                                            x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                                            i0, j0, n, r, r + 1, cs, c1, cutoff,
                                        )
                                local_sums[u, u] += 2.0 * sub
                            else:
                                sub = _reduce_rect_avx512(
                                    x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                                    i0, j0, n, r0, r1, c0, c1, cutoff,
                                )
                                local_sums[u, v] += (2.0 if u == v else 1.0) * sub
            task += 1


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def compute_worker_portable(
    x, norms, width, cutoff, dgemm_addr,
    n_blocks, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, bi_start, bi_end, local_sums,
):
    n_total = x.shape[0]
    k = x.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 8
    x_base = x.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float64)
    c_ptr = c_buf.ctypes.data

    use_paired = (n_threads > 1 and bi_start == 0 and bi_end == n_blocks and n_blocks >= 2 * n_threads)
    half_b = n_blocks // 2
    n_paired_full = (half_b // n_threads) * n_threads if use_paired else 0

    task = 0
    for bi in range(bi_start, bi_end):
        row_mode = 3
        if n_threads == 1:
            row_mode = 1
        elif use_paired:
            if bi < n_paired_full:
                if bi % n_threads != tid:
                    continue
                row_mode = 1
            elif bi >= n_blocks - n_paired_full:
                mirror = n_blocks - 1 - bi
                if mirror % n_threads != tid:
                    continue
                row_mode = 1
            else:
                row_mode = 2

        i0 = bi * width
        i1 = i0 + width
        if i1 > n_total:
            i1 = n_total
        m = i1 - i0
        a_ptr = x_base + i0 * row_bytes
        is0 = blk_s0[bi]
        is1 = blk_s1[bi]
        for bj in range(bi, n_blocks):
            run_tile = (
                row_mode == 1
                or (row_mode == 2 and (bj - bi) % n_threads == tid)
                or (row_mode == 3 and task % n_threads == tid)
            )
            if run_tile:
                j0 = bj * width
                j1 = j0 + width
                if j1 > n_total:
                    j1 = n_total
                n = j1 - j0
                b_ptr = x_base + j0 * row_bytes
                _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
                js0 = blk_s0[bj]
                js1 = blk_s1[bj]
                for si in range(is0, is1):
                    u = span_grp[si]
                    r0 = span_lo[si]
                    r1 = span_hi[si]
                    for sj in range(js0, js1):
                        v = span_grp[sj]
                        if bi == bj and v < u:
                            continue
                        c0 = span_lo[sj]
                        c1 = span_hi[sj]
                        sub = 0.0
                        is_diag_span = (bi == bj and u == v)
                        for r in range(r0, r1):
                            na = norms[i0 + r]
                            base = r * n
                            cs = r + 1 if is_diag_span else c0
                            row = 0.0
                            min_sq = 1e300
                            for c in range(cs, c1):
                                sq = na + norms[j0 + c] + c_buf[base + c]
                                if sq < min_sq:
                                    min_sq = sq
                                row += np.sqrt(sq if sq > 0.0 else 0.0)
                            if min_sq <= cutoff:
                                row = 0.0
                                for c in range(cs, c1):
                                    sq = na + norms[j0 + c] + c_buf[base + c]
                                    if sq > cutoff:
                                        row += np.sqrt(sq)
                                    else:
                                        direct = 0.0
                                        for d in range(k):
                                            delta = x[i0 + r, d] - x[j0 + c, d]
                                            direct += delta * delta
                                        row += np.sqrt(direct)
                            sub += row
                        local_sums[u, v] += (2.0 if u == v else 1.0) * sub
            task += 1


@njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def pair_kernel(x, norms, starts, left, right, ends, width, cutoff):
    totals = np.empty(ends[-1])
    for tile in prange(len(totals)):
        idx = np.int64(tile)
        pair = np.searchsorted(ends, idx, side="right")
        offset = idx - (ends[pair - 1] if pair else 0)
        u, v = left[pair], right[pair]
        ny = (starts[v + 1] - starts[v] + width - 1) // width
        i = starts[u] + offset // ny * width
        j = starts[v] + offset % ny * width
        if u == v and j < i:
            totals[idx] = 0.0
            continue
        a = x[i:min(i + width, starts[u + 1])]
        b = x[j:min(j + width, starts[v + 1])]
        gram = a @ b.T
        subtotal = 0.0
        for r in range(len(a)):
            norm = norms[i + r]
            row = 0.0
            near = 0
            for c in range(len(b)):
                sq = norm + norms[j + c] - 2.0 * gram[r, c]
                near += int(sq <= cutoff)
                row += np.sqrt(sq if sq > cutoff else 0.0)
            if near:
                for c in range(len(b)):
                    if norm + norms[j + c] - 2.0 * gram[r, c] <= cutoff:
                        direct = 0.0
                        for k in range(x.shape[1]):
                            delta = a[r, k] - b[c, k]
                            direct += delta * delta
                        row += np.sqrt(direct)
            subtotal += row
        totals[idx] = subtotal * (2 if u == v and i != j else 1)
    return totals


@njit(cache=True, parallel=True, fastmath={"reassoc", "contract"})
def direct_kernel(x, y, workers):
    m, n = len(x), len(y)
    xx = np.empty(m)
    yy = np.empty(n)
    peak = 0.0
    for i in range(m + n):
        sqnorm = 0.0
        arow = x[i] if i < m else y[i - m]
        for k in range(len(arow)):
            sqnorm += arow[k] * arow[k]
        if i < m:
            xx[i] = sqnorm
        else:
            yy[i - m] = sqnorm
        peak = max(peak, sqnorm)
    cutoff = peak * (x.shape[1] + 2) * 6e-14
    totals = np.empty(workers)
    for task in prange(workers):
        t = np.int64(task)
        value = 0.0
        for part in range(3):
            a = x if part != 2 else y
            b = y if part != 1 else x
            aa = xx if part != 2 else yy
            bb = yy if part != 1 else xx
            first = len(a) * t // workers
            end = len(a) * (t + 1) // workers
            if end == first:
                continue
            gram = a[first:end] @ b.T
            subtotal = 0.0
            for i in range(first, end):
                row = 0.0
                start = 0 if part == 0 else i + 1
                near = 0
                for j in range(start, len(b)):
                    sq = aa[i] + bb[j] - 2 * gram[i - first, j]
                    near += int(sq <= cutoff)
                    row += np.sqrt(sq if sq > cutoff else 0.0)
                if near:
                    for j in range(start, len(b)):
                        if aa[i] + bb[j] - 2 * gram[i - first, j] <= cutoff:
                            direct = 0.0
                            for k in range(a.shape[1]):
                                d = a[i, k] - b[j, k]
                                direct += d * d
                            row += np.sqrt(direct)
                subtotal += row
            value += (subtotal if part == 0 else -subtotal) / (len(a) * len(b))
        totals[t] = value
    total = 0.0
    for item in totals:
        total += item
    return 2 * total


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def compute_sp_worker_avx512(
    xs, norms_s, xp, norms_p, width, cutoff, dgemm_addr,
    n_blocks_p, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, out_a,
):
    ns = xs.shape[0]
    np_ = xp.shape[0]
    k = xs.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 8
    xs_base = xs.ctypes.data
    xp_base = xp.ctypes.data
    ns_base = norms_s.ctypes.data
    np_base = norms_p.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float64)
    c_ptr = c_buf.ctypes.data
    n_blocks_s = (ns + width - 1) // width

    for bi in range(tid, n_blocks_s, n_threads):
        i0 = bi * width
        i1 = i0 + width
        if i1 > ns:
            i1 = ns
        m = i1 - i0
        a_ptr = xs_base + i0 * row_bytes
        for bj in range(n_blocks_p):
            j0 = bj * width
            j1 = j0 + width
            if j1 > np_:
                j1 = np_
            n = j1 - j0
            b_ptr = xp_base + j0 * row_bytes
            _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
            js0 = blk_s0[bj]
            js1 = blk_s1[bj]
            for sj in range(js0, js1):
                v = span_grp[sj]
                c0 = span_lo[sj]
                c1 = span_hi[sj]
                for r in range(m):
                    out_a[i0 + r, v] += _reduce_rect_avx512(
                        xs, xp, norms_s, norms_p, c_buf, c_ptr, ns_base, np_base,
                        i0, j0, n, r, r + 1, c0, c1, cutoff,
                    )


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def compute_sp_worker_portable(
    xs, norms_s, xp, norms_p, width, cutoff, dgemm_addr,
    n_blocks_p, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, out_a,
):
    ns = xs.shape[0]
    np_ = xp.shape[0]
    k = xs.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 8
    xs_base = xs.ctypes.data
    xp_base = xp.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float64)
    c_ptr = c_buf.ctypes.data
    n_blocks_s = (ns + width - 1) // width

    for bi in range(tid, n_blocks_s, n_threads):
        i0 = bi * width
        i1 = i0 + width
        if i1 > ns:
            i1 = ns
        m = i1 - i0
        a_ptr = xs_base + i0 * row_bytes
        for bj in range(n_blocks_p):
            j0 = bj * width
            j1 = j0 + width
            if j1 > np_:
                j1 = np_
            n = j1 - j0
            b_ptr = xp_base + j0 * row_bytes
            _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
            js0 = blk_s0[bj]
            js1 = blk_s1[bj]
            for sj in range(js0, js1):
                v = span_grp[sj]
                c0 = span_lo[sj]
                c1 = span_hi[sj]
                for r in range(m):
                    na = norms_s[i0 + r]
                    base = r * n
                    row = 0.0
                    min_sq = 1e300
                    for c in range(c0, c1):
                        sq = na + norms_p[j0 + c] + c_buf[base + c]
                        if sq < min_sq:
                            min_sq = sq
                        row += np.sqrt(sq if sq > 0.0 else 0.0)
                    if min_sq <= cutoff:
                        row = 0.0
                        for c in range(c0, c1):
                            sq = na + norms_p[j0 + c] + c_buf[base + c]
                            if sq > cutoff:
                                row += np.sqrt(sq)
                            else:
                                direct = 0.0
                                for d in range(k):
                                    delta = xs[i0 + r, d] - xp[j0 + c, d]
                                    direct += delta * delta
                                row += np.sqrt(direct)
                    out_a[i0 + r, v] += row
