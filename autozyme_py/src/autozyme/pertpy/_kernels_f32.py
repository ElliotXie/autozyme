"""Lazy-imported native float32 SGEMM + AVX-512 <16 x float> kernels for Pertpy E-distance.

Isolated in its own submodule so float64 workloads pay zero import or JIT overhead.
"""
from __future__ import annotations

from llvmlite import ir
import numpy as np
from numba import njit, types
from numba.extending import intrinsic

from ._kernels import HAS_AVX512F, get_blas_addr


@intrinsic
def _call_sgemm(typingctx, fn_addr_t, m_t, n_t, k_t, alpha_t, a_ptr_t, b_ptr_t, c_ptr_t):
    sig = types.void(
        types.int64, types.int32, types.int32, types.int32,
        types.float32, types.intp, types.intp, types.intp,
    )

    def codegen(context, builder, signature, args):
        fn_addr, m_val, n_val, k_val, alpha_val, a_ptr, b_ptr, c_ptr = args
        i8 = ir.IntType(8)
        i32 = ir.IntType(32)
        f32 = ir.FloatType()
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
        alpha_p = box(f32, alpha_val)
        beta_p = box(f32, ir.Constant(f32, 0.0))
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
def _rect_sqrt_f32_from_c32(typingctx, c_ptr_t, na_ptr_t, nb_ptr_t, nrows_t, ncols_t, stride_t, cutoff_t):
    """Exact IEEE float32 vsqrtps on float64-accumulated squared distances (zero cancellation, zero rsqrt bias)."""
    sig = types.Tuple((types.float64, types.float64))(
        types.intp, types.intp, types.intp, types.int64, types.int64, types.int64, types.float64
    )

    def codegen(context, builder, signature, args):
        c_ptr_i, na_ptr_i, nb_ptr_i, nrows_val, ncols_val, stride_val, cutoff_val = args
        f32 = ir.FloatType()
        f64 = ir.DoubleType()
        v8f32 = ir.VectorType(f32, 8)
        v16f32 = ir.VectorType(f32, 16)
        v8f64 = ir.VectorType(f64, 8)
        i64 = ir.IntType(64)
        i32 = ir.IntType(32)
        p_f32 = ir.PointerType(f32)
        p_f64 = ir.PointerType(f64)
        p_v16f32 = ir.PointerType(v16f32)
        p_v8f64 = ir.PointerType(v8f64)

        c_base = builder.inttoptr(c_ptr_i, p_f32)
        na_ptr = builder.inttoptr(na_ptr_i, p_f64)
        nb_ptr = builder.inttoptr(nb_ptr_i, p_f64)

        mod = builder.module
        sqrt16_fn = mod.globals.get("llvm.sqrt.v16f32")
        if sqrt16_fn is None:
            sqrt16_fn = ir.Function(mod, ir.FunctionType(v16f32, [v16f32]), name="llvm.sqrt.v16f32")

        def splat8(val):
            v = ir.Constant(v8f64, ir.Undefined)
            v = builder.insert_element(v, val, ir.Constant(i32, 0))
            return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, 8), [0] * 8))

        v_zero64 = ir.Constant(v8f64, [0.0] * 8)
        v_zero32 = ir.Constant(v16f32, [0.0] * 16)
        v_big64 = ir.Constant(v8f64, [1e300] * 8)
        lo_mask = ir.Constant(ir.VectorType(i32, 8), list(range(8)))
        hi_mask = ir.Constant(ir.VectorType(i32, 8), list(range(8, 16)))
        concat_mask = ir.Constant(ir.VectorType(i32, 16), list(range(16)))

        r_p = builder.alloca(i64)
        c_p = builder.alloca(i64)
        acc_lo_p = builder.alloca(v8f64)
        acc_hi_p = builder.alloca(v8f64)
        min_lo_p = builder.alloca(v8f64)
        min_hi_p = builder.alloca(v8f64)
        builder.store(ir.Constant(i64, 0), r_p)
        builder.store(v_zero64, acc_lo_p)
        builder.store(v_zero64, acc_hi_p)
        builder.store(v_big64, min_lo_p)
        builder.store(v_big64, min_hi_p)

        n16 = builder.and_(ncols_val, ir.Constant(i64, ~15))

        bb_r_cond = builder.append_basic_block("r_cond")
        bb_r_body = builder.append_basic_block("r_body")
        bb_l16_cond = builder.append_basic_block("l16_cond")
        bb_l16_body = builder.append_basic_block("l16_body")
        bb_r_next = builder.append_basic_block("r_next")
        bb_done = builder.append_basic_block("done")

        v_na_p = builder.alloca(v8f64)
        row_c_p = builder.alloca(p_f32)

        builder.branch(bb_r_cond)

        builder.position_at_end(bb_r_cond)
        r_cur = builder.load(r_p)
        builder.cbranch(builder.icmp_signed("<", r_cur, nrows_val), bb_r_body, bb_done)

        builder.position_at_end(bb_r_body)
        na_val = builder.load(builder.gep(na_ptr, [r_cur]))
        builder.store(splat8(na_val), v_na_p)
        builder.store(builder.gep(c_base, [builder.mul(r_cur, stride_val)]), row_c_p)
        builder.store(ir.Constant(i64, 0), c_p)
        builder.branch(bb_l16_cond)

        builder.position_at_end(bb_l16_cond)
        c_cur = builder.load(c_p)
        builder.cbranch(builder.icmp_signed("<", c_cur, n16), bb_l16_body, bb_r_next)

        builder.position_at_end(bb_l16_body)
        rc = builder.load(row_c_p)
        vna = builder.load(v_na_p)
        c16 = builder.load(builder.bitcast(builder.gep(rc, [c_cur]), p_v16f32), align=4)
        c_lo = builder.fpext(builder.shuffle_vector(c16, c16, lo_mask), v8f64)
        c_hi = builder.fpext(builder.shuffle_vector(c16, c16, hi_mask), v8f64)
        nb_lo = builder.load(builder.bitcast(builder.gep(nb_ptr, [c_cur]), p_v8f64), align=8)
        nb_hi = builder.load(
            builder.bitcast(builder.gep(nb_ptr, [builder.add(c_cur, ir.Constant(i64, 8))]), p_v8f64), align=8
        )
        sq_lo = builder.fadd(builder.fadd(vna, nb_lo), c_lo)
        sq_hi = builder.fadd(builder.fadd(vna, nb_hi), c_hi)

        mlo = builder.load(min_lo_p)
        mhi = builder.load(min_hi_p)
        builder.store(builder.select(builder.fcmp_ordered("<", sq_lo, mlo), sq_lo, mlo), min_lo_p)
        builder.store(builder.select(builder.fcmp_ordered("<", sq_hi, mhi), sq_hi, mhi), min_hi_p)

        s_lo32 = builder.fptrunc(sq_lo, v8f32)
        s_hi32 = builder.fptrunc(sq_hi, v8f32)
        s16 = builder.shuffle_vector(s_lo32, s_hi32, concat_mask)
        s16_pos = builder.select(builder.fcmp_ordered(">", s16, v_zero32), s16, v_zero32)
        d16 = builder.call(sqrt16_fn, [s16_pos])
        d_lo = builder.fpext(builder.shuffle_vector(d16, d16, lo_mask), v8f64)
        d_hi = builder.fpext(builder.shuffle_vector(d16, d16, hi_mask), v8f64)
        builder.store(builder.fadd(builder.load(acc_lo_p), d_lo), acc_lo_p)
        builder.store(builder.fadd(builder.load(acc_hi_p), d_hi), acc_hi_p)
        builder.store(builder.add(c_cur, ir.Constant(i64, 16)), c_p)
        builder.branch(bb_l16_cond)

        builder.position_at_end(bb_r_next)
        builder.store(builder.add(builder.load(r_p), ir.Constant(i64, 1)), r_p)
        builder.branch(bb_r_cond)

        builder.position_at_end(bb_done)
        v_tot = builder.fadd(builder.load(acc_lo_p), builder.load(acc_hi_p))
        mlo = builder.load(min_lo_p)
        mhi = builder.load(min_hi_p)
        v_min = builder.select(builder.fcmp_ordered("<", mlo, mhi), mlo, mhi)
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
def _reduce_rect_f32_avx512(xa, xb, na_arr, nb_arr, c_buf, c_ptr, na_base, nb_base, i0, j0, n, r0, r1, c0, c1, cutoff):
    nr = r1 - r0
    nc = c1 - c0
    sub, min_sq = _rect_sqrt_f32_from_c32(
        c_ptr + (r0 * n + c0) * 4,
        na_base + (i0 + r0) * 8,
        nb_base + (j0 + c0) * 8,
        nr, nc, n, cutoff,
    )
    tail = c0 + (nc & ~15)
    if tail < c1:
        for r in range(r0, r1):
            na = na_arr[i0 + r]
            base = r * n
            for c in range(tail, c1):
                sq = na + nb_arr[j0 + c] + np.float64(c_buf[base + c])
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
                sq = na + nb_arr[j0 + c] + np.float64(c_buf[base + c])
                if sq > cutoff:
                    row += np.sqrt(sq)
                else:
                    direct = 0.0
                    for d in range(k):
                        delta = np.float64(xa[i0 + r, d]) - np.float64(xb[j0 + c, d])
                        direct += delta * delta
                    row += np.sqrt(direct)
            sub += row
    return sub


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def compute_worker_f32_avx512(
    x, norms, width, cutoff, sgemm_addr,
    n_blocks, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, bi_start, bi_end, local_sums,
):
    n_total = x.shape[0]
    k = x.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 4
    x_base = x.ctypes.data
    norms_base = norms.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float32)
    c_ptr = c_buf.ctypes.data
    alpha32 = np.float32(-2.0)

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
                _call_sgemm(sgemm_addr, np.int32(n), np.int32(m), k32, alpha32, b_ptr, a_ptr, c_ptr)
                js0 = blk_s0[bj]
                js1 = blk_s1[bj]
                if bi < bj and is1 - is0 == 1 and js1 - js0 == 1:
                    u = span_grp[is0]
                    v = span_grp[js0]
                    sub = _reduce_rect_f32_avx512(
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
                                        sub += _reduce_rect_f32_avx512(
                                            x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                                            i0, j0, n, r, r + 1, cs, c1, cutoff,
                                        )
                                local_sums[u, u] += 2.0 * sub
                            else:
                                sub = _reduce_rect_f32_avx512(
                                    x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                                    i0, j0, n, r0, r1, c0, c1, cutoff,
                                )
                                local_sums[u, v] += (2.0 if u == v else 1.0) * sub
            task += 1


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def compute_worker_f32_portable(
    x, norms, width, cutoff, sgemm_addr,
    n_blocks, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, bi_start, bi_end, local_sums,
):
    n_total = x.shape[0]
    k = x.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 4
    x_base = x.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float32)
    c_ptr = c_buf.ctypes.data
    alpha32 = np.float32(-2.0)
    zero32 = np.float32(0.0)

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
                _call_sgemm(sgemm_addr, np.int32(n), np.int32(m), k32, alpha32, b_ptr, a_ptr, c_ptr)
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
                                sq = na + norms[j0 + c] + np.float64(c_buf[base + c])
                                if sq < min_sq:
                                    min_sq = sq
                                row += np.sqrt(sq if sq > 0.0 else 0.0)
                            if min_sq <= cutoff:
                                row = 0.0
                                for c in range(cs, c1):
                                    sq = na + norms[j0 + c] + np.float64(c_buf[base + c])
                                    if sq > cutoff:
                                        row += np.sqrt(sq)
                                    else:
                                        direct = 0.0
                                        for d in range(k):
                                            delta = np.float64(x[i0 + r, d]) - np.float64(x[j0 + c, d])
                                            direct += delta * delta
                                        row += np.sqrt(direct)
                            sub += row
                        local_sums[u, v] += (2.0 if u == v else 1.0) * sub
            task += 1
