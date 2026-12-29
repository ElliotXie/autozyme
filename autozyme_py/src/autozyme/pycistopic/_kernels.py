"""Top-level disk-cached Numba kernels for `autozyme.pycistopic`.

All `@njit(cache=True, nogil=True)` kernels live at module top level (avoiding
closure-cell cache misses per contract-fuzz Rule 20) and never use
`parallel=True` (avoiding GNU OpenMP fork-safety hazards while releasing the
GIL for outer Python ThreadPoolExecutor model parallelism).
"""
from __future__ import annotations

import math
import os
import numpy as np

try:
    from numba import njit, uintp, uint32, uint64, types
    from numba.extending import intrinsic
except ImportError:  # pragma: no cover
    njit = None  # type: ignore[assignment]
    uintp = int  # type: ignore[assignment]
    uint32 = int  # type: ignore[assignment]
    uint64 = int  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    intrinsic = None  # type: ignore[assignment]

try:
    from llvmlite import ir as _llvm_ir
except ImportError:  # pragma: no cover
    _llvm_ir = None

_HAS_LLVM = njit is not None and intrinsic is not None and _llvm_ir is not None


def _supports_zmm() -> bool:
    """Only emit x86 intrinsics for a verified native Numba target."""
    if not _HAS_LLVM:
        return False
    try:
        from llvmlite import binding
        from numba.core import config

        # Host features alone cannot certify a custom LLVM target. A lowering
        # failure aborts the process before Python can catch a warmup error.
        if config.CPU_NAME is not None or config.CPU_FEATURES is not None:
            return False
        return (binding.get_process_triple().split("-")[0] == "x86_64"
                and bool(binding.get_host_cpu_features().get("avx512f", False)))
    except Exception:
        return False


HAS_ZMM_SIMD = _supports_zmm()


def _make_doc_loop_f32_intrinsic(
    widths: tuple[int, ...],
    k12_fast: bool = False,
    fma_r: bool = False,
    hoist_step: bool = True,
    optimistic: bool = False,
):
    """Build an N-model speculative `c_dec`/`c_inc` anti-sink + `kaddd` LLVM vector doc-loop.

    - Speculative 1-cycle `vblendmps` (`c_d = select(m_z0, cdec_phi, c_phi)`,
      `c_n = select(m_zn, c_inc_d, c_d)`, `cdec_n = select(m_zn, c_d, c_dec_d)`)
    - Runtime `one_u16 = 1` lowers `gt + 1` to pure-`k` `kaddd` (zero `k->GPR->k` crossing)
    - Cold-path `sink_p` anchor prevents LLVM from sinking `c_inc_d` or folding `vmulps {%k}`
    - Runtime `k3`/`k7` masks emit 3-permute `vaddps {%k3}/{%k7}` when `k12_fast=True`
    - When `optimistic=True` (used for pair/quad), updates state in-place before `bb_fb`
      and records `out_m_p` for undo on the 0.05% fallback path, freeing all duplicate
      pre-token ZMM registers (`zmm=0` spills on `pair_zmm_8_12`!).
    """
    ir = _llvm_ir
    n_models = len(widths)
    f32 = ir.FloatType()
    i8 = ir.IntType(8)
    i16 = ir.IntType(16)
    i32 = ir.IntType(32)
    i64 = ir.IntType(64)

    p_t = types.intp
    # Per model (8 args): zs_p, nzw_p, nda_p, inv_p, stp_p, c_p, cdec_p, km_v
    # Tail (8 args): out_m_p, sink_p, k3_u16, k7_u16, one_u16, n_len, tol_s, one_s
    m_sig = (p_t, p_t, p_t, p_t, p_t, p_t, p_t, types.int32)

    def _impl(typingctx, *arg_types):
        sig = types.int64(
            p_t, p_t,
            *(m_sig * n_models),
            p_t, p_t, types.uint16, types.uint16, types.uint16, types.int64, types.float32, types.float32,
        )

        def codegen(context, builder, signature, args):
            ws_p = builder.inttoptr(args[0], i32.as_pointer())
            rands32_p = builder.inttoptr(args[1], f32.as_pointer())
            models = []
            for m in range(n_models):
                raw = args[2 + 8 * m : 2 + 8 * (m + 1)]
                zs_elem_ty = ir.IntType(widths[m])
                models.append((
                    builder.inttoptr(raw[0], zs_elem_ty.as_pointer()),
                    builder.inttoptr(raw[1], f32.as_pointer()),
                    builder.inttoptr(raw[2], f32.as_pointer()),
                    builder.inttoptr(raw[3], f32.as_pointer()),
                    builder.inttoptr(raw[4], f32.as_pointer()),
                    builder.inttoptr(raw[5], f32.as_pointer()),
                    builder.inttoptr(raw[6], f32.as_pointer()),
                    raw[7],
                ))
            out_m_raw, sink_raw, k3_u16, k7_u16, one_u16, n_len, tol_scale_s, one_s = args[2 + 8 * n_models :]
            out_m_p = builder.inttoptr(out_m_raw, i16.as_pointer())
            sink_p = builder.inttoptr(sink_raw, f32.as_pointer())

            v32i8 = ir.VectorType(i8, 32)
            v64i8 = ir.VectorType(i8, 64)
            ty_info = {}
            for w in set(widths):
                mty = ir.IntType(w)
                vf = ir.VectorType(f32, w)
                vi = ir.VectorType(i32, w)
                v1 = ir.VectorType(ir.IntType(1), w)
                v_one = builder.shuffle_vector(
                    builder.insert_element(ir.Constant(vf, ir.Undefined), one_s, ir.Constant(i32, 0)),
                    ir.Constant(vf, ir.Undefined),
                    ir.Constant(vi, [0] * w),
                )
                v_tol = builder.shuffle_vector(
                    builder.insert_element(ir.Constant(vf, ir.Undefined), tol_scale_s, ir.Constant(i32, 0)),
                    ir.Constant(vf, ir.Undefined),
                    ir.Constant(vi, [0] * w),
                )
                one_m = builder.trunc(one_u16, i8) if w == 8 else one_u16
                ty_info[w] = (
                    mty, vf, vi, v1,
                    v_one,
                    ir.Constant(vf, [0.0] * w),
                    ir.Constant(vi, [0x7FFFFFFF] * w),
                    v_tol,
                    one_m,
                )

            def splat_f(val, w):
                _, vf, vi, *_ = ty_info[w]
                v = builder.insert_element(ir.Constant(vf, ir.Undefined), val, ir.Constant(i32, 0))
                return builder.shuffle_vector(
                    v, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [0] * w)
                )

            def shift_in_lane(v, n_bytes, w):
                _, vf, *_ = ty_info[w]
                vb = v32i8 if w == 8 else v64i8
                nb = 32 if w == 8 else 64
                mask = []
                for lane in range(nb // 16):
                    base = lane * 16
                    for j in range(16):
                        mask.append(nb if j < n_bytes else base + j - n_bytes)
                b = builder.bitcast(v, vb)
                zb = ir.Constant(vb, [0] * nb)
                return builder.bitcast(
                    builder.shuffle_vector(b, zb, ir.Constant(ir.VectorType(i32, nb), mask)),
                    vf,
                )

            k3_b = builder.bitcast(k3_u16, ir.VectorType(ir.IntType(1), 16))
            k7_b = builder.bitcast(k7_u16, ir.VectorType(ir.IntType(1), 16))

            def fast_prefix_and_r(p_v, u_v, w):
                _, vf, vi, v1, _, zeros, _, _, _ = ty_info[w]
                s1 = builder.fadd(p_v, shift_in_lane(p_v, 4, w))
                s2 = builder.fadd(s1, shift_in_lane(s1, 8, w))
                if w == 8:
                    if fma_r:
                        k_hi = builder.bitcast(ir.Constant(ir.IntType(8), 0xF0), v1)
                        b3_raw = builder.shuffle_vector(
                            s2, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [3] * 8)
                        )
                        b7_raw = builder.shuffle_vector(
                            s2, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [7] * 8)
                        )
                        ds = builder.fadd(s2, builder.select(k_hi, b3_raw, zeros))
                        d_tot_v = builder.fadd(b3_raw, b7_raw)
                        r_v = builder.fmul(u_v, d_tot_v)
                        return ds, d_tot_v, r_v
                    b3 = builder.shuffle_vector(s2, zeros, ir.Constant(vi, [8, 8, 8, 8, 3, 3, 3, 3]))
                    ds = builder.fadd(s2, b3)
                    d_tot_v = builder.shuffle_vector(
                        ds, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [7] * 8)
                    )
                    return ds, d_tot_v, builder.fmul(u_v, d_tot_v)
                if k12_fast:
                    b3_raw = builder.shuffle_vector(
                        s2, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [3] * 16)
                    )
                    b7_raw = builder.shuffle_vector(
                        s2, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [7] * 16)
                    )
                    if fma_r:
                        s3 = builder.select(k3_b, builder.fadd(s2, b3_raw), s2)
                        ds = builder.select(k7_b, builder.fadd(s3, b7_raw), s3)
                        fma16 = builder.module.globals.get("llvm.fma.v16f32")
                        if fma16 is None:
                            fma16 = ir.Function(
                                builder.module,
                                ir.FunctionType(vf, [vf, vf, vf]),
                                name="llvm.fma.v16f32",
                            )
                        b11_raw = builder.shuffle_vector(
                            s2, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [11] * 16)
                        )
                        b711 = builder.fadd(b7_raw, b11_raw)
                        ub3 = builder.fmul(u_v, b3_raw)
                        r_v = builder.call(fma16, [u_v, b711, ub3])
                        d_tot_v = builder.fadd(b3_raw, b711)
                        return ds, d_tot_v, r_v
                    k3 = builder.bitcast(ir.Constant(i16, 0xFFF0), v1)
                    k7 = builder.bitcast(ir.Constant(i16, 0xFF00), v1)
                    ds = builder.fadd(
                        builder.fadd(s2, builder.select(k3, b3_raw, zeros)),
                        builder.select(k7, b7_raw, zeros),
                    )
                    d_tot_v = builder.shuffle_vector(
                        ds, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [11] * 16)
                    )
                    return ds, d_tot_v, builder.fmul(u_v, d_tot_v)
                k3_11 = builder.bitcast(ir.Constant(i16, 0xF0F0), v1)
                k_hi = builder.bitcast(ir.Constant(i16, 0xFF00), v1)
                b3_11 = builder.select(
                    k3_11,
                    builder.shuffle_vector(
                        s2, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [3] * 8 + [11] * 8)
                    ),
                    zeros,
                )
                s3 = builder.fadd(s2, b3_11)
                b7 = builder.select(
                    k_hi,
                    builder.shuffle_vector(s3, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [7] * 16)),
                    zeros,
                )
                ds = builder.fadd(s3, b7)
                d_tot_v = builder.shuffle_vector(
                    ds, ir.Constant(vf, ir.Undefined), ir.Constant(vi, [15] * 16)
                )
                return ds, d_tot_v, builder.fmul(u_v, d_tot_v)

            val_vecs, step_vecs, nda_inits, inv_inits, c_inits, cdec_inits = [], [], [], [], [], []
            for m in range(n_models):
                w = widths[m]
                mty, vf, _, v1, *_ = ty_info[w]
                nda_p, inv_p, step_p, c_p, cdec_p, km_v = models[m][2:8]
                km_m1 = builder.sub(km_v, ir.Constant(i32, 1))
                vb = builder.sub(
                    builder.shl(ir.Constant(mty, 1), builder.trunc(km_m1, mty)),
                    ir.Constant(mty, 1),
                )
                val_vecs.append(builder.bitcast(vb, v1))
                nda_inits.append(builder.load(builder.bitcast(nda_p, vf.as_pointer()), align=4))
                inv_inits.append(builder.load(builder.bitcast(inv_p, vf.as_pointer()), align=4))
                step_vecs.append(
                    builder.load(builder.bitcast(step_p, vf.as_pointer()), align=4)
                    if hoist_step else None
                )
                c_inits.append(builder.load(builder.bitcast(c_p, vf.as_pointer()), align=4))
                cdec_inits.append(builder.load(builder.bitcast(cdec_p, vf.as_pointer()), align=4))

            fn = builder.function
            bb_entry = builder.block
            bb_loop = fn.append_basic_block("zmm_loop")
            bb_fb = fn.append_basic_block("zmm_fb")
            bb_cont = fn.append_basic_block("zmm_cont")
            bb_exit = fn.append_basic_block("zmm_exit")
            bb_done = fn.append_basic_block("zmm_done")

            zero64 = ir.Constant(i64, 0)
            builder.cbranch(builder.icmp_signed("<", zero64, n_len), bb_loop, bb_exit)

            builder.position_at_end(bb_loop)
            i_phi = builder.phi(i64, "i")
            i_phi.add_incoming(zero64, bb_entry)
            nda_phis, inv_phis, c_phis, cdec_phis = [], [], [], []
            for m in range(n_models):
                vf = ty_info[widths[m]][1]
                p1 = builder.phi(vf); p1.add_incoming(nda_inits[m], bb_entry); nda_phis.append(p1)
                p2 = builder.phi(vf); p2.add_incoming(inv_inits[m], bb_entry); inv_phis.append(p2)
                p3 = builder.phi(vf); p3.add_incoming(c_inits[m], bb_entry); c_phis.append(p3)
                p4 = builder.phi(vf); p4.add_incoming(cdec_inits[m], bb_entry); cdec_phis.append(p4)

            w_i64 = builder.zext(builder.load(builder.gep(ws_p, [i_phi])), i64)
            u_f32 = builder.load(builder.gep(rands32_p, [i_phi]))
            u_vecs = {w: splat_f(u_f32, w) for w in set(widths)}

            row_ptrs, nzw_decs, nda_decs, inv_decs, c_decs, c_inc_decs, c_dec_decs, mzn_list = (
                [], [], [], [], [], [], [], [],
            )
            nda_news, inv_news, c_news, cdec_news = [], [], [], []
            any_close_bits = ir.Constant(i16, 0)

            for m in range(n_models):
                w = widths[m]
                mty, vf, vi, v1, ones_f, _, abs_mask, v_tol, one_m = ty_info[w]
                zs_p, nzw_p = models[m][0], models[m][1]
                stp_v = (
                    step_vecs[m]
                    if hoist_step
                    else builder.load(builder.bitcast(models[m][4], vf.as_pointer()), align=4)
                )
                mz0_m = builder.load(builder.gep(zs_p, [i_phi]))
                row_off = builder.mul(w_i64, ir.Constant(i64, w))
                rp = builder.bitcast(builder.gep(nzw_p, [row_off]), vf.as_pointer())
                row_ptrs.append(rp)
                nzw_v = builder.load(rp, align=4)

                m_z0 = builder.bitcast(mz0_m, v1)
                c_d = builder.select(m_z0, cdec_phis[m], c_phis[m])
                nzw_d = builder.select(m_z0, builder.fsub(nzw_v, ones_f), nzw_v)
                p_v = builder.fmul(nzw_d, c_d)

                nda_d = builder.select(m_z0, builder.fsub(nda_phis[m], ones_f), nda_phis[m])
                inv_d = builder.select(m_z0, builder.fadd(inv_phis[m], stp_v), inv_phis[m])
                c_inc_d = builder.fmul(builder.fadd(nda_d, ones_f), builder.fsub(inv_d, stp_v))
                c_dec_d = builder.select(
                    m_z0,
                    builder.fmul(builder.fsub(nda_d, ones_f), builder.fadd(inv_d, stp_v)),
                    cdec_phis[m],
                )
                nzw_decs.append(nzw_d)
                nda_decs.append(nda_d)
                inv_decs.append(inv_d)
                c_decs.append(c_d)
                c_inc_decs.append(c_inc_d)
                c_dec_decs.append(c_dec_d)

                ds, d_tot_v, r_v = fast_prefix_and_r(p_v, u_vecs[w], w)

                gt_bits = builder.bitcast(
                    builder.and_(builder.fcmp_ordered(">", r_v, ds), val_vecs[m]), mty
                )
                mzn_m = builder.add(gt_bits, one_m)
                mzn_list.append(mzn_m)

                diff = builder.fsub(r_v, ds)
                abs_diff = builder.bitcast(
                    builder.and_(builder.bitcast(diff, vi), abs_mask), vf
                )
                tol_v = builder.fmul(v_tol, d_tot_v)
                cb = builder.bitcast(
                    builder.and_(builder.fcmp_ordered("<=", abs_diff, tol_v), val_vecs[m]),
                    mty,
                )
                any_close_bits = builder.or_(
                    any_close_bits, builder.zext(cb, i16) if w == 8 else cb
                )

                if optimistic:
                    m_zn = builder.bitcast(mzn_m, v1)
                    builder.store(
                        builder.select(m_zn, builder.fadd(nzw_d, ones_f), nzw_d),
                        rp,
                        align=4,
                    )
                    c_n = builder.select(m_zn, c_inc_d, c_d)
                    cdec_n = builder.select(m_zn, c_d, c_dec_d)
                    nda_n = builder.select(m_zn, builder.fadd(nda_d, ones_f), nda_d)
                    inv_n = builder.select(m_zn, builder.fsub(inv_d, stp_v), inv_d)
                    nda_news.append(nda_n)
                    inv_news.append(inv_n)
                    c_news.append(c_n)
                    cdec_news.append(cdec_n)
                    nda_phis[m].add_incoming(nda_n, bb_cont)
                    inv_phis[m].add_incoming(inv_n, bb_cont)
                    c_phis[m].add_incoming(c_n, bb_cont)
                    cdec_phis[m].add_incoming(cdec_n, bb_cont)

            builder.cbranch(
                builder.icmp_unsigned("!=", any_close_bits, ir.Constant(i16, 0)),
                bb_fb,
                bb_cont,
            )

            builder.position_at_end(bb_fb)
            for m in range(n_models):
                w = widths[m]
                vf = ty_info[w][1]
                nda_p, inv_p, _, c_p, cdec_p = models[m][2:7]
                if optimistic:
                    m16 = builder.zext(mzn_list[m], i16) if w == 8 else mzn_list[m]
                    builder.store(m16, builder.gep(out_m_p, [ir.Constant(i64, m)]))
                    builder.store(nda_news[m], builder.bitcast(nda_p, vf.as_pointer()), align=4)
                    builder.store(inv_news[m], builder.bitcast(inv_p, vf.as_pointer()), align=4)
                    builder.store(c_news[m], builder.bitcast(c_p, vf.as_pointer()), align=4)
                    builder.store(cdec_news[m], builder.bitcast(cdec_p, vf.as_pointer()), align=4)
                    # Anchor c_inc_d so LLVM cannot fold select(m_zn, c_inc_d, c_d) into vmulps {%k}!
                    builder.store(
                        c_inc_decs[m],
                        builder.bitcast(builder.gep(sink_p, [ir.Constant(i64, m * 16)]), vf.as_pointer()),
                        align=4,
                    )
                else:
                    builder.store(nda_phis[m], builder.bitcast(nda_p, vf.as_pointer()), align=4)
                    builder.store(inv_phis[m], builder.bitcast(inv_p, vf.as_pointer()), align=4)
                    builder.store(c_phis[m], builder.bitcast(c_p, vf.as_pointer()), align=4)
                    builder.store(cdec_phis[m], builder.bitcast(cdec_p, vf.as_pointer()), align=4)
                    v_anch = builder.fadd(c_inc_decs[m], c_dec_decs[m])
                    m_anch = builder.bitcast(mzn_list[m], ty_info[w][3])
                    v_anch = builder.select(m_anch, v_anch, c_decs[m])
                    builder.store(
                        v_anch,
                        builder.bitcast(builder.gep(sink_p, [ir.Constant(i64, m * 16)]), vf.as_pointer()),
                        align=4,
                    )
            builder.branch(bb_done)

            builder.position_at_end(bb_cont)
            if optimistic:
                for m in range(n_models):
                    builder.store(mzn_list[m], builder.gep(models[m][0], [i_phi]))
            else:
                for m in range(n_models):
                    w = widths[m]
                    vf = ty_info[w][1]
                    v1 = ty_info[w][3]
                    ones_f = ty_info[w][4]
                    zs_p = models[m][0]
                    stp_v = (
                        step_vecs[m]
                        if hoist_step
                        else builder.load(builder.bitcast(models[m][4], vf.as_pointer()), align=4)
                    )
                    mzn_m = mzn_list[m]
                    m_zn = builder.bitcast(mzn_m, v1)
                    builder.store(
                        builder.select(m_zn, builder.fadd(nzw_decs[m], ones_f), nzw_decs[m]),
                        row_ptrs[m],
                        align=4,
                    )
                    builder.store(mzn_m, builder.gep(zs_p, [i_phi]))
                    c_n = builder.select(m_zn, c_inc_decs[m], c_decs[m])
                    cdec_n = builder.select(m_zn, c_decs[m], c_dec_decs[m])
                    nda_n = builder.select(m_zn, builder.fadd(nda_decs[m], ones_f), nda_decs[m])
                    inv_n = builder.select(m_zn, builder.fsub(inv_decs[m], stp_v), inv_decs[m])
                    nda_news.append(nda_n)
                    inv_news.append(inv_n)
                    c_news.append(c_n)
                    cdec_news.append(cdec_n)
                    nda_phis[m].add_incoming(nda_n, bb_cont)
                    inv_phis[m].add_incoming(inv_n, bb_cont)
                    c_phis[m].add_incoming(c_n, bb_cont)
                    cdec_phis[m].add_incoming(cdec_n, bb_cont)

            i_next = builder.add(i_phi, ir.Constant(i64, 1))
            i_phi.add_incoming(i_next, bb_cont)
            builder.cbranch(builder.icmp_signed("<", i_next, n_len), bb_loop, bb_exit)

            builder.position_at_end(bb_exit)
            fin_phis = []
            for m in range(n_models):
                vf = ty_info[widths[m]][1]
                p1 = builder.phi(vf); p1.add_incoming(nda_inits[m], bb_entry); p1.add_incoming(nda_news[m], bb_cont)
                p2 = builder.phi(vf); p2.add_incoming(inv_inits[m], bb_entry); p2.add_incoming(inv_news[m], bb_cont)
                p3 = builder.phi(vf); p3.add_incoming(c_inits[m], bb_entry); p3.add_incoming(c_news[m], bb_cont)
                p4 = builder.phi(vf); p4.add_incoming(cdec_inits[m], bb_entry); p4.add_incoming(cdec_news[m], bb_cont)
                fin_phis.append((p1, p2, p3, p4))
            for m in range(n_models):
                vf = ty_info[widths[m]][1]
                nda_p, inv_p, _, c_p, cdec_p = models[m][2:7]
                p1, p2, p3, p4 = fin_phis[m]
                builder.store(p1, builder.bitcast(nda_p, vf.as_pointer()), align=4)
                builder.store(p2, builder.bitcast(inv_p, vf.as_pointer()), align=4)
                builder.store(p3, builder.bitcast(c_p, vf.as_pointer()), align=4)
                builder.store(p4, builder.bitcast(cdec_p, vf.as_pointer()), align=4)
            builder.branch(bb_done)

            builder.position_at_end(bb_done)
            ret_phi = builder.phi(i64, "ret_i")
            ret_phi.add_incoming(i_phi, bb_fb)
            ret_phi.add_incoming(n_len, bb_exit)
            return ret_phi

        return sig, codegen

    n_args = 2 + 8 * n_models + 8
    pnames = ", ".join(f"a{j}" for j in range(n_args))
    ns = {"_impl": _impl}
    exec(f"def _build(typingctx, {pnames}): return _impl(typingctx, {pnames})", ns)
    return intrinsic(ns["_build"])


def _make_popcnt64_intrinsic():
    ir = _llvm_ir

    @intrinsic
    def _popcnt64(typingctx, x_t):
        sig = types.int64(types.uint64)

        def codegen(context, builder, signature, args):
            i64 = ir.IntType(64)
            fn = builder.module.declare_intrinsic("llvm.ctpop", [i64])
            return builder.call(fn, [args[0]])

        return sig, codegen

    return _popcnt64


def _make_prefetch_f64_intrinsic():
    ir = _llvm_ir

    @intrinsic
    def _prefetch_f64(typingctx, ptr_t, idx_t):
        sig = types.void(types.intp, types.int64)

        def codegen(context, builder, signature, args):
            i8p = ir.IntType(8).as_pointer()
            i32 = ir.IntType(32)
            f64p = ir.DoubleType().as_pointer()
            p = builder.gep(builder.inttoptr(args[0], f64p), [args[1]])
            p8 = builder.bitcast(p, i8p)
            pf = builder.module.globals.get("llvm.prefetch.p0")
            if pf is None:
                pf = ir.Function(
                    builder.module,
                    ir.FunctionType(ir.VoidType(), [i8p, i32, i32, i32]),
                    name="llvm.prefetch.p0",
                )
            builder.call(pf, [p8, ir.Constant(i32, 1), ir.Constant(i32, 3), ir.Constant(i32, 1)])

        return sig, codegen

    return _prefetch_f64


def _make_super_packed_intrinsic(
    streams: tuple[str, ...],
    hoist_step: bool = False,
    pre_eta: bool = False,
    runtime_one: bool = False,
):
    """Zero-spill 4-pointer drop-`c_phi` bitmask-zs optimistic-update LLVM doc-loop.

    Eliminates `c_phi`, `c_n`, `vmovaps {%k}`, `popcnt`, `shlx`, and inner-loop
    `r_idx` wrapping while consuming `float32` `rands32` via 1-op `vbroadcastss`
    memory operands. With `pre_eta=True` (storing `nzw + eta` snapped every 5
    iters) and `runtime_one=True` (single `[+1.0]` ZMM via `vsubps`/`vaddps`),
    6-stream `octa6` (`2x p8 + 4x s12` = 8 models in ONE sweep) reaches ZERO
    ZMM spills (`219 insns, zmm=0`).
    """
    ir = _llvm_ir
    n_streams = len(streams)

    f32 = ir.FloatType()
    i8 = ir.IntType(8)
    i16 = ir.IntType(16)
    i32 = ir.IntType(32)
    i64 = ir.IntType(64)
    p_t = types.intp

    def _impl(typingctx, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12):
        sig = types.int64(
            p_t, p_t, p_t, p_t,
            p_t, p_t, p_t,
            p_t, p_t, types.float32,
            types.int64, types.float32, types.float32,
        )

        def codegen(context, builder, signature, args):
            ws_p = builder.inttoptr(args[0], i32.as_pointer())
            rands32_p = builder.inttoptr(args[1], f32.as_pointer())
            zs_p = builder.inttoptr(args[2], i16.as_pointer())
            nzw_p = builder.inttoptr(args[3], f32.as_pointer())
            nda_p = builder.inttoptr(args[4], f32.as_pointer())
            inv_p = builder.inttoptr(args[5], f32.as_pointer())
            stp_p = builder.inttoptr(args[6], f32.as_pointer())
            vm_p = builder.inttoptr(args[7], i16.as_pointer())
            out_m_p = builder.inttoptr(args[8], i16.as_pointer())
            eta_s = args[9]
            n_len = args[10]
            tol_scale_s = args[11]
            one_s = args[12]

            v64i8 = ir.VectorType(i8, 64)
            v16f = ir.VectorType(f32, 16)
            v16i = ir.VectorType(i32, 16)
            v16b = ir.VectorType(ir.IntType(1), 16)

            def splat16(val):
                v = builder.insert_element(ir.Constant(v16f, ir.Undefined), val, ir.Constant(i32, 0))
                return builder.shuffle_vector(v, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [0] * 16))

            ones16 = splat16(one_s) if runtime_one else ir.Constant(v16f, [1.0] * 16)
            zeros16 = ir.Constant(v16f, [0.0] * 16)
            abs16 = ir.Constant(v16i, [0x7FFFFFFF] * 16)
            tol16 = splat16(tol_scale_s)
            e_shared = None if pre_eta else splat16(eta_s)

            def shift_in_lane16(v, n_bytes):
                mask = [64 if j < n_bytes else lane * 16 + j - n_bytes for lane in range(4) for j in range(16)]
                return builder.bitcast(
                    builder.shuffle_vector(
                        builder.bitcast(v, v64i8),
                        ir.Constant(v64i8, [0] * 64),
                        ir.Constant(ir.VectorType(i32, 64), mask),
                    ),
                    v16f,
                )

            val_vecs, step_vecs, nda_inits, inv_inits = [], [], [], []
            for s in range(n_streams):
                off = ir.Constant(i64, s * 16)
                vm16 = builder.load(builder.gep(vm_p, [ir.Constant(i64, s)]))
                val_vecs.append(builder.bitcast(vm16, v16b))
                nda_inits.append(builder.load(builder.bitcast(builder.gep(nda_p, [off]), v16f.as_pointer()), align=4))
                inv_inits.append(builder.load(builder.bitcast(builder.gep(inv_p, [off]), v16f.as_pointer()), align=4))
                if hoist_step:
                    step_vecs.append(builder.load(builder.bitcast(builder.gep(stp_p, [off]), v16f.as_pointer()), align=4))

            fn = builder.function
            bb_entry = builder.block
            bb_loop = fn.append_basic_block("sp_loop")
            bb_fb = fn.append_basic_block("sp_fb")
            bb_cont = fn.append_basic_block("sp_cont")
            bb_exit = fn.append_basic_block("sp_exit")
            bb_done = fn.append_basic_block("sp_done")

            zero64 = ir.Constant(i64, 0)
            builder.cbranch(builder.icmp_signed("<", zero64, n_len), bb_loop, bb_exit)

            builder.position_at_end(bb_loop)
            i_phi = builder.phi(i64, "i"); i_phi.add_incoming(zero64, bb_entry)
            nda_phis, inv_phis = [], []
            for s in range(n_streams):
                p1 = builder.phi(v16f); p1.add_incoming(nda_inits[s], bb_entry); nda_phis.append(p1)
                p2 = builder.phi(v16f); p2.add_incoming(inv_inits[s], bb_entry); inv_phis.append(p2)

            w_i64 = builder.zext(builder.load(builder.gep(ws_p, [i_phi])), i64)
            base_off = builder.mul(w_i64, ir.Constant(i64, n_streams * 16))
            z_base = builder.mul(i_phi, ir.Constant(i64, n_streams))
            u16 = splat16(builder.load(builder.gep(rands32_p, [i_phi])))

            nda_news, inv_news, mzn_list = [], [], []
            any_close = ir.Constant(i16, 0)

            for s, st in enumerate(streams):
                rp = builder.bitcast(
                    builder.gep(nzw_p, [builder.add(base_off, ir.Constant(i64, s * 16))]),
                    v16f.as_pointer(),
                )
                nzw_v = builder.load(rp, align=4)
                stp_v = step_vecs[s] if hoist_step else builder.load(
                    builder.bitcast(builder.gep(stp_p, [ir.Constant(i64, s * 16)]), v16f.as_pointer()),
                    align=4,
                )
                mz0_i16 = builder.load(builder.gep(zs_p, [builder.add(z_base, ir.Constant(i64, s))]))
                m_z0 = builder.bitcast(mz0_i16, v16b)

                nzw_d = builder.select(m_z0, builder.fsub(nzw_v, ones16), nzw_v)
                nda_d = builder.select(m_z0, builder.fsub(nda_phis[s], ones16), nda_phis[s])
                inv_d = builder.select(m_z0, builder.fadd(inv_phis[s], stp_v), inv_phis[s])
                c_d = builder.fmul(nda_d, inv_d)

                p_v = builder.fmul(nzw_d, c_d) if pre_eta else builder.fmul(builder.fadd(nzw_d, e_shared), c_d)
                s1 = builder.fadd(p_v, shift_in_lane16(p_v, 4))
                s2 = builder.fadd(s1, shift_in_lane16(s1, 8))

                if st == "p8":
                    k_hi2 = builder.bitcast(ir.Constant(i16, 0xF0F0), v16b)
                    b3_11 = builder.select(
                        k_hi2,
                        builder.shuffle_vector(s2, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [3] * 8 + [11] * 8)),
                        zeros16,
                    )
                    ds = builder.fadd(s2, b3_11)
                    d_tot_v = builder.shuffle_vector(ds, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [7] * 8 + [15] * 8))
                    r_v = builder.fmul(u16, d_tot_v)
                    gt16 = builder.bitcast(builder.and_(builder.fcmp_ordered(">", r_v, ds), val_vecs[s]), i16)
                    mzn_i16 = builder.add(gt16, ir.Constant(i16, 0x0101))
                else:
                    k3 = builder.bitcast(ir.Constant(i16, 0xFFF0), v16b)
                    k7 = builder.bitcast(ir.Constant(i16, 0xFF00), v16b)
                    b3 = builder.select(k3, builder.shuffle_vector(s2, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [3] * 16)), zeros16)
                    b7 = builder.select(k7, builder.shuffle_vector(s2, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [7] * 16)), zeros16)
                    ds = builder.fadd(builder.fadd(s2, b3), b7)
                    d_tot_v = builder.shuffle_vector(ds, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [11] * 16))
                    r_v = builder.fmul(u16, d_tot_v)
                    gt16 = builder.bitcast(builder.and_(builder.fcmp_ordered(">", r_v, ds), val_vecs[s]), i16)
                    mzn_i16 = builder.add(gt16, ir.Constant(i16, 1))

                m_zn = builder.bitcast(mzn_i16, v16b)
                mzn_list.append(mzn_i16)

                diff = builder.fsub(r_v, ds)
                abs_diff = builder.bitcast(builder.and_(builder.bitcast(diff, v16i), abs16), v16f)
                cb = builder.bitcast(
                    builder.and_(builder.fcmp_ordered("<=", abs_diff, builder.fmul(tol16, d_tot_v)), val_vecs[s]),
                    i16,
                )
                any_close = builder.or_(any_close, cb)

                builder.store(builder.select(m_zn, builder.fadd(nzw_d, ones16), nzw_d), rp, align=4)
                nda_n = builder.select(m_zn, builder.fadd(nda_d, ones16), nda_d)
                inv_n = builder.select(m_zn, builder.fsub(inv_d, stp_v), inv_d)
                nda_news.append(nda_n); inv_news.append(inv_n)
                nda_phis[s].add_incoming(nda_n, bb_cont)
                inv_phis[s].add_incoming(inv_n, bb_cont)

            builder.cbranch(builder.icmp_unsigned("!=", any_close, ir.Constant(i16, 0)), bb_fb, bb_cont)

            builder.position_at_end(bb_fb)
            for s in range(n_streams):
                builder.store(mzn_list[s], builder.gep(out_m_p, [ir.Constant(i64, s)]))
                off = ir.Constant(i64, s * 16)
                builder.store(nda_news[s], builder.bitcast(builder.gep(nda_p, [off]), v16f.as_pointer()), align=4)
                builder.store(inv_news[s], builder.bitcast(builder.gep(inv_p, [off]), v16f.as_pointer()), align=4)
            builder.branch(bb_done)

            builder.position_at_end(bb_cont)
            for s in range(n_streams):
                builder.store(mzn_list[s], builder.gep(zs_p, [builder.add(z_base, ir.Constant(i64, s))]))

            i_next = builder.add(i_phi, ir.Constant(i64, 1))
            i_phi.add_incoming(i_next, bb_cont)
            builder.cbranch(builder.icmp_signed("<", i_next, n_len), bb_loop, bb_exit)

            builder.position_at_end(bb_exit)
            fin_phis = []
            for s in range(n_streams):
                p1 = builder.phi(v16f); p1.add_incoming(nda_inits[s], bb_entry); p1.add_incoming(nda_news[s], bb_cont)
                p2 = builder.phi(v16f); p2.add_incoming(inv_inits[s], bb_entry); p2.add_incoming(inv_news[s], bb_cont)
                fin_phis.append((p1, p2))
            for s in range(n_streams):
                off = ir.Constant(i64, s * 16)
                p1, p2 = fin_phis[s]
                builder.store(p1, builder.bitcast(builder.gep(nda_p, [off]), v16f.as_pointer()), align=4)
                builder.store(p2, builder.bitcast(builder.gep(inv_p, [off]), v16f.as_pointer()), align=4)
            builder.branch(bb_done)

            builder.position_at_end(bb_done)
            ret_phi = builder.phi(i64, "ret_i")
            ret_phi.add_incoming(i_phi, bb_fb); ret_phi.add_incoming(n_len, bb_exit)
            return ret_phi

        return sig, codegen

    return intrinsic(_impl)


def _make_pk16_super_intrinsic(
    streams: tuple[str, ...],
    hoist_step: bool = False,
    hoist_eidx: bool = True,
):
    """Information-theoretically minimal 5-ZMM-stream `PACKED16` doc-loop.

    Supports arbitrary-split 2-model `'pk'` streams (`kA + kB <= 16`, e.g.
    `(5,11)`, `(6,10)`, `(7,9)` with zero wasted lanes!) via a single 16-wide
    prefix sum `S`, shared `b3_11`/`b7` across all 5 streams (`-2 ZMMs`),
    `hoist_step=False` (memory-folded `stp_v`, `-5 ZMMs`) + `hoist_eidx=True`
    (`vpermps` for `end_v`, eliminating 3× `vmovups` + 3× `vpermi2ps`),
    `fma(u, end_v - base_v, base_v) > S`, and pure-`k` `kaddd` (`188 insns, zmm=0`).
    """
    ir = _llvm_ir
    n_streams = len(streams)

    f32 = ir.FloatType()
    i8 = ir.IntType(8)
    i16 = ir.IntType(16)
    i32 = ir.IntType(32)
    i64 = ir.IntType(64)
    p_t = types.intp

    def _impl(typingctx, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15):
        sig = types.int64(
            p_t, p_t, p_t, p_t,
            p_t, p_t, p_t,
            p_t, p_t, p_t, p_t, p_t,
            types.uint16, types.int64, types.float32, types.float32,
        )

        def codegen(context, builder, signature, args):
            ws_p = builder.inttoptr(args[0], i32.as_pointer())
            rands32_p = builder.inttoptr(args[1], f32.as_pointer())
            zs_p = builder.inttoptr(args[2], i16.as_pointer())
            nzw_p = builder.inttoptr(args[3], f32.as_pointer())
            nda_p = builder.inttoptr(args[4], f32.as_pointer())
            inv_p = builder.inttoptr(args[5], f32.as_pointer())
            stp_p = builder.inttoptr(args[6], f32.as_pointer())
            vm_p = builder.inttoptr(args[7], i16.as_pointer())
            addc_p = builder.inttoptr(args[8], i16.as_pointer())
            bidx_p = builder.inttoptr(args[9], i32.as_pointer())
            eidx_p = builder.inttoptr(args[10], i32.as_pointer())
            out_m_p = builder.inttoptr(args[11], i16.as_pointer())
            one_u16 = args[12]
            n_len = args[13]
            tol_s = args[14]
            one_s = args[15]

            v64i8 = ir.VectorType(i8, 64)
            v16f = ir.VectorType(f32, 16)
            v16i = ir.VectorType(i32, 16)
            v16b = ir.VectorType(ir.IntType(1), 16)

            fma16 = builder.module.globals.get("llvm.fma.v16f32")
            if fma16 is None:
                fma16 = ir.Function(
                    builder.module,
                    ir.FunctionType(v16f, [v16f, v16f, v16f]),
                    name="llvm.fma.v16f32",
                )
            vperm2 = builder.module.globals.get("llvm.x86.avx512.vpermi2var.ps.512")
            if vperm2 is None:
                vperm2 = ir.Function(
                    builder.module,
                    ir.FunctionType(v16f, [v16f, v16i, v16f]),
                    name="llvm.x86.avx512.vpermi2var.ps.512",
                )
            vperm1 = builder.module.globals.get("llvm.x86.avx512.mask.permvar.sf.512")
            if vperm1 is None:
                vperm1 = ir.Function(
                    builder.module,
                    ir.FunctionType(v16f, [v16f, v16i, v16f, i16]),
                    name="llvm.x86.avx512.mask.permvar.sf.512",
                )

            def splat16(val):
                v = builder.insert_element(ir.Constant(v16f, ir.Undefined), val, ir.Constant(i32, 0))
                return builder.shuffle_vector(v, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [0] * 16))

            ones16 = splat16(one_s)
            zeros16 = ir.Constant(v16f, [0.0] * 16)
            abs16 = ir.Constant(v16i, [0x7FFFFFFF] * 16)
            tol16 = splat16(tol_s)
            all_ones16 = ir.Constant(i16, 0xFFFF)

            def shift_in_lane16(v, n_bytes):
                mask = [64 if j < n_bytes else lane * 16 + j - n_bytes for lane in range(4) for j in range(16)]
                return builder.bitcast(
                    builder.shuffle_vector(
                        builder.bitcast(v, v64i8),
                        ir.Constant(v64i8, [0] * 64),
                        ir.Constant(ir.VectorType(i32, 64), mask),
                    ),
                    v16f,
                )

            val_vecs, add_consts, step_vecs, nda_inits, inv_inits, eidx_vecs = [], [], [], [], [], []
            for s, st in enumerate(streams):
                off = ir.Constant(i64, s * 16)
                vm16 = builder.load(builder.gep(vm_p, [ir.Constant(i64, s)]))
                val_vecs.append(builder.bitcast(vm16, v16b))
                add_consts.append(builder.load(builder.gep(addc_p, [ir.Constant(i64, s)])))
                nda_inits.append(builder.load(builder.bitcast(builder.gep(nda_p, [off]), v16f.as_pointer()), align=4))
                inv_inits.append(builder.load(builder.bitcast(builder.gep(inv_p, [off]), v16f.as_pointer()), align=4))
                step_vecs.append(
                    builder.load(builder.bitcast(builder.gep(stp_p, [off]), v16f.as_pointer()), align=4)
                    if hoist_step else None
                )
                eidx_vecs.append(
                    builder.load(builder.bitcast(builder.gep(eidx_p, [off]), v16i.as_pointer()), align=4)
                    if (st == "pk" and hoist_eidx) else None
                )

            fn = builder.function
            bb_entry = builder.block
            bb_loop = fn.append_basic_block("pk_loop")
            bb_fb = fn.append_basic_block("pk_fb")
            bb_cont = fn.append_basic_block("pk_cont")
            bb_exit = fn.append_basic_block("pk_exit")
            bb_done = fn.append_basic_block("pk_done")

            zero64 = ir.Constant(i64, 0)
            builder.cbranch(builder.icmp_signed("<", zero64, n_len), bb_loop, bb_exit)

            builder.position_at_end(bb_loop)
            i_phi = builder.phi(i64, "i"); i_phi.add_incoming(zero64, bb_entry)
            nda_phis, inv_phis = [], []
            for s in range(n_streams):
                p1 = builder.phi(v16f); p1.add_incoming(nda_inits[s], bb_entry); nda_phis.append(p1)
                p2 = builder.phi(v16f); p2.add_incoming(inv_inits[s], bb_entry); inv_phis.append(p2)

            w_i64 = builder.zext(builder.load(builder.gep(ws_p, [i_phi])), i64)
            base_off = builder.mul(w_i64, ir.Constant(i64, n_streams * 16))
            z_base = builder.mul(i_phi, ir.Constant(i64, n_streams))
            u16 = splat16(builder.load(builder.gep(rands32_p, [i_phi])))

            nda_news, inv_news, mzn_list = [], [], []
            any_close = ir.Constant(i16, 0)
            k3_11 = builder.bitcast(ir.Constant(i16, 0xF0F0), v16b)
            k_hi = builder.bitcast(ir.Constant(i16, 0xFF00), v16b)
            m3_11 = ir.Constant(v16i, [3] * 8 + [11] * 8)
            m7_all = ir.Constant(v16i, [7] * 16)

            for s, st in enumerate(streams):
                rp = builder.bitcast(
                    builder.gep(nzw_p, [builder.add(base_off, ir.Constant(i64, s * 16))]),
                    v16f.as_pointer(),
                )
                nzw_v = builder.load(rp, align=4)
                stp_v = step_vecs[s] if hoist_step else builder.load(
                    builder.bitcast(builder.gep(stp_p, [ir.Constant(i64, s * 16)]), v16f.as_pointer()),
                    align=4,
                )
                mz0_i16 = builder.load(builder.gep(zs_p, [builder.add(z_base, ir.Constant(i64, s))]))
                m_z0 = builder.bitcast(mz0_i16, v16b)

                nzw_d = builder.select(m_z0, builder.fsub(nzw_v, ones16), nzw_v)
                nda_d = builder.select(m_z0, builder.fsub(nda_phis[s], ones16), nda_phis[s])
                inv_d = builder.select(m_z0, builder.fadd(inv_phis[s], stp_v), inv_phis[s])
                c_d = builder.fmul(nda_d, inv_d)

                p_v = builder.fmul(nzw_d, c_d)
                s1 = builder.fadd(p_v, shift_in_lane16(p_v, 4))
                s2 = builder.fadd(s1, shift_in_lane16(s1, 8))
                # Shared b3_11 across all 5 streams (-2 ZMM constant regs)
                b3_11 = builder.select(
                    k3_11,
                    builder.shuffle_vector(s2, ir.Constant(v16f, ir.Undefined), m3_11),
                    zeros16,
                )
                s3 = builder.fadd(s2, b3_11)

                if st == "pk":
                    b7 = builder.select(
                        k_hi,
                        builder.shuffle_vector(s3, ir.Constant(v16f, ir.Undefined), m7_all),
                        zeros16,
                    )
                    ds = builder.fadd(s3, b7)
                    bi = builder.load(builder.bitcast(builder.gep(bidx_p, [ir.Constant(i64, s * 16)]), v16i.as_pointer()), align=4)
                    base_v = builder.call(vperm2, [ds, bi, zeros16])
                    if hoist_eidx:
                        end_v = builder.call(vperm1, [ds, eidx_vecs[s], zeros16, all_ones16])
                    else:
                        ei = builder.load(builder.bitcast(builder.gep(eidx_p, [ir.Constant(i64, s * 16)]), v16i.as_pointer()), align=4)
                        end_v = builder.call(vperm2, [ds, ei, zeros16])
                    d_tot_v = builder.fsub(end_v, base_v)
                    r_v = builder.call(fma16, [u16, d_tot_v, base_v])
                    gt16 = builder.bitcast(builder.and_(builder.fcmp_ordered(">", r_v, ds), val_vecs[s]), i16)
                    mzn_i16 = builder.add(gt16, add_consts[s])
                elif st == "s8":
                    ds = s3
                    d_tot_v = builder.shuffle_vector(ds, ir.Constant(v16f, ir.Undefined), m7_all)
                    r_v = builder.fmul(u16, d_tot_v)
                    gt16 = builder.bitcast(builder.and_(builder.fcmp_ordered(">", r_v, ds), val_vecs[s]), i16)
                    mzn_i16 = builder.add(gt16, one_u16)
                else:
                    b7 = builder.select(
                        k_hi,
                        builder.shuffle_vector(s3, ir.Constant(v16f, ir.Undefined), m7_all),
                        zeros16,
                    )
                    ds = builder.fadd(s3, b7)
                    d_tot_v = builder.shuffle_vector(ds, ir.Constant(v16f, ir.Undefined), ir.Constant(v16i, [11] * 16))
                    r_v = builder.fmul(u16, d_tot_v)
                    gt16 = builder.bitcast(builder.and_(builder.fcmp_ordered(">", r_v, ds), val_vecs[s]), i16)
                    mzn_i16 = builder.add(gt16, one_u16)

                m_zn = builder.bitcast(mzn_i16, v16b)
                mzn_list.append(mzn_i16)

                diff = builder.fsub(r_v, ds)
                abs_diff = builder.bitcast(builder.and_(builder.bitcast(diff, v16i), abs16), v16f)
                cb = builder.bitcast(
                    builder.and_(builder.fcmp_ordered("<=", abs_diff, builder.fmul(tol16, d_tot_v)), val_vecs[s]),
                    i16,
                )
                any_close = builder.or_(any_close, cb)

                builder.store(builder.select(m_zn, builder.fadd(nzw_d, ones16), nzw_d), rp, align=4)
                nda_n = builder.select(m_zn, builder.fadd(nda_d, ones16), nda_d)
                inv_n = builder.select(m_zn, builder.fsub(inv_d, stp_v), inv_d)
                nda_news.append(nda_n); inv_news.append(inv_n)
                nda_phis[s].add_incoming(nda_n, bb_cont)
                inv_phis[s].add_incoming(inv_n, bb_cont)

            builder.cbranch(builder.icmp_unsigned("!=", any_close, ir.Constant(i16, 0)), bb_fb, bb_cont)

            builder.position_at_end(bb_fb)
            for s in range(n_streams):
                builder.store(mzn_list[s], builder.gep(out_m_p, [ir.Constant(i64, s)]))
                off = ir.Constant(i64, s * 16)
                builder.store(nda_news[s], builder.bitcast(builder.gep(nda_p, [off]), v16f.as_pointer()), align=4)
                builder.store(inv_news[s], builder.bitcast(builder.gep(inv_p, [off]), v16f.as_pointer()), align=4)
            builder.branch(bb_done)

            builder.position_at_end(bb_cont)
            for s in range(n_streams):
                builder.store(mzn_list[s], builder.gep(zs_p, [builder.add(z_base, ir.Constant(i64, s))]))
            i_next = builder.add(i_phi, ir.Constant(i64, 1))
            i_phi.add_incoming(i_next, bb_cont)
            builder.cbranch(builder.icmp_signed("<", i_next, n_len), bb_loop, bb_exit)

            builder.position_at_end(bb_exit)
            fin_phis = []
            for s in range(n_streams):
                p1 = builder.phi(v16f); p1.add_incoming(nda_inits[s], bb_entry); p1.add_incoming(nda_news[s], bb_cont)
                p2 = builder.phi(v16f); p2.add_incoming(inv_inits[s], bb_entry); p2.add_incoming(inv_news[s], bb_cont)
                fin_phis.append((p1, p2))
            for s in range(n_streams):
                off = ir.Constant(i64, s * 16)
                p1, p2 = fin_phis[s]
                builder.store(p1, builder.bitcast(builder.gep(nda_p, [off]), v16f.as_pointer()), align=4)
                builder.store(p2, builder.bitcast(builder.gep(inv_p, [off]), v16f.as_pointer()), align=4)
            builder.branch(bb_done)

            builder.position_at_end(bb_done)
            ret_phi = builder.phi(i64, "ret_i")
            ret_phi.add_incoming(i_phi, bb_fb); ret_phi.add_incoming(n_len, bb_exit)
            return ret_phi

        return sig, codegen

    return intrinsic(_impl)


if HAS_ZMM_SIMD:
    _zmm_single_loop_8 = _make_doc_loop_f32_intrinsic((8,), k12_fast=False, fma_r=True, hoist_step=True, optimistic=False)
    _zmm_single_loop_12 = _make_doc_loop_f32_intrinsic((16,), k12_fast=True, fma_r=True, hoist_step=True, optimistic=False)
    _zmm_single_loop_16 = _make_doc_loop_f32_intrinsic((16,), k12_fast=False, fma_r=False, hoist_step=True, optimistic=False)
    _zmm_pair_loop_8 = _make_doc_loop_f32_intrinsic((8, 8), k12_fast=False, fma_r=True, hoist_step=True, optimistic=True)
    _zmm_pair_loop_8_12 = _make_doc_loop_f32_intrinsic((8, 16), k12_fast=True, fma_r=True, hoist_step=True, optimistic=True)
    _zmm_pair_loop_8_16 = _make_doc_loop_f32_intrinsic((8, 16), k12_fast=False, fma_r=False, hoist_step=True, optimistic=True)
    _zmm_pair_loop_16 = _make_doc_loop_f32_intrinsic((16, 16), k12_fast=False, fma_r=False, hoist_step=True, optimistic=True)
    _zmm_quad_loop_8 = _make_doc_loop_f32_intrinsic((8, 8, 8, 8), k12_fast=False, fma_r=False, hoist_step=False, optimistic=True)
    _zmm_quad_loop_12 = _make_doc_loop_f32_intrinsic((16, 16, 16, 16), k12_fast=True, fma_r=False, hoist_step=False, optimistic=True)
    _zmm_quad_loop_16 = _make_doc_loop_f32_intrinsic((16, 16, 16, 16), k12_fast=False, fma_r=False, hoist_step=False, optimistic=True)
    _zmm_octa5_loop = _make_pk16_super_intrinsic(("pk", "pk", "pk", "s8", "s12"), hoist_step=False, hoist_eidx=True)
    _zmm_octa6_loop = _make_super_packed_intrinsic(("p8", "p8", "s12", "s12", "s12", "s12"), hoist_step=False, pre_eta=True, runtime_one=True)
    _zmm_trio3_loop = _make_super_packed_intrinsic(("p8", "s12", "s12"), hoist_step=True, pre_eta=True, runtime_one=True)
else:  # pragma: no cover
    _zmm_single_loop_8 = None
    _zmm_single_loop_12 = None
    _zmm_single_loop_16 = None
    _zmm_pair_loop_8 = None
    _zmm_pair_loop_8_12 = None
    _zmm_pair_loop_8_16 = None
    _zmm_pair_loop_16 = None
    _zmm_quad_loop_8 = None
    _zmm_quad_loop_12 = None
    _zmm_quad_loop_16 = None
    _zmm_octa5_loop = None
    _zmm_octa6_loop = None
    _zmm_trio3_loop = None

# These use target-independent LLVM operations, including on scalar paths.
_popcnt64 = _make_popcnt64_intrinsic() if _HAS_LLVM else None
_prefetch_f64 = _make_prefetch_f64_intrinsic() if _HAS_LLVM else None


def _leaf_octa5_impl(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15):
    return _zmm_octa5_loop(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15)


def _leaf_octa6_impl(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12):
    return _zmm_octa6_loop(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12)


def _leaf_trio3_impl(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12):
    return _zmm_trio3_loop(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12)


def _leaf_s8_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_single_loop_8(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_s12_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_single_loop_12(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_s16_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_single_loop_16(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_p8_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_pair_loop_8(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_p8_12_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_pair_loop_8_12(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_p8_16_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_pair_loop_8_16(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_p16_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_pair_loop_16(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_q8_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, z2, n2, nd2, iv2, st2, c2, cd2, k2, z3, n3, nd3, iv3, st3, c3, cd3, k3m, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_quad_loop_8(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, z2, n2, nd2, iv2, st2, c2, cd2, k2, z3, n3, nd3, iv3, st3, c3, cd3, k3m, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_q12_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, z2, n2, nd2, iv2, st2, c2, cd2, k2, z3, n3, nd3, iv3, st3, c3, cd3, k3m, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_quad_loop_12(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, z2, n2, nd2, iv2, st2, c2, cd2, k2, z3, n3, nd3, iv3, st3, c3, cd3, k3m, om, sk, k3, k7, onem, nl, tol, one)


def _leaf_q16_impl(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, z2, n2, nd2, iv2, st2, c2, cd2, k2, z3, n3, nd3, iv3, st3, c3, cd3, k3m, om, sk, k3, k7, onem, nl, tol, one):
    return _zmm_quad_loop_16(wp, rp, z0, n0, nd0, iv0, st0, c0, cd0, k0, z1, n1, nd1, iv1, st1, c1, cd1, k1, z2, n2, nd2, iv2, st2, c2, cd2, k2, z3, n3, nd3, iv3, st3, c3, cd3, k3m, om, sk, k3, k7, onem, nl, tol, one)


_ZMM_TOL_SCALE = np.float32(4e-5)
_ZMM_CHUNK = 512


def _ctz16_impl(mask: int) -> int:
    k = 0
    v = int(mask)
    while (v & 1) == 0:
        v >>= 1
        k += 1
    return k


def _exact_step_super_impl(
    ws: np.ndarray,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    nda_all: np.ndarray,
    nds_all: np.ndarray,
    inv_all: np.ndarray,
    nzs_all: np.ndarray,
    n_streams: int,
    n_models: int,
    ks: np.ndarray,
    lane_offs: np.ndarray,
    s_is_p8: np.ndarray,
    alphas: np.ndarray,
    etas: np.ndarray,
    esums: np.ndarray,
    i: int,
    u: float,
    out_m: np.ndarray,
    ds_buf: np.ndarray,
) -> None:
    """Zero-allocation undo of optimistic bitmask z0->zt and exact IEEE-754 float64 step."""
    w = int(ws[i])
    row_base = w * (n_streams * 16)
    zi = i * n_streams
    mp = 0
    for s in range(n_streams):
        m0 = int(zs_m[zi + s])
        mt = int(out_m[s])
        if s_is_p8[s] != 0:
            # Model A (low 8 lanes)
            m = mp
            km = ks[m]; lo = lane_offs[m]; a0 = alphas[m]; et0 = etas[m]; es0 = esums[m]
            z0 = ctz16(m0 & 0xFF); zt = ctz16(mt & 0xFF)
            if zt != z0:
                nzw_all[row_base + lo + zt] -= np.float32(1.0)
                nzw_all[row_base + lo + z0] += np.float32(1.0)
                nda_all[lo + zt] -= np.float32(1.0)
                nda_all[lo + z0] += np.float32(1.0)
            dist_cum = 0.0
            for k in range(km):
                cw = np.rint(float(nzw_all[row_base + lo + k]) - et0)
                cd = np.rint(float(nda_all[lo + k]) - a0)
                nzk = float(nzs_all[lo + k]) + (cd - float(nds_all[lo + k]))
                if k == z0:
                    val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
                else:
                    val = (cw + et0) / (nzk + es0) * (cd + a0)
                dist_cum += val
                ds_buf[k] = dist_cum
            r = u * dist_cum
            znA = 0
            for k in range(km - 1):
                if r > ds_buf[k]:
                    znA += 1
            if znA != z0:
                cw0 = np.rint(float(nzw_all[row_base + lo + z0]) - et0) - 1.0
                cw1 = np.rint(float(nzw_all[row_base + lo + znA]) - et0) + 1.0
                nzw_all[row_base + lo + z0] = np.float32(cw0 + et0)
                nzw_all[row_base + lo + znA] = np.float32(cw1 + et0)
                cd0 = np.rint(float(nda_all[lo + z0]) - a0) - 1.0
                cd1 = np.rint(float(nda_all[lo + znA]) - a0) + 1.0
                nda_all[lo + z0] = np.float32(cd0 + a0)
                nda_all[lo + znA] = np.float32(cd1 + a0)
            for idx_k in (np.int64(z0), np.int64(zt), np.int64(znA)):
                if idx_k < km:
                    cd_k = np.rint(float(nda_all[lo + idx_k]) - a0)
                    nz_k = float(nzs_all[lo + idx_k]) + (cd_k - float(nds_all[lo + idx_k]))
                    nda_all[lo + idx_k] = np.float32(cd_k + a0)
                    inv_all[lo + idx_k] = np.float32(1.0 / (nz_k + es0))
            # Model B (high 8 lanes)
            m = mp + 1
            km = ks[m]; lo = lane_offs[m]; a0 = alphas[m]; et0 = etas[m]; es0 = esums[m]
            z0 = ctz16(m0 >> 8); zt = ctz16(mt >> 8)
            if zt != z0:
                nzw_all[row_base + lo + zt] -= np.float32(1.0)
                nzw_all[row_base + lo + z0] += np.float32(1.0)
                nda_all[lo + zt] -= np.float32(1.0)
                nda_all[lo + z0] += np.float32(1.0)
            dist_cum = 0.0
            for k in range(km):
                cw = np.rint(float(nzw_all[row_base + lo + k]) - et0)
                cd = np.rint(float(nda_all[lo + k]) - a0)
                nzk = float(nzs_all[lo + k]) + (cd - float(nds_all[lo + k]))
                if k == z0:
                    val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
                else:
                    val = (cw + et0) / (nzk + es0) * (cd + a0)
                dist_cum += val
                ds_buf[k] = dist_cum
            r = u * dist_cum
            znB = 0
            for k in range(km - 1):
                if r > ds_buf[k]:
                    znB += 1
            if znB != z0:
                cw0 = np.rint(float(nzw_all[row_base + lo + z0]) - et0) - 1.0
                cw1 = np.rint(float(nzw_all[row_base + lo + znB]) - et0) + 1.0
                nzw_all[row_base + lo + z0] = np.float32(cw0 + et0)
                nzw_all[row_base + lo + znB] = np.float32(cw1 + et0)
                cd0 = np.rint(float(nda_all[lo + z0]) - a0) - 1.0
                cd1 = np.rint(float(nda_all[lo + znB]) - a0) + 1.0
                nda_all[lo + z0] = np.float32(cd0 + a0)
                nda_all[lo + znB] = np.float32(cd1 + a0)
            for idx_k in (np.int64(z0), np.int64(zt), np.int64(znB)):
                if idx_k < km:
                    cd_k = np.rint(float(nda_all[lo + idx_k]) - a0)
                    nz_k = float(nzs_all[lo + idx_k]) + (cd_k - float(nds_all[lo + idx_k]))
                    nda_all[lo + idx_k] = np.float32(cd_k + a0)
                    inv_all[lo + idx_k] = np.float32(1.0 / (nz_k + es0))
            zs_m[zi + s] = np.uint16((1 << znA) | (256 << znB))
            mp += 2
        else:
            m = mp
            km = ks[m]; lo = lane_offs[m]; a0 = alphas[m]; et0 = etas[m]; es0 = esums[m]
            z0 = ctz16(m0); zt = ctz16(mt)
            if zt != z0:
                nzw_all[row_base + lo + zt] -= np.float32(1.0)
                nzw_all[row_base + lo + z0] += np.float32(1.0)
                nda_all[lo + zt] -= np.float32(1.0)
                nda_all[lo + z0] += np.float32(1.0)
            dist_cum = 0.0
            for k in range(km):
                cw = np.rint(float(nzw_all[row_base + lo + k]) - et0)
                cd = np.rint(float(nda_all[lo + k]) - a0)
                nzk = float(nzs_all[lo + k]) + (cd - float(nds_all[lo + k]))
                if k == z0:
                    val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
                else:
                    val = (cw + et0) / (nzk + es0) * (cd + a0)
                dist_cum += val
                ds_buf[k] = dist_cum
            r = u * dist_cum
            zn = 0
            for k in range(km - 1):
                if r > ds_buf[k]:
                    zn += 1
            if zn != z0:
                cw0 = np.rint(float(nzw_all[row_base + lo + z0]) - et0) - 1.0
                cw1 = np.rint(float(nzw_all[row_base + lo + zn]) - et0) + 1.0
                nzw_all[row_base + lo + z0] = np.float32(cw0 + et0)
                nzw_all[row_base + lo + zn] = np.float32(cw1 + et0)
                cd0 = np.rint(float(nda_all[lo + z0]) - a0) - 1.0
                cd1 = np.rint(float(nda_all[lo + zn]) - a0) + 1.0
                nda_all[lo + z0] = np.float32(cd0 + a0)
                nda_all[lo + zn] = np.float32(cd1 + a0)
            for idx_k in (np.int64(z0), np.int64(zt), np.int64(zn)):
                if idx_k < km:
                    cd_k = np.rint(float(nda_all[lo + idx_k]) - a0)
                    nz_k = float(nzs_all[lo + idx_k]) + (cd_k - float(nds_all[lo + idx_k]))
                    nda_all[lo + idx_k] = np.float32(cd_k + a0)
                    inv_all[lo + idx_k] = np.float32(1.0 / (nz_k + es0))
            zs_m[zi + s] = np.uint16(1 << zn)
            mp += 1


def _exact_step_pk_impl(
    ws: np.ndarray,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    nda_all: np.ndarray,
    nds_all: np.ndarray,
    inv_all: np.ndarray,
    nzs_all: np.ndarray,
    n_streams: int,
    n_models: int,
    ks: np.ndarray,
    lane_offs: np.ndarray,
    s_kA: np.ndarray,
    alphas: np.ndarray,
    etas: np.ndarray,
    esums: np.ndarray,
    i: int,
    u: float,
    out_m: np.ndarray,
    ds_buf: np.ndarray,
) -> None:
    """Zero-allocation undo of arbitrary-split bitmask z0->zt and exact IEEE-754 float64 step."""
    w = int(ws[i])
    row_base = w * (n_streams * 16)
    zi = i * n_streams
    mp = 0
    for s in range(n_streams):
        m0 = int(zs_m[zi + s])
        mt = int(out_m[s])
        kA = int(s_kA[s])
        if kA > 0:
            maskA = (1 << kA) - 1
            # Model A (lanes 0..kA-1)
            m = mp
            km = ks[m]; lo = lane_offs[m]; a0 = alphas[m]; et0 = etas[m]; es0 = esums[m]
            z0 = ctz16(m0 & maskA); zt = ctz16(mt & maskA)
            if zt != z0:
                nzw_all[row_base + lo + zt] -= np.float32(1.0)
                nzw_all[row_base + lo + z0] += np.float32(1.0)
                nda_all[lo + zt] -= np.float32(1.0)
                nda_all[lo + z0] += np.float32(1.0)
            dist_cum = 0.0
            for k in range(km):
                cw = np.rint(float(nzw_all[row_base + lo + k]) - et0)
                cd = np.rint(float(nda_all[lo + k]) - a0)
                nzk = float(nzs_all[lo + k]) + (cd - float(nds_all[lo + k]))
                if k == z0:
                    val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
                else:
                    val = (cw + et0) / (nzk + es0) * (cd + a0)
                dist_cum += val
                ds_buf[k] = dist_cum
            r = u * dist_cum
            znA = 0
            for k in range(km - 1):
                if r > ds_buf[k]:
                    znA += 1
            if znA != z0:
                cw0 = np.rint(float(nzw_all[row_base + lo + z0]) - et0) - 1.0
                cw1 = np.rint(float(nzw_all[row_base + lo + znA]) - et0) + 1.0
                nzw_all[row_base + lo + z0] = np.float32(cw0 + et0)
                nzw_all[row_base + lo + znA] = np.float32(cw1 + et0)
                cd0 = np.rint(float(nda_all[lo + z0]) - a0) - 1.0
                cd1 = np.rint(float(nda_all[lo + znA]) - a0) + 1.0
                nda_all[lo + z0] = np.float32(cd0 + a0)
                nda_all[lo + znA] = np.float32(cd1 + a0)
            for idx_k in (np.int64(z0), np.int64(zt), np.int64(znA)):
                if idx_k < km:
                    cd_k = np.rint(float(nda_all[lo + idx_k]) - a0)
                    nz_k = float(nzs_all[lo + idx_k]) + (cd_k - float(nds_all[lo + idx_k]))
                    nda_all[lo + idx_k] = np.float32(cd_k + a0)
                    inv_all[lo + idx_k] = np.float32(1.0 / (nz_k + es0))
            # Model B (lanes kA..kA+kB-1)
            m = mp + 1
            km = ks[m]; lo = lane_offs[m]; a0 = alphas[m]; et0 = etas[m]; es0 = esums[m]
            z0 = ctz16(m0 >> kA); zt = ctz16(mt >> kA)
            if zt != z0:
                nzw_all[row_base + lo + zt] -= np.float32(1.0)
                nzw_all[row_base + lo + z0] += np.float32(1.0)
                nda_all[lo + zt] -= np.float32(1.0)
                nda_all[lo + z0] += np.float32(1.0)
            dist_cum = 0.0
            for k in range(km):
                cw = np.rint(float(nzw_all[row_base + lo + k]) - et0)
                cd = np.rint(float(nda_all[lo + k]) - a0)
                nzk = float(nzs_all[lo + k]) + (cd - float(nds_all[lo + k]))
                if k == z0:
                    val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
                else:
                    val = (cw + et0) / (nzk + es0) * (cd + a0)
                dist_cum += val
                ds_buf[k] = dist_cum
            r = u * dist_cum
            znB = 0
            for k in range(km - 1):
                if r > ds_buf[k]:
                    znB += 1
            if znB != z0:
                cw0 = np.rint(float(nzw_all[row_base + lo + z0]) - et0) - 1.0
                cw1 = np.rint(float(nzw_all[row_base + lo + znB]) - et0) + 1.0
                nzw_all[row_base + lo + z0] = np.float32(cw0 + et0)
                nzw_all[row_base + lo + znB] = np.float32(cw1 + et0)
                cd0 = np.rint(float(nda_all[lo + z0]) - a0) - 1.0
                cd1 = np.rint(float(nda_all[lo + znB]) - a0) + 1.0
                nda_all[lo + z0] = np.float32(cd0 + a0)
                nda_all[lo + znB] = np.float32(cd1 + a0)
            for idx_k in (np.int64(z0), np.int64(zt), np.int64(znB)):
                if idx_k < km:
                    cd_k = np.rint(float(nda_all[lo + idx_k]) - a0)
                    nz_k = float(nzs_all[lo + idx_k]) + (cd_k - float(nds_all[lo + idx_k]))
                    nda_all[lo + idx_k] = np.float32(cd_k + a0)
                    inv_all[lo + idx_k] = np.float32(1.0 / (nz_k + es0))
            zs_m[zi + s] = np.uint16((1 << znA) | (1 << (kA + znB)))
            mp += 2
        else:
            m = mp
            km = ks[m]; lo = lane_offs[m]; a0 = alphas[m]; et0 = etas[m]; es0 = esums[m]
            z0 = ctz16(m0); zt = ctz16(mt)
            if zt != z0:
                nzw_all[row_base + lo + zt] -= np.float32(1.0)
                nzw_all[row_base + lo + z0] += np.float32(1.0)
                nda_all[lo + zt] -= np.float32(1.0)
                nda_all[lo + z0] += np.float32(1.0)
            dist_cum = 0.0
            for k in range(km):
                cw = np.rint(float(nzw_all[row_base + lo + k]) - et0)
                cd = np.rint(float(nda_all[lo + k]) - a0)
                nzk = float(nzs_all[lo + k]) + (cd - float(nds_all[lo + k]))
                if k == z0:
                    val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
                else:
                    val = (cw + et0) / (nzk + es0) * (cd + a0)
                dist_cum += val
                ds_buf[k] = dist_cum
            r = u * dist_cum
            zn = 0
            for k in range(km - 1):
                if r > ds_buf[k]:
                    zn += 1
            if zn != z0:
                cw0 = np.rint(float(nzw_all[row_base + lo + z0]) - et0) - 1.0
                cw1 = np.rint(float(nzw_all[row_base + lo + zn]) - et0) + 1.0
                nzw_all[row_base + lo + z0] = np.float32(cw0 + et0)
                nzw_all[row_base + lo + zn] = np.float32(cw1 + et0)
                cd0 = np.rint(float(nda_all[lo + z0]) - a0) - 1.0
                cd1 = np.rint(float(nda_all[lo + zn]) - a0) + 1.0
                nda_all[lo + z0] = np.float32(cd0 + a0)
                nda_all[lo + zn] = np.float32(cd1 + a0)
            for idx_k in (np.int64(z0), np.int64(zt), np.int64(zn)):
                if idx_k < km:
                    cd_k = np.rint(float(nda_all[lo + idx_k]) - a0)
                    nz_k = float(nzs_all[lo + idx_k]) + (cd_k - float(nds_all[lo + idx_k]))
                    nda_all[lo + idx_k] = np.float32(cd_k + a0)
                    inv_all[lo + idx_k] = np.float32(1.0 / (nz_k + es0))
            zs_m[zi + s] = np.uint16(1 << zn)
            mp += 1


def _sample_octa5_zmm_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    ndz_all: np.ndarray,
    nz_all: np.ndarray,
    ks: np.ndarray,
    lane_offs: np.ndarray,
    s_kA: np.ndarray,
    vm16: np.ndarray,
    addc: np.ndarray,
    bidx: np.ndarray,
    eidx: np.ndarray,
    alphas: np.ndarray,
    etas: np.ndarray,
    esums: np.ndarray,
    rands64: np.ndarray,
    rands32: np.ndarray,
) -> None:
    """5-ZMM-stream `PACKED16` sweep (3x pk + 1x s8 + 1x s12 = 8 models in 5 ZMMs)."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    tot = 80
    nda = np.zeros(tot, dtype=np.float32)
    inv = np.zeros(tot, dtype=np.float32)
    stp = np.zeros(tot, dtype=np.float32)
    nds = np.zeros(tot, dtype=np.int32)
    nzs = np.zeros(tot, dtype=np.int32)
    out_m = np.zeros(5, dtype=np.uint16)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for m in range(8):
        lo = lane_offs[m]
        es0 = esums[m]
        for k in range(ks[m]):
            nz_v = nz_all[lo + k]
            nzs[lo + k] = nz_v
            v_nz = float(nz_v) + es0
            if v_nz < min_nz:
                min_nz = v_nz
    if min_nz < 1.0:
        min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6:
        tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    onem = np.uint16(1)
    ws_base = ws.ctypes.data
    r32_base = rands32.ctypes.data
    zs_base = zs_m.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d])
        end = int(indptr[d + 1])
        if start == end:
            continue
        db = d * tot
        for m in range(8):
            lo = lane_offs[m]
            a0 = alphas[m]
            es0 = esums[m]
            for k in range(ks[m]):
                cnt = int(ndz_all[db + lo + k])
                nds[lo + k] = cnt
                na = float(cnt) + a0
                nda[lo + k] = np.float32(na)
                ik = 1.0 / (float(nzs[lo + k]) + es0)
                inv[lo + k] = np.float32(ik)
                stp[lo + k] = np.float32(ik * ik)
        cur = start
        next_refresh = start + chunk_sz
        while cur < end:
            blk_end = next_refresh
            if blk_end > end:
                blk_end = end
            rem_r = n_rand - r_idx
            if blk_end - cur > rem_r:
                blk_end = cur + rem_r
            n_len = blk_end - cur
            adv = _leaf_octa5(
                ws_base + cur * 4, r32_base + r_idx * 4, zs_base + cur * 10,
                nzw_all.ctypes.data, nda.ctypes.data, inv.ctypes.data, stp.ctypes.data,
                vm16.ctypes.data, addc.ctypes.data, bidx.ctypes.data, eidx.ctypes.data,
                out_m.ctypes.data, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand:
                r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]
                r_idx += 1
                if r_idx == n_rand:
                    r_idx = 0
                exact_step_pk(
                    ws, zs_m, nzw_all, nda, nds, inv, nzs,
                    5, 8, ks, lane_offs, s_kA, alphas, etas, esums, cur, u, out_m, ds_buf,
                )
                cur += 1
            if cur >= next_refresh and cur < end:
                next_refresh = cur + chunk_sz
                for m in range(8):
                    lo = lane_offs[m]
                    a0 = alphas[m]
                    es0 = esums[m]
                    for k in range(ks[m]):
                        v = int(np.rint(float(nda[lo + k]) - a0))
                        nzs[lo + k] += v - nds[lo + k]
                        nds[lo + k] = v
                        na = float(v) + a0
                        nda[lo + k] = np.float32(na)
                        ik = 1.0 / (float(nzs[lo + k]) + es0)
                        inv[lo + k] = np.float32(ik)
                        stp[lo + k] = np.float32(ik * ik)
        for m in range(8):
            lo = lane_offs[m]
            a0 = alphas[m]
            for k in range(ks[m]):
                v = int(np.rint(float(nda[lo + k]) - a0))
                ndz_all[db + lo + k] = v
                nzs[lo + k] += v - nds[lo + k]
    for m in range(8):
        lo = lane_offs[m]
        for k in range(ks[m]):
            nz_all[lo + k] = nzs[lo + k]


def _snap_nzw_pre_eta_impl(nzw_all: np.ndarray, eta: float) -> None:
    """Snap pre-eta float32 word-topic table back to exact `int + eta`."""
    for i in range(nzw_all.shape[0]):
        nzw_all[i] = np.float32(np.rint(float(nzw_all[i]) - eta) + eta)


def _sample_octa6_zmm_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    ndz_all: np.ndarray,
    nz_all: np.ndarray,
    ks: np.ndarray,
    lane_offs: np.ndarray,
    s_is_p8: np.ndarray,
    vm16: np.ndarray,
    alphas: np.ndarray,
    etas: np.ndarray,
    esums: np.ndarray,
    eta_shared: float,
    rands64: np.ndarray,
    rands32: np.ndarray,
) -> None:
    """Drop-`c_phi` bitmask-zs 8-model 6-ZMM-stream (2x p8 + 4x s12) sweep."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    tot = 96
    nda = np.zeros(tot, dtype=np.float32)
    inv = np.zeros(tot, dtype=np.float32)
    stp = np.zeros(tot, dtype=np.float32)
    nds = np.zeros(tot, dtype=np.int32)
    nzs = np.zeros(tot, dtype=np.int32)
    out_m = np.zeros(6, dtype=np.uint16)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for m in range(8):
        lo = lane_offs[m]
        es0 = esums[m]
        for k in range(ks[m]):
            nz_v = nz_all[lo + k]
            nzs[lo + k] = nz_v
            v_nz = float(nz_v) + es0
            if v_nz < min_nz:
                min_nz = v_nz
    if min_nz < 1.0:
        min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6:
        tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    eta32 = np.float32(eta_shared)
    one32 = np.float32(1.0)
    ws_base = ws.ctypes.data
    r32_base = rands32.ctypes.data
    zs_base = zs_m.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d])
        end = int(indptr[d + 1])
        if start == end:
            continue
        db = d * tot
        for m in range(8):
            lo = lane_offs[m]
            a0 = alphas[m]
            es0 = esums[m]
            for k in range(ks[m]):
                cnt = int(ndz_all[db + lo + k])
                nds[lo + k] = cnt
                na = float(cnt) + a0
                nda[lo + k] = np.float32(na)
                ik = 1.0 / (float(nzs[lo + k]) + es0)
                inv[lo + k] = np.float32(ik)
                stp[lo + k] = np.float32(ik * ik)
        cur = start
        next_refresh = start + chunk_sz
        while cur < end:
            blk_end = next_refresh
            if blk_end > end:
                blk_end = end
            rem_r = n_rand - r_idx
            if blk_end - cur > rem_r:
                blk_end = cur + rem_r
            n_len = blk_end - cur
            adv = _leaf_octa6(
                ws_base + cur * 4, r32_base + r_idx * 4, zs_base + cur * 12,
                nzw_all.ctypes.data, nda.ctypes.data, inv.ctypes.data, stp.ctypes.data,
                vm16.ctypes.data, out_m.ctypes.data, eta32, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand:
                r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]
                r_idx += 1
                if r_idx == n_rand:
                    r_idx = 0
                exact_step_super(
                    ws, zs_m, nzw_all, nda, nds, inv, nzs,
                    6, 8, ks, lane_offs, s_is_p8, alphas, etas, esums, cur, u, out_m, ds_buf,
                )
                cur += 1
            if cur >= next_refresh and cur < end:
                next_refresh = cur + chunk_sz
                for m in range(8):
                    lo = lane_offs[m]
                    a0 = alphas[m]
                    es0 = esums[m]
                    for k in range(ks[m]):
                        v = int(np.rint(float(nda[lo + k]) - a0))
                        nzs[lo + k] += v - nds[lo + k]
                        nds[lo + k] = v
                        na = float(v) + a0
                        nda[lo + k] = np.float32(na)
                        ik = 1.0 / (float(nzs[lo + k]) + es0)
                        inv[lo + k] = np.float32(ik)
                        stp[lo + k] = np.float32(ik * ik)
        for m in range(8):
            lo = lane_offs[m]
            a0 = alphas[m]
            for k in range(ks[m]):
                v = int(np.rint(float(nda[lo + k]) - a0))
                ndz_all[db + lo + k] = v
                nzs[lo + k] += v - nds[lo + k]
    for m in range(8):
        lo = lane_offs[m]
        for k in range(ks[m]):
            nz_all[lo + k] = nzs[lo + k]


def _sample_trio3_zmm_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    ndz_all: np.ndarray,
    nz_all: np.ndarray,
    ks: np.ndarray,
    lane_offs: np.ndarray,
    s_is_p8: np.ndarray,
    vm16: np.ndarray,
    alphas: np.ndarray,
    etas: np.ndarray,
    esums: np.ndarray,
    eta_shared: float,
    rands64: np.ndarray,
    rands32: np.ndarray,
) -> None:
    """Drop-`c_phi` bitmask-zs 4-model 3-ZMM-stream (1x p8 + 2x s12) sweep."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    tot = 48
    nda = np.zeros(tot, dtype=np.float32)
    inv = np.zeros(tot, dtype=np.float32)
    stp = np.zeros(tot, dtype=np.float32)
    nds = np.zeros(tot, dtype=np.int32)
    nzs = np.zeros(tot, dtype=np.int32)
    out_m = np.zeros(3, dtype=np.uint16)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for m in range(4):
        lo = lane_offs[m]
        es0 = esums[m]
        for k in range(ks[m]):
            nz_v = nz_all[lo + k]
            nzs[lo + k] = nz_v
            v_nz = float(nz_v) + es0
            if v_nz < min_nz:
                min_nz = v_nz
    if min_nz < 1.0:
        min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6:
        tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    eta32 = np.float32(eta_shared)
    one32 = np.float32(1.0)
    ws_base = ws.ctypes.data
    r32_base = rands32.ctypes.data
    zs_base = zs_m.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d])
        end = int(indptr[d + 1])
        if start == end:
            continue
        db = d * tot
        for m in range(4):
            lo = lane_offs[m]
            a0 = alphas[m]
            es0 = esums[m]
            for k in range(ks[m]):
                cnt = int(ndz_all[db + lo + k])
                nds[lo + k] = cnt
                na = float(cnt) + a0
                nda[lo + k] = np.float32(na)
                ik = 1.0 / (float(nzs[lo + k]) + es0)
                inv[lo + k] = np.float32(ik)
                stp[lo + k] = np.float32(ik * ik)
        cur = start
        next_refresh = start + chunk_sz
        while cur < end:
            blk_end = next_refresh
            if blk_end > end:
                blk_end = end
            rem_r = n_rand - r_idx
            if blk_end - cur > rem_r:
                blk_end = cur + rem_r
            n_len = blk_end - cur
            adv = _leaf_trio3(
                ws_base + cur * 4, r32_base + r_idx * 4, zs_base + cur * 6,
                nzw_all.ctypes.data, nda.ctypes.data, inv.ctypes.data, stp.ctypes.data,
                vm16.ctypes.data, out_m.ctypes.data, eta32, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand:
                r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]
                r_idx += 1
                if r_idx == n_rand:
                    r_idx = 0
                exact_step_super(
                    ws, zs_m, nzw_all, nda, nds, inv, nzs,
                    3, 4, ks, lane_offs, s_is_p8, alphas, etas, esums, cur, u, out_m, ds_buf,
                )
                cur += 1
            if cur >= next_refresh and cur < end:
                next_refresh = cur + chunk_sz
                for m in range(4):
                    lo = lane_offs[m]
                    a0 = alphas[m]
                    es0 = esums[m]
                    for k in range(ks[m]):
                        v = int(np.rint(float(nda[lo + k]) - a0))
                        nzs[lo + k] += v - nds[lo + k]
                        nds[lo + k] = v
                        na = float(v) + a0
                        nda[lo + k] = np.float32(na)
                        ik = 1.0 / (float(nzs[lo + k]) + es0)
                        inv[lo + k] = np.float32(ik)
                        stp[lo + k] = np.float32(ik * ik)
        for m in range(4):
            lo = lane_offs[m]
            a0 = alphas[m]
            for k in range(ks[m]):
                v = int(np.rint(float(nda[lo + k]) - a0))
                ndz_all[db + lo + k] = v
                nzs[lo + k] += v - nds[lo + k]
    for m in range(4):
        lo = lane_offs[m]
        for k in range(ks[m]):
            nz_all[lo + k] = nzs[lo + k]


def _sample_single_zmm12_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs: np.ndarray, nzw_f: np.ndarray, ndz: np.ndarray, nz: np.ndarray,
    k0: int, a0: float, et0: float, es0: float, rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Speculative c_dec/c_inc 16-wide float32 vector sweep specialized for k0 <= 12."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda = np.zeros(16, dtype=np.float32)
    inv = np.zeros(16, dtype=np.float32)
    stp = np.zeros(16, dtype=np.float32)
    c = np.zeros(16, dtype=np.float32)
    cdec = np.zeros(16, dtype=np.float32)
    out_m = np.zeros(1, dtype=np.uint16)
    sink = np.zeros(16, dtype=np.float32)
    nd_s = np.zeros(16, dtype=np.int32)
    nz_s = np.zeros(16, dtype=np.int32)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nz_s[k] = nz[k]
        v_nz = float(nz[k]) + es0
        if v_nz < min_nz:
            min_nz = v_nz
    if min_nz < 1.0:
        min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6:
        tol_f = 6.0e-6
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0)
    k7m = np.uint16(0xFF00)
    onem = np.uint16(1)
    ws_b = ws.ctypes.data
    r32_b = rands32.ctypes.data
    zs_b = zs.ctypes.data
    r_idx = 0
    for d in range(n_docs):
        start = int(indptr[d])
        end = int(indptr[d + 1])
        if start == end:
            continue
        for k in range(k0):
            cnt = int(ndz[d, k])
            nd_s[k] = cnt
            na = float(cnt) + a0
            nda[k] = np.float32(na)
            ik = 1.0 / (float(nz_s[k]) + es0)
            st = ik * ik
            inv[k] = np.float32(ik)
            stp[k] = np.float32(st)
            c[k] = np.float32(na * ik)
            cdec[k] = np.float32((na - 1.0) * (ik + st))
        cur = start
        nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem:
                blk_end = cur + rem
            n_len = blk_end - cur
            adv = _leaf_s12(
                ws_b + cur * 4, r32_b + r_idx * 4,
                zs_b + cur * 2, nzw_f.ctypes.data, nda.ctypes.data,
                inv.ctypes.data, stp.ctypes.data, c.ctypes.data, cdec.ctypes.data,
                np.int32(k0), out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand:
                r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]
                r_idx += 1
                if r_idx == n_rand:
                    r_idx = 0
                exact_step_f32(ws, zs, nzw_f, nda, nd_s, inv, stp, c, cdec, nz_s, k0, 16, a0, et0, es0, cur, u, ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0):
                    v = int(np.rint(float(nda[k]) - a0))
                    nz_s[k] += v - nd_s[k]
                    nd_s[k] = v
                    na = float(v) + a0
                    nda[k] = np.float32(na)
                    ik = 1.0 / (float(nz_s[k]) + es0)
                    st = ik * ik
                    inv[k] = np.float32(ik)
                    stp[k] = np.float32(st)
                    c[k] = np.float32(na * ik)
                    cdec[k] = np.float32((na - 1.0) * (ik + st))
        for k in range(k0):
            v = int(np.rint(float(nda[k]) - a0))
            ndz[d, k] = v
            nz_s[k] += v - nd_s[k]
    for k in range(k0):
        nz[k] = nz_s[k]


def _sample_pair_zmm_8_12_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs0: np.ndarray, nzw0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, nzw1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Dual-model speculative c_dec/c_inc (8-wide + 12-fast) vector sweep for k0 <= 8, k1 <= 12."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda0 = np.zeros(8, np.float32); inv0 = np.zeros(8, np.float32); st0 = np.zeros(8, np.float32); c0 = np.zeros(8, np.float32); cd0 = np.zeros(8, np.float32); nds0 = np.zeros(8, np.int32); nzs0 = np.zeros(8, np.int32)
    nda1 = np.zeros(16, np.float32); inv1 = np.zeros(16, np.float32); st1 = np.zeros(16, np.float32); c1 = np.zeros(16, np.float32); cd1 = np.zeros(16, np.float32); nds1 = np.zeros(16, np.int32); nzs1 = np.zeros(16, np.int32)
    out_m = np.zeros(2, np.uint16)
    sink = np.zeros(32, np.float32)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nzs0[k] = nz0[k]
        v_nz = float(nz0[k]) + es0
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k1):
        nzs1[k] = nz1[k]
        v_nz = float(nz1[k]) + es1
        if v_nz < min_nz: min_nz = v_nz
    if min_nz < 1.0: min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6: tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data; zs0_b = zs0.ctypes.data; zs1_b = zs1.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d]); end = int(indptr[d + 1])
        if start == end: continue
        for k in range(k0): cnt = int(ndz0[d, k]); nds0[k] = cnt; na = float(cnt)+a0; nda0[k] = np.float32(na); ik = 1.0/(float(nzs0[k])+es0); st = ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k1): cnt = int(ndz1[d, k]); nds1[k] = cnt; na = float(cnt)+a1; nda1[k] = np.float32(na); ik = 1.0/(float(nzs1[k])+es1); st = ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        cur = start; nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem: blk_end = cur + rem
            n_len = blk_end - cur
            adv = _leaf_p8_12(
                ws_b + cur * 4, r32_b + r_idx * 4,
                zs0_b + cur, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                zs1_b + cur * 2, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand: r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]; r_idx += 1
                if r_idx == n_rand: r_idx = 0
                exact_step_opt_f32(ws, zs0, nzw0, nda0, nds0, inv0, st0, c0, cd0, nzs0, k0, 8, a0, et0, es0, cur, u, int(out_m[0]), ds_buf)
                exact_step_opt_f32(ws, zs1, nzw1, nda1, nds1, inv1, st1, c1, cd1, nzs1, k1, 16, a1, et1, es1, cur, u, int(out_m[1]), ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0): v = int(np.rint(float(nda0[k])-a0)); nzs0[k] += v - nds0[k]; nds0[k] = v; na = float(v)+a0; nda0[k]=np.float32(na); ik=1.0/(float(nzs0[k])+es0); st=ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k1): v = int(np.rint(float(nda1[k])-a1)); nzs1[k] += v - nds1[k]; nds1[k] = v; na = float(v)+a1; nda1[k]=np.float32(na); ik=1.0/(float(nzs1[k])+es1); st=ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k0): v = int(np.rint(float(nda0[k]) - a0)); ndz0[d, k] = v; nzs0[k] += v - nds0[k]
        for k in range(k1): v = int(np.rint(float(nda1[k]) - a1)); ndz1[d, k] = v; nzs1[k] += v - nds1[k]
    for k in range(k0): nz0[k] = nzs0[k]
    for k in range(k1): nz1[k] = nzs1[k]


def _mt19937_twist_temper_impl(mt: np.ndarray, out: np.ndarray) -> None:
    """Branchless SIMD-vectorizable MT19937 twist + 624-word batch temper."""
    mA = uint32(0x9908B0DF)
    hi = uint32(0x80000000)
    lo = uint32(0x7FFFFFFF)
    one = uint32(1)
    z0 = uint32(0)
    for i in range(227):
        y = uint32((mt[i] & hi) | (mt[i + 1] & lo))
        mt[i] = uint32(mt[i + 397] ^ (y >> one) ^ (uint32(z0 - (y & one)) & mA))
    for i in range(227, 623):
        y = uint32((mt[i] & hi) | (mt[i + 1] & lo))
        mt[i] = uint32(mt[i - 227] ^ (y >> one) ^ (uint32(z0 - (y & one)) & mA))
    y = uint32((mt[623] & hi) | (mt[0] & lo))
    mt[623] = uint32(mt[396] ^ (y >> one) ^ (uint32(z0 - (y & one)) & mA))
    for i in range(624):
        v = mt[i]
        v = uint32(v ^ (v >> uint32(11)))
        v = uint32(v ^ (uint32(v << uint32(7)) & uint32(0x9D2C5680)))
        v = uint32(v ^ (uint32(v << uint32(15)) & uint32(0xEFC60000)))
        out[i] = uint32(v ^ (v >> uint32(18)))


def _mt19937_temper_only_impl(mt: np.ndarray, out: np.ndarray) -> None:
    for i in range(624):
        v = mt[i]
        v = uint32(v ^ (v >> uint32(11)))
        v = uint32(v ^ (uint32(v << uint32(7)) & uint32(0x9D2C5680)))
        v = uint32(v ^ (uint32(v << uint32(15)) & uint32(0xEFC60000)))
        out[i] = uint32(v ^ (v >> uint32(18)))


def _mt19937_shuffle_f64_impl(arr: np.ndarray, mt: np.ndarray, mt_out: np.ndarray, pos: int) -> int:
    """Bit-exact nogil MT19937 shuffle with branchless rejection + 16-ahead prefetch (2.42x faster)."""
    n = arr.shape[0]
    p = pos
    jbuf = np.empty(256, dtype=np.int32)
    base_ptr = arr.ctypes.data
    i = n - 1
    while i > 0:
        mask = uint32(i)
        mask |= mask >> uint32(1)
        mask |= mask >> uint32(2)
        mask |= mask >> uint32(4)
        mask |= mask >> uint32(8)
        mask |= mask >> uint32(16)
        low = int(mask >> uint32(1))
        while i > low:
            blk = i - low
            if blk > 256:
                blk = 256
            b = 0
            while b < blk:
                if p >= 624:
                    mt19937_twist_temper(mt, mt_out)
                    p = 0
                val = mt_out[p] & mask
                p += 1
                jbuf[b] = int(val)
                b += 1 if val <= uint32(i - b) else 0
            pf_init = 16 if blk > 16 else blk
            for b in range(pf_init):
                _prefetch_f64(base_ptr, jbuf[b])
            for b in range(blk):
                if b + 16 < blk:
                    _prefetch_f64(base_ptr, jbuf[b + 16])
                ii = i - b
                jj = jbuf[b]
                tmp = arr[ii]
                arr[ii] = arr[jj]
                arr[jj] = tmp
            i -= blk
    return p


def _mt19937_shuffle_f64_f32_impl(
    arr: np.ndarray,
    arr32: np.ndarray,
    mt: np.ndarray,
    mt_out: np.ndarray,
    pos: int,
) -> int:
    """Bit-exact nogil MT19937 shuffle + contiguous float64->float32 cast."""
    p = mt19937_shuffle_f64(arr, mt, mt_out, pos)
    n = arr.shape[0]
    for i in range(n):
        arr32[i] = np.float32(arr[i])
    return p


def _mt19937_shuffle_copy_f64_impl(
    src: np.ndarray,
    dst: np.ndarray,
    mt: np.ndarray,
    mt_out: np.ndarray,
    pos: int,
) -> int:
    """Bit-exact nogil MT19937 shuffle + copy into ring slot (zero GIL)."""
    p = mt19937_shuffle_f64(src, mt, mt_out, pos)
    n = src.shape[0]
    for i in range(n):
        dst[i] = src[i]
    return p


def _mt19937_shuffle_copy_f64_f32_impl(
    src: np.ndarray,
    dst64: np.ndarray,
    dst32: np.ndarray,
    mt: np.ndarray,
    mt_out: np.ndarray,
    pos: int,
) -> int:
    """Bit-exact nogil MT19937 shuffle + fused copy to float64 and float32 ring slots."""
    p = mt19937_shuffle_f64(src, mt, mt_out, pos)
    n = src.shape[0]
    for i in range(n):
        v = src[i]
        dst64[i] = v
        dst32[i] = np.float32(v)
    return p


def _exact_step_f32_impl(
    ws: np.ndarray,
    zs: np.ndarray,
    nzw_f: np.ndarray,
    nda_f: np.ndarray,
    nd_start: np.ndarray,
    inv_f: np.ndarray,
    stp_f: np.ndarray,
    c_f: np.ndarray,
    cdec_f: np.ndarray,
    nz_start: np.ndarray,
    km: int,
    stride: int,
    a0: float,
    et0: float,
    es0: float,
    i: int,
    u: float,
    ds_buf: np.ndarray,
) -> None:
    """Zero-allocation exact IEEE-754 float64 fallback for pre_eta speculative ZMM kernels."""
    w = int(ws[i])
    z0 = ctz16(int(zs[i]))
    base = w * stride
    dist_cum = 0.0
    for k in range(km):
        cw = np.rint(float(nzw_f[base + k]) - et0)
        cd = np.rint(float(nda_f[k]) - a0)
        nzk = float(nz_start[k]) + (cd - float(nd_start[k]))
        if k == z0:
            val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
        else:
            val = (cw + et0) / (nzk + es0) * (cd + a0)
        dist_cum += val
        ds_buf[k] = dist_cum
    r = u * dist_cum
    zn = 0
    for k in range(km - 1):
        if r > ds_buf[k]:
            zn += 1
    if zn != z0:
        zs[i] = 1 << zn
        cw0 = np.rint(float(nzw_f[base + z0]) - et0) - 1.0
        cw1 = np.rint(float(nzw_f[base + zn]) - et0) + 1.0
        nzw_f[base + z0] = np.float32(cw0 + et0)
        nzw_f[base + zn] = np.float32(cw1 + et0)
        cd0 = np.rint(float(nda_f[z0]) - a0) - 1.0
        cd1 = np.rint(float(nda_f[zn]) - a0) + 1.0
        nda_f[z0] = np.float32(cd0 + a0)
        nda_f[zn] = np.float32(cd1 + a0)
        nz0 = float(nz_start[z0]) + (cd0 - float(nd_start[z0]))
        nz1 = float(nz_start[zn]) + (cd1 - float(nd_start[zn]))
        ik0 = 1.0 / (nz0 + es0)
        ik1 = 1.0 / (nz1 + es0)
        inv_f[z0] = np.float32(ik0)
        inv_f[zn] = np.float32(ik1)
        c_f[z0] = np.float32((cd0 + a0) * ik0)
        c_f[zn] = np.float32((cd1 + a0) * ik1)
        cdec_f[z0] = np.float32((cd0 - 1.0 + a0) * (ik0 + float(stp_f[z0])))
        cdec_f[zn] = np.float32((cd1 - 1.0 + a0) * (ik1 + float(stp_f[zn])))


def _exact_step_opt_f32_impl(
    ws: np.ndarray,
    zs: np.ndarray,
    nzw_f: np.ndarray,
    nda_f: np.ndarray,
    nd_start: np.ndarray,
    inv_f: np.ndarray,
    stp_f: np.ndarray,
    c_f: np.ndarray,
    cdec_f: np.ndarray,
    nz_start: np.ndarray,
    km: int,
    stride: int,
    a0: float,
    et0: float,
    es0: float,
    i: int,
    u: float,
    mt_mask: int,
    ds_buf: np.ndarray,
) -> None:
    """Zero-allocation undo of optimistic z0->zt and exact IEEE-754 float64 step."""
    w = int(ws[i])
    z0 = ctz16(int(zs[i]))
    zt = ctz16(int(mt_mask))
    base = w * stride
    if zt != z0:
        nzw_f[base + zt] -= np.float32(1.0)
        nzw_f[base + z0] += np.float32(1.0)
        nda_f[zt] -= np.float32(1.0)
        nda_f[z0] += np.float32(1.0)
    dist_cum = 0.0
    for k in range(km):
        cw = np.rint(float(nzw_f[base + k]) - et0)
        cd = np.rint(float(nda_f[k]) - a0)
        nzk = float(nz_start[k]) + (cd - float(nd_start[k]))
        if k == z0:
            val = ((cw - 1.0) + et0) / ((nzk - 1.0) + es0) * ((cd - 1.0) + a0)
        else:
            val = (cw + et0) / (nzk + es0) * (cd + a0)
        dist_cum += val
        ds_buf[k] = dist_cum
    r = u * dist_cum
    zn = 0
    for k in range(km - 1):
        if r > ds_buf[k]:
            zn += 1
    zs[i] = 1 << zn
    if zn != z0:
        cw0 = np.rint(float(nzw_f[base + z0]) - et0) - 1.0
        cw1 = np.rint(float(nzw_f[base + zn]) - et0) + 1.0
        nzw_f[base + z0] = np.float32(cw0 + et0)
        nzw_f[base + zn] = np.float32(cw1 + et0)
        cd0 = np.rint(float(nda_f[z0]) - a0) - 1.0
        cd1 = np.rint(float(nda_f[zn]) - a0) + 1.0
        nda_f[z0] = np.float32(cd0 + a0)
        nda_f[zn] = np.float32(cd1 + a0)
    for idx_k in (np.int64(z0), np.int64(zt), np.int64(zn)):
        if idx_k < km:
            cd_k = np.rint(float(nda_f[idx_k]) - a0)
            nz_k = float(nz_start[idx_k]) + (cd_k - float(nd_start[idx_k]))
            ik_k = 1.0 / (nz_k + es0)
            nda_f[idx_k] = np.float32(cd_k + a0)
            inv_f[idx_k] = np.float32(ik_k)
            c_f[idx_k] = np.float32((cd_k + a0) * ik_k)
            cdec_f[idx_k] = np.float32((cd_k - 1.0 + a0) * (ik_k + float(stp_f[idx_k])))


def _csr_t_to_ws_indptr_ones_impl(
    src_indptr: np.ndarray,
    src_indices: np.ndarray,
    src_data: np.ndarray,
    n_rows_src: int,
    n_cols_src: int,
):
    """1-pass exact (W, D) binary CSR -> (D, W) sorted (ws, indptr, doc_len, ok)."""
    nnz = src_indices.shape[0]
    doc_len = np.zeros(n_cols_src, dtype=np.int32)
    for p in range(nnz):
        if src_data[p] != 1:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), doc_len, False
        doc_len[src_indices[p]] += 1
    indptr = np.empty(n_cols_src + 1, dtype=np.int32)
    cur_pos = np.empty(n_cols_src, dtype=np.int32)
    acc = 0
    for d in range(n_cols_src):
        indptr[d] = acc
        cur_pos[d] = acc
        acc += doc_len[d]
    indptr[n_cols_src] = acc
    ws = np.empty(nnz, dtype=np.int32)
    for w in range(n_rows_src):
        s = int(src_indptr[w])
        e = int(src_indptr[w + 1])
        for p in range(s, e):
            d = int(src_indices[p])
            pos = cur_pos[d]
            ws[pos] = w
            cur_pos[d] = pos + 1
    return ws, indptr, doc_len, True


def _init_zmm_assignments_u8_impl(
    ws: np.ndarray, indptr: np.ndarray, k: int, lda_eta: float,
    zs_m: np.ndarray, nzw_f: np.ndarray, ndz: np.ndarray, nz: np.ndarray,
) -> None:
    """Single-pass bitmask-zs + exact float32 pre_eta init for stride-8 ZMM models."""
    n_docs = indptr.shape[0] - 1
    z = 0
    one_f = np.float32(1.0)
    for d in range(n_docs):
        s = indptr[d]
        e = indptr[d + 1]
        for i in range(s, e):
            zs_m[i] = np.uint8(1 << z)
            ndz[d, z] += 1
            nzw_f[int(ws[i]) * 8 + z] += one_f
            nz[z] += 1
            z += 1
            if z == k:
                z = 0
    if lda_eta != 0.0:
        e32 = np.float32(lda_eta)
        for j in range(nzw_f.shape[0]):
            nzw_f[j] += e32


def _init_zmm_assignments_u16_impl(
    ws: np.ndarray, indptr: np.ndarray, k: int, lda_eta: float,
    zs_m: np.ndarray, nzw_f: np.ndarray, ndz: np.ndarray, nz: np.ndarray,
) -> None:
    """Single-pass bitmask-zs + exact float32 pre_eta init for stride-16 ZMM models."""
    n_docs = indptr.shape[0] - 1
    z = 0
    one_f = np.float32(1.0)
    for d in range(n_docs):
        s = indptr[d]
        e = indptr[d + 1]
        for i in range(s, e):
            zs_m[i] = np.uint16(1 << z)
            ndz[d, z] += 1
            nzw_f[int(ws[i]) * 16 + z] += one_f
            nz[z] += 1
            z += 1
            if z == k:
                z = 0
    if lda_eta != 0.0:
        e32 = np.float32(lda_eta)
        for j in range(nzw_f.shape[0]):
            nzw_f[j] += e32


def _sample_single_zmm8_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs: np.ndarray, nzw_f: np.ndarray, ndz: np.ndarray, nz: np.ndarray,
    k0: int, a0: float, et0: float, es0: float, rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Speculative c_dec/c_inc 8-wide float32 vector sweep for k0 <= 8."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda = np.zeros(8, dtype=np.float32)
    inv = np.zeros(8, dtype=np.float32)
    stp = np.zeros(8, dtype=np.float32)
    c = np.zeros(8, dtype=np.float32)
    cdec = np.zeros(8, dtype=np.float32)
    out_m = np.zeros(1, dtype=np.uint16)
    sink = np.zeros(16, dtype=np.float32)
    nd_s = np.zeros(8, dtype=np.int32)
    nz_s = np.zeros(8, dtype=np.int32)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nz_s[k] = nz[k]
        v_nz = float(nz[k]) + es0
        if v_nz < min_nz:
            min_nz = v_nz
    if min_nz < 1.0:
        min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6:
        tol_f = 6.0e-6
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data; zs_b = zs.ctypes.data
    r_idx = 0
    for d in range(n_docs):
        start = int(indptr[d])
        end = int(indptr[d + 1])
        if start == end:
            continue
        for k in range(k0):
            cnt = int(ndz[d, k])
            nd_s[k] = cnt
            na = float(cnt) + a0
            nda[k] = np.float32(na)
            ik = 1.0 / (float(nz_s[k]) + es0)
            st = ik * ik
            inv[k] = np.float32(ik)
            stp[k] = np.float32(st)
            c[k] = np.float32(na * ik)
            cdec[k] = np.float32((na - 1.0) * (ik + st))
        cur = start
        nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem:
                blk_end = cur + rem
            n_len = blk_end - cur
            adv = _leaf_s8(
                ws_b + cur * 4, r32_b + r_idx * 4,
                zs_b + cur, nzw_f.ctypes.data, nda.ctypes.data,
                inv.ctypes.data, stp.ctypes.data, c.ctypes.data, cdec.ctypes.data,
                np.int32(k0), out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand:
                r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]
                r_idx += 1
                if r_idx == n_rand:
                    r_idx = 0
                exact_step_f32(ws, zs, nzw_f, nda, nd_s, inv, stp, c, cdec, nz_s, k0, 8, a0, et0, es0, cur, u, ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0):
                    v = int(np.rint(float(nda[k]) - a0))
                    nz_s[k] += v - nd_s[k]
                    nd_s[k] = v
                    na = float(v) + a0
                    nda[k] = np.float32(na)
                    ik = 1.0 / (float(nz_s[k]) + es0)
                    st = ik * ik
                    inv[k] = np.float32(ik)
                    stp[k] = np.float32(st)
                    c[k] = np.float32(na * ik)
                    cdec[k] = np.float32((na - 1.0) * (ik + st))
        for k in range(k0):
            v = int(np.rint(float(nda[k]) - a0))
            ndz[d, k] = v
            nz_s[k] += v - nd_s[k]
    for k in range(k0):
        nz[k] = nz_s[k]


def _sample_single_zmm16_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs: np.ndarray, nzw_f: np.ndarray, ndz: np.ndarray, nz: np.ndarray,
    k0: int, a0: float, et0: float, es0: float, rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Speculative c_dec/c_inc 16-wide float32 vector sweep for k0 <= 16."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda = np.zeros(16, dtype=np.float32)
    inv = np.zeros(16, dtype=np.float32)
    stp = np.zeros(16, dtype=np.float32)
    c = np.zeros(16, dtype=np.float32)
    cdec = np.zeros(16, dtype=np.float32)
    out_m = np.zeros(1, dtype=np.uint16)
    sink = np.zeros(16, dtype=np.float32)
    nd_s = np.zeros(16, dtype=np.int32)
    nz_s = np.zeros(16, dtype=np.int32)
    ds_buf = np.empty(16, dtype=np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nz_s[k] = nz[k]
        v_nz = float(nz[k]) + es0
        if v_nz < min_nz:
            min_nz = v_nz
    if min_nz < 1.0:
        min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6:
        tol_f = 6.0e-6
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data; zs_b = zs.ctypes.data
    r_idx = 0
    for d in range(n_docs):
        start = int(indptr[d])
        end = int(indptr[d + 1])
        if start == end:
            continue
        for k in range(k0):
            cnt = int(ndz[d, k])
            nd_s[k] = cnt
            na = float(cnt) + a0
            nda[k] = np.float32(na)
            ik = 1.0 / (float(nz_s[k]) + es0)
            st = ik * ik
            inv[k] = np.float32(ik)
            stp[k] = np.float32(st)
            c[k] = np.float32(na * ik)
            cdec[k] = np.float32((na - 1.0) * (ik + st))
        cur = start
        nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem:
                blk_end = cur + rem
            n_len = blk_end - cur
            if k0 <= 12:
                adv = _leaf_s12(
                    ws_b + cur * 4, r32_b + r_idx * 4,
                    zs_b + cur * 2, nzw_f.ctypes.data, nda.ctypes.data,
                    inv.ctypes.data, stp.ctypes.data, c.ctypes.data, cdec.ctypes.data,
                    np.int32(k0), out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
                )
            else:
                adv = _leaf_s16(
                    ws_b + cur * 4, r32_b + r_idx * 4,
                    zs_b + cur * 2, nzw_f.ctypes.data, nda.ctypes.data,
                    inv.ctypes.data, stp.ctypes.data, c.ctypes.data, cdec.ctypes.data,
                    np.int32(k0), out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
                )
            r_idx += adv
            if r_idx == n_rand:
                r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]
                r_idx += 1
                if r_idx == n_rand:
                    r_idx = 0
                exact_step_f32(ws, zs, nzw_f, nda, nd_s, inv, stp, c, cdec, nz_s, k0, 16, a0, et0, es0, cur, u, ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0):
                    v = int(np.rint(float(nda[k]) - a0))
                    nz_s[k] += v - nd_s[k]
                    nd_s[k] = v
                    na = float(v) + a0
                    nda[k] = np.float32(na)
                    ik = 1.0 / (float(nz_s[k]) + es0)
                    st = ik * ik
                    inv[k] = np.float32(ik)
                    stp[k] = np.float32(st)
                    c[k] = np.float32(na * ik)
                    cdec[k] = np.float32((na - 1.0) * (ik + st))
        for k in range(k0):
            v = int(np.rint(float(nda[k]) - a0))
            ndz[d, k] = v
            nz_s[k] += v - nd_s[k]
    for k in range(k0):
        nz[k] = nz_s[k]


def _sample_pair_zmm8_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs0: np.ndarray, nzw0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, nzw1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Dual-model speculative c_dec/c_inc 8-wide float32 vector sweep for k0, k1 <= 8."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda0 = np.zeros(8, np.float32); inv0 = np.zeros(8, np.float32); st0 = np.zeros(8, np.float32); c0 = np.zeros(8, np.float32); cd0 = np.zeros(8, np.float32); nds0 = np.zeros(8, np.int32); nzs0 = np.zeros(8, np.int32)
    nda1 = np.zeros(8, np.float32); inv1 = np.zeros(8, np.float32); st1 = np.zeros(8, np.float32); c1 = np.zeros(8, np.float32); cd1 = np.zeros(8, np.float32); nds1 = np.zeros(8, np.int32); nzs1 = np.zeros(8, np.int32)
    out_m = np.zeros(2, np.uint16); sink = np.zeros(32, np.float32); ds_buf = np.empty(16, np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nzs0[k] = nz0[k]; v_nz = float(nz0[k]) + es0
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k1):
        nzs1[k] = nz1[k]; v_nz = float(nz1[k]) + es1
        if v_nz < min_nz: min_nz = v_nz
    if min_nz < 1.0: min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6: tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data; zs0_b = zs0.ctypes.data; zs1_b = zs1.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d]); end = int(indptr[d + 1])
        if start == end: continue
        for k in range(k0): cnt = int(ndz0[d, k]); nds0[k] = cnt; na = float(cnt)+a0; nda0[k] = np.float32(na); ik = 1.0/(float(nzs0[k])+es0); st = ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k1): cnt = int(ndz1[d, k]); nds1[k] = cnt; na = float(cnt)+a1; nda1[k] = np.float32(na); ik = 1.0/(float(nzs1[k])+es1); st = ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        cur = start; nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem: blk_end = cur + rem
            n_len = blk_end - cur
            adv = _leaf_p8(
                ws_b + cur * 4, r32_b + r_idx * 4,
                zs0_b + cur, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                zs1_b + cur, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand: r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]; r_idx += 1
                if r_idx == n_rand: r_idx = 0
                exact_step_opt_f32(ws, zs0, nzw0, nda0, nds0, inv0, st0, c0, cd0, nzs0, k0, 8, a0, et0, es0, cur, u, int(out_m[0]), ds_buf)
                exact_step_opt_f32(ws, zs1, nzw1, nda1, nds1, inv1, st1, c1, cd1, nzs1, k1, 8, a1, et1, es1, cur, u, int(out_m[1]), ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0): v = int(np.rint(float(nda0[k])-a0)); nzs0[k] += v - nds0[k]; nds0[k] = v; na = float(v)+a0; nda0[k]=np.float32(na); ik=1.0/(float(nzs0[k])+es0); st=ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k1): v = int(np.rint(float(nda1[k])-a1)); nzs1[k] += v - nds1[k]; nds1[k] = v; na = float(v)+a1; nda1[k]=np.float32(na); ik=1.0/(float(nzs1[k])+es1); st=ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k0): v = int(np.rint(float(nda0[k]) - a0)); ndz0[d, k] = v; nzs0[k] += v - nds0[k]
        for k in range(k1): v = int(np.rint(float(nda1[k]) - a1)); ndz1[d, k] = v; nzs1[k] += v - nds1[k]
    for k in range(k0): nz0[k] = nzs0[k]
    for k in range(k1): nz1[k] = nzs1[k]


def _sample_pair_zmm_8_16_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs0: np.ndarray, nzw0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, nzw1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Dual-model speculative c_dec/c_inc (8-wide + 16-wide) vector sweep for k0 <= 8, k1 <= 16."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda0 = np.zeros(8, np.float32); inv0 = np.zeros(8, np.float32); st0 = np.zeros(8, np.float32); c0 = np.zeros(8, np.float32); cd0 = np.zeros(8, np.float32); nds0 = np.zeros(8, np.int32); nzs0 = np.zeros(8, np.int32)
    nda1 = np.zeros(16, np.float32); inv1 = np.zeros(16, np.float32); st1 = np.zeros(16, np.float32); c1 = np.zeros(16, np.float32); cd1 = np.zeros(16, np.float32); nds1 = np.zeros(16, np.int32); nzs1 = np.zeros(16, np.int32)
    out_m = np.zeros(2, np.uint16); sink = np.zeros(32, np.float32); ds_buf = np.empty(16, np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nzs0[k] = nz0[k]; v_nz = float(nz0[k]) + es0
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k1):
        nzs1[k] = nz1[k]; v_nz = float(nz1[k]) + es1
        if v_nz < min_nz: min_nz = v_nz
    if min_nz < 1.0: min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6: tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data; zs0_b = zs0.ctypes.data; zs1_b = zs1.ctypes.data
    use12 = k1 <= 12
    for d in range(n_docs):
        start = int(indptr[d]); end = int(indptr[d + 1])
        if start == end: continue
        for k in range(k0): cnt = int(ndz0[d, k]); nds0[k] = cnt; na = float(cnt)+a0; nda0[k] = np.float32(na); ik = 1.0/(float(nzs0[k])+es0); st = ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k1): cnt = int(ndz1[d, k]); nds1[k] = cnt; na = float(cnt)+a1; nda1[k] = np.float32(na); ik = 1.0/(float(nzs1[k])+es1); st = ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        cur = start; nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem: blk_end = cur + rem
            n_len = blk_end - cur
            if use12:
                adv = _leaf_p8_12(
                    ws_b + cur * 4, r32_b + r_idx * 4,
                    zs0_b + cur, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                    zs1_b + cur * 2, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                    out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
                )
            else:
                adv = _leaf_p8_16(
                    ws_b + cur * 4, r32_b + r_idx * 4,
                    zs0_b + cur, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                    zs1_b + cur * 2, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                    out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
                )
            r_idx += adv
            if r_idx == n_rand: r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]; r_idx += 1
                if r_idx == n_rand: r_idx = 0
                exact_step_opt_f32(ws, zs0, nzw0, nda0, nds0, inv0, st0, c0, cd0, nzs0, k0, 8, a0, et0, es0, cur, u, int(out_m[0]), ds_buf)
                exact_step_opt_f32(ws, zs1, nzw1, nda1, nds1, inv1, st1, c1, cd1, nzs1, k1, 16, a1, et1, es1, cur, u, int(out_m[1]), ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0): v = int(np.rint(float(nda0[k])-a0)); nzs0[k] += v - nds0[k]; nds0[k] = v; na = float(v)+a0; nda0[k]=np.float32(na); ik=1.0/(float(nzs0[k])+es0); st=ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k1): v = int(np.rint(float(nda1[k])-a1)); nzs1[k] += v - nds1[k]; nds1[k] = v; na = float(v)+a1; nda1[k]=np.float32(na); ik=1.0/(float(nzs1[k])+es1); st=ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k0): v = int(np.rint(float(nda0[k]) - a0)); ndz0[d, k] = v; nzs0[k] += v - nds0[k]
        for k in range(k1): v = int(np.rint(float(nda1[k]) - a1)); ndz1[d, k] = v; nzs1[k] += v - nds1[k]
    for k in range(k0): nz0[k] = nzs0[k]
    for k in range(k1): nz1[k] = nzs1[k]


def _sample_pair_zmm16_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs0: np.ndarray, nzw0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, nzw1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Dual-model speculative c_dec/c_inc 16-wide float32 vector sweep for k0, k1 <= 16."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda0 = np.zeros(16, np.float32); inv0 = np.zeros(16, np.float32); st0 = np.zeros(16, np.float32); c0 = np.zeros(16, np.float32); cd0 = np.zeros(16, np.float32); nds0 = np.zeros(16, np.int32); nzs0 = np.zeros(16, np.int32)
    nda1 = np.zeros(16, np.float32); inv1 = np.zeros(16, np.float32); st1 = np.zeros(16, np.float32); c1 = np.zeros(16, np.float32); cd1 = np.zeros(16, np.float32); nds1 = np.zeros(16, np.int32); nzs1 = np.zeros(16, np.int32)
    out_m = np.zeros(2, np.uint16); sink = np.zeros(32, np.float32); ds_buf = np.empty(16, np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nzs0[k] = nz0[k]; v_nz = float(nz0[k]) + es0
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k1):
        nzs1[k] = nz1[k]; v_nz = float(nz1[k]) + es1
        if v_nz < min_nz: min_nz = v_nz
    if min_nz < 1.0: min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6: tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data; zs0_b = zs0.ctypes.data; zs1_b = zs1.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d]); end = int(indptr[d + 1])
        if start == end: continue
        for k in range(k0): cnt = int(ndz0[d, k]); nds0[k] = cnt; na = float(cnt)+a0; nda0[k] = np.float32(na); ik = 1.0/(float(nzs0[k])+es0); st = ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k1): cnt = int(ndz1[d, k]); nds1[k] = cnt; na = float(cnt)+a1; nda1[k] = np.float32(na); ik = 1.0/(float(nzs1[k])+es1); st = ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        cur = start; nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem: blk_end = cur + rem
            n_len = blk_end - cur
            adv = _leaf_p16(
                ws_b + cur * 4, r32_b + r_idx * 4,
                zs0_b + cur * 2, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                zs1_b + cur * 2, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand: r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]; r_idx += 1
                if r_idx == n_rand: r_idx = 0
                exact_step_opt_f32(ws, zs0, nzw0, nda0, nds0, inv0, st0, c0, cd0, nzs0, k0, 16, a0, et0, es0, cur, u, int(out_m[0]), ds_buf)
                exact_step_opt_f32(ws, zs1, nzw1, nda1, nds1, inv1, st1, c1, cd1, nzs1, k1, 16, a1, et1, es1, cur, u, int(out_m[1]), ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0): v = int(np.rint(float(nda0[k])-a0)); nzs0[k] += v - nds0[k]; nds0[k] = v; na = float(v)+a0; nda0[k]=np.float32(na); ik=1.0/(float(nzs0[k])+es0); st=ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k1): v = int(np.rint(float(nda1[k])-a1)); nzs1[k] += v - nds1[k]; nds1[k] = v; na = float(v)+a1; nda1[k]=np.float32(na); ik=1.0/(float(nzs1[k])+es1); st=ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k0): v = int(np.rint(float(nda0[k]) - a0)); ndz0[d, k] = v; nzs0[k] += v - nds0[k]
        for k in range(k1): v = int(np.rint(float(nda1[k]) - a1)); ndz1[d, k] = v; nzs1[k] += v - nds1[k]
    for k in range(k0): nz0[k] = nzs0[k]
    for k in range(k1): nz1[k] = nzs1[k]


def _sample_quad_zmm8_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs0: np.ndarray, nzw0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, nzw1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    zs2: np.ndarray, nzw2: np.ndarray, ndz2: np.ndarray, nz2: np.ndarray, k2: int, a2: float, et2: float, es2: float,
    zs3: np.ndarray, nzw3: np.ndarray, ndz3: np.ndarray, nz3: np.ndarray, k3: int, a3: float, et3: float, es3: float,
    rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Quad-model speculative c_dec/c_inc 8-wide float32 vector sweep for all k <= 8."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda0 = np.zeros(8, np.float32); inv0 = np.zeros(8, np.float32); st0 = np.zeros(8, np.float32); c0 = np.zeros(8, np.float32); cd0 = np.zeros(8, np.float32); nds0 = np.zeros(8, np.int32); nzs0 = np.zeros(8, np.int32)
    nda1 = np.zeros(8, np.float32); inv1 = np.zeros(8, np.float32); st1 = np.zeros(8, np.float32); c1 = np.zeros(8, np.float32); cd1 = np.zeros(8, np.float32); nds1 = np.zeros(8, np.int32); nzs1 = np.zeros(8, np.int32)
    nda2 = np.zeros(8, np.float32); inv2 = np.zeros(8, np.float32); st2 = np.zeros(8, np.float32); c2 = np.zeros(8, np.float32); cd2 = np.zeros(8, np.float32); nds2 = np.zeros(8, np.int32); nzs2 = np.zeros(8, np.int32)
    nda3 = np.zeros(8, np.float32); inv3 = np.zeros(8, np.float32); st3 = np.zeros(8, np.float32); c3 = np.zeros(8, np.float32); cd3 = np.zeros(8, np.float32); nds3 = np.zeros(8, np.int32); nzs3 = np.zeros(8, np.int32)
    out_m = np.zeros(4, np.uint16); sink = np.zeros(64, np.float32); ds_buf = np.empty(16, np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nzs0[k] = nz0[k]; v_nz = float(nz0[k]) + es0
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k1):
        nzs1[k] = nz1[k]; v_nz = float(nz1[k]) + es1
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k2):
        nzs2[k] = nz2[k]; v_nz = float(nz2[k]) + es2
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k3):
        nzs3[k] = nz3[k]; v_nz = float(nz3[k]) + es3
        if v_nz < min_nz: min_nz = v_nz
    if min_nz < 1.0: min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6: tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data
    zs0_b = zs0.ctypes.data; zs1_b = zs1.ctypes.data; zs2_b = zs2.ctypes.data; zs3_b = zs3.ctypes.data
    for d in range(n_docs):
        start = int(indptr[d]); end = int(indptr[d + 1])
        if start == end: continue
        for k in range(k0): cnt = int(ndz0[d, k]); nds0[k] = cnt; na = float(cnt)+a0; nda0[k] = np.float32(na); ik = 1.0/(float(nzs0[k])+es0); st = ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k1): cnt = int(ndz1[d, k]); nds1[k] = cnt; na = float(cnt)+a1; nda1[k] = np.float32(na); ik = 1.0/(float(nzs1[k])+es1); st = ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k2): cnt = int(ndz2[d, k]); nds2[k] = cnt; na = float(cnt)+a2; nda2[k] = np.float32(na); ik = 1.0/(float(nzs2[k])+es2); st = ik*ik; inv2[k]=np.float32(ik); st2[k]=np.float32(st); c2[k]=np.float32(na*ik); cd2[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k3): cnt = int(ndz3[d, k]); nds3[k] = cnt; na = float(cnt)+a3; nda3[k] = np.float32(na); ik = 1.0/(float(nzs3[k])+es3); st = ik*ik; inv3[k]=np.float32(ik); st3[k]=np.float32(st); c3[k]=np.float32(na*ik); cd3[k]=np.float32((na-1.0)*(ik+st))
        cur = start; nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem: blk_end = cur + rem
            n_len = blk_end - cur
            adv = _leaf_q8(
                ws_b + cur * 4, r32_b + r_idx * 4,
                zs0_b + cur, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                zs1_b + cur, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                zs2_b + cur, nzw2.ctypes.data, nda2.ctypes.data, inv2.ctypes.data, st2.ctypes.data, c2.ctypes.data, cd2.ctypes.data, np.int32(k2),
                zs3_b + cur, nzw3.ctypes.data, nda3.ctypes.data, inv3.ctypes.data, st3.ctypes.data, c3.ctypes.data, cd3.ctypes.data, np.int32(k3),
                out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
            )
            r_idx += adv
            if r_idx == n_rand: r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]; r_idx += 1
                if r_idx == n_rand: r_idx = 0
                exact_step_opt_f32(ws, zs0, nzw0, nda0, nds0, inv0, st0, c0, cd0, nzs0, k0, 8, a0, et0, es0, cur, u, int(out_m[0]), ds_buf)
                exact_step_opt_f32(ws, zs1, nzw1, nda1, nds1, inv1, st1, c1, cd1, nzs1, k1, 8, a1, et1, es1, cur, u, int(out_m[1]), ds_buf)
                exact_step_opt_f32(ws, zs2, nzw2, nda2, nds2, inv2, st2, c2, cd2, nzs2, k2, 8, a2, et2, es2, cur, u, int(out_m[2]), ds_buf)
                exact_step_opt_f32(ws, zs3, nzw3, nda3, nds3, inv3, st3, c3, cd3, nzs3, k3, 8, a3, et3, es3, cur, u, int(out_m[3]), ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0): v = int(np.rint(float(nda0[k])-a0)); nzs0[k] += v - nds0[k]; nds0[k] = v; na = float(v)+a0; nda0[k]=np.float32(na); ik=1.0/(float(nzs0[k])+es0); st=ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k1): v = int(np.rint(float(nda1[k])-a1)); nzs1[k] += v - nds1[k]; nds1[k] = v; na = float(v)+a1; nda1[k]=np.float32(na); ik=1.0/(float(nzs1[k])+es1); st=ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k2): v = int(np.rint(float(nda2[k])-a2)); nzs2[k] += v - nds2[k]; nds2[k] = v; na = float(v)+a2; nda2[k]=np.float32(na); ik=1.0/(float(nzs2[k])+es2); st=ik*ik; inv2[k]=np.float32(ik); st2[k]=np.float32(st); c2[k]=np.float32(na*ik); cd2[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k3): v = int(np.rint(float(nda3[k])-a3)); nzs3[k] += v - nds3[k]; nds3[k] = v; na = float(v)+a3; nda3[k]=np.float32(na); ik=1.0/(float(nzs3[k])+es3); st=ik*ik; inv3[k]=np.float32(ik); st3[k]=np.float32(st); c3[k]=np.float32(na*ik); cd3[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k0): v = int(np.rint(float(nda0[k]) - a0)); ndz0[d, k] = v; nzs0[k] += v - nds0[k]
        for k in range(k1): v = int(np.rint(float(nda1[k]) - a1)); ndz1[d, k] = v; nzs1[k] += v - nds1[k]
        for k in range(k2): v = int(np.rint(float(nda2[k]) - a2)); ndz2[d, k] = v; nzs2[k] += v - nds2[k]
        for k in range(k3): v = int(np.rint(float(nda3[k]) - a3)); ndz3[d, k] = v; nzs3[k] += v - nds3[k]
    for k in range(k0): nz0[k] = nzs0[k]
    for k in range(k1): nz1[k] = nzs1[k]
    for k in range(k2): nz2[k] = nzs2[k]
    for k in range(k3): nz3[k] = nzs3[k]


def _sample_quad_zmm16_impl(
    ws: np.ndarray, indptr: np.ndarray,
    zs0: np.ndarray, nzw0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, nzw1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    zs2: np.ndarray, nzw2: np.ndarray, ndz2: np.ndarray, nz2: np.ndarray, k2: int, a2: float, et2: float, es2: float,
    zs3: np.ndarray, nzw3: np.ndarray, ndz3: np.ndarray, nz3: np.ndarray, k3: int, a3: float, et3: float, es3: float,
    rands64: np.ndarray, rands32: np.ndarray,
) -> None:
    """Quad-model speculative c_dec/c_inc 16-wide float32 vector sweep for all k <= 16."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands64.shape[0]
    nda0 = np.zeros(16, np.float32); inv0 = np.zeros(16, np.float32); st0 = np.zeros(16, np.float32); c0 = np.zeros(16, np.float32); cd0 = np.zeros(16, np.float32); nds0 = np.zeros(16, np.int32); nzs0 = np.zeros(16, np.int32)
    nda1 = np.zeros(16, np.float32); inv1 = np.zeros(16, np.float32); st1 = np.zeros(16, np.float32); c1 = np.zeros(16, np.float32); cd1 = np.zeros(16, np.float32); nds1 = np.zeros(16, np.int32); nzs1 = np.zeros(16, np.int32)
    nda2 = np.zeros(16, np.float32); inv2 = np.zeros(16, np.float32); st2 = np.zeros(16, np.float32); c2 = np.zeros(16, np.float32); cd2 = np.zeros(16, np.float32); nds2 = np.zeros(16, np.int32); nzs2 = np.zeros(16, np.int32)
    nda3 = np.zeros(16, np.float32); inv3 = np.zeros(16, np.float32); st3 = np.zeros(16, np.float32); c3 = np.zeros(16, np.float32); cd3 = np.zeros(16, np.float32); nds3 = np.zeros(16, np.int32); nzs3 = np.zeros(16, np.int32)
    out_m = np.zeros(4, np.uint16); sink = np.zeros(64, np.float32); ds_buf = np.empty(16, np.float64)
    min_nz = 1.0e30
    for k in range(k0):
        nzs0[k] = nz0[k]; v_nz = float(nz0[k]) + es0
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k1):
        nzs1[k] = nz1[k]; v_nz = float(nz1[k]) + es1
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k2):
        nzs2[k] = nz2[k]; v_nz = float(nz2[k]) + es2
        if v_nz < min_nz: min_nz = v_nz
    for k in range(k3):
        nzs3[k] = nz3[k]; v_nz = float(nz3[k]) + es3
        if v_nz < min_nz: min_nz = v_nz
    if min_nz < 1.0: min_nz = 1.0
    chunk_sz = 1024 if min_nz >= 25000.0 else 512
    tol_f = (60.0 / min_nz) ** 2
    if tol_f < 6.0e-6: tol_f = 6.0e-6
    r_idx = 0
    tol32 = np.float32(tol_f)
    one32 = np.float32(1.0)
    k3m = np.uint16(0xFFF0); k7m = np.uint16(0xFF00); onem = np.uint16(1)
    ws_b = ws.ctypes.data; r32_b = rands32.ctypes.data
    zs0_b = zs0.ctypes.data; zs1_b = zs1.ctypes.data; zs2_b = zs2.ctypes.data; zs3_b = zs3.ctypes.data
    use12 = k0 <= 12 and k1 <= 12 and k2 <= 12 and k3 <= 12
    for d in range(n_docs):
        start = int(indptr[d]); end = int(indptr[d + 1])
        if start == end: continue
        for k in range(k0): cnt = int(ndz0[d, k]); nds0[k] = cnt; na = float(cnt)+a0; nda0[k] = np.float32(na); ik = 1.0/(float(nzs0[k])+es0); st = ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k1): cnt = int(ndz1[d, k]); nds1[k] = cnt; na = float(cnt)+a1; nda1[k] = np.float32(na); ik = 1.0/(float(nzs1[k])+es1); st = ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k2): cnt = int(ndz2[d, k]); nds2[k] = cnt; na = float(cnt)+a2; nda2[k] = np.float32(na); ik = 1.0/(float(nzs2[k])+es2); st = ik*ik; inv2[k]=np.float32(ik); st2[k]=np.float32(st); c2[k]=np.float32(na*ik); cd2[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k3): cnt = int(ndz3[d, k]); nds3[k] = cnt; na = float(cnt)+a3; nda3[k] = np.float32(na); ik = 1.0/(float(nzs3[k])+es3); st = ik*ik; inv3[k]=np.float32(ik); st3[k]=np.float32(st); c3[k]=np.float32(na*ik); cd3[k]=np.float32((na-1.0)*(ik+st))
        cur = start; nxt_r = start + chunk_sz
        while cur < end:
            blk_end = nxt_r if nxt_r < end else end
            rem = n_rand - r_idx
            if blk_end - cur > rem: blk_end = cur + rem
            n_len = blk_end - cur
            if use12:
                adv = _leaf_q12(
                    ws_b + cur * 4, r32_b + r_idx * 4,
                    zs0_b + cur * 2, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                    zs1_b + cur * 2, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                    zs2_b + cur * 2, nzw2.ctypes.data, nda2.ctypes.data, inv2.ctypes.data, st2.ctypes.data, c2.ctypes.data, cd2.ctypes.data, np.int32(k2),
                    zs3_b + cur * 2, nzw3.ctypes.data, nda3.ctypes.data, inv3.ctypes.data, st3.ctypes.data, c3.ctypes.data, cd3.ctypes.data, np.int32(k3),
                    out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
                )
            else:
                adv = _leaf_q16(
                    ws_b + cur * 4, r32_b + r_idx * 4,
                    zs0_b + cur * 2, nzw0.ctypes.data, nda0.ctypes.data, inv0.ctypes.data, st0.ctypes.data, c0.ctypes.data, cd0.ctypes.data, np.int32(k0),
                    zs1_b + cur * 2, nzw1.ctypes.data, nda1.ctypes.data, inv1.ctypes.data, st1.ctypes.data, c1.ctypes.data, cd1.ctypes.data, np.int32(k1),
                    zs2_b + cur * 2, nzw2.ctypes.data, nda2.ctypes.data, inv2.ctypes.data, st2.ctypes.data, c2.ctypes.data, cd2.ctypes.data, np.int32(k2),
                    zs3_b + cur * 2, nzw3.ctypes.data, nda3.ctypes.data, inv3.ctypes.data, st3.ctypes.data, c3.ctypes.data, cd3.ctypes.data, np.int32(k3),
                    out_m.ctypes.data, sink.ctypes.data, k3m, k7m, onem, n_len, tol32, one32,
                )
            r_idx += adv
            if r_idx == n_rand: r_idx = 0
            cur += adv
            if adv < n_len:
                u = rands64[r_idx]; r_idx += 1
                if r_idx == n_rand: r_idx = 0
                exact_step_opt_f32(ws, zs0, nzw0, nda0, nds0, inv0, st0, c0, cd0, nzs0, k0, 16, a0, et0, es0, cur, u, int(out_m[0]), ds_buf)
                exact_step_opt_f32(ws, zs1, nzw1, nda1, nds1, inv1, st1, c1, cd1, nzs1, k1, 16, a1, et1, es1, cur, u, int(out_m[1]), ds_buf)
                exact_step_opt_f32(ws, zs2, nzw2, nda2, nds2, inv2, st2, c2, cd2, nzs2, k2, 16, a2, et2, es2, cur, u, int(out_m[2]), ds_buf)
                exact_step_opt_f32(ws, zs3, nzw3, nda3, nds3, inv3, st3, c3, cd3, nzs3, k3, 16, a3, et3, es3, cur, u, int(out_m[3]), ds_buf)
                cur += 1
            if cur >= nxt_r and cur < end:
                nxt_r = cur + chunk_sz
                for k in range(k0): v = int(np.rint(float(nda0[k])-a0)); nzs0[k] += v - nds0[k]; nds0[k] = v; na = float(v)+a0; nda0[k]=np.float32(na); ik=1.0/(float(nzs0[k])+es0); st=ik*ik; inv0[k]=np.float32(ik); st0[k]=np.float32(st); c0[k]=np.float32(na*ik); cd0[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k1): v = int(np.rint(float(nda1[k])-a1)); nzs1[k] += v - nds1[k]; nds1[k] = v; na = float(v)+a1; nda1[k]=np.float32(na); ik=1.0/(float(nzs1[k])+es1); st=ik*ik; inv1[k]=np.float32(ik); st1[k]=np.float32(st); c1[k]=np.float32(na*ik); cd1[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k2): v = int(np.rint(float(nda2[k])-a2)); nzs2[k] += v - nds2[k]; nds2[k] = v; na = float(v)+a2; nda2[k]=np.float32(na); ik=1.0/(float(nzs2[k])+es2); st=ik*ik; inv2[k]=np.float32(ik); st2[k]=np.float32(st); c2[k]=np.float32(na*ik); cd2[k]=np.float32((na-1.0)*(ik+st))
                for k in range(k3): v = int(np.rint(float(nda3[k])-a3)); nzs3[k] += v - nds3[k]; nds3[k] = v; na = float(v)+a3; nda3[k]=np.float32(na); ik=1.0/(float(nzs3[k])+es3); st=ik*ik; inv3[k]=np.float32(ik); st3[k]=np.float32(st); c3[k]=np.float32(na*ik); cd3[k]=np.float32((na-1.0)*(ik+st))
        for k in range(k0): v = int(np.rint(float(nda0[k]) - a0)); ndz0[d, k] = v; nzs0[k] += v - nds0[k]
        for k in range(k1): v = int(np.rint(float(nda1[k]) - a1)); ndz1[d, k] = v; nzs1[k] += v - nds1[k]
        for k in range(k2): v = int(np.rint(float(nda2[k]) - a2)); ndz2[d, k] = v; nzs2[k] += v - nds2[k]
        for k in range(k3): v = int(np.rint(float(nda3[k]) - a3)); ndz3[d, k] = v; nzs3[k] += v - nds3[k]
    for k in range(k0): nz0[k] = nzs0[k]
    for k in range(k1): nz1[k] = nzs1[k]
    for k in range(k2): nz2[k] = nzs2[k]
    for k in range(k3): nz3[k] = nzs3[k]


def _make_njit(use_cache: bool, fastmath: bool = False, inline: str = "never" if False else "always"):
    if njit is None:
        return None
    if inline == "never":
        return njit(cache=use_cache, nogil=True, boundscheck=False, fastmath=fastmath, inline="never")
    return njit(cache=use_cache, nogil=True, boundscheck=False, fastmath=fastmath)


_USE_CACHE = os.environ.get("AUTOZYME_NUMBA_NOCACHE", "").strip().lower() not in (
    "1", "true", "yes", "on",
)
_DEC = _make_njit(_USE_CACHE, fastmath=False)
_DEC_FM = _make_njit(_USE_CACHE, fastmath=True)
_DEC_LEAF = _make_njit(_USE_CACHE, fastmath=False, inline="never")


def _init_octa5_assignments_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    k0: int, k1: int, k2: int, k3: int,
    k4: int, k5: int, k6: int, k7: int,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    ndz_all: np.ndarray,
    nz_all: np.ndarray,
) -> None:
    """Single-pass bit-exact bitmask-zs initialization for 5-ZMM `octa5` (3x pk + s8 + s12)."""
    n_docs = indptr.shape[0] - 1
    z0 = 0; z1 = 0; z2 = 0; z3 = 0
    z4 = 0; z5 = 0; z6 = 0; z7 = 0
    o1 = k0
    o3 = 16 + k2
    o5 = 32 + k4
    one_f = np.float32(1.0)
    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        db = d * 80
        for i in range(start, end):
            wb = int(ws[i]) * 80
            zi = i * 5
            zs_m[zi] = np.uint16((1 << z0) | (1 << (k0 + z1)))
            zs_m[zi + 1] = np.uint16((1 << z2) | (1 << (k2 + z3)))
            zs_m[zi + 2] = np.uint16((1 << z4) | (1 << (k4 + z5)))
            zs_m[zi + 3] = np.uint16(1 << z6)
            zs_m[zi + 4] = np.uint16(1 << z7)
            ndz_all[db + z0] += 1; nzw_all[wb + z0] += one_f; nz_all[z0] += 1
            ndz_all[db + o1 + z1] += 1; nzw_all[wb + o1 + z1] += one_f; nz_all[o1 + z1] += 1
            ndz_all[db + 16 + z2] += 1; nzw_all[wb + 16 + z2] += one_f; nz_all[16 + z2] += 1
            ndz_all[db + o3 + z3] += 1; nzw_all[wb + o3 + z3] += one_f; nz_all[o3 + z3] += 1
            ndz_all[db + 32 + z4] += 1; nzw_all[wb + 32 + z4] += one_f; nz_all[32 + z4] += 1
            ndz_all[db + o5 + z5] += 1; nzw_all[wb + o5 + z5] += one_f; nz_all[o5 + z5] += 1
            ndz_all[db + 48 + z6] += 1; nzw_all[wb + 48 + z6] += one_f; nz_all[48 + z6] += 1
            ndz_all[db + 64 + z7] += 1; nzw_all[wb + 64 + z7] += one_f; nz_all[64 + z7] += 1
            z0 += 1
            if z0 == k0: z0 = 0
            z1 += 1
            if z1 == k1: z1 = 0
            z2 += 1
            if z2 == k2: z2 = 0
            z3 += 1
            if z3 == k3: z3 = 0
            z4 += 1
            if z4 == k4: z4 = 0
            z5 += 1
            if z5 == k5: z5 = 0
            z6 += 1
            if z6 == k6: z6 = 0
            z7 += 1
            if z7 == k7: z7 = 0


def _init_octa6_assignments_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    k0: int, k1: int, k2: int, k3: int,
    k4: int, k5: int, k6: int, k7: int,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    ndz_all: np.ndarray,
    nz_all: np.ndarray,
) -> None:
    """Single-pass bit-exact bitmask-zs initialization for 8-model 6-ZMM-stream `octa6`."""
    n_docs = indptr.shape[0] - 1
    z0 = 0; z1 = 0; z2 = 0; z3 = 0
    z4 = 0; z5 = 0; z6 = 0; z7 = 0
    one_f = np.float32(1.0)
    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        db = d * 96
        for i in range(start, end):
            wb = int(ws[i]) * 96
            zi = i * 6
            zs_m[zi] = np.uint16((1 << z0) | (256 << z1))
            zs_m[zi + 1] = np.uint16((1 << z2) | (256 << z3))
            zs_m[zi + 2] = np.uint16(1 << z4)
            zs_m[zi + 3] = np.uint16(1 << z5)
            zs_m[zi + 4] = np.uint16(1 << z6)
            zs_m[zi + 5] = np.uint16(1 << z7)
            ndz_all[db + z0] += 1; nzw_all[wb + z0] += one_f; nz_all[z0] += 1
            ndz_all[db + 8 + z1] += 1; nzw_all[wb + 8 + z1] += one_f; nz_all[8 + z1] += 1
            ndz_all[db + 16 + z2] += 1; nzw_all[wb + 16 + z2] += one_f; nz_all[16 + z2] += 1
            ndz_all[db + 24 + z3] += 1; nzw_all[wb + 24 + z3] += one_f; nz_all[24 + z3] += 1
            ndz_all[db + 32 + z4] += 1; nzw_all[wb + 32 + z4] += one_f; nz_all[32 + z4] += 1
            ndz_all[db + 48 + z5] += 1; nzw_all[wb + 48 + z5] += one_f; nz_all[48 + z5] += 1
            ndz_all[db + 64 + z6] += 1; nzw_all[wb + 64 + z6] += one_f; nz_all[64 + z6] += 1
            ndz_all[db + 80 + z7] += 1; nzw_all[wb + 80 + z7] += one_f; nz_all[80 + z7] += 1
            z0 += 1
            if z0 == k0: z0 = 0
            z1 += 1
            if z1 == k1: z1 = 0
            z2 += 1
            if z2 == k2: z2 = 0
            z3 += 1
            if z3 == k3: z3 = 0
            z4 += 1
            if z4 == k4: z4 = 0
            z5 += 1
            if z5 == k5: z5 = 0
            z6 += 1
            if z6 == k6: z6 = 0
            z7 += 1
            if z7 == k7: z7 = 0


def _init_trio3_assignments_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    k0: int, k1: int, k2: int, k3: int,
    zs_m: np.ndarray,
    nzw_all: np.ndarray,
    ndz_all: np.ndarray,
    nz_all: np.ndarray,
) -> None:
    """Single-pass bit-exact bitmask-zs initialization for 4-model 3-ZMM-stream `trio3`."""
    n_docs = indptr.shape[0] - 1
    z0 = 0; z1 = 0; z2 = 0; z3 = 0
    one_f = np.float32(1.0)
    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        db = d * 48
        for i in range(start, end):
            wb = int(ws[i]) * 48
            zi = i * 3
            zs_m[zi] = np.uint16((1 << z0) | (256 << z1))
            zs_m[zi + 1] = np.uint16(1 << z2)
            zs_m[zi + 2] = np.uint16(1 << z3)
            ndz_all[db + z0] += 1
            nzw_all[wb + z0] += one_f
            nz_all[z0] += 1
            ndz_all[db + 8 + z1] += 1
            nzw_all[wb + 8 + z1] += one_f
            nz_all[8 + z1] += 1
            ndz_all[db + 16 + z2] += 1
            nzw_all[wb + 16 + z2] += one_f
            nz_all[16 + z2] += 1
            ndz_all[db + 32 + z3] += 1
            nzw_all[wb + 32 + z3] += one_f
            nz_all[32 + z3] += 1
            z0 += 1
            if z0 == k0:
                z0 = 0
            z1 += 1
            if z1 == k1:
                z1 = 0
            z2 += 1
            if z2 == k2:
                z2 = 0
            z3 += 1
            if z3 == k3:
                z3 = 0


def _init_assignments_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    n_topics: int,
    zs: np.ndarray,
    nzw_t: np.ndarray,
    ndz: np.ndarray,
    nz: np.ndarray,
) -> None:
    """Bit-exact replica of `lda.LDA._initialize` assignment loop."""
    n_docs = indptr.shape[0] - 1
    z_new = 0
    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        for i in range(start, end):
            w = ws[i]
            zs[i] = z_new
            ndz[d, z_new] += 1
            nzw_t[w, z_new] += 1
            nz[z_new] += 1
            z_new += 1
            if z_new == n_topics:
                z_new = 0


def _sample_topics_exact_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs: np.ndarray,
    nzw_t: np.ndarray,
    ndz: np.ndarray,
    nz: np.ndarray,
    alpha_val: float,
    eta_val: float,
    eta_sum: float,
    rands: np.ndarray,
) -> None:
    """Bit-exact fallback replica of `lda._lda._sample_topics` (0.0 ULP, any K)."""
    n_docs = indptr.shape[0] - 1
    n_topics = nz.shape[0]
    n_rand = rands.shape[0]

    nz_eta = np.empty(n_topics, dtype=np.float64)
    for k in range(n_topics):
        nz_eta[k] = nz[k] + eta_sum

    ndz_d = np.empty(n_topics, dtype=np.int32)
    ndz_a = np.empty(n_topics, dtype=np.float64)
    p = np.empty(n_topics, dtype=np.float64)
    dist_sum = np.empty(n_topics, dtype=np.float64)

    r_idx = 0
    k_last = n_topics - 1

    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        if start == end:
            continue

        for k in range(n_topics):
            cnt = ndz[d, k]
            ndz_d[k] = cnt
            ndz_a[k] = cnt + alpha_val

        for i in range(start, end):
            w = ws[i]
            z = zs[i]

            for k in range(n_topics):
                p[k] = (nzw_t[w, k] + eta_val) / nz_eta[k] * ndz_a[k]

            p[z] = (
                ((nzw_t[w, z] - 1) + eta_val)
                / ((nz[z] - 1) + eta_sum)
                * ((ndz_d[z] - 1) + alpha_val)
            )

            dist_cum = 0.0
            for k in range(n_topics):
                dist_cum += p[k]
                dist_sum[k] = dist_cum

            r = rands[r_idx] * dist_cum
            r_idx += 1
            if r_idx == n_rand:
                r_idx = 0

            z_new = 0
            for k in range(k_last):
                if r > dist_sum[k]:
                    z_new += 1

            if z_new != z:
                zs[i] = z_new
                nzw_t[w, z] -= 1
                nzw_t[w, z_new] += 1

                cnt_z = ndz_d[z] - 1
                ndz_d[z] = cnt_z
                ndz_a[z] = cnt_z + alpha_val

                cnt_new = ndz_d[z_new] + 1
                ndz_d[z_new] = cnt_new
                ndz_a[z_new] = cnt_new + alpha_val

                nz_z = nz[z] - 1
                nz[z] = nz_z
                nz_eta[z] = nz_z + eta_sum

                nz_new = nz[z_new] + 1
                nz[z_new] = nz_new
                nz_eta[z_new] = nz_new + eta_sum

        for k in range(n_topics):
            ndz[d, k] = ndz_d[k]


def _exact_fb_after_dec_impl(
    base_off: int,
    E: np.ndarray,
    nd_a: np.ndarray,
    nz: np.ndarray,
    km: int,
    alpha_val: float,
    eta_val: float,
    eta_sum: float,
    u: float,
) -> int:
    """Exact float64 IEEE-754 boundary fallback called after unconditional decrement."""
    dist_cum = 0.0
    dist_sum = np.empty(km, dtype=np.float64)
    for k in range(km):
        uk = uintp(k)
        cnt_w = np.rint(E[base_off + uk] - eta_val)
        cnt_d = np.rint(nd_a[uk] - alpha_val)
        dist_cum += (cnt_w + eta_val) / (nz[uk] + eta_sum) * (cnt_d + alpha_val)
        dist_sum[uk] = dist_cum
    r = u * dist_cum
    zn = 0
    for k in range(km - 1):
        if r > dist_sum[uintp(k)]:
            zn += 1
    return zn


def _exact_fb_packed_impl(
    base_off: int,
    z: int,
    E: np.ndarray,
    nd_d: np.ndarray,
    nd_off: int,
    nz: np.ndarray,
    nz_off: int,
    km: int,
    alpha_val: float,
    eta_val: float,
    eta_sum: float,
    u: float,
) -> int:
    """Exact float64 IEEE-754 boundary fallback for packed arbitrary-K kernels."""
    dist_cum = 0.0
    dist_sum = np.empty(km, dtype=np.float64)
    for k in range(km):
        cnt_w = np.rint(E[base_off + k] - eta_val)
        if k == z:
            val = (
                ((cnt_w - 1.0) + eta_val)
                / ((nz[nz_off + k] - 1) + eta_sum)
                * ((nd_d[nd_off + k] - 1) + alpha_val)
            )
        else:
            val = (
                (cnt_w + eta_val)
                / (nz[nz_off + k] + eta_sum)
                * (nd_d[nd_off + k] + alpha_val)
            )
        dist_cum += val
        dist_sum[k] = dist_cum
    r = u * dist_cum
    zn = 0
    for k in range(km - 1):
        if r > dist_sum[k]:
            zn += 1
    return zn


# A cell can move a substantial fraction of a topic's mass. Recompute the
# reciprocal for the two affected topics only. Packed kernels speculate
# before decrementing nz, while register kernels decrement it first.
def _sample_single_reg8_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs: np.ndarray,
    E: np.ndarray,
    ndz: np.ndarray,
    nz: np.ndarray,
    k0: int,
    a0: float,
    et0: float,
    es0: float,
    rands: np.ndarray,
) -> None:
    """Zero-branch uintp single-model sweep for any k0 <= 8 (stride=8)."""
    n_docs = uintp(indptr.shape[0] - 1)
    n_rand = uintp(rands.shape[0])
    uk0 = uintp(k0)
    kl = uintp(k0 - 1)
    nd = np.zeros(8, dtype=np.float64)
    c = np.zeros(8, dtype=np.float64)
    p = np.empty(8, dtype=np.float64)
    ds = np.empty(8, dtype=np.float64)
    r_idx = uintp(0)

    for d in range(n_docs):
        start = uintp(indptr[d])
        end = uintp(indptr[d + uintp(1)])
        if start == end:
            continue
        for k in range(uk0):
            na = ndz[d, k] + a0
            nd[k] = na
            ik = 1.0 / (nz[k] + es0)
            c[k] = na * ik

        for i in range(start, end):
            wb = uintp(ws[i]) << uintp(3)
            u = rands[r_idx]
            r_idx += uintp(1)
            if r_idx == n_rand:
                r_idx = uintp(0)
            z0 = uintp(zs[i])

            E[wb + z0] -= 1.0
            na0 = nd[z0] - 1.0
            nd[z0] = na0
            nz[z0] -= 1
            iz0 = 1.0 / (nz[z0] + es0)
            c[z0] = na0 * iz0

            for k in range(uintp(8)):
                p[k] = E[wb + k] * c[k]

            d0 = p[uintp(0)]; d1 = d0 + p[uintp(1)]; s23 = p[uintp(2)] + p[uintp(3)]; d2 = d1 + p[uintp(2)]; d3 = d1 + s23
            s45 = p[uintp(4)] + p[uintp(5)]; s67 = p[uintp(6)] + p[uintp(7)]; d4 = d3 + p[uintp(4)]; d5 = d3 + s45; d6 = d5 + p[uintp(6)]; d7 = d3 + (s45 + s67)
            r0 = u * d7
            zn0 = uintp((r0 > d0) + (r0 > d1) + (r0 > d2) + (r0 > d3) + (r0 > d4) + (r0 > d5) + (r0 > d6))
            ds[uintp(0)] = d0; ds[uintp(1)] = d1; ds[uintp(2)] = d2; ds[uintp(3)] = d3
            ds[uintp(4)] = d4; ds[uintp(5)] = d5; ds[uintp(6)] = d6; ds[uintp(7)] = d7
            tol = 1e-6 * d7
            if zn0 >= uk0 or (zn0 < kl and ds[zn0] - r0 <= tol) or (zn0 > uintp(0) and r0 - ds[zn0 - uintp(1)] <= tol):
                zn0 = uintp(exact_fb_after_dec(wb, E, nd, nz, k0, a0, et0, es0, u))

            zs[i] = np.uint8(zn0)
            E[wb + zn0] += 1.0
            na1 = nd[zn0] + 1.0
            nd[zn0] = na1
            nz[zn0] += 1
            in0 = 1.0 / (nz[zn0] + es0)
            c[zn0] = na1 * in0

        for k in range(uk0):
            ndz[d, k] = int(np.rint(nd[k] - a0))


def _sample_single_reg12_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs: np.ndarray,
    E: np.ndarray,
    ndz: np.ndarray,
    nz: np.ndarray,
    k0: int,
    a0: float,
    et0: float,
    es0: float,
    rands: np.ndarray,
) -> None:
    """Zero-branch uintp single-model sweep for any k0 <= 12 (stride=12)."""
    n_docs = uintp(indptr.shape[0] - 1)
    n_rand = uintp(rands.shape[0])
    uk0 = uintp(k0)
    kl = uintp(k0 - 1)
    nd = np.zeros(12, dtype=np.float64)
    c = np.zeros(12, dtype=np.float64)
    p = np.empty(12, dtype=np.float64)
    ds = np.empty(12, dtype=np.float64)
    r_idx = uintp(0)

    for d in range(n_docs):
        start = uintp(indptr[d])
        end = uintp(indptr[d + uintp(1)])
        if start == end:
            continue
        for k in range(uk0):
            na = ndz[d, k] + a0
            nd[k] = na
            ik = 1.0 / (nz[k] + es0)
            c[k] = na * ik

        for i in range(start, end):
            wb = uintp(ws[i]) * uintp(12)
            u = rands[r_idx]
            r_idx += uintp(1)
            if r_idx == n_rand:
                r_idx = uintp(0)
            z0 = uintp(zs[i])

            E[wb + z0] -= 1.0
            na0 = nd[z0] - 1.0
            nd[z0] = na0
            nz[z0] -= 1
            iz0 = 1.0 / (nz[z0] + es0)
            c[z0] = na0 * iz0

            for k in range(uintp(12)):
                p[k] = E[wb + k] * c[k]

            d0 = p[uintp(0)]; d1 = d0 + p[uintp(1)]; s23 = p[uintp(2)] + p[uintp(3)]; d2 = d1 + p[uintp(2)]; d3 = d1 + s23
            s45 = p[uintp(4)] + p[uintp(5)]; s67 = p[uintp(6)] + p[uintp(7)]; d4 = d3 + p[uintp(4)]; d5 = d3 + s45; d6 = d5 + p[uintp(6)]; d7 = d3 + (s45 + s67)
            s89 = p[uintp(8)] + p[uintp(9)]; sab = p[uintp(10)] + p[uintp(11)]; d8 = d7 + p[uintp(8)]; d9 = d7 + s89; d10 = d9 + p[uintp(10)]; d11 = d7 + (s89 + sab)
            r0 = u * d11
            zn0 = uintp(
                (r0 > d0) + (r0 > d1) + (r0 > d2) + (r0 > d3)
                + (r0 > d4) + (r0 > d5) + (r0 > d6) + (r0 > d7)
                + (r0 > d8) + (r0 > d9) + (r0 > d10)
            )
            ds[uintp(0)] = d0; ds[uintp(1)] = d1; ds[uintp(2)] = d2; ds[uintp(3)] = d3
            ds[uintp(4)] = d4; ds[uintp(5)] = d5; ds[uintp(6)] = d6; ds[uintp(7)] = d7
            ds[uintp(8)] = d8; ds[uintp(9)] = d9; ds[uintp(10)] = d10; ds[uintp(11)] = d11
            tol = 1e-6 * d11
            if zn0 >= uk0 or (zn0 < kl and ds[zn0] - r0 <= tol) or (zn0 > uintp(0) and r0 - ds[zn0 - uintp(1)] <= tol):
                zn0 = uintp(exact_fb_after_dec(wb, E, nd, nz, k0, a0, et0, es0, u))

            zs[i] = np.uint8(zn0)
            E[wb + zn0] += 1.0
            na1 = nd[zn0] + 1.0
            nd[zn0] = na1
            nz[zn0] += 1
            in0 = 1.0 / (nz[zn0] + es0)
            c[zn0] = na1 * in0

        for k in range(uk0):
            ndz[d, k] = int(np.rint(nd[k] - a0))


def _sample_pair_reg_8_12_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs0: np.ndarray, e0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, e1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    rands: np.ndarray,
) -> None:
    """Zero-branch uintp dual-model ILP sweep for k0 <= 8 and k1 <= 12."""
    n_docs = uintp(indptr.shape[0] - 1)
    n_rand = uintp(rands.shape[0])
    uk0 = uintp(k0); uk1 = uintp(k1)
    nd0 = np.zeros(8); c0 = np.zeros(8)
    nd1 = np.zeros(12); c1 = np.zeros(12)
    r_idx = uintp(0)

    for d in range(n_docs):
        start = uintp(indptr[d])
        end = uintp(indptr[d + uintp(1)])
        if start == end:
            continue
        for k in range(uk0):
            na = ndz0[d, k] + a0; nd0[k] = na
            ik = 1.0 / (nz0[k] + es0); c0[k] = na * ik
        for k in range(uk1):
            na = ndz1[d, k] + a1; nd1[k] = na
            ik = 1.0 / (nz1[k] + es1); c1[k] = na * ik

        for i in range(start, end):
            uw = uintp(ws[i])
            b0 = uw << uintp(3)
            b1 = uw * uintp(12)
            u = rands[r_idx]
            r_idx += uintp(1)
            if r_idx == n_rand:
                r_idx = uintp(0)
            z0 = uintp(zs0[i]); z1 = uintp(zs1[i])

            e0[b0 + z0] -= 1.0; na0 = nd0[z0] - 1.0; nd0[z0] = na0; nz0[z0] -= 1; iz0 = 1.0 / (nz0[z0] + es0); c0[z0] = na0 * iz0
            e1[b1 + z1] -= 1.0; na1 = nd1[z1] - 1.0; nd1[z1] = na1; nz1[z1] -= 1; iz1 = 1.0 / (nz1[z1] + es1); c1[z1] = na1 * iz1

            p0 = e0[b0] * c0[uintp(0)]; p1 = e0[b0 + uintp(1)] * c0[uintp(1)]
            p2 = e0[b0 + uintp(2)] * c0[uintp(2)]; p3 = e0[b0 + uintp(3)] * c0[uintp(3)]
            p4 = e0[b0 + uintp(4)] * c0[uintp(4)]; p5 = e0[b0 + uintp(5)] * c0[uintp(5)]
            p6 = e0[b0 + uintp(6)] * c0[uintp(6)]; p7 = e0[b0 + uintp(7)] * c0[uintp(7)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23
            s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            r0 = u * d7
            g0 = r0 - d0; g1 = r0 - d1; g2 = r0 - d2; g3 = r0 - d3; g4 = r0 - d4; g5 = r0 - d5; g6 = r0 - d6
            zn0 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0))
            if zn0 >= uk0 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(abs(g4), abs(g5)), abs(g6))) <= 1e-6 * d7:
                zn0 = uintp(exact_fb_after_dec(b0, e0, nd0, nz0, k0, a0, et0, es0, u))

            p0 = e1[b1] * c1[uintp(0)]; p1 = e1[b1 + uintp(1)] * c1[uintp(1)]
            p2 = e1[b1 + uintp(2)] * c1[uintp(2)]; p3 = e1[b1 + uintp(3)] * c1[uintp(3)]
            p4 = e1[b1 + uintp(4)] * c1[uintp(4)]; p5 = e1[b1 + uintp(5)] * c1[uintp(5)]
            p6 = e1[b1 + uintp(6)] * c1[uintp(6)]; p7 = e1[b1 + uintp(7)] * c1[uintp(7)]
            p8 = e1[b1 + uintp(8)] * c1[uintp(8)]; p9 = e1[b1 + uintp(9)] * c1[uintp(9)]
            p10 = e1[b1 + uintp(10)] * c1[uintp(10)]; p11 = e1[b1 + uintp(11)] * c1[uintp(11)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23
            s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            s89 = p8 + p9; sab = p10 + p11; d8 = d7 + p8; d9 = d7 + s89; d10 = d9 + p10; d11 = d7 + (s89 + sab)
            r1 = u * d11
            g0 = r1 - d0; g1 = r1 - d1; g2 = r1 - d2; g3 = r1 - d3; g4 = r1 - d4; g5 = r1 - d5
            g6 = r1 - d6; g7 = r1 - d7; g8 = r1 - d8; g9 = r1 - d9; g10 = r1 - d10
            zn1 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0) + (g7 > 0.0) + (g8 > 0.0) + (g9 > 0.0) + (g10 > 0.0))
            if zn1 >= uk1 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(min(abs(g4), abs(g5)), min(abs(g6), abs(g7))), min(min(abs(g8), abs(g9)), abs(g10)))) <= 1e-6 * d11:
                zn1 = uintp(exact_fb_after_dec(b1, e1, nd1, nz1, k1, a1, et1, es1, u))

            zs0[i] = np.uint8(zn0); e0[b0 + zn0] += 1.0; na0 = nd0[zn0] + 1.0; nd0[zn0] = na0; nz0[zn0] += 1; in0 = 1.0 / (nz0[zn0] + es0); c0[zn0] = na0 * in0
            zs1[i] = np.uint8(zn1); e1[b1 + zn1] += 1.0; na1 = nd1[zn1] + 1.0; nd1[zn1] = na1; nz1[zn1] += 1; in1 = 1.0 / (nz1[zn1] + es1); c1[zn1] = na1 * in1

        for k in range(uk0):
            ndz0[d, k] = int(np.rint(nd0[k] - a0))
        for k in range(uk1):
            ndz1[d, k] = int(np.rint(nd1[k] - a1))


def _sample_quad_reg8_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs0: np.ndarray, e0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, e1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    zs2: np.ndarray, e2: np.ndarray, ndz2: np.ndarray, nz2: np.ndarray, k2: int, a2: float, et2: float, es2: float,
    zs3: np.ndarray, e3: np.ndarray, ndz3: np.ndarray, nz3: np.ndarray, k3: int, a3: float, et3: float, es3: float,
    rands: np.ndarray,
) -> None:
    """Zero-branch uintp quad-model ILP sweep for any 4 models with k <= 8."""
    n_docs = uintp(indptr.shape[0] - 1)
    n_rand = uintp(rands.shape[0])
    uk0 = uintp(k0); uk1 = uintp(k1); uk2 = uintp(k2); uk3 = uintp(k3)
    nd0 = np.zeros(8); c0 = np.zeros(8)
    nd1 = np.zeros(8); c1 = np.zeros(8)
    nd2 = np.zeros(8); c2 = np.zeros(8)
    nd3 = np.zeros(8); c3 = np.zeros(8)
    r_idx = uintp(0)

    for d in range(n_docs):
        start = uintp(indptr[d])
        end = uintp(indptr[d + uintp(1)])
        if start == end:
            continue
        for k in range(uk0): na = ndz0[d, k] + a0; nd0[k] = na; ik = 1.0 / (nz0[k] + es0); c0[k] = na * ik
        for k in range(uk1): na = ndz1[d, k] + a1; nd1[k] = na; ik = 1.0 / (nz1[k] + es1); c1[k] = na * ik
        for k in range(uk2): na = ndz2[d, k] + a2; nd2[k] = na; ik = 1.0 / (nz2[k] + es2); c2[k] = na * ik
        for k in range(uk3): na = ndz3[d, k] + a3; nd3[k] = na; ik = 1.0 / (nz3[k] + es3); c3[k] = na * ik

        for i in range(start, end):
            b = uintp(ws[i]) << uintp(3)
            u = rands[r_idx]
            r_idx += uintp(1)
            if r_idx == n_rand:
                r_idx = uintp(0)
            z0 = uintp(zs0[i]); z1 = uintp(zs1[i]); z2 = uintp(zs2[i]); z3 = uintp(zs3[i])

            e0[b + z0] -= 1.0; na0 = nd0[z0] - 1.0; nd0[z0] = na0; nz0[z0] -= 1; iz0 = 1.0 / (nz0[z0] + es0); c0[z0] = na0 * iz0
            e1[b + z1] -= 1.0; na1 = nd1[z1] - 1.0; nd1[z1] = na1; nz1[z1] -= 1; iz1 = 1.0 / (nz1[z1] + es1); c1[z1] = na1 * iz1
            e2[b + z2] -= 1.0; na2 = nd2[z2] - 1.0; nd2[z2] = na2; nz2[z2] -= 1; iz2 = 1.0 / (nz2[z2] + es2); c2[z2] = na2 * iz2
            e3[b + z3] -= 1.0; na3 = nd3[z3] - 1.0; nd3[z3] = na3; nz3[z3] -= 1; iz3 = 1.0 / (nz3[z3] + es3); c3[z3] = na3 * iz3

            p0 = e0[b] * c0[uintp(0)]; p1 = e0[b + uintp(1)] * c0[uintp(1)]; p2 = e0[b + uintp(2)] * c0[uintp(2)]; p3 = e0[b + uintp(3)] * c0[uintp(3)]
            p4 = e0[b + uintp(4)] * c0[uintp(4)]; p5 = e0[b + uintp(5)] * c0[uintp(5)]; p6 = e0[b + uintp(6)] * c0[uintp(6)]; p7 = e0[b + uintp(7)] * c0[uintp(7)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            r = u * d7; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6
            zn0 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0))
            if zn0 >= uk0 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(abs(g4), abs(g5)), abs(g6))) <= 1e-6 * d7:
                zn0 = uintp(exact_fb_after_dec(b, e0, nd0, nz0, k0, a0, et0, es0, u))

            p0 = e1[b] * c1[uintp(0)]; p1 = e1[b + uintp(1)] * c1[uintp(1)]; p2 = e1[b + uintp(2)] * c1[uintp(2)]; p3 = e1[b + uintp(3)] * c1[uintp(3)]
            p4 = e1[b + uintp(4)] * c1[uintp(4)]; p5 = e1[b + uintp(5)] * c1[uintp(5)]; p6 = e1[b + uintp(6)] * c1[uintp(6)]; p7 = e1[b + uintp(7)] * c1[uintp(7)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            r = u * d7; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6
            zn1 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0))
            if zn1 >= uk1 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(abs(g4), abs(g5)), abs(g6))) <= 1e-6 * d7:
                zn1 = uintp(exact_fb_after_dec(b, e1, nd1, nz1, k1, a1, et1, es1, u))

            p0 = e2[b] * c2[uintp(0)]; p1 = e2[b + uintp(1)] * c2[uintp(1)]; p2 = e2[b + uintp(2)] * c2[uintp(2)]; p3 = e2[b + uintp(3)] * c2[uintp(3)]
            p4 = e2[b + uintp(4)] * c2[uintp(4)]; p5 = e2[b + uintp(5)] * c2[uintp(5)]; p6 = e2[b + uintp(6)] * c2[uintp(6)]; p7 = e2[b + uintp(7)] * c2[uintp(7)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            r = u * d7; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6
            zn2 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0))
            if zn2 >= uk2 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(abs(g4), abs(g5)), abs(g6))) <= 1e-6 * d7:
                zn2 = uintp(exact_fb_after_dec(b, e2, nd2, nz2, k2, a2, et2, es2, u))

            p0 = e3[b] * c3[uintp(0)]; p1 = e3[b + uintp(1)] * c3[uintp(1)]; p2 = e3[b + uintp(2)] * c3[uintp(2)]; p3 = e3[b + uintp(3)] * c3[uintp(3)]
            p4 = e3[b + uintp(4)] * c3[uintp(4)]; p5 = e3[b + uintp(5)] * c3[uintp(5)]; p6 = e3[b + uintp(6)] * c3[uintp(6)]; p7 = e3[b + uintp(7)] * c3[uintp(7)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            r = u * d7; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6
            zn3 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0))
            if zn3 >= uk3 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(abs(g4), abs(g5)), abs(g6))) <= 1e-6 * d7:
                zn3 = uintp(exact_fb_after_dec(b, e3, nd3, nz3, k3, a3, et3, es3, u))

            zs0[i] = np.uint8(zn0); e0[b + zn0] += 1.0; na0 = nd0[zn0] + 1.0; nd0[zn0] = na0; nz0[zn0] += 1; in0 = 1.0 / (nz0[zn0] + es0); c0[zn0] = na0 * in0
            zs1[i] = np.uint8(zn1); e1[b + zn1] += 1.0; na1 = nd1[zn1] + 1.0; nd1[zn1] = na1; nz1[zn1] += 1; in1 = 1.0 / (nz1[zn1] + es1); c1[zn1] = na1 * in1
            zs2[i] = np.uint8(zn2); e2[b + zn2] += 1.0; na2 = nd2[zn2] + 1.0; nd2[zn2] = na2; nz2[zn2] += 1; in2 = 1.0 / (nz2[zn2] + es2); c2[zn2] = na2 * in2
            zs3[i] = np.uint8(zn3); e3[b + zn3] += 1.0; na3 = nd3[zn3] + 1.0; nd3[zn3] = na3; nz3[zn3] += 1; in3 = 1.0 / (nz3[zn3] + es3); c3[zn3] = na3 * in3

        for k in range(uk0): ndz0[d, k] = int(np.rint(nd0[k] - a0))
        for k in range(uk1): ndz1[d, k] = int(np.rint(nd1[k] - a1))
        for k in range(uk2): ndz2[d, k] = int(np.rint(nd2[k] - a2))
        for k in range(uk3): ndz3[d, k] = int(np.rint(nd3[k] - a3))


def _sample_quad_reg12_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs0: np.ndarray, e0: np.ndarray, ndz0: np.ndarray, nz0: np.ndarray, k0: int, a0: float, et0: float, es0: float,
    zs1: np.ndarray, e1: np.ndarray, ndz1: np.ndarray, nz1: np.ndarray, k1: int, a1: float, et1: float, es1: float,
    zs2: np.ndarray, e2: np.ndarray, ndz2: np.ndarray, nz2: np.ndarray, k2: int, a2: float, et2: float, es2: float,
    zs3: np.ndarray, e3: np.ndarray, ndz3: np.ndarray, nz3: np.ndarray, k3: int, a3: float, et3: float, es3: float,
    rands: np.ndarray,
) -> None:
    """Zero-branch uintp quad-model ILP sweep for any 4 models with k <= 12."""
    n_docs = uintp(indptr.shape[0] - 1)
    n_rand = uintp(rands.shape[0])
    uk0 = uintp(k0); uk1 = uintp(k1); uk2 = uintp(k2); uk3 = uintp(k3)
    nd0 = np.zeros(12); c0 = np.zeros(12)
    nd1 = np.zeros(12); c1 = np.zeros(12)
    nd2 = np.zeros(12); c2 = np.zeros(12)
    nd3 = np.zeros(12); c3 = np.zeros(12)
    r_idx = uintp(0)

    for d in range(n_docs):
        start = uintp(indptr[d])
        end = uintp(indptr[d + uintp(1)])
        if start == end:
            continue
        for k in range(uk0): na = ndz0[d, k] + a0; nd0[k] = na; ik = 1.0 / (nz0[k] + es0); c0[k] = na * ik
        for k in range(uk1): na = ndz1[d, k] + a1; nd1[k] = na; ik = 1.0 / (nz1[k] + es1); c1[k] = na * ik
        for k in range(uk2): na = ndz2[d, k] + a2; nd2[k] = na; ik = 1.0 / (nz2[k] + es2); c2[k] = na * ik
        for k in range(uk3): na = ndz3[d, k] + a3; nd3[k] = na; ik = 1.0 / (nz3[k] + es3); c3[k] = na * ik

        for i in range(start, end):
            b = uintp(ws[i]) * uintp(12)
            u = rands[r_idx]
            r_idx += uintp(1)
            if r_idx == n_rand:
                r_idx = uintp(0)
            z0 = uintp(zs0[i]); z1 = uintp(zs1[i]); z2 = uintp(zs2[i]); z3 = uintp(zs3[i])

            e0[b + z0] -= 1.0; na0 = nd0[z0] - 1.0; nd0[z0] = na0; nz0[z0] -= 1; iz0 = 1.0 / (nz0[z0] + es0); c0[z0] = na0 * iz0
            e1[b + z1] -= 1.0; na1 = nd1[z1] - 1.0; nd1[z1] = na1; nz1[z1] -= 1; iz1 = 1.0 / (nz1[z1] + es1); c1[z1] = na1 * iz1
            e2[b + z2] -= 1.0; na2 = nd2[z2] - 1.0; nd2[z2] = na2; nz2[z2] -= 1; iz2 = 1.0 / (nz2[z2] + es2); c2[z2] = na2 * iz2
            e3[b + z3] -= 1.0; na3 = nd3[z3] - 1.0; nd3[z3] = na3; nz3[z3] -= 1; iz3 = 1.0 / (nz3[z3] + es3); c3[z3] = na3 * iz3

            p0 = e0[b] * c0[uintp(0)]; p1 = e0[b + uintp(1)] * c0[uintp(1)]; p2 = e0[b + uintp(2)] * c0[uintp(2)]; p3 = e0[b + uintp(3)] * c0[uintp(3)]
            p4 = e0[b + uintp(4)] * c0[uintp(4)]; p5 = e0[b + uintp(5)] * c0[uintp(5)]; p6 = e0[b + uintp(6)] * c0[uintp(6)]; p7 = e0[b + uintp(7)] * c0[uintp(7)]
            p8 = e0[b + uintp(8)] * c0[uintp(8)]; p9 = e0[b + uintp(9)] * c0[uintp(9)]; p10 = e0[b + uintp(10)] * c0[uintp(10)]; p11 = e0[b + uintp(11)] * c0[uintp(11)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            s89 = p8 + p9; sab = p10 + p11; d8 = d7 + p8; d9 = d7 + s89; d10 = d9 + p10; d11 = d7 + (s89 + sab)
            r = u * d11; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6; g7 = r - d7; g8 = r - d8; g9 = r - d9; g10 = r - d10
            zn0 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0) + (g7 > 0.0) + (g8 > 0.0) + (g9 > 0.0) + (g10 > 0.0))
            if zn0 >= uk0 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(min(abs(g4), abs(g5)), min(abs(g6), abs(g7))), min(min(abs(g8), abs(g9)), abs(g10)))) <= 1e-6 * d11:
                zn0 = uintp(exact_fb_after_dec(b, e0, nd0, nz0, k0, a0, et0, es0, u))

            p0 = e1[b] * c1[uintp(0)]; p1 = e1[b + uintp(1)] * c1[uintp(1)]; p2 = e1[b + uintp(2)] * c1[uintp(2)]; p3 = e1[b + uintp(3)] * c1[uintp(3)]
            p4 = e1[b + uintp(4)] * c1[uintp(4)]; p5 = e1[b + uintp(5)] * c1[uintp(5)]; p6 = e1[b + uintp(6)] * c1[uintp(6)]; p7 = e1[b + uintp(7)] * c1[uintp(7)]
            p8 = e1[b + uintp(8)] * c1[uintp(8)]; p9 = e1[b + uintp(9)] * c1[uintp(9)]; p10 = e1[b + uintp(10)] * c1[uintp(10)]; p11 = e1[b + uintp(11)] * c1[uintp(11)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            s89 = p8 + p9; sab = p10 + p11; d8 = d7 + p8; d9 = d7 + s89; d10 = d9 + p10; d11 = d7 + (s89 + sab)
            r = u * d11; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6; g7 = r - d7; g8 = r - d8; g9 = r - d9; g10 = r - d10
            zn1 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0) + (g7 > 0.0) + (g8 > 0.0) + (g9 > 0.0) + (g10 > 0.0))
            if zn1 >= uk1 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(min(abs(g4), abs(g5)), min(abs(g6), abs(g7))), min(min(abs(g8), abs(g9)), abs(g10)))) <= 1e-6 * d11:
                zn1 = uintp(exact_fb_after_dec(b, e1, nd1, nz1, k1, a1, et1, es1, u))

            p0 = e2[b] * c2[uintp(0)]; p1 = e2[b + uintp(1)] * c2[uintp(1)]; p2 = e2[b + uintp(2)] * c2[uintp(2)]; p3 = e2[b + uintp(3)] * c2[uintp(3)]
            p4 = e2[b + uintp(4)] * c2[uintp(4)]; p5 = e2[b + uintp(5)] * c2[uintp(5)]; p6 = e2[b + uintp(6)] * c2[uintp(6)]; p7 = e2[b + uintp(7)] * c2[uintp(7)]
            p8 = e2[b + uintp(8)] * c2[uintp(8)]; p9 = e2[b + uintp(9)] * c2[uintp(9)]; p10 = e2[b + uintp(10)] * c2[uintp(10)]; p11 = e2[b + uintp(11)] * c2[uintp(11)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            s89 = p8 + p9; sab = p10 + p11; d8 = d7 + p8; d9 = d7 + s89; d10 = d9 + p10; d11 = d7 + (s89 + sab)
            r = u * d11; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6; g7 = r - d7; g8 = r - d8; g9 = r - d9; g10 = r - d10
            zn2 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0) + (g7 > 0.0) + (g8 > 0.0) + (g9 > 0.0) + (g10 > 0.0))
            if zn2 >= uk2 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(min(abs(g4), abs(g5)), min(abs(g6), abs(g7))), min(min(abs(g8), abs(g9)), abs(g10)))) <= 1e-6 * d11:
                zn2 = uintp(exact_fb_after_dec(b, e2, nd2, nz2, k2, a2, et2, es2, u))

            p0 = e3[b] * c3[uintp(0)]; p1 = e3[b + uintp(1)] * c3[uintp(1)]; p2 = e3[b + uintp(2)] * c3[uintp(2)]; p3 = e3[b + uintp(3)] * c3[uintp(3)]
            p4 = e3[b + uintp(4)] * c3[uintp(4)]; p5 = e3[b + uintp(5)] * c3[uintp(5)]; p6 = e3[b + uintp(6)] * c3[uintp(6)]; p7 = e3[b + uintp(7)] * c3[uintp(7)]
            p8 = e3[b + uintp(8)] * c3[uintp(8)]; p9 = e3[b + uintp(9)] * c3[uintp(9)]; p10 = e3[b + uintp(10)] * c3[uintp(10)]; p11 = e3[b + uintp(11)] * c3[uintp(11)]
            d0 = p0; d1 = p0 + p1; s23 = p2 + p3; d2 = d1 + p2; d3 = d1 + s23; s45 = p4 + p5; s67 = p6 + p7; d4 = d3 + p4; d5 = d3 + s45; d6 = d5 + p6; d7 = d3 + (s45 + s67)
            s89 = p8 + p9; sab = p10 + p11; d8 = d7 + p8; d9 = d7 + s89; d10 = d9 + p10; d11 = d7 + (s89 + sab)
            r = u * d11; g0 = r - d0; g1 = r - d1; g2 = r - d2; g3 = r - d3; g4 = r - d4; g5 = r - d5; g6 = r - d6; g7 = r - d7; g8 = r - d8; g9 = r - d9; g10 = r - d10
            zn3 = uintp((g0 > 0.0) + (g1 > 0.0) + (g2 > 0.0) + (g3 > 0.0) + (g4 > 0.0) + (g5 > 0.0) + (g6 > 0.0) + (g7 > 0.0) + (g8 > 0.0) + (g9 > 0.0) + (g10 > 0.0))
            if zn3 >= uk3 or min(min(min(abs(g0), abs(g1)), min(abs(g2), abs(g3))), min(min(min(abs(g4), abs(g5)), min(abs(g6), abs(g7))), min(min(abs(g8), abs(g9)), abs(g10)))) <= 1e-6 * d11:
                zn3 = uintp(exact_fb_after_dec(b, e3, nd3, nz3, k3, a3, et3, es3, u))

            zs0[i] = np.uint8(zn0); e0[b + zn0] += 1.0; na0 = nd0[zn0] + 1.0; nd0[zn0] = na0; nz0[zn0] += 1; in0 = 1.0 / (nz0[zn0] + es0); c0[zn0] = na0 * in0
            zs1[i] = np.uint8(zn1); e1[b + zn1] += 1.0; na1 = nd1[zn1] + 1.0; nd1[zn1] = na1; nz1[zn1] += 1; in1 = 1.0 / (nz1[zn1] + es1); c1[zn1] = na1 * in1
            zs2[i] = np.uint8(zn2); e2[b + zn2] += 1.0; na2 = nd2[zn2] + 1.0; nd2[zn2] = na2; nz2[zn2] += 1; in2 = 1.0 / (nz2[zn2] + es2); c2[zn2] = na2 * in2
            zs3[i] = np.uint8(zn3); e3[b + zn3] += 1.0; na3 = nd3[zn3] + 1.0; nd3[zn3] = na3; nz3[zn3] += 1; in3 = 1.0 / (nz3[zn3] + es3); c3[zn3] = na3 * in3

        for k in range(uk0): ndz0[d, k] = int(np.rint(nd0[k] - a0))
        for k in range(uk1): ndz1[d, k] = int(np.rint(nd1[k] - a1))
        for k in range(uk2): ndz2[d, k] = int(np.rint(nd2[k] - a2))
        for k in range(uk3): ndz3[d, k] = int(np.rint(nd3[k] - a3))


def _sample_single_fast_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs: np.ndarray,
    E: np.ndarray,
    ndz_pack: np.ndarray,
    nz_pack: np.ndarray,
    k0: int,
    a0: float,
    et0: float,
    es0: float,
    rands: np.ndarray,
) -> None:
    """Single-model Gibbs sweep for arbitrary K <= 255."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands.shape[0]
    nd = np.empty(k0, dtype=np.int32)
    c = np.empty(k0, dtype=np.float64)
    ds = np.empty(k0, dtype=np.float64)
    k_last = k0 - 1
    r_idx = 0

    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        if start == end:
            continue
        db = d * k0
        for k in range(k0):
            cnt = ndz_pack[db + k]
            nd[k] = cnt
            ik = 1.0 / (nz_pack[k] + es0)
            c[k] = (cnt + a0) * ik

        for i in range(start, end):
            w = ws[i]
            u = rands[r_idx]
            r_idx += 1
            if r_idx == n_rand:
                r_idx = 0
            z0 = int(zs[i])
            wb = w * k0

            for k in range(k0):
                ds[k] = E[wb + k] * c[k]
            iz0 = 1.0 / (nz_pack[z0] - 1 + es0)
            ds[z0] = (E[wb + z0] - 1.0) * ((nd[z0] - 1) + a0) * iz0

            dc0 = 0.0
            for k in range(k0):
                dc0 += ds[k]
                ds[k] = dc0

            r0 = u * dc0
            zn0 = 0
            for k in range(k_last):
                if r0 > ds[k]:
                    zn0 += 1
            tol0 = 1e-6 * dc0
            if (zn0 < k_last and ds[zn0] - r0 <= tol0) or (zn0 > 0 and r0 - ds[zn0 - 1] <= tol0):
                zn0 = exact_fb_packed(wb, z0, E, nd, 0, nz_pack, 0, k0, a0, et0, es0, u)

            if zn0 != z0:
                zs[i] = zn0
                E[wb + z0] -= 1.0
                E[wb + zn0] += 1.0
                nd[z0] -= 1
                nd[zn0] += 1
                nz_pack[z0] -= 1
                nz_pack[zn0] += 1
                in0 = 1.0 / (nz_pack[zn0] + es0)
                c[z0] = (nd[z0] + a0) * iz0
                c[zn0] = (nd[zn0] + a0) * in0

        for k in range(k0):
            ndz_pack[db + k] = nd[k]


def _sample_pair_packed_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs_pack: np.ndarray,
    E: np.ndarray,
    ndz_pack: np.ndarray,
    nz_pack: np.ndarray,
    k0: int,
    k1: int,
    a0: float,
    a1: float,
    et0: float,
    et1: float,
    es0: float,
    es1: float,
    rands: np.ndarray,
) -> None:
    """Dual-model ILP-fused packed Gibbs sweep for arbitrary K <= 255."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands.shape[0]
    o1 = k0
    tot_k = o1 + k1
    nd = np.empty(tot_k, dtype=np.int32)
    c = np.empty(tot_k, dtype=np.float64)
    ds = np.empty(tot_k, dtype=np.float64)
    r_idx = 0

    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        if start == end:
            continue
        db = d * tot_k
        for k in range(k0):
            cnt = ndz_pack[db + k]; nd[k] = cnt
            ik = 1.0 / (nz_pack[k] + es0); c[k] = (cnt + a0) * ik
        for k in range(k1):
            j = o1 + k; cnt = ndz_pack[db + j]; nd[j] = cnt
            ik = 1.0 / (nz_pack[j] + es1); c[j] = (cnt + a1) * ik

        for i in range(start, end):
            w = ws[i]
            u = rands[r_idx]
            r_idx += 1
            if r_idx == n_rand:
                r_idx = 0
            zp = zs_pack[i]
            z0 = int(zp & np.uint16(0xFF))
            z1 = int(zp >> np.uint16(8))
            wb = w * tot_k

            for j in range(tot_k):
                ds[j] = E[wb + j] * c[j]

            iz0 = 1.0 / (nz_pack[z0] - 1 + es0)
            ds[z0] = (E[wb + z0] - 1.0) * ((nd[z0] - 1) + a0) * iz0
            j1 = o1 + z1
            iz1 = 1.0 / (nz_pack[j1] - 1 + es1)
            ds[j1] = (E[wb + j1] - 1.0) * ((nd[j1] - 1) + a1) * iz1

            dc0 = 0.0
            for k in range(k0):
                dc0 += ds[k]; ds[k] = dc0
            dc1 = 0.0
            for k in range(o1, tot_k):
                dc1 += ds[k]; ds[k] = dc1

            r0 = u * dc0; r1 = u * dc1

            zn0 = 0
            for k in range(k0 - 1):
                if r0 > ds[k]:
                    zn0 += 1
            tol0 = 1e-6 * dc0
            if (zn0 < k0 - 1 and ds[zn0] - r0 <= tol0) or (zn0 > 0 and r0 - ds[zn0 - 1] <= tol0):
                zn0 = exact_fb_packed(wb, z0, E, nd, 0, nz_pack, 0, k0, a0, et0, es0, u)

            zn1 = 0
            for k in range(o1, tot_k - 1):
                if r1 > ds[k]:
                    zn1 += 1
            tol1 = 1e-6 * dc1
            if (zn1 < k1 - 1 and ds[o1 + zn1] - r1 <= tol1) or (zn1 > 0 and r1 - ds[o1 + zn1 - 1] <= tol1):
                zn1 = exact_fb_packed(wb + o1, z1, E, nd, o1, nz_pack, o1, k1, a1, et1, es1, u)

            new_zp = np.uint16(zn0) | (np.uint16(zn1) << np.uint16(8))
            if new_zp != zp:
                zs_pack[i] = new_zp
                if zn0 != z0:
                    E[wb + z0] -= 1.0; E[wb + zn0] += 1.0
                    nd[z0] -= 1; nd[zn0] += 1; nz_pack[z0] -= 1; nz_pack[zn0] += 1
                    in0 = 1.0 / (nz_pack[zn0] + es0)
                    c[z0] = (nd[z0] + a0) * iz0; c[zn0] = (nd[zn0] + a0) * in0
                if zn1 != z1:
                    n1 = o1 + zn1
                    E[wb + j1] -= 1.0; E[wb + n1] += 1.0
                    nd[j1] -= 1; nd[n1] += 1; nz_pack[j1] -= 1; nz_pack[n1] += 1
                    in1 = 1.0 / (nz_pack[n1] + es1)
                    c[j1] = (nd[j1] + a1) * iz1; c[n1] = (nd[n1] + a1) * in1

        for j in range(tot_k):
            ndz_pack[db + j] = nd[j]


def _sample_quad_packed_impl(
    ws: np.ndarray,
    indptr: np.ndarray,
    zs_pack: np.ndarray,
    E: np.ndarray,
    ndz_pack: np.ndarray,
    nz_pack: np.ndarray,
    k0: int, k1: int, k2: int, k3: int,
    a0: float, a1: float, a2: float, a3: float,
    et0: float, et1: float, et2: float, et3: float,
    es0: float, es1: float, es2: float, es3: float,
    rands: np.ndarray,
) -> None:
    """Quad-model ILP-fused packed Gibbs sweep for arbitrary K <= 255."""
    n_docs = indptr.shape[0] - 1
    n_rand = rands.shape[0]
    o1 = k0; o2 = o1 + k1; o3 = o2 + k2; tot_k = o3 + k3
    nd = np.empty(tot_k, dtype=np.int32)
    c = np.empty(tot_k, dtype=np.float64)
    ds = np.empty(tot_k, dtype=np.float64)
    r_idx = 0

    for d in range(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        if start == end:
            continue
        db = d * tot_k
        for k in range(k0):
            cnt = ndz_pack[db + k]; nd[k] = cnt; ik = 1.0 / (nz_pack[k] + es0); c[k] = (cnt + a0) * ik
        for k in range(k1):
            j = o1 + k; cnt = ndz_pack[db + j]; nd[j] = cnt; ik = 1.0 / (nz_pack[j] + es1); c[j] = (cnt + a1) * ik
        for k in range(k2):
            j = o2 + k; cnt = ndz_pack[db + j]; nd[j] = cnt; ik = 1.0 / (nz_pack[j] + es2); c[j] = (cnt + a2) * ik
        for k in range(k3):
            j = o3 + k; cnt = ndz_pack[db + j]; nd[j] = cnt; ik = 1.0 / (nz_pack[j] + es3); c[j] = (cnt + a3) * ik

        for i in range(start, end):
            w = ws[i]; u = rands[r_idx]; r_idx += 1
            if r_idx == n_rand:
                r_idx = 0
            zp = zs_pack[i]
            z0 = int(zp & np.uint32(0xFF))
            z1 = int((zp >> np.uint32(8)) & np.uint32(0xFF))
            z2 = int((zp >> np.uint32(16)) & np.uint32(0xFF))
            z3 = int(zp >> np.uint32(24))
            wb = w * tot_k

            for j in range(tot_k):
                ds[j] = E[wb + j] * c[j]

            iz0 = 1.0 / (nz_pack[z0] - 1 + es0); ds[z0] = (E[wb + z0] - 1.0) * ((nd[z0] - 1) + a0) * iz0
            j1 = o1 + z1; iz1 = 1.0 / (nz_pack[j1] - 1 + es1); ds[j1] = (E[wb + j1] - 1.0) * ((nd[j1] - 1) + a1) * iz1
            j2 = o2 + z2; iz2 = 1.0 / (nz_pack[j2] - 1 + es2); ds[j2] = (E[wb + j2] - 1.0) * ((nd[j2] - 1) + a2) * iz2
            j3 = o3 + z3; iz3 = 1.0 / (nz_pack[j3] - 1 + es3); ds[j3] = (E[wb + j3] - 1.0) * ((nd[j3] - 1) + a3) * iz3

            dc0 = 0.0
            for k in range(k0): dc0 += ds[k]; ds[k] = dc0
            dc1 = 0.0
            for k in range(o1, o2): dc1 += ds[k]; ds[k] = dc1
            dc2 = 0.0
            for k in range(o2, o3): dc2 += ds[k]; ds[k] = dc2
            dc3 = 0.0
            for k in range(o3, tot_k): dc3 += ds[k]; ds[k] = dc3

            r0 = u * dc0; r1 = u * dc1; r2 = u * dc2; r3 = u * dc3

            zn0 = 0
            for k in range(k0 - 1):
                if r0 > ds[k]: zn0 += 1
            tol0 = 1e-6 * dc0
            if (zn0 < k0 - 1 and ds[zn0] - r0 <= tol0) or (zn0 > 0 and r0 - ds[zn0 - 1] <= tol0):
                zn0 = exact_fb_packed(wb, z0, E, nd, 0, nz_pack, 0, k0, a0, et0, es0, u)

            zn1 = 0
            for k in range(o1, o2 - 1):
                if r1 > ds[k]: zn1 += 1
            tol1 = 1e-6 * dc1
            if (zn1 < k1 - 1 and ds[o1 + zn1] - r1 <= tol1) or (zn1 > 0 and r1 - ds[o1 + zn1 - 1] <= tol1):
                zn1 = exact_fb_packed(wb + o1, z1, E, nd, o1, nz_pack, o1, k1, a1, et1, es1, u)

            zn2 = 0
            for k in range(o2, o3 - 1):
                if r2 > ds[k]: zn2 += 1
            tol2 = 1e-6 * dc2
            if (zn2 < k2 - 1 and ds[o2 + zn2] - r2 <= tol2) or (zn2 > 0 and r2 - ds[o2 + zn2 - 1] <= tol2):
                zn2 = exact_fb_packed(wb + o2, z2, E, nd, o2, nz_pack, o2, k2, a2, et2, es2, u)

            zn3 = 0
            for k in range(o3, tot_k - 1):
                if r3 > ds[k]: zn3 += 1
            tol3 = 1e-6 * dc3
            if (zn3 < k3 - 1 and ds[o3 + zn3] - r3 <= tol3) or (zn3 > 0 and r3 - ds[o3 + zn3 - 1] <= tol3):
                zn3 = exact_fb_packed(wb + o3, z3, E, nd, o3, nz_pack, o3, k3, a3, et3, es3, u)

            new_zp = (
                np.uint32(zn0)
                | (np.uint32(zn1) << np.uint32(8))
                | (np.uint32(zn2) << np.uint32(16))
                | (np.uint32(zn3) << np.uint32(24))
            )
            if new_zp != zp:
                zs_pack[i] = new_zp
                if zn0 != z0:
                    E[wb + z0] -= 1.0; E[wb + zn0] += 1.0
                    nd[z0] -= 1; nd[zn0] += 1; nz_pack[z0] -= 1; nz_pack[zn0] += 1
                    in0 = 1.0 / (nz_pack[zn0] + es0)
                    c[z0] = (nd[z0] + a0) * iz0; c[zn0] = (nd[zn0] + a0) * in0
                if zn1 != z1:
                    n1 = o1 + zn1
                    E[wb + j1] -= 1.0; E[wb + n1] += 1.0
                    nd[j1] -= 1; nd[n1] += 1; nz_pack[j1] -= 1; nz_pack[n1] += 1
                    in1 = 1.0 / (nz_pack[n1] + es1)
                    c[j1] = (nd[j1] + a1) * iz1; c[n1] = (nd[n1] + a1) * in1
                if zn2 != z2:
                    n2 = o2 + zn2
                    E[wb + j2] -= 1.0; E[wb + n2] += 1.0
                    nd[j2] -= 1; nd[n2] += 1; nz_pack[j2] -= 1; nz_pack[n2] += 1
                    in2 = 1.0 / (nz_pack[n2] + es2)
                    c[j2] = (nd[j2] + a2) * iz2; c[n2] = (nd[n2] + a2) * in2
                if zn3 != z3:
                    n3 = o3 + zn3
                    E[wb + j3] -= 1.0; E[wb + n3] += 1.0
                    nd[j3] -= 1; nd[n3] += 1; nz_pack[j3] -= 1; nz_pack[n3] += 1
                    in3 = 1.0 / (nz_pack[n3] + es3)
                    c[j3] = (nd[j3] + a3) * iz3; c[n3] = (nd[n3] + a3) * in3

        for j in range(tot_k):
            ndz_pack[db + j] = nd[j]


def _mimno_coherence_csc_impl(
    top_words: np.ndarray,
    csc_indptr: np.ndarray,
    csc_indices: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Bit-exact U_Mass Mimno 2011 coherence directly from sorted binary CSC."""
    n_topics = top_words.shape[0]
    top_n = top_words.shape[1]
    coh = np.empty(n_topics, dtype=np.float64)
    scale = 2.0 / (top_n * (top_n - 1))
    for t in range(n_topics):
        c_t = 0.0
        for m in range(1, top_n):
            wm = top_words[t, m]
            sm = csc_indptr[wm]
            em = csc_indptr[wm + 1]
            for l in range(m):
                wl = top_words[t, l]
                sl = csc_indptr[wl]
                el = csc_indptr[wl + 1]
                df_l = float(el - sl)
                pm = sm
                pl = sl
                cnt = 0
                while pm < em and pl < el:
                    rm = csc_indices[pm]
                    rl = csc_indices[pl]
                    if rm == rl:
                        cnt += 1
                        pm += 1
                        pl += 1
                    elif rm < rl:
                        pm += 1
                    else:
                        pl += 1
                c_t += math.log((cnt + eps) / df_l)
        coh[t] = c_t * scale
    return coh


def _mimno_coherence_csr_bitset_impl(
    top_words: np.ndarray,
    ws: np.ndarray,
    indptr: np.ndarray,
    vocab_size: int,
    eps: float,
) -> np.ndarray:
    """Bit-exact U_Mass Mimno 2011 coherence directly from CSR (ws, indptr) without CSC copy."""
    n_topics = top_words.shape[0]
    top_n = top_words.shape[1]
    n_docs = indptr.shape[0] - 1
    word_to_slot = np.full(vocab_size, -1, dtype=np.int32)
    slot_map = np.empty((n_topics, top_n), dtype=np.int32)
    n_u = 0
    for t in range(n_topics):
        for m in range(top_n):
            w = int(top_words[t, m])
            sl = word_to_slot[w]
            if sl == -1:
                sl = n_u
                word_to_slot[w] = sl
                n_u += 1
            slot_map[t, m] = sl
    n_words64 = (n_docs + 63) >> 6
    bits = np.zeros((n_u, n_words64), dtype=np.uint64)
    one = uint64(1)
    for d in range(n_docs):
        dw = d >> 6
        dbit = one << uint64(d & 63)
        s = int(indptr[d])
        e = int(indptr[d + 1])
        for p in range(s, e):
            sl = word_to_slot[ws[p]]
            if sl >= 0:
                bits[sl, dw] |= dbit
    dfs = np.empty(n_u, dtype=np.float64)
    for u in range(n_u):
        cnt = 0
        for j in range(n_words64):
            cnt += _popcnt64(bits[u, j])
        dfs[u] = float(cnt)
    coh = np.empty(n_topics, dtype=np.float64)
    scale = 2.0 / (top_n * (top_n - 1))
    for t in range(n_topics):
        c_t = 0.0
        for m in range(1, top_n):
            sm = slot_map[t, m]
            for l in range(m):
                sl = slot_map[t, l]
                cnt = 0
                for j in range(n_words64):
                    cnt += _popcnt64(bits[sm, j] & bits[sl, j])
                c_t += math.log((cnt + eps) / dfs[sl])
        coh[t] = c_t * scale
    return coh


def _mimno_coherence_bitset_impl(
    top_words: np.ndarray,
    csc_indptr: np.ndarray,
    csc_indices: np.ndarray,
    n_docs: int,
    eps: float,
) -> np.ndarray:
    """Bit-exact U_Mass Mimno 2011 coherence via L1-resident uint64 bitsets + popcnt."""
    n_topics = top_words.shape[0]
    top_n = top_words.shape[1]
    n_words64 = (n_docs + 63) >> 6
    bits = np.zeros((top_n, n_words64), dtype=np.uint64)
    dfs = np.empty(top_n, dtype=np.float64)
    coh = np.empty(n_topics, dtype=np.float64)
    scale = 2.0 / (top_n * (top_n - 1))
    one = uint64(1)

    for t in range(n_topics):
        for m in range(top_n):
            for j in range(n_words64):
                bits[m, j] = uint64(0)
            w = top_words[t, m]
            s = csc_indptr[w]
            e = csc_indptr[w + 1]
            dfs[m] = float(e - s)
            for p in range(s, e):
                row = csc_indices[p]
                bits[m, row >> 6] |= one << uint64(row & 63)
        c_t = 0.0
        for m in range(1, top_n):
            for l in range(m):
                cnt = 0
                for j in range(n_words64):
                    cnt += _popcnt64(bits[m, j] & bits[l, j])
                c_t += math.log((cnt + eps) / dfs[l])
        coh[t] = c_t * scale
    return coh


def _pycistopic_loglikelihood_impl(
    nzw_t: np.ndarray,
    ndz: np.ndarray,
    alpha: float,
    eta: float,
) -> float:
    """Bit-exact replica of `pycisTopic.utils.loglikelihood` (preserving overwrite semantics)."""
    n_docs = ndz.shape[0]
    n_topics = ndz.shape[1]
    vocab_size = nzw_t.shape[0]

    const_prior = (n_topics * math.lgamma(alpha) - math.lgamma(alpha * n_topics)) * n_docs
    const_ll = (
        vocab_size * math.lgamma(eta) - math.lgamma(eta * vocab_size)
    ) * n_topics

    topic_ll = 0.0
    eta_vocab = eta * vocab_size
    for k in range(n_topics):
        s = eta_vocab
        for w in range(vocab_size):
            v = nzw_t[w, k]
            if v > 0:
                topic_ll = math.lgamma(v + eta)
                s += v
        topic_ll -= math.lgamma(s)

    doc_ll = 0.0
    alpha_topics = alpha * n_topics
    for d in range(n_docs):
        s = alpha_topics
        for k in range(n_topics):
            v = ndz[d, k]
            if v > 0:
                doc_ll = math.lgamma(v + alpha)
                s += v
        doc_ll -= math.lgamma(s)

    return doc_ll - const_prior + topic_ll - const_ll


if _DEC is not None:
    try:
        init_assignments = _DEC(_init_assignments_impl)
        init_zmm_assignments_u8 = _DEC(_init_zmm_assignments_u8_impl)
        init_zmm_assignments_u16 = _DEC(_init_zmm_assignments_u16_impl)
        init_octa5_assignments = _DEC(_init_octa5_assignments_impl)
        init_octa6_assignments = _DEC(_init_octa6_assignments_impl)
        init_trio3_assignments = _DEC(_init_trio3_assignments_impl)
        csr_t_to_ws_indptr_ones = _DEC(_csr_t_to_ws_indptr_ones_impl)
        ctz16 = _DEC(_ctz16_impl)
        sample_topics_exact = _DEC(_sample_topics_exact_impl)
        exact_fb_after_dec = _DEC(_exact_fb_after_dec_impl)
        exact_fb_packed = _DEC(_exact_fb_packed_impl)
        exact_step_f32 = _DEC(_exact_step_f32_impl)
        exact_step_opt_f32 = _DEC(_exact_step_opt_f32_impl)
        exact_step_super = _DEC(_exact_step_super_impl)
        exact_step_pk = _DEC(_exact_step_pk_impl)
        snap_nzw_pre_eta = _DEC(_snap_nzw_pre_eta_impl)
        mt19937_twist_temper = _DEC(_mt19937_twist_temper_impl)
        mt19937_temper_only = _DEC(_mt19937_temper_only_impl)
        mt19937_shuffle_f64 = _DEC(_mt19937_shuffle_f64_impl) if _HAS_LLVM else None
        mt19937_shuffle_f64_f32 = _DEC(_mt19937_shuffle_f64_f32_impl) if _HAS_LLVM else None
        mt19937_shuffle_copy_f64 = _DEC(_mt19937_shuffle_copy_f64_impl) if _HAS_LLVM else None
        mt19937_shuffle_copy_f64_f32 = _DEC(_mt19937_shuffle_copy_f64_f32_impl) if _HAS_LLVM else None
        _leaf_s8 = _DEC_LEAF(_leaf_s8_impl) if HAS_ZMM_SIMD else None
        _leaf_s12 = _DEC_LEAF(_leaf_s12_impl) if HAS_ZMM_SIMD else None
        _leaf_s16 = _DEC_LEAF(_leaf_s16_impl) if HAS_ZMM_SIMD else None
        _leaf_p8 = _DEC_LEAF(_leaf_p8_impl) if HAS_ZMM_SIMD else None
        _leaf_p8_12 = _DEC_LEAF(_leaf_p8_12_impl) if HAS_ZMM_SIMD else None
        _leaf_p8_16 = _DEC_LEAF(_leaf_p8_16_impl) if HAS_ZMM_SIMD else None
        _leaf_p16 = _DEC_LEAF(_leaf_p16_impl) if HAS_ZMM_SIMD else None
        _leaf_q8 = _DEC_LEAF(_leaf_q8_impl) if HAS_ZMM_SIMD else None
        _leaf_q12 = _DEC_LEAF(_leaf_q12_impl) if HAS_ZMM_SIMD else None
        _leaf_q16 = _DEC_LEAF(_leaf_q16_impl) if HAS_ZMM_SIMD else None
        _leaf_octa5 = _DEC_LEAF(_leaf_octa5_impl) if HAS_ZMM_SIMD else None
        _leaf_octa6 = _DEC_LEAF(_leaf_octa6_impl) if HAS_ZMM_SIMD else None
        _leaf_trio3 = _DEC_LEAF(_leaf_trio3_impl) if HAS_ZMM_SIMD else None
        sample_single_zmm8 = _DEC(_sample_single_zmm8_impl) if HAS_ZMM_SIMD else None
        sample_single_zmm12 = _DEC(_sample_single_zmm12_impl) if HAS_ZMM_SIMD else None
        sample_single_zmm16 = _DEC(_sample_single_zmm16_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm8 = _DEC(_sample_pair_zmm8_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm_8_12 = _DEC(_sample_pair_zmm_8_12_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm_8_16 = _DEC(_sample_pair_zmm_8_16_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm16 = _DEC(_sample_pair_zmm16_impl) if HAS_ZMM_SIMD else None
        sample_quad_zmm8 = _DEC(_sample_quad_zmm8_impl) if HAS_ZMM_SIMD else None
        sample_quad_zmm16 = _DEC(_sample_quad_zmm16_impl) if HAS_ZMM_SIMD else None
        sample_octa5_zmm = _DEC(_sample_octa5_zmm_impl) if HAS_ZMM_SIMD else None
        sample_octa6_zmm = _DEC(_sample_octa6_zmm_impl) if HAS_ZMM_SIMD else None
        sample_trio3_zmm = _DEC(_sample_trio3_zmm_impl) if HAS_ZMM_SIMD else None
        sample_single_reg8 = _DEC_FM(_sample_single_reg8_impl)
        sample_single_reg12 = _DEC_FM(_sample_single_reg12_impl)
        sample_pair_reg_8_12 = _DEC_FM(_sample_pair_reg_8_12_impl)
        sample_quad_reg8 = _DEC_FM(_sample_quad_reg8_impl)
        sample_quad_reg12 = _DEC_FM(_sample_quad_reg12_impl)
        sample_single_fast = _DEC_FM(_sample_single_fast_impl)
        sample_pair_packed = _DEC_FM(_sample_pair_packed_impl)
        sample_quad_packed = _DEC_FM(_sample_quad_packed_impl)
        mimno_coherence_csc = _DEC(_mimno_coherence_csc_impl)
        mimno_coherence_bitset = _DEC(_mimno_coherence_bitset_impl) if _HAS_LLVM else None
        mimno_coherence_csr_bitset = _DEC(_mimno_coherence_csr_bitset_impl) if _HAS_LLVM else None
        pycistopic_loglikelihood = _DEC(_pycistopic_loglikelihood_impl)
    except Exception:  # read-only cache dir fallback
        _FB = _make_njit(False, fastmath=False)
        _FB_FM = _make_njit(False, fastmath=True)
        _FB_LEAF = _make_njit(False, fastmath=False, inline="never")
        init_assignments = _FB(_init_assignments_impl)
        init_zmm_assignments_u8 = _FB(_init_zmm_assignments_u8_impl)
        init_zmm_assignments_u16 = _FB(_init_zmm_assignments_u16_impl)
        init_octa5_assignments = _FB(_init_octa5_assignments_impl)
        init_octa6_assignments = _FB(_init_octa6_assignments_impl)
        init_trio3_assignments = _FB(_init_trio3_assignments_impl)
        csr_t_to_ws_indptr_ones = _FB(_csr_t_to_ws_indptr_ones_impl)
        ctz16 = _FB(_ctz16_impl)
        sample_topics_exact = _FB(_sample_topics_exact_impl)
        exact_fb_after_dec = _FB(_exact_fb_after_dec_impl)
        exact_fb_packed = _FB(_exact_fb_packed_impl)
        exact_step_f32 = _FB(_exact_step_f32_impl)
        exact_step_opt_f32 = _FB(_exact_step_opt_f32_impl)
        exact_step_super = _FB(_exact_step_super_impl)
        exact_step_pk = _FB(_exact_step_pk_impl)
        snap_nzw_pre_eta = _FB(_snap_nzw_pre_eta_impl)
        mt19937_twist_temper = _FB(_mt19937_twist_temper_impl)
        mt19937_temper_only = _FB(_mt19937_temper_only_impl)
        mt19937_shuffle_f64 = _FB(_mt19937_shuffle_f64_impl) if _HAS_LLVM else None
        mt19937_shuffle_f64_f32 = _FB(_mt19937_shuffle_f64_f32_impl) if _HAS_LLVM else None
        mt19937_shuffle_copy_f64 = _FB(_mt19937_shuffle_copy_f64_impl) if _HAS_LLVM else None
        mt19937_shuffle_copy_f64_f32 = _FB(_mt19937_shuffle_copy_f64_f32_impl) if _HAS_LLVM else None
        _leaf_s8 = _FB_LEAF(_leaf_s8_impl) if HAS_ZMM_SIMD else None
        _leaf_s12 = _FB_LEAF(_leaf_s12_impl) if HAS_ZMM_SIMD else None
        _leaf_s16 = _FB_LEAF(_leaf_s16_impl) if HAS_ZMM_SIMD else None
        _leaf_p8 = _FB_LEAF(_leaf_p8_impl) if HAS_ZMM_SIMD else None
        _leaf_p8_12 = _FB_LEAF(_leaf_p8_12_impl) if HAS_ZMM_SIMD else None
        _leaf_p8_16 = _FB_LEAF(_leaf_p8_16_impl) if HAS_ZMM_SIMD else None
        _leaf_p16 = _FB_LEAF(_leaf_p16_impl) if HAS_ZMM_SIMD else None
        _leaf_q8 = _FB_LEAF(_leaf_q8_impl) if HAS_ZMM_SIMD else None
        _leaf_q12 = _FB_LEAF(_leaf_q12_impl) if HAS_ZMM_SIMD else None
        _leaf_q16 = _FB_LEAF(_leaf_q16_impl) if HAS_ZMM_SIMD else None
        _leaf_octa5 = _FB_LEAF(_leaf_octa5_impl) if HAS_ZMM_SIMD else None
        _leaf_octa6 = _FB_LEAF(_leaf_octa6_impl) if HAS_ZMM_SIMD else None
        _leaf_trio3 = _FB_LEAF(_leaf_trio3_impl) if HAS_ZMM_SIMD else None
        sample_single_zmm8 = _FB(_sample_single_zmm8_impl) if HAS_ZMM_SIMD else None
        sample_single_zmm12 = _FB(_sample_single_zmm12_impl) if HAS_ZMM_SIMD else None
        sample_single_zmm16 = _FB(_sample_single_zmm16_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm8 = _FB(_sample_pair_zmm8_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm_8_12 = _FB(_sample_pair_zmm_8_12_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm_8_16 = _FB(_sample_pair_zmm_8_16_impl) if HAS_ZMM_SIMD else None
        sample_pair_zmm16 = _FB(_sample_pair_zmm16_impl) if HAS_ZMM_SIMD else None
        sample_quad_zmm8 = _FB(_sample_quad_zmm8_impl) if HAS_ZMM_SIMD else None
        sample_quad_zmm16 = _FB(_sample_quad_zmm16_impl) if HAS_ZMM_SIMD else None
        sample_octa5_zmm = _FB(_sample_octa5_zmm_impl) if HAS_ZMM_SIMD else None
        sample_octa6_zmm = _FB(_sample_octa6_zmm_impl) if HAS_ZMM_SIMD else None
        sample_trio3_zmm = _FB(_sample_trio3_zmm_impl) if HAS_ZMM_SIMD else None
        sample_single_reg8 = _FB_FM(_sample_single_reg8_impl)
        sample_single_reg12 = _FB_FM(_sample_single_reg12_impl)
        sample_pair_reg_8_12 = _FB_FM(_sample_pair_reg_8_12_impl)
        sample_quad_reg8 = _FB_FM(_sample_quad_reg8_impl)
        sample_quad_reg12 = _FB_FM(_sample_quad_reg12_impl)
        sample_single_fast = _FB_FM(_sample_single_fast_impl)
        sample_pair_packed = _FB_FM(_sample_pair_packed_impl)
        sample_quad_packed = _FB_FM(_sample_quad_packed_impl)
        mimno_coherence_csc = _FB(_mimno_coherence_csc_impl)
        mimno_coherence_bitset = _FB(_mimno_coherence_bitset_impl) if _HAS_LLVM else None
        mimno_coherence_csr_bitset = _FB(_mimno_coherence_csr_bitset_impl) if _HAS_LLVM else None
        pycistopic_loglikelihood = _FB(_pycistopic_loglikelihood_impl)
else:  # pragma: no cover
    init_assignments = None
    init_zmm_assignments_u8 = None
    init_zmm_assignments_u16 = None
    init_octa5_assignments = None
    init_octa6_assignments = None
    init_trio3_assignments = None
    csr_t_to_ws_indptr_ones = None
    ctz16 = None
    sample_topics_exact = None
    exact_fb_after_dec = None
    exact_fb_packed = None
    exact_step_f32 = None
    exact_step_opt_f32 = None
    exact_step_super = None
    exact_step_pk = None
    snap_nzw_pre_eta = None
    mt19937_twist_temper = None
    mt19937_temper_only = None
    mt19937_shuffle_f64 = None
    mt19937_shuffle_f64_f32 = None
    mt19937_shuffle_copy_f64 = None
    mt19937_shuffle_copy_f64_f32 = None
    _leaf_s8 = None
    _leaf_s12 = None
    _leaf_s16 = None
    _leaf_p8 = None
    _leaf_p8_12 = None
    _leaf_p8_16 = None
    _leaf_p16 = None
    _leaf_q8 = None
    _leaf_q12 = None
    _leaf_q16 = None
    _leaf_octa5 = None
    _leaf_octa6 = None
    _leaf_trio3 = None
    sample_single_zmm8 = None
    sample_single_zmm12 = None
    sample_single_zmm16 = None
    sample_pair_zmm8 = None
    sample_pair_zmm_8_12 = None
    sample_pair_zmm_8_16 = None
    sample_pair_zmm16 = None
    sample_quad_zmm8 = None
    sample_quad_zmm16 = None
    sample_octa5_zmm = None
    sample_octa6_zmm = None
    sample_trio3_zmm = None
    sample_single_reg8 = None
    sample_single_reg12 = None
    sample_pair_reg_8_12 = None
    sample_quad_reg8 = None
    sample_quad_reg12 = None
    sample_single_fast = None
    sample_pair_packed = None
    sample_quad_packed = None
    mimno_coherence_csc = None
    mimno_coherence_bitset = None
    mimno_coherence_csr_bitset = None
    pycistopic_loglikelihood = None


def warmup_kernels() -> bool:
    """Compile or load disk-cached primary nogil kernels on tiny dummy arrays."""
    if init_assignments is None:
        return False
    ws = np.array([0, 1], dtype=np.int32)
    indptr = np.array([0, 1, 2], dtype=np.int32)
    zs = np.empty(2, dtype=np.int32)
    nzw_t = np.zeros((2, 2), dtype=np.int32)
    ndz = np.zeros((2, 2), dtype=np.int32)
    nz = np.zeros(2, dtype=np.int32)
    rands = np.array([0.25, 0.75], dtype=np.float64)
    init_assignments(ws, indptr, 2, zs, nzw_t, ndz, nz)
    csr_t_to_ws_indptr_ones(indptr, ws, np.ones(2, dtype=np.int32), 2, 2)
    pycistopic_loglikelihood(nzw_t, ndz, 1.0, 0.1)
    if mimno_coherence_csr_bitset is not None:
        mimno_coherence_csr_bitset(np.array([[0, 1]], dtype=np.int32), ws, indptr, 2, 1e-12)
    elif mimno_coherence_bitset is not None:
        mimno_coherence_bitset(np.array([[0, 1]], dtype=np.int32), indptr, ws, 2, 1e-12)
    else:
        mimno_coherence_csc(np.array([[0, 1]], dtype=np.int32), indptr, ws, 1e-12)

    z8 = np.zeros(2, dtype=np.uint8)
    nd2 = np.array([[1, 0], [1, 0]], dtype=np.int32)
    nz2 = np.array([2, 0], dtype=np.int32)
    if HAS_ZMM_SIMD and sample_single_zmm8 is not None:
        mt_w = np.ones(624, dtype=np.uint32)
        mt_o = np.empty(624, dtype=np.uint32)
        mt19937_temper_only(mt_w, mt_o)
        rands32 = rands.astype(np.float32)
        mt19937_shuffle_f64_f32(rands.copy(), rands32, mt_w.copy(), mt_o.copy(), 624)
        mt19937_shuffle_copy_f64_f32(rands.copy(), np.empty(2, dtype=np.float64), rands32.copy(), mt_w.copy(), mt_o.copy(), 624)
        zm8 = np.ones(2, dtype=np.uint8)
        zm16 = np.ones(2, dtype=np.uint16)
        f8 = np.zeros(16, dtype=np.float32)
        f16 = np.zeros(32, dtype=np.float32)
        init_zmm_assignments_u8(ws, indptr, 2, 0.1, zm8, f8, np.zeros((2, 2), dtype=np.int32), np.zeros(2, dtype=np.int32))
        init_zmm_assignments_u16(ws, indptr, 2, 0.1, zm16, f16, np.zeros((2, 2), dtype=np.int32), np.zeros(2, dtype=np.int32))
        sample_single_zmm8(ws, indptr, zm8.copy(), f8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2, rands, rands32)
        sample_single_zmm12(ws, indptr, zm16.copy(), f16.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2, rands, rands32)
        sample_pair_zmm_8_12(
            ws, indptr,
            zm8.copy(), f8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            zm16.copy(), f16.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            rands, rands32,
        )
        # Warm up 5-ZMM-stream PACKED16 octa5 kernel (primary 1T path)
        ks_o5 = np.full(8, 2, dtype=np.int32)
        lo_o5 = np.array([0, 2, 16, 18, 32, 34, 48, 64], dtype=np.int32)
        sk_o5 = np.array([2, 2, 2, 0, 0], dtype=np.int32)
        vm_o5 = np.array([0x0005, 0x0005, 0x0005, 1, 1], dtype=np.uint16)
        ac_o5 = np.array([0x0005, 0x0005, 0x0005, 1, 1], dtype=np.uint16)
        bi_o5 = np.full((5, 16), 16, dtype=np.int32)
        ei_o5 = np.zeros((5, 16), dtype=np.int32)
        for s_i in range(3):
            bi_o5[s_i, 2:4] = 1
            ei_o5[s_i, :2] = 1; ei_o5[s_i, 2:4] = 3
        al_o5 = np.full(8, 1.0, dtype=np.float64)
        et_o5 = np.full(8, 0.1, dtype=np.float64)
        es_o5 = np.full(8, 0.2, dtype=np.float64)
        zs_o5 = np.empty(2 * 5, dtype=np.uint16)
        nzw_o5 = np.zeros(2 * 80, dtype=np.float32)
        ndz_o5 = np.zeros(2 * 80, dtype=np.int32)
        nz_o5 = np.zeros(80, dtype=np.int32)
        init_octa5_assignments(ws, indptr, 2, 2, 2, 2, 2, 2, 2, 2, zs_o5, nzw_o5, ndz_o5, nz_o5)
        nzw_o5 += np.float32(0.1)
        snap_nzw_pre_eta(nzw_o5, 0.1)
        sample_octa5_zmm(
            ws, indptr, zs_o5, nzw_o5, ndz_o5, nz_o5,
            ks_o5, lo_o5, sk_o5, vm_o5, ac_o5, bi_o5.ravel(), ei_o5.ravel(),
            al_o5, et_o5, es_o5, rands, rands32,
        )
    else:
        e8 = np.full(16, 1.1, dtype=np.float64)
        e12 = np.full(24, 1.1, dtype=np.float64)
        sample_single_reg8(ws, indptr, z8.copy(), e8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2, rands)
        sample_single_reg12(ws, indptr, z8.copy(), e12.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2, rands)
        sample_pair_reg_8_12(
            ws, indptr,
            z8.copy(), e8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e12.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            rands,
        )
        sample_quad_reg8(
            ws, indptr,
            z8.copy(), e8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e8.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            rands,
        )
        sample_quad_reg12(
            ws, indptr,
            z8.copy(), e12.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e12.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e12.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            z8.copy(), e12.copy(), nd2.copy(), nz2.copy(), 2, 1.0, 0.1, 0.2,
            rands,
        )
    return True
