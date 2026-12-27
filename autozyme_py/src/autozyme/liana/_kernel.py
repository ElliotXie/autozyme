import numba as nb
import numpy as np

_MUL_HI = np.uint64(0x2360ED051FC65DA4)
_MUL_LO = np.uint64(0x4385DF649FCCF645)
_MASK32 = np.uint64(0xFFFFFFFF)


@nb.njit(cache=True, nogil=True)
def gen_perms_pcg64_u32(state, codes, L_T):
    """Exact NumPy PCG64 uint32 bitmask Fisher-Yates filling L_T[cells, B] directly.

    state: uint64[6] = [s_hi, s_lo, inc_hi, inc_lo, has_u32, u32_buf], updated in place.
    """
    s_hi = state[0]
    s_lo = state[1]
    inc_hi = state[2]
    inc_lo = state[3]
    has_u32 = state[4]
    u32_buf = np.uint32(state[5])

    n = len(codes)
    B = L_T.shape[1]
    order = np.empty(n, np.int32)
    for p in range(B):
        for i in range(n):
            order[i] = i
        if n > 1:
            mask = np.uint32(n - 1)
            mask |= mask >> np.uint32(1)
            mask |= mask >> np.uint32(2)
            mask |= mask >> np.uint32(4)
            mask |= mask >> np.uint32(8)
            mask |= mask >> np.uint32(16)
            for i in range(n - 1, 0, -1):
                ui = np.uint32(i)
                if (ui & (ui + np.uint32(1))) == np.uint32(0):
                    mask = ui
                while True:
                    if has_u32 != np.uint64(0):
                        v = u32_buf
                        has_u32 = np.uint64(0)
                    else:
                        a0 = s_lo & _MASK32
                        a1 = s_lo >> np.uint64(32)
                        b0 = _MUL_LO & _MASK32
                        b1 = _MUL_LO >> np.uint64(32)
                        p00 = a0 * b0
                        p01 = a0 * b1
                        p10 = a1 * b0
                        p11 = a1 * b1
                        mid = (p00 >> np.uint64(32)) + (p01 & _MASK32) + (p10 & _MASK32)
                        new_lo = (p00 & _MASK32) | (mid << np.uint64(32))
                        carry = (
                            (mid >> np.uint64(32))
                            + (p01 >> np.uint64(32))
                            + (p10 >> np.uint64(32))
                            + p11
                        )
                        new_hi = carry + s_lo * _MUL_HI + s_hi * _MUL_LO
                        res_lo = new_lo + inc_lo
                        c_add = np.uint64(1) if res_lo < new_lo else np.uint64(0)
                        s_hi = new_hi + inc_hi + c_add
                        s_lo = res_lo
                        xs = s_hi ^ s_lo
                        rot = s_hi >> np.uint64(58)
                        out = (xs >> rot) | (xs << ((np.uint64(0) - rot) & np.uint64(63)))
                        v = np.uint32(out & _MASK32)
                        u32_buf = np.uint32(out >> np.uint64(32))
                        has_u32 = np.uint64(1)
                    j = v & mask
                    if j <= ui:
                        break
                ji = np.int32(j)
                tmp = order[i]
                order[i] = order[ji]
                order[ji] = tmp
        for i in range(n):
            L_T[order[i], p] = codes[i]

    state[0] = s_hi
    state[1] = s_lo
    state[4] = has_u32
    state[5] = np.uint64(u32_buf)


@nb.njit(cache=True, nogil=True)
def csc_batch_count(csc_data, csc_indices, csc_indptr, L_T, counts_f64,
                    n_groups, width, left, right, observed, tolerance, hits):
    """CSC column-batched permutation accumulation (L1 acc) + contiguous SIMD pair scoring."""
    B = L_T.shape[1]
    means = np.empty((width * n_groups, B), np.float64)
    acc = np.empty((n_groups, B), np.float64)
    for g in range(width):
        for c in range(n_groups):
            for p in range(B):
                acc[c, p] = 0.0
        for k in range(csc_indptr[g], csc_indptr[g + 1]):
            val = np.float64(csc_data[k])
            row = csc_indices[k]
            for p in range(B):
                acc[L_T[row, p], p] += val
        base = g * n_groups
        for c in range(n_groups):
            cnt = counts_f64[c]
            idx = base + c
            for p in range(B):
                means[idx, p] = acc[c, p] / cnt

    for j in range(len(left)):
        obs = observed[j]
        if obs <= 0.0:
            hits[j] += B
            continue
        li = left[j]
        ri = right[j]
        tol = tolerance[j]
        c_hit = 0
        for p in range(B):
            x = means[li, p]
            y = means[ri, p]
            if x > 0.0 and y > 0.0:
                null = (x + y) * 0.5
                if null >= obs or abs(null - obs) <= tol:
                    c_hit += 1
        hits[j] += c_hit


@nb.njit(cache=True, nogil=True)
def count(rows, data, indices, ptr, codes, counts, width, left, right,
          observed, tolerance, sequential, hits):
    """Fallback CSR permutation counter for non-sequential (float64/noncanonical) matrices."""
    means = np.empty(len(counts) * width, np.float64)
    labels = np.empty_like(codes)
    for order in rows:
        means.fill(0.)
        if sequential:
            for j in range(len(order)):
                labels[order[j]] = codes[j]
        for j in range(len(order)):
            row = j if sequential else order[j]
            offset = width * (labels[j] if sequential else codes[j])
            for k in range(ptr[row], ptr[row + 1]):
                means[offset + indices[k]] += data[k]
        for g in range(len(counts)):
            for k in range(g * width, (g + 1) * width):
                means[k] /= counts[g]
        for j in range(len(left)):
            x = means[left[j]]
            y = means[right[j]]
            null = (x + y) * 0.5 if x and y else 0.0
            hits[j] += null >= observed[j] or abs(null - observed[j]) <= tolerance[j]
