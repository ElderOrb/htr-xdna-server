#!/usr/bin/env python3
"""
32-Core (8 cols x 4 rows) Unified HTR-XDNA SO4-3.00 (L=11, 16KiB LUT) M=256 Prefill Kernel v2!
  - M = 256 tokens (4 rows x 64 tokens/row) in ONE dispatch!
  - K_chunk = 128 (2 x 64x64 tiles per Y_acc load/store -> 2x fewer acc spills vs v1!)
  - Peeled np = 0 LUT copy (copies 16 KiB LUT ONCE on np = 0; np = 1..n_passes-1 skips @copy_8k!)
  - 100% BIT-IDENTICAL unified 3.000 BPW weight slab shared with gen_so4_decode_32t.py (v2)!
  - ZERO ACTIVATION DUPLICATION on ALL 5 shapes including 2048x7680 (18 or 62 retained 8KiB records <= 64!)
  - Per-core L1 SRAM = 16K(LUT) + 16K(X_2) + 16K(Y_acc/out) + 8K(W_deq) + 6K(W_2: 2x3072B) = 62 KiB / 64 KiB!
  - Fused hardware vsrs.2x.b-to-w.signed (i32 >> shift -> i16) on last K_chunk + 16 KiB pair drain!
"""
import os, sys, subprocess, time

TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

def emit_copy_8k():
    return """low.func.def target<amd.xdna.aie2p.core>(@core) @copy_8k(
    %src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>,
    %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {
  %ms = mov.modifier %src_off
  %ps0 = padds.modifier %src_base, %ms
  %md = mov.modifier %dst_off
  %pd0 = padds.modifier %dst_base, %md
  %i0 = mov.short 0
  %i1 = mov.short 1
  %it = mov.short 16
  low.br ^chdr(%i0: reg<aie2p.er>, %ps0: reg<aie2p.ep>, %pd0: reg<aie2p.ep>)
^chdr(%ci: reg<aie2p.er>, %ps: reg<aie2p.ep>, %pd: reg<aie2p.ep>):
  %cc = lt %ci, %it
  low.cond_br %cc, ^cbody, ^cdone : reg<aie2p.er>
^cbody:
  %v0, %ps1 = vlda.512.i8x64.post %ps, 64
  %pd1 = vst.512.i8x64.post %v0, %pd, 64
  %v1, %ps2 = vlda.512.i8x64.post %ps1, 64
  %pd2 = vst.512.i8x64.post %v1, %pd1, 64
  %v2, %ps3 = vlda.512.i8x64.post %ps2, 64
  %pd3 = vst.512.i8x64.post %v2, %pd2, 64
  %v3, %ps4 = vlda.512.i8x64.post %ps3, 64
  %pd4 = vst.512.i8x64.post %v3, %pd3, 64
  %v4, %ps5 = vlda.512.i8x64.post %ps4, 64
  %pd5 = vst.512.i8x64.post %v4, %pd4, 64
  %v5, %ps6 = vlda.512.i8x64.post %ps5, 64
  %pd6 = vst.512.i8x64.post %v5, %pd5, 64
  %v6, %ps7 = vlda.512.i8x64.post %ps6, 64
  %pd7 = vst.512.i8x64.post %v6, %pd6, 64
  %v7, %ps8 = vlda.512.i8x64.post %ps7, 64
  %pd8 = vst.512.i8x64.post %v7, %pd7, 64
  %cn = add.nc %ci, %i1
  low.br ^chdr(%cn: reg<aie2p.er>, %ps8: reg<aie2p.ep>, %pd8: reg<aie2p.ep>)
^cdone:
  return
}"""

def emit_deq_so4_64x128(L=11):
    """Dequantize 3072B (16 pairs of 192B = 2 x 64x64 tiles) -> 8192B int8 in ONE call!"""
    mask_byte = (1 << (L - 8)) - 1
    lines = [
        f"low.func.def target<amd.xdna.aie2p.core>(@core) @deq_so4_64x128(",
        f"    %tbl: reg<aie2p.ep>, %w_base: reg<aie2p.ep>, %w_off_r: reg<aie2p.er>, %w_out: reg<aie2p.ep>) asm {{",
        f"  %mw_off = mov.modifier %w_off_r",
        f"  %w_in = padds.modifier %w_base, %mw_off",
        f"  %t_i32 = mov.address-to-scalar %tbl",
        f"  %vtbl_base = vbcst.32 %t_i32",
        f"  %z32 = mova.i32 0",
        f"  %vzero = vbcst.32 %z32",
        f"  %m8 = mova.i32 {mask_byte}",
        f"  %vmask = vbcst.8 %m8",
        f"  %c63 = mova.i32 63",
        f"  %cm4 = mova.i32 4",
        f"  %cm18 = mova.i32 18",
        f"  %cm19 = mova.i32 19",
        f"  %cm20 = mova.i32 20",
        f"  %cm21 = mova.i32 21",
        f"  %i0 = mov.short 0",
        f"  %i1 = mov.short 1",
        f"  %it = mov.short 16",
        f"  low.br ^dhdr(%i0: reg<aie2p.er>, %w_in: reg<aie2p.ep>, %w_out: reg<aie2p.ep>)",
        f"^dhdr(%di: reg<aie2p.er>, %pw_c: reg<aie2p.ep>, %pd_c: reg<aie2p.ep>):",
        f"  %dc = lt %di, %it",
        f"  low.cond_br %dc, ^dbody, ^ddone : reg<aie2p.er>",
        f"^dbody:",
        f"  %ba, %pw1 = vlda.512.i8x64.post %pw_c, 64",
        f"  %bb, %pw2 = vlda.512.i8x64.post %pw1, 64",
        f"  %sv, %pw3 = vlda.512.i8x64.post %pw2, 64",
    ]
    pd = "%pd_c"
    for hi, breg in enumerate(["%ba", "%bb"]):
        ht = f"h{hi}"
        lines.extend([
            f"  %bp_{ht} = vshift {breg}, {breg}, %c63",
            f"  %bpm_{ht} = vband %bp_{ht}, %vmask",
            f"  %st01_{ht} = vshuffle {breg}, %bpm_{ht}, %cm20",
            f"  %st23_{ht} = vshuffle {breg}, %bpm_{ht}, %cm21",
            f"  %o01a_{ht} = vadd.16 %st01_{ht}, %st01_{ht}",
            f"  %o01b_{ht} = vadd.16 %o01a_{ht}, %o01a_{ht}",
            f"  %o01_{ht}  = vadd.16 %o01b_{ht}, %o01b_{ht}",
            f"  %o23a_{ht} = vadd.16 %st23_{ht}, %st23_{ht}",
            f"  %o23b_{ht} = vadd.16 %o23a_{ht}, %o23a_{ht}",
            f"  %o23_{ht}  = vadd.16 %o23b_{ht}, %o23b_{ht}",
        ])
        for ti, (src16, sh_mode) in enumerate([
            (f"%o01_{ht}", "%cm18"),
            (f"%o01_{ht}", "%cm19"),
            (f"%o23_{ht}", "%cm18"),
            (f"%o23_{ht}", "%cm19"),
        ]):
            tt = f"{ht}_t{ti}"
            lines.extend([
                f"  %off32_{tt} = vshuffle {src16}, %vzero, {sh_mode}",
                f"  %addr_{tt} = vadd.32 %vtbl_base, %off32_{tt}",
                f"  %a0_{tt} = slice %addr_{tt}[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>",
                f"  %a1_{tt} = slice %addr_{tt}[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>",
            ])
        for ti in range(4):
            tt = f"{ht}_t{ti}"
            lines.extend([
                f"  %g0_{tt} = vldb.4x32.lo %a0_{tt}",
                f"  %g1_{tt} = vldb.4x32.hi %a0_{tt}",
                f"  %g2_{tt} = vldb.4x32.lo %a1_{tt}",
                f"  %g3_{tt} = vldb.4x32.hi %a1_{tt}",
            ])
        for ti in range(4):
            tt = f"{ht}_t{ti}"
            sgn_idx = hi * 4 + ti
            lines.extend([
                f"  %g01_{tt} = concat(%g0_{tt}, %g1_{tt}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                f"  %g23_{tt} = concat(%g2_{tt}, %g3_{tt}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                f"  %mag_{tt} = vshuffle %g01_{tt}, %g23_{tt}, %cm4",
                f"  %neg_{tt} = vsub.8 %vzero, %mag_{tt}",
                f"  %p_{tt} = vextract.predicate64 %sv, {sgn_idx}",
                f"  %w_{tt} = vsel.8 %mag_{tt}, %neg_{tt}, %p_{tt}",
                f"  %pdn_{tt} = vst.512.i8x64.post %w_{tt}, {pd}, 64",
            ])
            pd = f"%pdn_{tt}"
    lines.extend([
        f"  %dn = add.nc %di, %i1",
        f"  low.br ^dhdr(%dn: reg<aie2p.er>, %pw3: reg<aie2p.ep>, {pd}: reg<aie2p.ep>)",
        f"^ddone:",
        f"  return",
        f"}}",
    ])
    return "\n".join(lines)

def emit_gemm_s8s8_k128(mode="acc", srs_shift=5):
    """64x64x128 s8 x s8 GEMM (2 consecutive 64x64 tiles accumulated in ONE Y_acc load/store!).
    X_rec (8192B): [tile0 (4096B: 8 m x 8 k x 64B), tile1 (4096B: 8 m x 8 k x 64B)]
    W_deq (8192B): [tile0 (4096B: nh0 2048B, nh1 2048B), tile1 (4096B: nh0 2048B, nh1 2048B)]
    """
    fname = f"@gemm_s8s8_k128_{mode}"
    lines = [
        f"low.func.def target<amd.xdna.aie2p.core>(@core) {fname}(",
        f"    %px_buf: reg<aie2p.ep>, %x_off_r: reg<aie2p.er>, %pw_base: reg<aie2p.ep>, %py_base: reg<aie2p.ep>) asm {{",
        f"  %mx_off = mov.modifier %x_off_r",
        f"  %px_t0 = padds.modifier %px_buf, %mx_off",
        f"  %mode = mova.i32 776",
        f"  %c512 = mova.i32 512",
        f"  %c1024 = add.nc %c512, %c512",
        f"  %c2048 = add.nc %c1024, %c1024",
        f"  %c4096 = add.nc %c2048, %c2048",
        f"  %m2048 = mov.modifier %c2048",
        f"  %m4096 = mov.modifier %c4096",
        f"  %px_t1_tmp = copy %px_t0 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %px_t1 = padds.modifier %px_t1_tmp, %m4096",
        # W_deq pointers: t0_h0=+0, t0_h1=+2048, t1_h0=+4096, t1_h1=+6144
        f"  %pw_00 = copy %pw_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_01_t = copy %pw_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_01 = padds.modifier %pw_01_t, %m2048",
        f"  %pw_10_t = copy %pw_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_10 = padds.modifier %pw_10_t, %m4096",
        f"  %pw_11_t = copy %pw_10 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_11 = padds.modifier %pw_11_t, %m2048",
    ]
    if mode == "last":
        lines.extend([
            f"  set.srs-mode 0",
            f"  set.saturation 1",
            f"  set.rounding 12",
            f"  %sh = mov.shift {srs_shift}",
            f"  %py_r0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>",
            f"  %py_w0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        ])
    elif mode == "acc":
        lines.extend([
            f"  %py_r0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>",
            f"  %py_w0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        ])
    else:
        lines.append(f"  %py_w0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>")

    lines.extend([
        f"  %i0 = mov.short 0",
        f"  %i1 = mov.short 1",
        f"  %im = mov.short 8",
    ])
    if mode == "first":
        lines.extend([
            f"  low.br ^mhdr(%i0: reg<aie2p.er>, %px_t0: reg<aie2p.ep>, %px_t1: reg<aie2p.ep>, %py_w0: reg<aie2p.ep>)",
            f"^mhdr(%mi: reg<aie2p.er>, %px0_m: reg<aie2p.ep>, %px1_m: reg<aie2p.ep>, %py_w: reg<aie2p.ep>):",
        ])
    else:
        lines.extend([
            f"  low.br ^mhdr(%i0: reg<aie2p.er>, %px_t0: reg<aie2p.ep>, %px_t1: reg<aie2p.ep>, %py_r0: reg<aie2p.ep>, %py_w0: reg<aie2p.ep>)",
            f"^mhdr(%mi: reg<aie2p.er>, %px0_m: reg<aie2p.ep>, %px1_m: reg<aie2p.ep>, %py_r: reg<aie2p.ep>, %py_w: reg<aie2p.ep>):",
        ])
    lines.extend([
        f"  %mc = lt %mi, %im",
        f"  low.cond_br %mc, ^mbody, ^mdone : reg<aie2p.er>",
        f"^mbody:",
        f"  %px0_h0 = copy %px0_m : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %px0_h1 = copy %px0_m : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %px1_h0 = copy %px1_m : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %px1_h1 = copy %px1_m : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_c00 = copy %pw_00 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_c01 = copy %pw_01 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_c10 = copy %pw_10 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_c11 = copy %pw_11 : reg<aie2p.ep> -> reg<aie2p.ep>",
    ])
    pl = "%py_r"
    ps = "%py_w"
    for nh in range(2):
        th = f"h{nh}"
        if mode == "first":
            lines.append(f"  %z_{th} = acc.clear.i32x64")
            a0 = a1 = a2 = a3 = f"%z_{th}"
        else:
            accs = []
            for ai in range(4):
                lines.extend([
                    f"  %l{ai}_0_{th}, %pl{ai}_1_{th} = vlda.acc.post {pl}, 64",
                    f"  %l{ai}_1_{th}, %pl{ai}_2_{th} = vlda.acc.post %pl{ai}_1_{th}, 64",
                    f"  %l{ai}_2_{th}, %pl{ai}_3_{th} = vlda.acc.post %pl{ai}_2_{th}, 64",
                    f"  %l{ai}_3_{th}, %pl{ai}_4_{th} = vlda.acc.post %pl{ai}_3_{th}, 64",
                    f"  %la{ai}_{th} = concat(%l{ai}_0_{th}, %l{ai}_1_{th}, %l{ai}_2_{th}, %l{ai}_3_{th}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>",
                ])
                pl = f"%pl{ai}_4_{th}"
                accs.append(f"%la{ai}_{th}")
            a0, a1, a2, a3 = accs

        # Accumulate BOTH K-tiles (ti=0 and ti=1 -> 16 k-steps total!) without touching Y_acc!
        for ti in range(2):
            px = f"%px{ti}_h{nh}"
            pw = f"%pw_c{ti}{nh}"
            for k in range(8):
                tk = f"{th}_t{ti}_k{k}"
                lines.append(f"  %x_{tk}, %pxn_{tk} = vlda.512.i8x64.post {px}, 64")
                px = f"%pxn_{tk}"
                lines.append(f"  %w0_{tk}, %pw0_{tk} = vldb.512.i8x64.post {pw}, 64")
                lines.append(f"  %w1_{tk}, %pw1_{tk} = vldb.512.i8x64.post %pw0_{tk}, 64")
                lines.append(f"  %w2_{tk}, %pw2_{tk} = vldb.512.i8x64.post %pw1_{tk}, 64")
                lines.append(f"  %w3_{tk}, %pw3_{tk} = vldb.512.i8x64.post %pw2_{tk}, 64")
                pw = f"%pw3_{tk}"
                lines.append(f"  %a0_{tk} = mma.s8s8.m8n8k8 {a0}, %x_{tk}, %w0_{tk}, %mode")
                lines.append(f"  %a1_{tk} = mma.s8s8.m8n8k8 {a1}, %x_{tk}, %w1_{tk}, %mode")
                lines.append(f"  %a2_{tk} = mma.s8s8.m8n8k8 {a2}, %x_{tk}, %w2_{tk}, %mode")
                lines.append(f"  %a3_{tk} = mma.s8s8.m8n8k8 {a3}, %x_{tk}, %w3_{tk}, %mode")
                a0, a1, a2, a3 = f"%a0_{tk}", f"%a1_{tk}", f"%a2_{tk}", f"%a3_{tk}"
            if nh == 1:
                if ti == 0: px0_end = px
                else: px1_end = px

        for ai, aval in enumerate([a0, a1, a2, a3]):
            st = f"s{ai}_{th}"
            if mode == "last":
                lines.extend([
                    f"  %{st}_a0 = slice {aval}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_a1 = slice {aval}[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_a2 = slice {aval}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_a3 = slice {aval}[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_w0 = vsrs.2x.b-to-w.signed %{st}_a0, %sh",
                    f"  %{st}_w1 = vsrs.2x.b-to-w.signed %{st}_a1, %sh",
                    f"  %{st}_w2 = vsrs.2x.b-to-w.signed %{st}_a2, %sh",
                    f"  %{st}_w3 = vsrs.2x.b-to-w.signed %{st}_a3, %sh",
                    f"  %{st}_x0 = concat(%{st}_w0, %{st}_w1) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                    f"  %{st}_x1 = concat(%{st}_w2, %{st}_w3) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                    f"  %{st}_p1 = vst.512.i16x32.post %{st}_x0, {ps}, 64",
                    f"  %{st}_p2 = vst.512.i16x32.post %{st}_x1, %{st}_p1, 64",
                ])
                ps = f"%{st}_p2"
            else:
                lines.extend([
                    f"  %{st}_0 = slice {aval}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_1 = slice {aval}[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_2 = slice {aval}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_3 = slice {aval}[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                    f"  %{st}_p1 = vst.acc.post %{st}_0, {ps}, 64",
                    f"  %{st}_p2 = vst.acc.post %{st}_1, %{st}_p1, 64",
                    f"  %{st}_p3 = vst.acc.post %{st}_2, %{st}_p2, 64",
                    f"  %{st}_p4 = vst.acc.post %{st}_3, %{st}_p3, 64",
                ])
                ps = f"%{st}_p4"
    lines.append(f"  %mn = add.nc %mi, %i1")
    if mode == "first":
        lines.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px0_end}: reg<aie2p.ep>, {px1_end}: reg<aie2p.ep>, {ps}: reg<aie2p.ep>)")
    else:
        lines.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px0_end}: reg<aie2p.ep>, {px1_end}: reg<aie2p.ep>, {pl}: reg<aie2p.ep>, {ps}: reg<aie2p.ep>)")
    lines.extend(["^mdone:", "  return", "}"])
    return "\n".join(lines)

def generate_prefill_m256(func_name, n_passes, K, srs_shift, L=11):
    assert K % 256 == 0
    k_chunks = K // 128       # 16 for K=2048, 60 for K=7680, 64 for K=8192, 84 for K=10752!
    assert k_chunks % 2 == 0
    lx_row_recs = 2 + k_chunks # 18 for K=2048, 62 for K=7680, 66 for K=8192, 86 for K=10752
    use_retained = (lx_row_recs <= 62) # <= 496 KiB fits in 1 MemTile (512 KiB) alongside 6 KiB W FIFO!
    w_recs_per_col = n_passes * k_chunks # 3072B each!
    w_col_bytes = w_recs_per_col * 3072
    y_bytes_per_pair = n_passes * 16384

    dst8_args = ", ".join([f"%d{c}: channel<tile<8192xi8>>" for c in range(8)])
    if use_retained:
        fan9_types = ", ".join(["read<tile<8192xi8>>"] * 9)
        fan_x = [
            f"func.def inline @fanout_lx8(%src: channel<tile<8192xi8>>, {dst8_args}) {{",
            f"  %c0 = index.constant 0 : index",
            f"  %c1 = index.constant 1 : index",
            f"  %cnp = index.constant {n_passes} : index",
        ]
        for i in range(lx_row_recs):
            fan_x.append(f"  %r{i}, %p{i} = channel.acquire %src : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)")
        iter_args = ", ".join([f"%h{i} = %r{i} : read<tile<8192xi8>>" for i in range(lx_row_recs)])
        ret_types = ", ".join(["read<tile<8192xi8>>"] * lx_row_recs)
        last_outs = ", ".join([f"%last{i}" for i in range(lx_row_recs)])
        fan_x.append(f"  {last_outs} = scf.for %np = [%c0 to %cnp step %c1]({iter_args}) -> ({ret_types}) {{")
        for i in range(lx_row_recs):
            outs = ", ".join([f"%k{i}"] + [f"%o{i}_{c}" for c in range(8)])
            fan_x.append(f"    {outs} = channel.fanout %h{i} : read<tile<8192xi8>> -> ({fan9_types})")
            for c in range(8):
                fan_x.append(f"    %w{i}_{c}, %wp{i}_{c} = channel.reserve %d{c} : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)")
            for c in range(8):
                fan_x.append(f"    channel.copy %o{i}_{c} -> %w{i}_{c} : read<tile<8192xi8>>, write<tile<8192xi8>>")
        yields = ", ".join([f"%k{i}" for i in range(lx_row_recs)])
        fan_x.append(f"    scf.yield {yields} : {ret_types}")
        fan_x.append("  }")
        for i in range(lx_row_recs):
            fan_x.append(f"  channel.release %last{i} : read<tile<8192xi8>>")
        fan_x.extend(["  func.return", "}"])
    else:
        fan8_types = ", ".join(["read<tile<8192xi8>>"] * 8)
        tot_recs = n_passes * lx_row_recs
        fan_x = [
            f"func.def inline @fanout_lx8(%src: channel<tile<8192xi8>>, {dst8_args}) {{",
            f"  %c0 = index.constant 0 : index",
            f"  %c1 = index.constant 1 : index",
            f"  %ct = index.constant {tot_recs} : index",
            f"  scf.for %i = [%c0 to %ct step %c1] {{",
            f"    %r, %v = channel.acquire %src : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)",
            f"    %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 = channel.fanout %r : read<tile<8192xi8>> -> ({fan8_types})",
        ]
        for c in range(8):
            fan_x.append(f"    %w{c}, %wp{c} = channel.reserve %d{c} : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)")
        for c in range(8):
            fan_x.append(f"    channel.copy %o{c} -> %w{c} : read<tile<8192xi8>>, write<tile<8192xi8>>")
        fan_x.extend(["  }", "  func.return", "}"])

    fan4_types = ", ".join(["read<tile<3072xi8>>"] * 4)
    fan_w = f"""func.def inline @fanout_w4(%src: channel<tile<3072xi8>>,
    %d0: channel<tile<3072xi8>>, %d1: channel<tile<3072xi8>>,
    %d2: channel<tile<3072xi8>>, %d3: channel<tile<3072xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {w_recs_per_col} : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %r, %v = channel.acquire %src : channel<tile<3072xi8>> -> (read<tile<3072xi8>>, view<3072xi8>)
    %o0, %o1, %o2, %o3 = channel.fanout %r : read<tile<3072xi8>> -> ({fan4_types})
    %w0, %p0 = channel.reserve %d0 : channel<tile<3072xi8>> -> (write<tile<3072xi8>>, view<3072xi8>)
    %w1, %p1 = channel.reserve %d1 : channel<tile<3072xi8>> -> (write<tile<3072xi8>>, view<3072xi8>)
    %w2, %p2 = channel.reserve %d2 : channel<tile<3072xi8>> -> (write<tile<3072xi8>>, view<3072xi8>)
    %w3, %p3 = channel.reserve %d3 : channel<tile<3072xi8>> -> (write<tile<3072xi8>>, view<3072xi8>)
    channel.copy %o0 -> %w0 : read<tile<3072xi8>>, write<tile<3072xi8>>
    channel.copy %o1 -> %w1 : read<tile<3072xi8>>, write<tile<3072xi8>>
    channel.copy %o2 -> %w2 : read<tile<3072xi8>>, write<tile<3072xi8>>
    channel.copy %o3 -> %w3 : read<tile<3072xi8>>, write<tile<3072xi8>>
  }}
  func.return
}}"""

    def emit_kc_step(tag, x_off, w_off, mode):
        return f"""    %rx_{tag}, %vx_{tag} = channel.acquire %xc : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    %rw_{tag}, %vw_{tag} = channel.acquire %wc : channel<tile<3072xi8>> -> (read<tile<3072xi8>>, view<3072xi8>)
    low.invoke @deq_so4_64x128(%ls, %ws, {w_off}, %wds) : (buffer, buffer, i32, buffer)
    low.invoke @gemm_s8s8_k128_{mode}(%xs, {x_off}, %wds, %ys) : (buffer, i32, buffer, buffer)
    channel.release %rw_{tag} : read<tile<3072xi8>>
    channel.release %rx_{tag} : read<tile<8192xi8>>"""

    def emit_compute_pass(pfx):
        return "\n".join([
            emit_kc_step(f"{pfx}_r0", "%z0_i32", "%z0_i32", "first"),
            emit_kc_step(f"{pfx}_r1", "%c8k_i32", "%w1_i32", "acc"),
            f"    scf.for %xr_{pfx} = [%c2 to %cx_m2 step %c2] {{",
            "  " + emit_kc_step(f"{pfx}_ma", "%z0_i32", "%z0_i32", "acc").replace("\n", "\n  "),
            "  " + emit_kc_step(f"{pfx}_mb", "%c8k_i32", "%w1_i32", "acc").replace("\n", "\n  "),
            f"    }}",
            emit_kc_step(f"{pfx}_rL0", "%z0_i32", "%z0_i32", "acc"),
            emit_kc_step(f"{pfx}_rL1", "%c8k_i32", "%w1_i32", "last"),
        ])

    lut_copy = """    %rl0_p0, %vl0_p0 = channel.acquire %xc : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    low.invoke @copy_8k(%xs, %z0_i32, %ls, %z0_i32) : (buffer, i32, buffer, i32)
    channel.release %rl0_p0 : read<tile<8192xi8>>
    %rl1_p0, %vl1_p0 = channel.acquire %xc : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    low.invoke @copy_8k(%xs, %c8k_i32, %ls, %c8k_i32) : (buffer, i32, buffer, i32)
    channel.release %rl1_p0 : read<tile<8192xi8>>"""

    lut_skip = """    %rl0_s, %vl0_s = channel.acquire %xc : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    channel.release %rl0_s : read<tile<8192xi8>>
    %rl1_s, %vl1_s = channel.acquire %xc : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    channel.release %rl1_s : read<tile<8192xi8>>"""

    worker_odd = f"""func.def inline @worker_odd(
    %ls: buffer, %xs: buffer, %ws: buffer, %wds: buffer, %ys: buffer,
    %xc: channel<tile<8192xi8>>, %wc: channel<tile<3072xi8>>, %yp: channel<tile<8192xi8>>) {{
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %cx_m2 = index.constant {k_chunks - 2} : index
  %cnp = index.constant {n_passes} : index
  %z0_i32 = scalar.constant 0 : i32
  %w1_i32 = scalar.constant 3072 : i32
  %c8k_i32 = scalar.constant 8192 : i32
  // np = 0: copy LUT once!
{lut_copy}
  %yw0, %yv0 = channel.reserve %yp : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
{emit_compute_pass("p0")}
  channel.publish %yw0 : write<tile<8192xi8>>
  // np = 1..n_passes-1: skip LUT copy!
  scf.for %np = [%c1 to %cnp step %c1] {{
{lut_skip}
    %yw, %yv = channel.reserve %yp : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
{emit_compute_pass("pm")}
    channel.publish %yw : write<tile<8192xi8>>
  }}
  func.return
}}"""

    worker_even = f"""func.def inline @worker_even(
    %ls: buffer, %xs: buffer, %ws: buffer, %wds: buffer, %ys: buffer, %ys_nbr: buffer,
    %xc: channel<tile<8192xi8>>, %wc: channel<tile<3072xi8>>,
    %yc: channel<tile<16384xi8>>, %yp: channel<tile<8192xi8>>,
    %y_buf: buffer, %y_base: index) {{
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %cx_m2 = index.constant {k_chunks - 2} : index
  %cnp = index.constant {n_passes} : index
  %c16384 = index.constant 16384 : index
  %z0_i32 = scalar.constant 0 : i32
  %w1_i32 = scalar.constant 3072 : i32
  %c8k_i32 = scalar.constant 8192 : i32
  // np = 0: copy LUT once!
{lut_copy}
  %yw0, %yv0 = channel.reserve %yc : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
{emit_compute_pass("p0")}
  %rn0, %vn0 = channel.acquire %yp : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
  low.invoke @copy_8k(%ys_nbr, %z0_i32, %ys, %c8k_i32) : (buffer, i32, buffer, i32)
  channel.release %rn0 : read<tile<8192xi8>>
  channel.publish %yw0 : write<tile<16384xi8>>
  %r0_0, %v0_0 = channel.acquire %yc : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
  %o0_0 = index.cast %y_base : index to offset
  %e0_0 = buffer.view %y_buf[%o0_0] : buffer -> view<16384xi8>
  %cp0_0 = kernel.async.copy %v0_0 to %e0_0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<16384xi8> to view<16384xi8> -> kernel.async.token
  %g0_0 = kernel.async.group %cp0_0 : kernel.async.token -> kernel.async.group
  kernel.async.wait %g0_0 {{newer_groups = 0}} : kernel.async.group
  channel.release %r0_0 : read<tile<16384xi8>>

  // np = 1..n_passes-1: skip LUT copy!
  scf.for %np = [%c1 to %cnp step %c1] {{
{lut_skip}
    %yw, %yv = channel.reserve %yc : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
{emit_compute_pass("pm")}
    %rn, %vn = channel.acquire %yp : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    low.invoke @copy_8k(%ys_nbr, %z0_i32, %ys, %c8k_i32) : (buffer, i32, buffer, i32)
    channel.release %rn : read<tile<8192xi8>>
    channel.publish %yw : write<tile<16384xi8>>

    %r0, %v0 = channel.acquire %yc : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
    %np_off = index.mul %np, %c16384 : index
    %b0 = index.add %y_base, %np_off : index
    %o0 = index.cast %b0 : index to offset
    %e0 = buffer.view %y_buf[%o0] : buffer -> view<16384xi8>
    %cp0 = kernel.async.copy %v0 to %e0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<16384xi8> to view<16384xi8> -> kernel.async.token
    %g0 = kernel.async.group %cp0 : kernel.async.token -> kernel.async.group
    kernel.async.wait %g0 {{newer_groups = 0}} : kernel.async.group
    channel.release %r0 : read<tile<16384xi8>>
  }}
  func.return
}}"""

    xl2_slots = lx_row_recs if use_retained else 2
    xl2_bytes = xl2_slots * 8192
    p = [
        f"pipeline.def<kernel> public retain target(@npu) @{func_name}() run(%lx_a: buffer, %w_a: buffer, %y_a: buffer) {{",
        f"  %lxu, %wu, %yu = buffer.assume.noalias %lx_a, %w_a, %y_a : buffer, buffer, buffer",
        f"  %lx, %w, %y = buffer.assume.alignment %lxu, %wu, %yu {{minimum_alignment = 64}} : buffer, buffer, buffer",
        f"  %orig = index.constant 0 : offset",
        f"  %c1 = index.constant 1 : index",
        f"  %c2 = index.constant 2 : index",
        f"  %cxr = index.constant {xl2_slots} : index",
        f"  %c_xl2 = index.constant {xl2_bytes} : offset",
        f"  %c_6k = index.constant 6144 : offset",
        f"  %c_8k = index.constant 8192 : offset",
        f"  %c_16k = index.constant 16384 : offset",
    ]
    for col in range(8):
        p.append(f"  %mt_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        p.append(f"  %wl2s_{col} = buffer.alloca<workgroup> pool(%mt_{col}) align(64) %c_6k : buffer")
        p.append(f"  %wl2v_{col} = buffer.view %wl2s_{col}[%orig] : buffer -> view<2x3072xi8>")
        p.append(f"  %wl2c_{col} = channel.bind<fifo> %wl2v_{col}, %c2 : view<2x3072xi8>, index -> channel<tile<3072xi8>>")
    for r_idx in range(4):
        p.append(f"  %xl2s_{r_idx} = buffer.alloca<workgroup> pool(%mt_{r_idx}) align(64) %c_xl2 : buffer")
        p.append(f"  %xl2v_{r_idx} = buffer.view %xl2s_{r_idx}[%orig] : buffer -> view<{xl2_slots}x8192xi8>")
        p.append(f"  %xl2c_{r_idx} = channel.bind<fifo> %xl2v_{r_idx}, %cxr : view<{xl2_slots}x8192xi8>, index -> channel<tile<8192xi8>>")

    for col in range(8):
        for row in range(2, 6):
            p.append(f"  %m_{col}_{row} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            p.append(f"  %ls_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_16k : buffer")
            p.append(f"  %xs_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_16k : buffer")
            p.append(f"  %xv_{col}_{row} = buffer.view %xs_{col}_{row}[%orig] : buffer -> view<2x8192xi8>")
            p.append(f"  %xc_{col}_{row} = channel.bind<fifo> %xv_{col}_{row}, %c2 : view<2x8192xi8>, index -> channel<tile<8192xi8>>")
            p.append(f"  %ws_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_6k : buffer")
            p.append(f"  %wv_{col}_{row} = buffer.view %ws_{col}_{row}[%orig] : buffer -> view<2x3072xi8>")
            p.append(f"  %wc_{col}_{row} = channel.bind<fifo> %wv_{col}_{row}, %c2 : view<2x3072xi8>, index -> channel<tile<3072xi8>>")
            p.append(f"  %wds_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_8k : buffer")
            p.append(f"  %ys_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_16k : buffer")
            if row in (2, 4):
                p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x16384xi8>")
                p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x16384xi8>, index -> channel<tile<16384xi8>>")
            else:
                p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x8192xi8>")
                p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x8192xi8>, index -> channel<tile<8192xi8>>")

    d8_types = ", ".join(["channel<tile<8192xi8>>"] * 8)
    for r_idx in range(4):
        row = r_idx + 2
        row_off = r_idx * (lx_row_recs if use_retained else (n_passes * lx_row_recs)) * 8192
        p.append(f"  %lxoff_{r_idx} = index.constant {row_off} : index")
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @ingress_lx(%lx, %xl2c_{r_idx}, %lxoff_{r_idx}) : (buffer, channel<tile<8192xi8>>, index) }}")
        dsts = ", ".join([f"%xc_{c}_{row}" for c in range(8)])
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @fanout_lx8(%xl2c_{r_idx}, {dsts}) : (channel<tile<8192xi8>>, {d8_types}) }}")

    for col in range(8):
        w_off = col * w_col_bytes
        p.append(f"  %woff_{col} = index.constant {w_off} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ingress_w(%w, %wl2c_{col}, %woff_{col}) : (buffer, channel<tile<3072xi8>>, index) }}")
        wdsts = ", ".join([f"%wc_{col}_{r}" for r in range(2, 6)])
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fanout_w4(%wl2c_{col}, {wdsts}) : (channel<tile<3072xi8>>, channel<tile<3072xi8>>, channel<tile<3072xi8>>, channel<tile<3072xi8>>, channel<tile<3072xi8>>) }}")
        for pi, (re, ro) in enumerate([(2, 3), (4, 5)]):
            y_base = (col * 2 + pi) * y_bytes_per_pair
            p.append(f"  %yoff_{col}_{pi} = index.constant {y_base} : index")
            p.append(f"  pipeline.strand workers([{col}, {re}], [1, 1], [1, 1]) {{ func.call @worker_even(%ls_{col}_{re}, %xs_{col}_{re}, %ws_{col}_{re}, %wds_{col}_{re}, %ys_{col}_{re}, %ys_{col}_{ro}, %xc_{col}_{re}, %wc_{col}_{re}, %yc_{col}_{re}, %yc_{col}_{ro}, %y, %yoff_{col}_{pi}) : (buffer, buffer, buffer, buffer, buffer, buffer, channel<tile<8192xi8>>, channel<tile<3072xi8>>, channel<tile<16384xi8>>, channel<tile<8192xi8>>, buffer, index) }}")
            p.append(f"  pipeline.strand workers([{col}, {ro}], [1, 1], [1, 1]) {{ func.call @worker_odd(%ls_{col}_{ro}, %xs_{col}_{ro}, %ws_{col}_{ro}, %wds_{col}_{ro}, %ys_{col}_{ro}, %xc_{col}_{ro}, %wc_{col}_{ro}, %yc_{col}_{ro}) : (buffer, buffer, buffer, buffer, buffer, channel<tile<8192xi8>>, channel<tile<3072xi8>>, channel<tile<8192xi8>>) }}")
    p.append("}")

    ingress_recs = lx_row_recs if use_retained else (n_passes * lx_row_recs)
    ingress_lx_fn = f"""func.def inline @ingress_lx(%buf: buffer, %ch: channel<tile<8192xi8>>, %base_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {ingress_recs} : index
  %c8192 = index.constant 8192 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %rel = index.mul %i, %c8192 : index
    %bo = index.add %base_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<8192xi8>
    %w, %p = channel.reserve %ch : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<8192xi8> to view<8192xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<8192xi8>>
  }}
  func.return
}}"""

    return f"""aie2p.target<array> @npu
aie2p.target<core> @core

{emit_copy_8k()}

{emit_deq_so4_64x128(L=L)}

{emit_gemm_s8s8_k128(mode="first", srs_shift=srs_shift)}

{emit_gemm_s8s8_k128(mode="acc", srs_shift=srs_shift)}

{emit_gemm_s8s8_k128(mode="last", srs_shift=srs_shift)}

{ingress_lx_fn}

func.def inline @ingress_w(%buf: buffer, %ch: channel<tile<3072xi8>>, %base_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {w_recs_per_col} : index
  %c3072 = index.constant 3072 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %rel = index.mul %i, %c3072 : index
    %bo = index.add %base_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<3072xi8>
    %w, %p = channel.reserve %ch : channel<tile<3072xi8>> -> (write<tile<3072xi8>>, view<3072xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<3072xi8> to view<3072xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<3072xi8>>
  }}
  func.return
}}

{chr(10).join(fan_x)}

{fan_w}

{worker_odd}

{worker_even}

{chr(10).join(p)}
"""

if __name__ == "__main__":
    N = int(sys.argv[1])
    K = int(sys.argv[2])
    srs_shift = int(sys.argv[3])
    out_prefix = sys.argv[4]
    assert N % 512 == 0 and K % 256 == 0
    fname = f"so4_pf256_{N}x{K}"
    loom_p = f"{out_prefix}.loom"
    xdna_p = f"{out_prefix}.xdna"
    src = generate_prefill_m256(fname, N // 512, K, srs_shift, L=11)
    with open(loom_p, "w") as f: f.write(src)
    t0 = time.perf_counter()
    r = subprocess.run([".venv/bin/loom-compile", f"--target={TARGET}", loom_p, f"--output={xdna_p}"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"COMPILE FAIL {fname}:\n", r.stderr[:2500])
        sys.exit(1)
    print(f"COMPILED {fname} OK in {time.perf_counter()-t0:.2f}s ({os.path.getsize(xdna_p)} bytes)!", flush=True)
