#!/usr/bin/env python3
"""
32-Core (8 cols x 4 rows) TURBO v2 HTR-XDNA SO4-3.00 M=512 Prefill Kernel!
DROP-IN 100% BIT-IDENTICAL REPLACEMENT FOR gen_so4_prefill_m512.py (ZERO host/slab changes!):
  - 2 x 4 KiB DOUBLE-BUFFERED X FIFO in L1 (eliminates single-buffered X DMA stall completely!)
  - x_lo (m=0..63) overlaps x_hi DMA; x_hi (m=64..127) overlaps next k_tile's x_lo DMA!
  - 8-slot MemTile L2 W FIFO (12 KiB) so Shim W DMA never stalls!
  - Reuses 4 KiB W_deq across BOTH x_lo and x_hi (1x SO4 dequant for 128 tokens/core)!
  - Exact same LX layout, exact same unified 3.000 BPW weights_so4.bin, exact same Y i16 output layout!
"""
import os, sys, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_so4_prefill_m256 import TARGET
from gen_so4_prefill_m512 import emit_copy_16k, emit_deq_so4_64x64

def emit_copy_4k_pf():
    return """low.func.def target<amd.xdna.aie2p.core>(@core) @copy_4k(
    %src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>,
    %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {
  %ms = mov.modifier %src_off
  %ps0 = padds.modifier %src_base, %ms
  %md = mov.modifier %dst_off
  %pd0 = padds.modifier %dst_base, %md
  %i0 = mov.short 0
  %i1 = mov.short 1
  %it = mov.short 8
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

def emit_gemm_m64_k64(mode="acc", srs_shift=5):
    """64x64x64 s8 x s8 GEMM (8 m_blks) with explicit x_off, yr_off, yw_off!
    - x_lo: x_off=0,    yr_off=0,     yw_off=0
    - x_hi: x_off=4096, yr_off=16384, yw_off=16384 (first/acc) or yw_off=8192 (last -> contiguous 16KiB i16!)
    """
    fname = f"@gemm_m64_{mode}"
    lines = [
        f"low.func.def target<amd.xdna.aie2p.core>(@core) {fname}(",
        f"    %px_buf: reg<aie2p.ep>, %x_off_r: reg<aie2p.er>, %pw_base: reg<aie2p.ep>,",
        f"    %py_buf: reg<aie2p.ep>, %yr_off_r: reg<aie2p.er>, %yw_off_r: reg<aie2p.er>) asm {{",
        f"  %mx_off = mov.modifier %x_off_r",
        f"  %px_base = padds.modifier %px_buf, %mx_off",
        f"  %mode = mova.i32 776",
        f"  %c512 = mova.i32 512",
        f"  %c1024 = add.nc %c512, %c512",
        f"  %c2048 = add.nc %c1024, %c1024",
        f"  %m2048 = mov.modifier %c2048",
        f"  %pw_h1_b = copy %pw_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_h1 = padds.modifier %pw_h1_b, %m2048",
        f"  %myw = mov.modifier %yw_off_r",
        f"  %py_wb = copy %py_buf : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %py_w0 = padds.modifier %py_wb, %myw",
    ]
    if mode in ("acc", "last"):
        lines.extend([
            f"  %myr = mov.modifier %yr_off_r",
            f"  %py_rb = copy %py_buf : reg<aie2p.ep> -> reg<aie2p.ep>",
            f"  %py_r0 = padds.modifier %py_rb, %myr",
        ])
    if mode == "last":
        lines.extend([
            f"  set.srs-mode 0",
            f"  set.saturation 1",
            f"  set.rounding 12",
            f"  %sh = mov.shift {srs_shift}",
        ])
    lines.extend([
        f"  %i0 = mov.short 0",
        f"  %i1 = mov.short 1",
        f"  %im = mov.short 8",
    ])
    if mode == "first":
        lines.extend([
            f"  low.br ^mhdr(%i0: reg<aie2p.er>, %px_base: reg<aie2p.ep>, %py_w0: reg<aie2p.ep>)",
            f"^mhdr(%mi: reg<aie2p.er>, %px_m: reg<aie2p.ep>, %py_w: reg<aie2p.ep>):",
        ])
    else:
        lines.extend([
            f"  low.br ^mhdr(%i0: reg<aie2p.er>, %px_base: reg<aie2p.ep>, %py_r0: reg<aie2p.ep>, %py_w0: reg<aie2p.ep>)",
            f"^mhdr(%mi: reg<aie2p.er>, %px_m: reg<aie2p.ep>, %py_r: reg<aie2p.ep>, %py_w: reg<aie2p.ep>):",
        ])
    lines.extend([
        f"  %mc = lt %mi, %im",
        f"  low.cond_br %mc, ^mbody, ^mdone : reg<aie2p.er>",
        f"^mbody:",
        f"  %px_h0 = copy %px_m : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %px_h1 = copy %px_m : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_c0 = copy %pw_base : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_c1 = copy %pw_h1 : reg<aie2p.ep> -> reg<aie2p.ep>",
    ])
    pl = "%py_r"; ps = "%py_w"
    for nh in range(2):
        pw = f"%pw_c{nh}"; px = f"%px_h{nh}"; th = f"h{nh}"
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
                pl = f"%pl{ai}_4_{th}"; accs.append(f"%la{ai}_{th}")
            a0, a1, a2, a3 = accs
        for k in range(8):
            tk = f"{th}_k{k}"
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
        lines.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px}: reg<aie2p.ep>, {ps}: reg<aie2p.ep>)")
    else:
        lines.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px}: reg<aie2p.ep>, {pl}: reg<aie2p.ep>, {ps}: reg<aie2p.ep>)")
    lines.extend(["^mdone:", "  return", "}"])
    return "\n".join(lines)

def generate_prefill_m512_v2(func_name, n_passes, K, srs_shift, L=11):
    assert K % 256 == 0
    k_tiles = K // 64          # 32 for K=2048, 120 for K=7680
    lx_row_recs = 4 + 2 * k_tiles # 68 for K=2048 (272 KiB <= 512 KiB), 244 for K=7680 (streaming!)
    use_retained = (lx_row_recs <= 120)
    w_recs_per_col = n_passes * k_tiles # 1536B each
    w_col_bytes = w_recs_per_col * 1536
    y_bytes_per_pair = n_passes * 32768

    dst8_args = ", ".join([f"%d{c}: channel<tile<4096xi8>>" for c in range(8)])
    if use_retained:
        fan9_types = ", ".join(["read<tile<4096xi8>>"] * 9)
        fan_x = [
            f"func.def inline @fanout_lx8(%src: channel<tile<4096xi8>>, {dst8_args}) {{",
            f"  %c0 = index.constant 0 : index",
            f"  %c1 = index.constant 1 : index",
            f"  %cnp = index.constant {n_passes} : index",
        ]
        for i in range(lx_row_recs):
            fan_x.append(f"  %r{i}, %p{i} = channel.acquire %src : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)")
        iter_args = ", ".join([f"%h{i} = %r{i} : read<tile<4096xi8>>" for i in range(lx_row_recs)])
        ret_types = ", ".join(["read<tile<4096xi8>>"] * lx_row_recs)
        last_outs = ", ".join([f"%last{i}" for i in range(lx_row_recs)])
        fan_x.append(f"  {last_outs} = scf.for %np = [%c0 to %cnp step %c1]({iter_args}) -> ({ret_types}) {{")
        for i in range(lx_row_recs):
            outs = ", ".join([f"%k{i}"] + [f"%o{i}_{c}" for c in range(8)])
            fan_x.append(f"    {outs} = channel.fanout %h{i} : read<tile<4096xi8>> -> ({fan9_types})")
            for c in range(8):
                fan_x.append(f"    %w{i}_{c}, %wp{i}_{c} = channel.reserve %d{c} : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)")
            for c in range(8):
                fan_x.append(f"    channel.copy %o{i}_{c} -> %w{i}_{c} : read<tile<4096xi8>>, write<tile<4096xi8>>")
        yields = ", ".join([f"%k{i}" for i in range(lx_row_recs)])
        fan_x.append(f"    scf.yield {yields} : {ret_types}")
        fan_x.append("  }")
        for i in range(lx_row_recs):
            fan_x.append(f"  channel.release %last{i} : read<tile<4096xi8>>")
        fan_x.extend(["  func.return", "}"])
    else:
        fan8_types = ", ".join(["read<tile<4096xi8>>"] * 8)
        tot_recs = n_passes * lx_row_recs
        fan_x = [
            f"func.def inline @fanout_lx8(%src: channel<tile<4096xi8>>, {dst8_args}) {{",
            f"  %c0 = index.constant 0 : index", f"  %c1 = index.constant 1 : index",
            f"  %ct = index.constant {tot_recs} : index",
            f"  scf.for %i = [%c0 to %ct step %c1] {{",
            f"    %r, %v = channel.acquire %src : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)",
            f"    %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 = channel.fanout %r : read<tile<4096xi8>> -> ({fan8_types})",
        ]
        for c in range(8):
            fan_x.append(f"    %w{c}, %wp{c} = channel.reserve %d{c} : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)")
        for c in range(8):
            fan_x.append(f"    channel.copy %o{c} -> %w{c} : read<tile<4096xi8>>, write<tile<4096xi8>>")
        fan_x.extend(["  }", "  func.return", "}"])

    fan4_types = ", ".join(["read<tile<1536xi8>>"] * 4)
    fan_w = f"""func.def inline @fanout_w4(%src: channel<tile<1536xi8>>,
    %d0: channel<tile<1536xi8>>, %d1: channel<tile<1536xi8>>,
    %d2: channel<tile<1536xi8>>, %d3: channel<tile<1536xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {w_recs_per_col} : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %r, %v = channel.acquire %src : channel<tile<1536xi8>> -> (read<tile<1536xi8>>, view<1536xi8>)
    %o0, %o1, %o2, %o3 = channel.fanout %r : read<tile<1536xi8>> -> ({fan4_types})
    %w0, %p0 = channel.reserve %d0 : channel<tile<1536xi8>> -> (write<tile<1536xi8>>, view<1536xi8>)
    %w1, %p1 = channel.reserve %d1 : channel<tile<1536xi8>> -> (write<tile<1536xi8>>, view<1536xi8>)
    %w2, %p2 = channel.reserve %d2 : channel<tile<1536xi8>> -> (write<tile<1536xi8>>, view<1536xi8>)
    %w3, %p3 = channel.reserve %d3 : channel<tile<1536xi8>> -> (write<tile<1536xi8>>, view<1536xi8>)
    channel.copy %o0 -> %w0 : read<tile<1536xi8>>, write<tile<1536xi8>>
    channel.copy %o1 -> %w1 : read<tile<1536xi8>>, write<tile<1536xi8>>
    channel.copy %o2 -> %w2 : read<tile<1536xi8>>, write<tile<1536xi8>>
    channel.copy %o3 -> %w3 : read<tile<1536xi8>>, write<tile<1536xi8>>
  }}
  func.return
}}"""

    # Note: 4 LUT records (slots 0,1,0,1) -> next record (kt=0 x_lo) lands in slot 0, x_hi in slot 1!
    # Every kt consumes 2 X records -> slot parity ALWAYS resets to 0!
    def emit_kt_step(tag, w_off, mode):
        yw_hi = "%c8k_i32" if mode == "last" else "%c16k_i32"
        return f"""    %rx0_{tag}, %vx0_{tag} = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    %rw_{tag}, %vw_{tag} = channel.acquire %wc : channel<tile<1536xi8>> -> (read<tile<1536xi8>>, view<1536xi8>)
    low.invoke @deq_so4_64x64(%ls, %ws, {w_off}, %wds) : (buffer, buffer, i32, buffer)
    low.invoke @gemm_m64_{mode}(%xs, %z0_i32, %wds, %ys, %z0_i32, %z0_i32) : (buffer, i32, buffer, buffer, i32, i32)
    channel.release %rx0_{tag} : read<tile<4096xi8>>
    %rx1_{tag}, %vx1_{tag} = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    low.invoke @gemm_m64_{mode}(%xs, %c4k_i32, %wds, %ys, %c16k_i32, {yw_hi}) : (buffer, i32, buffer, buffer, i32, i32)
    channel.release %rx1_{tag} : read<tile<4096xi8>>
    channel.release %rw_{tag} : read<tile<1536xi8>>"""

    def emit_compute_pass(pfx):
        return "\n".join([
            emit_kt_step(f"{pfx}_r0", "%z0_i32", "first"),
            emit_kt_step(f"{pfx}_r1", "%w1_i32", "acc"),
            f"    scf.for %xr_{pfx} = [%c2 to %ck_m2 step %c2] {{",
            "  " + emit_kt_step(f"{pfx}_ma", "%z0_i32", "acc").replace("\n", "\n  "),
            "  " + emit_kt_step(f"{pfx}_mb", "%w1_i32", "acc").replace("\n", "\n  "),
            f"    }}",
            emit_kt_step(f"{pfx}_rL0", "%z0_i32", "acc"),
            emit_kt_step(f"{pfx}_rL1", "%w1_i32", "last"),
        ])

    lut_copy = """    %rl0, %vl0 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    low.invoke @copy_4k(%xs, %z0_i32, %ls, %z0_i32) : (buffer, i32, buffer, i32)
    channel.release %rl0 : read<tile<4096xi8>>
    %rl1, %vl1 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    low.invoke @copy_4k(%xs, %c4k_i32, %ls, %c4k_i32) : (buffer, i32, buffer, i32)
    channel.release %rl1 : read<tile<4096xi8>>
    %rl2, %vl2 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    low.invoke @copy_4k(%xs, %z0_i32, %ls, %c8k_i32) : (buffer, i32, buffer, i32)
    channel.release %rl2 : read<tile<4096xi8>>
    %rl3, %vl3 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    low.invoke @copy_4k(%xs, %c4k_i32, %ls, %c12k_i32) : (buffer, i32, buffer, i32)
    channel.release %rl3 : read<tile<4096xi8>>"""

    lut_skip = """    %rs0, %vs0 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    channel.release %rs0 : read<tile<4096xi8>>
    %rs1, %vs1 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    channel.release %rs1 : read<tile<4096xi8>>
    %rs2, %vs2 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    channel.release %rs2 : read<tile<4096xi8>>
    %rs3, %vs3 = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    channel.release %rs3 : read<tile<4096xi8>>"""

    worker_odd = f"""func.def inline @worker_odd(
    %ls: buffer, %xs: buffer, %ws: buffer, %wds: buffer, %ys: buffer,
    %xc: channel<tile<4096xi8>>, %wc: channel<tile<1536xi8>>, %yp: channel<tile<16384xi8>>) {{
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %ck_m2 = index.constant {k_tiles - 2} : index
  %cnp = index.constant {n_passes} : index
  %z0_i32 = scalar.constant 0 : i32
  %w1_i32 = scalar.constant 1536 : i32
  %c4k_i32 = scalar.constant 4096 : i32
  %c8k_i32 = scalar.constant 8192 : i32
  %c12k_i32 = scalar.constant 12288 : i32
  %c16k_i32 = scalar.constant 16384 : i32
{lut_copy}
  %yw0, %yv0 = channel.reserve %yp : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
{emit_compute_pass("p0")}
  channel.publish %yw0 : write<tile<16384xi8>>
  scf.for %np = [%c1 to %cnp step %c1] {{
{lut_skip}
    %yw, %yv = channel.reserve %yp : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
{emit_compute_pass("pm")}
    channel.publish %yw : write<tile<16384xi8>>
  }}
  func.return
}}"""

    worker_even = f"""func.def inline @worker_even(
    %ls: buffer, %xs: buffer, %ws: buffer, %wds: buffer, %ys: buffer, %ys_nbr: buffer,
    %xc: channel<tile<4096xi8>>, %wc: channel<tile<1536xi8>>,
    %yc: channel<tile<32768xi8>>, %yp: channel<tile<16384xi8>>,
    %y_buf: buffer, %y_base: index) {{
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %ck_m2 = index.constant {k_tiles - 2} : index
  %cnp = index.constant {n_passes} : index
  %c32768 = index.constant 32768 : index
  %z0_i32 = scalar.constant 0 : i32
  %w1_i32 = scalar.constant 1536 : i32
  %c4k_i32 = scalar.constant 4096 : i32
  %c8k_i32 = scalar.constant 8192 : i32
  %c12k_i32 = scalar.constant 12288 : i32
  %c16k_i32 = scalar.constant 16384 : i32
{lut_copy}
  %yw0, %yv0 = channel.reserve %yc : channel<tile<32768xi8>> -> (write<tile<32768xi8>>, view<32768xi8>)
{emit_compute_pass("p0")}
  %rn0, %vn0 = channel.acquire %yp : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
  low.invoke @copy_16k(%ys_nbr, %ys, %c16k_i32) : (buffer, buffer, i32)
  channel.release %rn0 : read<tile<16384xi8>>
  channel.publish %yw0 : write<tile<32768xi8>>
  %r0_0, %v0_0 = channel.acquire %yc : channel<tile<32768xi8>> -> (read<tile<32768xi8>>, view<32768xi8>)
  %o0_0 = index.cast %y_base : index to offset
  %e0_0 = buffer.view %y_buf[%o0_0] : buffer -> view<32768xi8>
  %cp0_0 = kernel.async.copy %v0_0 to %e0_0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<32768xi8> to view<32768xi8> -> kernel.async.token
  %g0_0 = kernel.async.group %cp0_0 : kernel.async.token -> kernel.async.group
  kernel.async.wait %g0_0 {{newer_groups = 0}} : kernel.async.group
  channel.release %r0_0 : read<tile<32768xi8>>

  scf.for %np = [%c1 to %cnp step %c1] {{
{lut_skip}
    %yw, %yv = channel.reserve %yc : channel<tile<32768xi8>> -> (write<tile<32768xi8>>, view<32768xi8>)
{emit_compute_pass("pm")}
    %rn, %vn = channel.acquire %yp : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
    low.invoke @copy_16k(%ys_nbr, %ys, %c16k_i32) : (buffer, buffer, i32)
    channel.release %rn : read<tile<16384xi8>>
    channel.publish %yw : write<tile<32768xi8>>
    %r0, %v0 = channel.acquire %yc : channel<tile<32768xi8>> -> (read<tile<32768xi8>>, view<32768xi8>)
    %np_off = index.mul %np, %c32768 : index
    %b0 = index.add %y_base, %np_off : index
    %o0 = index.cast %b0 : index to offset
    %e0 = buffer.view %y_buf[%o0] : buffer -> view<32768xi8>
    %cp0 = kernel.async.copy %v0 to %e0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<32768xi8> to view<32768xi8> -> kernel.async.token
    %g0 = kernel.async.group %cp0 : kernel.async.token -> kernel.async.group
    kernel.async.wait %g0 {{newer_groups = 0}} : kernel.async.group
    channel.release %r0 : read<tile<32768xi8>>
  }}
  func.return
}}"""

    xl2_slots = lx_row_recs if use_retained else 4
    xl2_bytes = xl2_slots * 4096
    ingress_recs = lx_row_recs if use_retained else (n_passes * lx_row_recs)
    p = [
        f"pipeline.def<kernel> public retain target(@npu) @{func_name}() run(%lx_a: buffer, %w_a: buffer, %y_a: buffer) {{",
        f"  %lxu, %wu, %yu = buffer.assume.noalias %lx_a, %w_a, %y_a : buffer, buffer, buffer",
        f"  %lx, %w, %y = buffer.assume.alignment %lxu, %wu, %yu {{minimum_alignment = 64}} : buffer, buffer, buffer",
        f"  %orig = index.constant 0 : offset",
        f"  %c1 = index.constant 1 : index",
        f"  %c2 = index.constant 2 : index",
        f"  %c8 = index.constant 8 : index",
        f"  %cxr = index.constant {xl2_slots} : index",
        f"  %c_xl2 = index.constant {xl2_bytes} : offset",
        f"  %c_3k = index.constant 3072 : offset",
        f"  %c_12k = index.constant 12288 : offset",
        f"  %c_4k = index.constant 4096 : offset",
        f"  %c_8k = index.constant 8192 : offset",
        f"  %c_16k = index.constant 16384 : offset",
        f"  %c_32k = index.constant 32768 : offset",
    ]
    for col in range(8):
        p.append(f"  %mt_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        p.append(f"  %wl2s_{col} = buffer.alloca<workgroup> pool(%mt_{col}) align(64) %c_12k : buffer")
        p.append(f"  %wl2v_{col} = buffer.view %wl2s_{col}[%orig] : buffer -> view<8x1536xi8>")
        p.append(f"  %wl2c_{col} = channel.bind<fifo> %wl2v_{col}, %c8 : view<8x1536xi8>, index -> channel<tile<1536xi8>>")
    for r_idx in range(4):
        p.append(f"  %xl2s_{r_idx} = buffer.alloca<workgroup> pool(%mt_{r_idx}) align(64) %c_xl2 : buffer")
        p.append(f"  %xl2v_{r_idx} = buffer.view %xl2s_{r_idx}[%orig] : buffer -> view<{xl2_slots}x4096xi8>")
        p.append(f"  %xl2c_{r_idx} = channel.bind<fifo> %xl2v_{r_idx}, %cxr : view<{xl2_slots}x4096xi8>, index -> channel<tile<4096xi8>>")

    for col in range(8):
        for row in range(2, 6):
            p.append(f"  %m_{col}_{row} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            p.append(f"  %ls_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_16k : buffer")
            p.append(f"  %xs_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_8k : buffer")
            p.append(f"  %xv_{col}_{row} = buffer.view %xs_{col}_{row}[%orig] : buffer -> view<2x4096xi8>")
            p.append(f"  %xc_{col}_{row} = channel.bind<fifo> %xv_{col}_{row}, %c2 : view<2x4096xi8>, index -> channel<tile<4096xi8>>")
            p.append(f"  %ws_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_3k : buffer")
            p.append(f"  %wv_{col}_{row} = buffer.view %ws_{col}_{row}[%orig] : buffer -> view<2x1536xi8>")
            p.append(f"  %wc_{col}_{row} = channel.bind<fifo> %wv_{col}_{row}, %c2 : view<2x1536xi8>, index -> channel<tile<1536xi8>>")
            p.append(f"  %wds_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_4k : buffer")
            p.append(f"  %ys_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_32k : buffer")
            if row in (2, 4):
                p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x32768xi8>")
                p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x32768xi8>, index -> channel<tile<32768xi8>>")
            else:
                p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x16384xi8>")
                p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x16384xi8>, index -> channel<tile<16384xi8>>")

    d8_types = ", ".join(["channel<tile<4096xi8>>"] * 8)
    for r_idx in range(4):
        row = r_idx + 2
        row_off = r_idx * ingress_recs * 4096
        p.append(f"  %lxoff_{r_idx} = index.constant {row_off} : index")
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @ingress_lx(%lx, %xl2c_{r_idx}, %lxoff_{r_idx}) : (buffer, channel<tile<4096xi8>>, index) }}")
        dsts = ", ".join([f"%xc_{c}_{row}" for c in range(8)])
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @fanout_lx8(%xl2c_{r_idx}, {dsts}) : (channel<tile<4096xi8>>, {d8_types}) }}")

    for col in range(8):
        w_off = col * w_col_bytes
        p.append(f"  %woff_{col} = index.constant {w_off} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ingress_w(%w, %wl2c_{col}, %woff_{col}) : (buffer, channel<tile<1536xi8>>, index) }}")
        wdsts = ", ".join([f"%wc_{col}_{r}" for r in range(2, 6)])
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fanout_w4(%wl2c_{col}, {wdsts}) : (channel<tile<1536xi8>>, channel<tile<1536xi8>>, channel<tile<1536xi8>>, channel<tile<1536xi8>>, channel<tile<1536xi8>>) }}")
        for pi, (re, ro) in enumerate([(2, 3), (4, 5)]):
            y_base = (col * 2 + pi) * y_bytes_per_pair
            p.append(f"  %yoff_{col}_{pi} = index.constant {y_base} : index")
            p.append(f"  pipeline.strand workers([{col}, {re}], [1, 1], [1, 1]) {{ func.call @worker_even(%ls_{col}_{re}, %xs_{col}_{re}, %ws_{col}_{re}, %wds_{col}_{re}, %ys_{col}_{re}, %ys_{col}_{ro}, %xc_{col}_{re}, %wc_{col}_{re}, %yc_{col}_{re}, %yc_{col}_{ro}, %y, %yoff_{col}_{pi}) : (buffer, buffer, buffer, buffer, buffer, buffer, channel<tile<4096xi8>>, channel<tile<1536xi8>>, channel<tile<32768xi8>>, channel<tile<16384xi8>>, buffer, index) }}")
            p.append(f"  pipeline.strand workers([{col}, {ro}], [1, 1], [1, 1]) {{ func.call @worker_odd(%ls_{col}_{ro}, %xs_{col}_{ro}, %ws_{col}_{ro}, %wds_{col}_{ro}, %ys_{col}_{ro}, %xc_{col}_{ro}, %wc_{col}_{ro}, %yc_{col}_{ro}) : (buffer, buffer, buffer, buffer, buffer, channel<tile<4096xi8>>, channel<tile<1536xi8>>, channel<tile<16384xi8>>) }}")
    p.append("}")

    return f"""aie2p.target<array> @npu
aie2p.target<core> @core
{emit_copy_4k_pf()}
{emit_copy_16k()}
{emit_deq_so4_64x64(L=L)}
{emit_gemm_m64_k64(mode="first", srs_shift=srs_shift)}
{emit_gemm_m64_k64(mode="acc", srs_shift=srs_shift)}
{emit_gemm_m64_k64(mode="last", srs_shift=srs_shift)}
func.def inline @ingress_lx(%buf: buffer, %ch: channel<tile<4096xi8>>, %base_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {ingress_recs} : index
  %c4096 = index.constant 4096 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %rel = index.mul %i, %c4096 : index
    %bo = index.add %base_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<4096xi8>
    %w, %p = channel.reserve %ch : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<4096xi8> to view<4096xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<4096xi8>>
  }}
  func.return
}}
func.def inline @ingress_w(%buf: buffer, %ch: channel<tile<1536xi8>>, %base_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {w_recs_per_col} : index
  %c1536 = index.constant 1536 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %rel = index.mul %i, %c1536 : index
    %bo = index.add %base_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<1536xi8>
    %w, %p = channel.reserve %ch : channel<tile<1536xi8>> -> (write<tile<1536xi8>>, view<1536xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<1536xi8> to view<1536xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<1536xi8>>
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
    N = int(sys.argv[1]); K = int(sys.argv[2]); srs_shift = int(sys.argv[3]); out_prefix = sys.argv[4]
    fname = f"so4_pf512_{N}x{K}"
    loom_p = f"{out_prefix}.loom"; xdna_p = f"{out_prefix}.xdna"
    src = generate_prefill_m512_v2(fname, N // 512, K, srs_shift, L=11)
    with open(loom_p, "w") as f: f.write(src)
    t0 = time.perf_counter()
    r = subprocess.run([".venv/bin/loom-compile", f"--target={TARGET}", loom_p, f"--output={xdna_p}"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"COMPILE FAIL {fname}:\n", r.stderr[:2500]); sys.exit(1)
    print(f"COMPILED {fname} v2 OK in {time.perf_counter()-t0:.2f}s ({os.path.getsize(xdna_p)} bytes)!", flush=True)
