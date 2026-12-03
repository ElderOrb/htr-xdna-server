#!/usr/bin/env python3
"""
Production 32-Core (8 cols x 4 rows) Zero-Spill, Zero-Bank-Conflict K128_VSW Prefill Kernel Generator (Phase 5D)!
  - M = 512 (4 rows x 128), N_pass = 1024 (8 cols x 128), K_tile = 128 (2x fewer ups/srs conversions!)
  - Vertical-Shared Double-Buffered W: even rows (2,4) hold W_h0 (2x8K DB), odd rows (3,5) hold W_h1 (2x8K DB)
  - 100% DISJOINT 16 KiB AIE2P L1 SRAM Banks (56.06 KiB / 64 KiB):
      * ys: 32 KiB (Banks 0-1) | ws: 16 KiB (Bank 2) | xs: 8 KiB (Bank 3, 2x4K DB) | ts: 64 B (Bank 3)
  - Single px pointer, 2 modifiers (-2048, -8192), 0 B stack spills, mp-outer (100% Y-layout compatible!)
  - Measured on live Strix Halo silicon (Default pmode):
      * 15360x2048: 1.321 ms (24.38 TOP/s, no_y=1.065 ms / 30.26 TOP/s)
      * 2048x7680:  0.635-0.649 ms (24.8-25.4 TOP/s)
      * 6144x2048:  0.640-0.654 ms (19.7-20.1 TOP/s)
      * 3072x2048:  0.412-0.421 ms (15.3-15.6 TOP/s)
"""
import os, subprocess, sys, time

TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

COPY_32K = """low.func.def target<amd.xdna.aie2p.core>(@core) @copy_32k(
    %src_base: reg<aie2p.ep>, %dst_base: reg<aie2p.ep>) asm {
  %i0 = mov.short 0
  %i1 = mov.short 1
  %it = mov.short 32
  low.br ^chdr(%i0: reg<aie2p.er>, %src_base: reg<aie2p.ep>, %dst_base: reg<aie2p.ep>)
^chdr(%ci: reg<aie2p.er>, %ps: reg<aie2p.ep>, %pd: reg<aie2p.ep>):
  %cc = lt %ci, %it
  low.cond_br %cc, ^cbody, ^cdone : reg<aie2p.er>
^cbody:
  %v0, %ps1 = vlda.512.i8x64.post %ps, 64
  %v1, %ps2 = vlda.512.i8x64.post %ps1, 64
  %v2, %ps3 = vlda.512.i8x64.post %ps2, 64
  %v3, %ps4 = vlda.512.i8x64.post %ps3, 64
  %v4, %ps5 = vlda.512.i8x64.post %ps4, 64
  %v5, %ps6 = vlda.512.i8x64.post %ps5, 64
  %v6, %ps7 = vlda.512.i8x64.post %ps6, 64
  %v7, %ps8 = vlda.512.i8x64.post %ps7, 64
  %pd1 = vst.512.i8x64.post %v0, %pd, 64
  %v8, %ps9 = vlda.512.i8x64.post %ps8, 64
  %pd2 = vst.512.i8x64.post %v1, %pd1, 64
  %v9, %ps10 = vlda.512.i8x64.post %ps9, 64
  %pd3 = vst.512.i8x64.post %v2, %pd2, 64
  %v10, %ps11 = vlda.512.i8x64.post %ps10, 64
  %pd4 = vst.512.i8x64.post %v3, %pd3, 64
  %v11, %ps12 = vlda.512.i8x64.post %ps11, 64
  %pd5 = vst.512.i8x64.post %v4, %pd4, 64
  %v12, %ps13 = vlda.512.i8x64.post %ps12, 64
  %pd6 = vst.512.i8x64.post %v5, %pd5, 64
  %v13, %ps14 = vlda.512.i8x64.post %ps13, 64
  %pd7 = vst.512.i8x64.post %v6, %pd6, 64
  %v14, %ps15 = vlda.512.i8x64.post %ps14, 64
  %pd8 = vst.512.i8x64.post %v7, %pd7, 64
  %v15, %ps16 = vlda.512.i8x64.post %ps15, 64
  %pd9 = vst.512.i8x64.post %v8, %pd8, 64
  %pd10 = vst.512.i8x64.post %v9, %pd9, 64
  %pd11 = vst.512.i8x64.post %v10, %pd10, 64
  %pd12 = vst.512.i8x64.post %v11, %pd11, 64
  %pd13 = vst.512.i8x64.post %v12, %pd12, 64
  %pd14 = vst.512.i8x64.post %v13, %pd13, 64
  %pd15 = vst.512.i8x64.post %v14, %pd14, 64
  %pd16 = vst.512.i8x64.post %v15, %pd15, 64
  %cn = add.nc %ci, %i1
  low.br ^chdr(%cn: reg<aie2p.er>, %ps16: reg<aie2p.ep>, %pd16: reg<aie2p.ep>)
^cdone:
  return
}
"""

def emit_gemm_32x64_k128(mode="acc", sh_in=5, sh_out=5, unroll_m=2):
    fname = f"@g32x64_k128_{mode}_{sh_in}_{sh_out}"
    L = [
        f"low.func.def target<amd.xdna.aie2p.core>(@core) {fname}(",
        f"    %px_buf: reg<aie2p.ep>, %x_off_r: reg<aie2p.er>,",
        f"    %pw_buf: reg<aie2p.ep>, %w_off_r: reg<aie2p.er>,",
        f"    %py_buf: reg<aie2p.ep>, %y_off_r: reg<aie2p.er>) asm {{",
        f"  %mx_off = mov.modifier %x_off_r",
        f"  %px_0 = padds.modifier %px_buf, %mx_off",
        f"  %mw_off = mov.modifier %w_off_r",
        f"  %pw_0 = padds.modifier %pw_buf, %mw_off",
        f"  %my_off = mov.modifier %y_off_r",
        f"  %py_0 = padds.modifier %py_buf, %my_off",
        f"  %mode = mova.i32 776",
        f"  set.ups-mode 0", f"  set.srs-mode 0", f"  set.saturation 1", f"  set.rounding 12",
        f"  %sh_in = mov.shift {sh_in}", f"  %sh_out = mov.shift {sh_out}",
        f"  %cm1024 = mova.i32 -1024",
        f"  %cm2048 = add.nc %cm1024, %cm1024",
        f"  %mm2048 = mov.modifier %cm2048",
        f"  %cm4096 = add.nc %cm2048, %cm2048",
        f"  %cm8192 = add.nc %cm4096, %cm4096",
        f"  %mm8192 = mov.modifier %cm8192",
    ]
    if mode != "first":
        L.append("  %pyw_0 = copy %py_0 : reg<aie2p.ep> -> reg<aie2p.ep>")

    def emit_one_nb(tag, px, pw, pyr, pyw, rew_x, rew_w):
        if mode == "first":
            L.append(f"  %z_{tag} = acc.clear.i32x64")
            a00 = a01 = a10 = a11 = f"%z_{tag}"
        else:
            accs = []
            for ai in range(4):
                L.append(f"  %lc0_{tag}_{ai}, %p1_{tag}_{ai} = vlda.ups.2x.x-to-c.signed.post %sh_in, {pyr}, 64")
                L.append(f"  %lc1_{tag}_{ai}, %p2_{tag}_{ai} = vlda.ups.2x.x-to-c.signed.post %sh_in, %p1_{tag}_{ai}, 64")
                L.append(f"  %la_{tag}_{ai} = concat(%lc0_{tag}_{ai}, %lc1_{tag}_{ai}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
                pyr = f"%p2_{tag}_{ai}"; accs.append(f"%la_{tag}_{ai}")
            a00, a01, a10, a11 = accs
        for k in range(16):
            tk = f"{tag}_k{k}"
            L.append(f"  %x0_{tk}, %pxa_{tk} = vlda.512.i8x64.post {px}, 64")
            L.append(f"  %x1_{tk}, %pxb_{tk} = vlda.512.i8x64.post %pxa_{tk}, 64")
            L.append(f"  %w0_{tk}, %pwa_{tk} = vldb.512.i8x64.post {pw}, 64")
            L.append(f"  %w1_{tk}, %pwb_{tk} = vldb.512.i8x64.post %pwa_{tk}, 64")
            px, pw = f"%pxb_{tk}", f"%pwb_{tk}"
            L.append(f"  %a00_{tk} = mma.s8s8.m8n8k8 {a00}, %x0_{tk}, %w0_{tk}, %mode")
            L.append(f"  %a01_{tk} = mma.s8s8.m8n8k8 {a01}, %x0_{tk}, %w1_{tk}, %mode")
            L.append(f"  %a10_{tk} = mma.s8s8.m8n8k8 {a10}, %x1_{tk}, %w0_{tk}, %mode")
            L.append(f"  %a11_{tk} = mma.s8s8.m8n8k8 {a11}, %x1_{tk}, %w1_{tk}, %mode")
            a00, a01, a10, a11 = f"%a00_{tk}", f"%a01_{tk}", f"%a10_{tk}", f"%a11_{tk}"
        if rew_x:
            L.append(f"  %pxr_{tag} = padds.modifier {px}, {rew_x}")
            px = f"%pxr_{tag}"
        if rew_w:
            L.append(f"  %pwr_{tag} = padds.modifier {pw}, {rew_w}")
            pw = f"%pwr_{tag}"
        for ai, av in enumerate([a00, a01, a10, a11]):
            st = f"{tag}_s{ai}"
            L.append(f"  %s0_{st} = slice {av}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            L.append(f"  %s1_{st} = slice {av}[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            L.append(f"  %s2_{st} = slice {av}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            L.append(f"  %s3_{st} = slice {av}[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            L.append(f"  %sc0_{st} = concat(%s0_{st}, %s1_{st}) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
            L.append(f"  %sc1_{st} = concat(%s2_{st}, %s3_{st}) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
            L.append(f"  %sp1_{st} = vst.srs.2x.c-to-x.signed.post %sc0_{st}, %sh_out, {pyw}, 64")
            L.append(f"  %sp2_{st} = vst.srs.2x.c-to-x.signed.post %sc1_{st}, %sh_out, %sp1_{st}, 64")
            pyw = f"%sp2_{st}"
        return px, pw, pyr, pyw

    if unroll_m == 2:
        px, pw = "%px_0", "%pw_0"
        pyr = "%py_0" if mode != "first" else None
        pyw = "%pyw_0" if mode != "first" else "%py_0"
        for mp in range(2):
            for nb in range(4):
                rew_x = "%mm2048" if (nb < 3) else None
                rew_w = "%mm8192" if (nb == 3 and mp == 0) else None
                px, pw, pyr, pyw = emit_one_nb(f"m{mp}_n{nb}", px, pw, pyr, pyw, rew_x, rew_w)
        L.extend(["  return", "}"])
    else:
        L.extend(["  %i0 = mov.short 0", "  %i1 = mov.short 1", "  %im = mov.short 2"])
        if mode == "first":
            L.append("  low.br ^mhdr(%i0: reg<aie2p.er>, %px_0: reg<aie2p.ep>, %pw_0: reg<aie2p.ep>, %py_0: reg<aie2p.ep>)")
            L.append("^mhdr(%mi: reg<aie2p.er>, %px: reg<aie2p.ep>, %pw: reg<aie2p.ep>, %pyw: reg<aie2p.ep>):")
        else:
            L.append("  low.br ^mhdr(%i0: reg<aie2p.er>, %px_0: reg<aie2p.ep>, %pw_0: reg<aie2p.ep>, %py_0: reg<aie2p.ep>, %pyw_0: reg<aie2p.ep>)")
            L.append("^mhdr(%mi: reg<aie2p.er>, %px: reg<aie2p.ep>, %pw: reg<aie2p.ep>, %pyr: reg<aie2p.ep>, %pyw: reg<aie2p.ep>):")
        L.extend(["  %mc = lt %mi, %im", "  low.cond_br %mc, ^mbody, ^mdone : reg<aie2p.er>", "^mbody:"])
        px, pw = "%px", "%pw"
        pyr = "%pyr" if mode != "first" else None
        pyw = "%pyw"
        for nb in range(4):
            rew_x = "%mm2048" if (nb < 3) else None
            rew_w = "%mm8192" if (nb == 3) else None
            px, pw, pyr, pyw = emit_one_nb(f"n{nb}", px, pw, pyr, pyw, rew_x, rew_w)
        L.append("  %mn = add.nc %mi, %i1")
        if mode == "first":
            L.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px}: reg<aie2p.ep>, {pw}: reg<aie2p.ep>, {pyw}: reg<aie2p.ep>)")
        else:
            L.append(f"  low.br ^mhdr(%mn: reg<aie2p.er>, {px}: reg<aie2p.ep>, {pw}: reg<aie2p.ep>, {pyr}: reg<aie2p.ep>, {pyw}: reg<aie2p.ep>)")
        L.extend(["^mdone:", "  return", "}"])
    return "\n".join(L), fname

def generate_i8_prefill_128(func_name, N, K, sh_acc, sh_out, wl2_slots=4):
    assert N % 1024 == 0 and K % 256 == 0
    n_passes = N // 1024
    k_tiles = K // 128
    x_row_slots = k_tiles * 4
    use_ret_x = (x_row_slots <= 64)
    x_ing_recs = x_row_slots if use_ret_x else (n_passes * x_row_slots)
    xl2_slots = x_row_slots if use_ret_x else 8

    # Use fully unrolled um=2 (~13 KiB <= 16 KiB PM!) when sh_out == sh_acc, else um=1 (~11.5 KiB <= 16 KiB!)
    um = 2 if (sh_out == sh_acc) else 1
    g_first, fn_first = emit_gemm_32x64_k128("first", sh_acc, sh_acc, unroll_m=um)
    g_acc,   fn_acc   = emit_gemm_32x64_k128("acc",   sh_acc, sh_acc, unroll_m=um)
    g_last,  fn_last  = (emit_gemm_32x64_k128("acc",  sh_acc, sh_out, unroll_m=um) if sh_out != sh_acc else ("", fn_acc))

    ingress_x = f"""func.def inline @ingress_x(%x_buf: buffer, %dst: channel<tile<4096xi8>>, %base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {x_ing_recs} : index
  %c4096 = index.constant 4096 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %off_i = index.mul %i, %c4096 : index
    %bi = index.add %base, %off_i : index
    %oi = index.cast %bi : index to offset
    %ei = buffer.view %x_buf[%oi] : buffer -> view<4096xi8>
    %w, %v = channel.reserve %dst : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)
    %cp = kernel.async.copy %ei to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<4096xi8> to view<4096xi8> -> kernel.async.token
    %g = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %g {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<4096xi8>>
  }}
  func.return
}}"""
    dst8_args = ", ".join([f"%d{c}: channel<tile<4096xi8>>" for c in range(8)])
    if use_ret_x:
        fan9_t = ", ".join(["read<tile<4096xi8>>"] * 9)
        fx = [
            f"func.def inline @fanout_x8(%src: channel<tile<4096xi8>>, {dst8_args}) {{",
            f"  %c0 = index.constant 0 : index", f"  %c1 = index.constant 1 : index",
            f"  %cnp = index.constant {n_passes} : index",
        ]
        for i in range(x_row_slots):
            fx.append(f"  %r{i}, %p{i} = channel.acquire %src : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)")
        iter_args = ", ".join([f"%h{i} = %r{i} : read<tile<4096xi8>>" for i in range(x_row_slots)])
        ret_types = ", ".join(["read<tile<4096xi8>>"] * x_row_slots)
        last_outs = ", ".join([f"%last{i}" for i in range(x_row_slots)])
        fx.append(f"  {last_outs} = scf.for %np = [%c0 to %cnp step %c1]({iter_args}) -> ({ret_types}) {{")
        for i in range(x_row_slots):
            outs = ", ".join([f"%k{i}"] + [f"%o{i}_{c}" for c in range(8)])
            fx.append(f"    {outs} = channel.fanout %h{i} : read<tile<4096xi8>> -> ({fan9_t})")
            for c in range(8): fx.append(f"    %w{i}_{c}, %wp{i}_{c} = channel.reserve %d{c} : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)")
            for c in range(8): fx.append(f"    channel.copy %o{i}_{c} -> %w{i}_{c} : read<tile<4096xi8>>, write<tile<4096xi8>>")
        fx.append("    scf.yield " + ", ".join([f"%k{i}" for i in range(x_row_slots)]) + f" : {ret_types}\n  }}")
        for i in range(x_row_slots): fx.append(f"  channel.release %last{i} : read<tile<4096xi8>>")
        fx.extend(["  func.return", "}"])
        fan_x = "\n".join(fx)
    else:
        fan8_t = ", ".join(["read<tile<4096xi8>>"] * 8)
        fx = [
            f"func.def inline @fanout_x8(%src: channel<tile<4096xi8>>, {dst8_args}) {{",
            f"  %c0 = index.constant 0 : index", f"  %c1 = index.constant 1 : index",
            f"  %ct = index.constant {x_ing_recs} : index",
            f"  scf.for %i = [%c0 to %ct step %c1] {{",
            f"    %r, %v = channel.acquire %src : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)",
            f"    %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7 = channel.fanout %r : read<tile<4096xi8>> -> ({fan8_t})",
        ]
        for c in range(8): fx.append(f"    %w{c}, %wp{c} = channel.reserve %d{c} : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)")
        for c in range(8): fx.append(f"    channel.copy %o{c} -> %w{c} : read<tile<4096xi8>>, write<tile<4096xi8>>")
        fx.extend(["  }", "  func.return", "}"])
        fan_x = "\n".join(fx)

    w_recs_per_col = n_passes * k_tiles * 2
    ingress_w = f"""func.def inline @ingress_w(%w_buf: buffer, %dst: channel<tile<8192xi8>>, %base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {w_recs_per_col} : index
  %c8192 = index.constant 8192 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %off_i = index.mul %i, %c8192 : index
    %bi = index.add %base, %off_i : index
    %oi = index.cast %bi : index to offset
    %ei = buffer.view %w_buf[%oi] : buffer -> view<8192xi8>
    %w, %v = channel.reserve %dst : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
    %cp = kernel.async.copy %ei to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<8192xi8> to view<8192xi8> -> kernel.async.token
    %g = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %g {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<8192xi8>>
  }}
  func.return
}}"""
    fan2_t = "read<tile<8192xi8>>, read<tile<8192xi8>>"
    fan_w = f"""func.def inline @fanout_w(%src: channel<tile<8192xi8>>,
    %d2: channel<tile<8192xi8>>, %d3: channel<tile<8192xi8>>,
    %d4: channel<tile<8192xi8>>, %d5: channel<tile<8192xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {n_passes * k_tiles} : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %re, %ve = channel.acquire %src : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    %oe0, %oe1 = channel.fanout %re : read<tile<8192xi8>> -> ({fan2_t})
    %we0, %pe0 = channel.reserve %d2 : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
    %we1, %pe1 = channel.reserve %d4 : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
    channel.copy %oe0 -> %we0 : read<tile<8192xi8>>, write<tile<8192xi8>>
    channel.copy %oe1 -> %we1 : read<tile<8192xi8>>, write<tile<8192xi8>>
    %ro, %vo = channel.acquire %src : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)
    %oo0, %oo1 = channel.fanout %ro : read<tile<8192xi8>> -> ({fan2_t})
    %wo0, %po0 = channel.reserve %d3 : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
    %wo1, %po1 = channel.reserve %d5 : channel<tile<8192xi8>> -> (write<tile<8192xi8>>, view<8192xi8>)
    channel.copy %oo0 -> %wo0 : read<tile<8192xi8>>, write<tile<8192xi8>>
    channel.copy %oo1 -> %wo1 : read<tile<8192xi8>>, write<tile<8192xi8>>
  }}
  func.return
}}"""

    def emit_k_body(is_even, prefix):
        y_loc = ["%y0", "%y4k", "%y8k", "%y12k"] if is_even else ["%y16k", "%y20k", "%y24k", "%y28k"]
        y_nbr = ["%y16k", "%y20k", "%y24k", "%y28k"] if is_even else ["%y0", "%y4k", "%y8k", "%y12k"]
        def emit_kt(tag, w_off, fn):
            t = f"{prefix}_{tag}"
            lines = [f"    %rw_{t}, %vw_{t} = channel.acquire %wc : channel<tile<8192xi8>> -> (read<tile<8192xi8>>, view<8192xi8>)"]
            if is_even:
                lines += [
                    f"    %srw_{t}, %srv_{t} = channel.reserve %tok_tx : channel<tile<64xi8>> -> (write<tile<64xi8>>, view<64xi8>)",
                    f"    channel.publish %srw_{t} : write<tile<64xi8>>",
                    f"    %srr_{t}, %srv2_{t} = channel.acquire %tok_rx : channel<tile<64xi8>> -> (read<tile<64xi8>>, view<64xi8>)",
                    f"    channel.release %srr_{t} : read<tile<64xi8>>",
                ]
            else:
                lines += [
                    f"    %srr_{t}, %srv2_{t} = channel.acquire %tok_rx : channel<tile<64xi8>> -> (read<tile<64xi8>>, view<64xi8>)",
                    f"    channel.release %srr_{t} : read<tile<64xi8>>",
                    f"    %srw_{t}, %srv_{t} = channel.reserve %tok_tx : channel<tile<64xi8>> -> (write<tile<64xi8>>, view<64xi8>)",
                    f"    channel.publish %srw_{t} : write<tile<64xi8>>",
                ]
            for ms in range(4):
                x_off = "%y0" if (ms % 2 == 0) else "%y4k"
                lines += [
                    f"    %rx_{t}_{ms}, %vx_{t}_{ms} = channel.acquire %xc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)",
                    f"    low.invoke {fn}(%xs, {x_off}, %ws, {w_off}, %ys, {y_loc[ms]}) : (buffer, i32, buffer, i32, buffer, i32)",
                    f"    low.invoke {fn}(%xs, {x_off}, %ws_nbr, {w_off}, %ys, {y_nbr[ms]}) : (buffer, i32, buffer, i32, buffer, i32)",
                    f"    channel.release %rx_{t}_{ms} : read<tile<4096xi8>>",
                ]
            if is_even:
                lines += [
                    f"    %sdw_{t}, %sdv_{t} = channel.reserve %tok_tx : channel<tile<64xi8>> -> (write<tile<64xi8>>, view<64xi8>)",
                    f"    channel.publish %sdw_{t} : write<tile<64xi8>>",
                    f"    %sdr_{t}, %sdv2_{t} = channel.acquire %tok_rx : channel<tile<64xi8>> -> (read<tile<64xi8>>, view<64xi8>)",
                    f"    channel.release %sdr_{t} : read<tile<64xi8>>",
                ]
            else:
                lines += [
                    f"    %sdr_{t}, %sdv2_{t} = channel.acquire %tok_rx : channel<tile<64xi8>> -> (read<tile<64xi8>>, view<64xi8>)",
                    f"    channel.release %sdr_{t} : read<tile<64xi8>>",
                    f"    %sdw_{t}, %sdv_{t} = channel.reserve %tok_tx : channel<tile<64xi8>> -> (write<tile<64xi8>>, view<64xi8>)",
                    f"    channel.publish %sdw_{t} : write<tile<64xi8>>",
                ]
            lines.append(f"    channel.release %rw_{t} : read<tile<8192xi8>>")
            return "\n".join(lines)
        return "\n".join([
            emit_kt("k0", "%y0", fn_first),
            emit_kt("k1", "%y8k", fn_acc),
            f"    scf.for %kt_{prefix} = [%c2 to %ck_m2 step %c2] {{",
            "  " + emit_kt("ka", "%y0", fn_acc).replace("\n", "\n  "),
            "  " + emit_kt("kb", "%y8k", fn_acc).replace("\n", "\n  "),
            f"    }}",
            emit_kt("kL0", "%y0", fn_acc),
            emit_kt("kL1", "%y8k", fn_last),
        ])

    worker_odd = f"""func.def inline @worker_odd(
    %xs: buffer, %ws: buffer, %ws_nbr: buffer, %ys: buffer,
    %xc: channel<tile<4096xi8>>, %wc: channel<tile<8192xi8>>,
    %yc: channel<tile<32768xi8>>,
    %tok_tx: channel<tile<64xi8>>, %tok_rx: channel<tile<64xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %ck_m2 = index.constant {k_tiles - 2} : index
  %cnp = index.constant {n_passes} : index
  %y0 = scalar.constant 0 : i32
  %y4k = scalar.constant 4096 : i32
  %y8k = scalar.constant 8192 : i32
  %y12k = scalar.constant 12288 : i32
  %y16k = scalar.constant 16384 : i32
  %y20k = scalar.constant 20480 : i32
  %y24k = scalar.constant 24576 : i32
  %y28k = scalar.constant 28672 : i32
  scf.for %np = [%c0 to %cnp step %c1] {{
    %yw, %yv = channel.reserve %yc : channel<tile<32768xi8>> -> (write<tile<32768xi8>>, view<32768xi8>)
{emit_k_body(False, "o")}
    channel.publish %yw : write<tile<32768xi8>>
  }}
  func.return
}}"""
    worker_even = f"""func.def inline @worker_even(
    %xs: buffer, %ws: buffer, %ws_nbr: buffer, %ys: buffer, %ys_nbr: buffer,
    %xc: channel<tile<4096xi8>>, %wc: channel<tile<8192xi8>>,
    %yc: channel<tile<32768xi8>>, %yp: channel<tile<32768xi8>>,
    %tok_tx: channel<tile<64xi8>>, %tok_rx: channel<tile<64xi8>>,
    %y_buf: buffer, %y_base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %ck_m2 = index.constant {k_tiles - 2} : index
  %cnp = index.constant {n_passes} : index
  %c32768 = index.constant 32768 : index
  %c65536 = index.constant 65536 : index
  %y0 = scalar.constant 0 : i32
  %y4k = scalar.constant 4096 : i32
  %y8k = scalar.constant 8192 : i32
  %y12k = scalar.constant 12288 : i32
  %y16k = scalar.constant 16384 : i32
  %y20k = scalar.constant 20480 : i32
  %y24k = scalar.constant 24576 : i32
  %y28k = scalar.constant 28672 : i32
  scf.for %np = [%c0 to %cnp step %c1] {{
    %yw, %yv = channel.reserve %yc : channel<tile<32768xi8>> -> (write<tile<32768xi8>>, view<32768xi8>)
{emit_k_body(True, "e")}
    channel.publish %yw : write<tile<32768xi8>>
    %r0, %v0 = channel.acquire %yc : channel<tile<32768xi8>> -> (read<tile<32768xi8>>, view<32768xi8>)
    %np_off = index.mul %np, %c65536 : index
    %b0 = index.add %y_base, %np_off : index
    %o0 = index.cast %b0 : index to offset
    %e0 = buffer.view %y_buf[%o0] : buffer -> view<32768xi8>
    %cp0 = kernel.async.copy %v0 to %e0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<32768xi8> to view<32768xi8> -> kernel.async.token
    %g0 = kernel.async.group %cp0 : kernel.async.token -> kernel.async.group
    kernel.async.wait %g0 {{newer_groups = 0}} : kernel.async.group
    channel.release %r0 : read<tile<32768xi8>>
    %yw1, %yv1 = channel.reserve %yc : channel<tile<32768xi8>> -> (write<tile<32768xi8>>, view<32768xi8>)
    %rn, %vn = channel.acquire %yp : channel<tile<32768xi8>> -> (read<tile<32768xi8>>, view<32768xi8>)
    low.invoke @copy_32k(%ys_nbr, %ys) : (buffer, buffer)
    channel.release %rn : read<tile<32768xi8>>
    channel.publish %yw1 : write<tile<32768xi8>>
    %r1, %v1 = channel.acquire %yc : channel<tile<32768xi8>> -> (read<tile<32768xi8>>, view<32768xi8>)
    %b1 = index.add %b0, %c32768 : index
    %o1 = index.cast %b1 : index to offset
    %e1 = buffer.view %y_buf[%o1] : buffer -> view<32768xi8>
    %cp1 = kernel.async.copy %v1 to %e1 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<32768xi8> to view<32768xi8> -> kernel.async.token
    %g1 = kernel.async.group %cp1 : kernel.async.token -> kernel.async.group
    kernel.async.wait %g1 {{newer_groups = 0}} : kernel.async.group
    channel.release %r1 : read<tile<32768xi8>>
  }}
  func.return
}}"""

    p = [
        f"pipeline.def<kernel> public retain target(@npu) @{func_name}() run(%x_a: buffer, %w_a: buffer, %y_a: buffer) {{",
        f"  %xu, %wu, %yu = buffer.assume.noalias %x_a, %w_a, %y_a : buffer, buffer, buffer",
        f"  %x, %w, %y = buffer.assume.alignment %xu, %wu, %yu {{minimum_alignment = 64}} : buffer, buffer, buffer",
        f"  %orig = index.constant 0 : offset", f"  %c1 = index.constant 1 : index",
        f"  %c2 = index.constant 2 : index", f"  %cwl = index.constant {wl2_slots} : index",
        f"  %cxl = index.constant {xl2_slots} : index",
        f"  %c_64 = index.constant 64 : offset",
        f"  %c_8k = index.constant 8192 : offset",
        f"  %c_16k = index.constant 16384 : offset",
        f"  %c_32k = index.constant 32768 : offset",
        f"  %c_wl2 = index.constant {wl2_slots * 8192} : offset",
        f"  %c_xl2 = index.constant {xl2_slots * 4096} : offset",
    ]
    for col in range(8):
        p.append(f"  %mt_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        p.append(f"  %wl2s_{col} = buffer.alloca<workgroup> pool(%mt_{col}) align(64) %c_wl2 : buffer")
        p.append(f"  %wl2v_{col} = buffer.view %wl2s_{col}[%orig] : buffer -> view<{wl2_slots}x8192xi8>")
        p.append(f"  %wl2c_{col} = channel.bind<fifo> %wl2v_{col}, %cwl : view<{wl2_slots}x8192xi8>, index -> channel<tile<8192xi8>>")
    for r_idx in range(4):
        p.append(f"  %xl2s_{r_idx} = buffer.alloca<workgroup> pool(%mt_{r_idx}) align(64) %c_xl2 : buffer")
        p.append(f"  %xl2v_{r_idx} = buffer.view %xl2s_{r_idx}[%orig] : buffer -> view<{xl2_slots}x4096xi8>")
        p.append(f"  %xl2c_{r_idx} = channel.bind<fifo> %xl2v_{r_idx}, %cxl : view<{xl2_slots}x4096xi8>, index -> channel<tile<4096xi8>>")
    for col in range(8):
        for row in range(2, 6):
            # 100% DISJOINT 16 KiB SRAM BANKS: ys=[0..32K) (Banks 0-1), ws=[32K..48K) (Bank 2), xs=[48K..56K) (Bank 3)!
            p.append(f"  %m_{col}_{row} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            p.append(f"  %ys_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_32k : buffer")
            p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x32768xi8>")
            p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x32768xi8>, index -> channel<tile<32768xi8>>")
            p.append(f"  %ws_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_16k : buffer")
            p.append(f"  %wv_{col}_{row} = buffer.view %ws_{col}_{row}[%orig] : buffer -> view<2x8192xi8>")
            p.append(f"  %wc_{col}_{row} = channel.bind<fifo> %wv_{col}_{row}, %c2 : view<2x8192xi8>, index -> channel<tile<8192xi8>>")
            p.append(f"  %xs_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_8k : buffer")
            p.append(f"  %xv_{col}_{row} = buffer.view %xs_{col}_{row}[%orig] : buffer -> view<2x4096xi8>")
            p.append(f"  %xc_{col}_{row} = channel.bind<fifo> %xv_{col}_{row}, %c2 : view<2x4096xi8>, index -> channel<tile<4096xi8>>")
            p.append(f"  %ts_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_64 : buffer")
            p.append(f"  %tv_{col}_{row} = buffer.view %ts_{col}_{row}[%orig] : buffer -> view<1x64xi8>")
            p.append(f"  %tc_{col}_{row} = channel.bind<fifo> %tv_{col}_{row}, %c1 : view<1x64xi8>, index -> channel<tile<64xi8>>")
    d8_types = ", ".join(["channel<tile<4096xi8>>"] * 8)
    for r_idx in range(4):
        row = r_idx + 2
        p.append(f"  %xoff_{r_idx} = index.constant {r_idx * x_ing_recs * 4096} : index")
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @ingress_x(%x, %xl2c_{r_idx}, %xoff_{r_idx}) : (buffer, channel<tile<4096xi8>>, index) }}")
        dsts = ", ".join([f"%xc_{c}_{row}" for c in range(8)])
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @fanout_x8(%xl2c_{r_idx}, {dsts}) : (channel<tile<4096xi8>>, {d8_types}) }}")
    d4_w = ", ".join(["channel<tile<8192xi8>>"] * 4)
    w_col_bytes = w_recs_per_col * 8192
    y_pair_bytes = n_passes * 65536
    for col in range(8):
        p.append(f"  %woff_{col} = index.constant {col * w_col_bytes} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ingress_w(%w, %wl2c_{col}, %woff_{col}) : (buffer, channel<tile<8192xi8>>, index) }}")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fanout_w(%wl2c_{col}, %wc_{col}_2, %wc_{col}_3, %wc_{col}_4, %wc_{col}_5) : (channel<tile<8192xi8>>, {d4_w}) }}")
        for pi, (re, ro) in enumerate([(2, 3), (4, 5)]):
            p.append(f"  %yoff_{col}_{pi} = index.constant {(col * 2 + pi) * y_pair_bytes} : index")
            p.append(f"  pipeline.strand workers([{col}, {re}], [1, 1], [1, 1]) {{ func.call @worker_even(%xs_{col}_{re}, %ws_{col}_{re}, %ws_{col}_{ro}, %ys_{col}_{re}, %ys_{col}_{ro}, %xc_{col}_{re}, %wc_{col}_{re}, %yc_{col}_{re}, %yc_{col}_{ro}, %tc_{col}_{re}, %tc_{col}_{ro}, %y, %yoff_{col}_{pi}) : (buffer, buffer, buffer, buffer, buffer, channel<tile<4096xi8>>, channel<tile<8192xi8>>, channel<tile<32768xi8>>, channel<tile<32768xi8>>, channel<tile<64xi8>>, channel<tile<64xi8>>, buffer, index) }}")
            p.append(f"  pipeline.strand workers([{col}, {ro}], [1, 1], [1, 1]) {{ func.call @worker_odd(%xs_{col}_{ro}, %ws_{col}_{ro}, %ws_{col}_{re}, %ys_{col}_{ro}, %xc_{col}_{ro}, %wc_{col}_{ro}, %yc_{col}_{ro}, %tc_{col}_{ro}, %tc_{col}_{re}) : (buffer, buffer, buffer, buffer, channel<tile<4096xi8>>, channel<tile<8192xi8>>, channel<tile<32768xi8>>, channel<tile<64xi8>>, channel<tile<64xi8>>) }}")
    p.append("}")
    hdr = "aie2p.target<array> @npu\naie2p.target<core> @core\n"
    return "\n".join([hdr, COPY_32K, g_first, g_acc, g_last, ingress_x, ingress_w, fan_x, fan_w, worker_odd, worker_even, "\n".join(p)])

if __name__ == "__main__":
    N = int(sys.argv[1]); K = int(sys.argv[2])
    sh_acc = int(sys.argv[3]); sh_out = int(sys.argv[4]); out_prefix = sys.argv[5]
    fname = f"i8_pf512_128_{N}x{K}"
    loom_p = f"{out_prefix}.loom"; xdna_p = f"{out_prefix}.xdna"
    src = generate_i8_prefill_128(fname, N, K, sh_acc, sh_out)
    with open(loom_p, "w") as f: f.write(src)
    t0 = time.perf_counter()
    r = subprocess.run([".venv/bin/loom-compile", f"--target={TARGET}", loom_p, f"--output={xdna_p}"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"COMPILE FAIL {fname}:\n", r.stderr[:2000]); sys.exit(1)
    print(f"COMPILED {fname} OK in {time.perf_counter()-t0:.2f}s ({os.path.getsize(xdna_p)} bytes)!", flush=True)
