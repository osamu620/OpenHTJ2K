#!/usr/bin/env python3
"""Check open_htj2k_transcode -order with OpenJPEG's opj_decompress.

usage: transcoder_order_opj_check.py <build/bin of OpenHTJ2K> <opj_decompress> <workdir> [inputs...]

Without inputs: the conformance streams, and streams made by open_htj2k_enc from kodim23 (Part 1 with
3 to 12 layers, precincts, tiles, SOP/EPH, every code-block switch; HTJ2K lossless and at a rate).
Run from the repository root.

A  Every input, both -layers modes, the five orders (with -drop_profile): the OpenJPEG decode of the
   output, full and at -r 1, is that of the output without -order.
B  Layer by layer (opj_decompress -l n, every n) for Part 1 outputs: an HTJ2K input in each order,
   against the default order; and a Part 1 input with layers taken to HTJ2K with -layers keep in each
   order and back to Part 1, against the same round trip without -order (and, for information, the
   input itself).
C  OpenJPEG does not read the placeholder passes of -layers keep output, so for that output: back to
   Part 1 in the input's order, it is byte for byte the round trip without -order (Rsiz aside, which
   -drop_profile clears).

"unreadable-both" means OpenJPEG refuses the output without -order as well (placeholder passes, or
RGN in HT code-blocks), so -order is not the cause.
"""
import glob
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BIN, OPJ, WORK = sys.argv[1:4]
TRANS, ENC = os.path.join(BIN, "open_htj2k_transcode"), os.path.join(BIN, "open_htj2k_enc")
ORDERS = ["LRCP", "RLCP", "RPCL", "PCRL", "CPRL"]
L12 = "0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1,1.5,2,3"
GENERATED = {
    "p1_layers3": "Cmodes=0 -rate 0.25,0.5,1",
    "p1_layers12_prec": "Cmodes=0 Cprecincts={64,64},{32,32} -rate " + L12,
    "p1_allmodes_layers": "Cmodes=BYPASS|RESET|RESTART|CAUSAL|ERTERM|SEGMARK -rate " + L12,
    "p1_tiles_layers": "Cmodes=0 Stiles={64,64} -rate 0.25,0.5,1,2",
    "p1_rpcl_sop_eph": "Cmodes=0 Corder=RPCL Cuse_sop=yes Cuse_eph=yes Cprecincts={64,64},{32,32} -rate 0.1,0.3,0.6,1.2",
    "p1_pcrl_cblk16": "Cmodes=0 Corder=PCRL Cblk={16,16} -rate 0.1,0.4,1.2,3",
    "p1_lossless_prec": "Cmodes=0 Creversible=yes Cprecincts={128,128},{64,64}",
    "ht_lossless_prec": "Creversible=yes Cprecincts={128,128},{64,64}",
    "ht_rate": "-rate 1",
}


def run(args):
    return subprocess.run(args, capture_output=True, text=True)


def transcode(src, dst, *args):
    return run([TRANS, "-i", src, "-o", dst, "-num_threads", "1", *args]).returncode == 0


def opj(path, layers=0, reduce=0):
    """MD5 of the OpenJPEG decode (every component, as PGX), or None if OpenJPEG refuses it."""
    base = f"{path}.l{layers}r{reduce}"
    args = [OPJ, "-i", path, "-o", base + ".pgx", "-quiet"]
    if layers:
        args += ["-l", str(layers)]
    if reduce:
        args += ["-r", str(reduce)]
    ok = run(args).returncode == 0
    outs = sorted(glob.glob(base + "*.pgx"))
    digest = hashlib.md5()
    for o in outs:
        with open(o, "rb") as fh:
            digest.update(fh.read())
        os.remove(o)
    return digest.hexdigest() if ok and outs else None


def header(path):
    """(progression order, number of layers, Rsiz) of the main header."""
    with open(path, "rb") as fh:
        d = fh.read(1 << 16)
    siz, cod = d.find(b"\xff\x51"), d.find(b"\xff\x52")
    return d[cod + 5], int.from_bytes(d[cod + 6:cod + 8], "big"), int.from_bytes(d[siz + 4:siz + 6], "big")


def without_rsiz(path):
    with open(path, "rb") as fh:
        d = bytearray(fh.read())
    siz = d.find(b"\xff\x51")
    d[siz + 4:siz + 6] = b"\0\0"
    return bytes(d)


def check(src):
    name = os.path.basename(src).rsplit(".", 1)[0]
    work = os.path.join(WORK, name)
    os.makedirs(work, exist_ok=True)
    is_ht = bool(header(src)[2] & 0x4000)
    ext = "j2k" if is_ht else "j2c"
    res = {"A": [], "B": [], "C": []}

    for mode in ("merge", "keep"):
        ref = f"{work}/ref_{mode}.{ext}"
        if not transcode(src, ref, "-layers", mode):
            continue  # refused by the layer mode, with or without -order
        r_full, r_half = opj(ref), opj(ref, reduce=1)
        for order in ORDERS:
            out = f"{work}/{order}_{mode}.{ext}"
            if not transcode(src, out, "-layers", mode, "-order", order, "-drop_profile"):
                res["A"].append((name, mode, order, "TRANSCODE-FAILED"))
                continue
            o_full, o_half = opj(out), opj(out, reduce=1)
            if r_full is None and o_full is None:
                state = "unreadable-both"
            elif (o_full, o_half) == (r_full, r_half):
                state = "ok"
            else:
                state = "MISMATCH"
            res["A"].append((name, mode, order, state))

    if is_ht:
        ref = f"{work}/ref_keep.j2k"
        if os.path.exists(ref):
            layers = header(ref)[1]
            refs = [opj(ref, n) for n in range(1, layers + 1)]
            for order in ORDERS:
                out = f"{work}/{order}_keep.j2k"
                if os.path.exists(out):
                    got = [opj(out, n) for n in range(1, layers + 1)]
                    if all(x is None for x in refs + got):
                        state = "unreadable-both"
                    else:
                        state = "ok" if got == refs and None not in refs else "MISMATCH"
                    res["B"].append((name, "htj2k->part1", order, layers, state))
        return res

    order_in, layers, _ = header(src)
    ht, back = f"{work}/rt_ht.j2c", f"{work}/rt_back.j2k"
    if layers < 2 or not (transcode(src, ht, "-layers", "keep") and transcode(ht, back)):
        return res
    refs = [opj(back, n) for n in range(1, layers + 1)]
    original = [opj(src, n) for n in range(1, layers + 1)]
    for order in ORDERS:
        ht_o, back_o, back_in = f"{work}/rt_ht_{order}.j2c", f"{work}/rt_back_{order}.j2k", f"{work}/rt_in_{order}.j2k"
        if not (transcode(src, ht_o, "-layers", "keep", "-order", order, "-drop_profile") and transcode(ht_o, back_o)):
            res["B"].append((name, "part1->htj2k->part1", order, layers, "TRANSCODE-FAILED"))
            continue
        got = [opj(back_o, n) for n in range(1, layers + 1)]
        state = "ok" if got == refs and None not in refs else "MISMATCH"
        state += " (=input)" if got == original else ""
        res["B"].append((name, "part1->htj2k->part1", order, layers, state))
        if transcode(ht_o, back_in, "-order", ORDERS[order_in]):
            res["C"].append((name, order, "ok" if without_rsiz(back_in) == without_rsiz(back) else "DIFFERENT"))
        else:
            res["C"].append((name, order, "TRANSCODE-FAILED"))
    return res


def main():
    os.makedirs(WORK, exist_ok=True)
    inputs = sys.argv[4:]
    if not inputs:
        inputs = sorted(glob.glob("conformance_data/*.j2[kc]"))
        for name, args in GENERATED.items():
            out = os.path.join(WORK, f"gen_{name}.j2c")
            if run([ENC, "-i", "conformance_data/references/kodim23.ppm", "-o", out, *args.split()]).returncode == 0:
                inputs.append(out)
            else:
                print("encoder refused", name)
    results = {"A": [], "B": [], "C": []}
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for res in pool.map(check, inputs):
            for key in results:
                results[key] += res[key]
    failed = False
    for key, title in (("A", "full and -r 1 decodes"), ("B", "layer-by-layer decodes"),
                       ("C", "back in the input's order, byte for byte")):
        rows, tally = results[key], {}
        for row in rows:
            tally[row[-1]] = tally.get(row[-1], 0) + 1
        print(f"{key} {title}: {len(rows)} cases {tally}")
        for row in rows:
            if not row[-1].startswith("ok") and row[-1] != "unreadable-both":
                print("   ", row)
                failed = True
        unreadable = sorted({row[:2] for row in rows if row[-1] == "unreadable-both"})
        if unreadable:
            print("    unreadable-both:", ", ".join(f"{n} {m}" for n, m in unreadable))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
