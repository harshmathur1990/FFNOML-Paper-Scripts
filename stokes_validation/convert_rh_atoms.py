# RH atom files -> FFNOML (Muspel YAML) atoms with RH's line data, for the RH reproduction only.
#   python convert_rh_atoms.py H_6_sublevel_strict_pb_rates.atom CaII.atom OUTDIR
# Bound-bound data as RH uses them (broad.c): radiative damping; van der Waals UNSOLD (H, He coefficients),
# BARKLEM (RH's tables, Unsöld fallback; resolved by FFNOInversion.resolve_abo_broadening) or ABO_EXPL (sigma, alpha
# given, He by Unsöld); quadratic Stark with RH's recipe times the coefficient; for hydrogen Sutton's linear Stark,
# which RH adds to every hydrogen line. All profiles Voigt (FFNOML is CRD). Bound-free data are not needed (FFNO lines
# build no continuum). The hydrogen atom is a sublevel atom on atom.h6_tiago2.yaml (the FFNO's n levels), so given
# n-level populations are shared out by g / 2n^2, which is how the paper's sublevel populations were made.
import sys, re, os

def records(path):
    for line in open(path):
        line = line.split("#")[0].rstrip()
        if line.strip():
            yield line

def parse(path):
    it = records(path)
    ident = next(it).strip()
    nlevel, nline, ncont, nfixed = map(int, next(it).split()[:4])
    levels = []
    for _ in range(nlevel):
        line = next(it)
        m = re.match(r"\s*(\S+)\s+(\S+)\s+'(.*)'\s+(\d+)\s+(\d+)", line)
        levels.append(dict(E=float(m.group(1)), g=float(m.group(2)), label=m.group(3).strip(), stage=int(m.group(4))))
    lines = []
    for _ in range(nline):
        w = next(it).split()
        lines.append(dict(j=int(w[0]), i=int(w[1]), f=float(w[2]), vdw=w[8], cvdw=list(map(float, w[9:13])),
                          rad=float(w[13]), stark=float(w[14])))
    return ident, levels, lines

def jlabel(level):          # RH's "2PO 3" (2J) -> "2PO 3/2"; J from g
    twoj = int(round(level["g"])) - 1
    words = level["label"].split()
    if words and words[-1].isdigit():
        words = words[:-1]
    return " ".join(words) + (" %d/2" % twoj if twoj % 2 else " %d" % (twoj // 2))

H_IDS = {"1S": "lev1s", "2S": "lev2s", "2P": "lev2p", "3S": "lev3s", "3P": "lev3p", "3D": "lev3d"}

def h_principal(label):
    m = re.match(r"H I (\d+)", label)
    return int(m.group(1)) if m else None

def write(path, symbol, abundance, mass, levels, lines, hydrogen):
    out = ["%YAML 1.1", "---",
           "# Converted from RH's %s by convert_rh_atoms.py for the RH reproduction (FFNOML phase 7 validation)." % os.path.basename(path), ""]
    out += ["element:", "  symbol: %s" % symbol, "  abundance: %s" % abundance, "  atomic_mass: {value: %s, unit: u}" % mass, ""]
    if hydrogen:
        out += ["parent_atom: atom.h6_tiago2.yaml", ""]
    out += ["atomic_levels:"]
    ids = []
    for k, lv in enumerate(levels):
        if lv["stage"] == levels[0]["stage"] + 1:
            ident = "lev1_ion1"; label = lv["label"]; parent = "lev1_ion1"
        elif hydrogen:
            n = h_principal(lv["label"]); key = lv["label"].split()[2]
            ident = H_IDS[key] + str(int(round(lv["g"])) - 1); label = jlabel(lv); parent = "lev%d" % n
        else:
            ident = "lev%d" % (k + 1); label = jlabel(lv); parent = None
        ids.append(ident)
        extra = ", parent: %s" % parent if hydrogen else ""
        out.append("  %s: {energy: {value: %.9f, unit: cm^-1}, g: %d, stage: %d, label: %s%s}" %
                   (ident, lv["E"], int(round(lv["g"])), lv["stage"] + 1, label, extra))
    if hydrogen:   # n = 4, 5 of the parent without sublevels here (no line of this atom uses them)
        out.append("  lev4: {energy: {value: 102821.219, unit: cm^-1}, g: 32, stage: 1, label: H BF N=4, parent: lev4}")
        out.append("  lev5: {energy: {value: 105288.859, unit: cm^-1}, g: 50, stage: 1, label: H BF N=5, parent: lev5}")
    out += ["", "radiative_bound_bound:"]
    for ln in lines:
        b = ["      - {type: Natural, value: %r, unit: s^-1}" % ln["rad"]]
        h, ha, he, hea = ln["cvdw"]
        if ln["vdw"] == "UNSOLD":
            b.append("      - {type: VanderWaals_Unsold, h_coefficient: %r, he_coefficient: %r}" % (h, he))
        elif ln["vdw"] == "BARKLEM":
            b.append("      - {type: VanderWaals_ABO, h_coefficient: %r, he_coefficient: %r}" % (h, he))
        elif ln["vdw"] == "ABO_EXPL":
            b.append("      - {type: VanderWaals_ABO, σ: {value: %r, unit: a_0^2}, α: {value: %r, unit: m/m}}" % (h, ha))
            b.append("      - {type: VanderWaals_Unsold, h_coefficient: 0.0, he_coefficient: %r}" % he)
        else:
            raise ValueError(ln["vdw"])
        if ln["stark"] > 0:
            b.append("      - {type: Stark_quadratic, coefficient: %r}" % ln["stark"])
        elif ln["stark"] < 0:
            b.append("      - {type: Stark_quadratic, c_4: {value: %r, unit: m^3 / s}}" % abs(ln["stark"]))  # not used here
        if hydrogen:
            nu, nl = h_principal(levels[ln["j"]]["label"]), h_principal(levels[ln["i"]]["label"])
            b.append("      - {type: Stark_linear_Sutton, n_upper: %d, n_lower: %d, coefficient: 1.0}" % (nu, nl))
        out += ["  - transition: [%s, %s]" % (ids[ln["j"]], ids[ln["i"]]), "    f_value: %r" % ln["f"],
                "    profile_type: Voigt", "    broadening:"] + b + \
               ["    wavelengths: {type: MULTI, nλ: 101, qmax: 100.0, q0: 2.0, qnorm: {value: 8.0, unit: km / s}}"]
    out += ["", "radiative_bound_free: []", ""]
    return "\n".join(out)

hfile, cafile, outdir = sys.argv[1:4]
_, levels, lines = parse(hfile)
open(os.path.join(outdir, "atom.h10_rh_paper.yaml"), "w").write(write(hfile, "H", "12.0", "1.008", levels, lines, True))
_, levels, lines = parse(cafile)
open(os.path.join(outdir, "atom.ca2_rh.yaml"), "w").write(write(cafile, "Ca", "6.34", "40.078", levels, lines, False))
