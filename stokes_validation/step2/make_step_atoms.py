# Phase 7 step 2: atoms between the paper's RH 10-level atom and the tiago2-anchored fine-structure atom, one ingredient
# of the seven Hα components at a time (cumulative), to attribute the difference between the two syntheses:
#   s1 paper atom (line_center "reference" in its run, s0 is the step-1 run with "atom")
#   s2 + tiago2 level energies (NIST fine-structure offsets on tiago2's n energies)
#   s3 + tiago2 f-values
#   s4 + tiago2 natural damping
#   s5 + tiago2 van der Waals (Unsöld, H 1, He 0)
#   s6 + tiago2 quadratic Stark (c_4 = 0) = the tiago2 atom's Hα
import sys, os, copy, yaml
atoms = sys.argv[1]
paper = yaml.safe_load(open(os.path.join(atoms, "atom.h10_rh_paper.yaml")))
fs = yaml.safe_load(open(os.path.join(atoms, "atom.h_fs_tiago2.yaml")))
key = lambda t: tuple(t["transition"])
fs_lines = {key(t): t for t in fs["radiative_bound_bound"]}
halpha = [key(t) for t in paper["radiative_bound_bound"] if t["transition"][0].startswith("lev3") and t["transition"][1].startswith("lev2")]
assert len(halpha) == 7 and all(k in fs_lines for k in halpha), halpha

def kind(m):
    return m["type"].lower()

def swap(line, ref, kinds):          # replace the mechanisms of these kinds by the reference line's
    keep = [m for m in line["broadening"] if not any(kind(m).startswith(k) for k in kinds)]
    new = [m for m in ref["broadening"] if any(kind(m).startswith(k) for k in kinds)]
    line["broadening"] = keep + new

atom = copy.deepcopy(paper)
steps = {"s1": None, "s2": "energies", "s3": "f", "s4": "natural", "s5": "vanderwaals", "s6": "stark_quadratic"}
for name, what in steps.items():
    if what == "energies":
        for lid, lv in atom["atomic_levels"].items():
            if lid in fs["atomic_levels"] and lid.startswith(("lev2", "lev3")):
                lv["energy"] = fs["atomic_levels"][lid]["energy"]
    for t in atom["radiative_bound_bound"]:
        if key(t) not in halpha or what in (None, "energies"):
            continue
        ref = fs_lines[key(t)]
        if what == "f":
            t["f_value"] = ref["f_value"]
        else:
            swap(t, ref, [what])
    with open(os.path.join(atoms, f"atom.h10_step2_{name}.yaml"), "w") as f:
        f.write("%%YAML 1.1\n---\n# Phase 7 step 2, %s: the paper's RH atom with the tiago2 atom's Hα data up to '%s'.\n" % (name, what))
        yaml.safe_dump(atom, f, allow_unicode=True, sort_keys=False, width=200)
print("made", list(steps))
