# The zero-shot resolution figure of mpp.py with panel d, cbh24 s0957 at 95.2 and 47.6 km, all four from Forward.jl
# intensities of the same model (intensity_ml_cbh24_s0957 and intensity_ml_cbh24_s0957full in MODEL_DIR), read as mpp.py reads
# panels a-c (wavelength index 50, the line centre of the symmetric 101-point grid); for the atom FFNOML_ACTIVE_ATOMS (H or CA). The paper's panel d came from the FFNOInversion forward (mpp_zero_d.py).
import h5py
import numpy as np
import mpp

original = mpp.get_data_for_zero_shot_super_resolution_plots


def with_cbh24():
    data = original()
    d = mpp.Path(mpp.PRED_DIR) / "FFNOML" / mpp.MODEL_DIR
    core = {}
    for name in ("cbh24_s0957", "cbh24_s0957full"):
        with h5py.File(d / f"intensity_ml_{name}_{mpp.MODEL}_{mpp.PAPER_PLOT_ATOM}.h5", "r") as f:
            core[name] = np.asarray(f[mpp.PAPER_PLOT_ATOM]["intensity"][:, :, 50])
    lo_dx, lo_dy = mpp._read_mesh_dx_dy_megameters(mpp.PRED_DIR + "bifrost_data/cbh24/s0957/mesh")
    hi_dx, hi_dy = mpp._read_mesh_dx_dy_megameters(mpp.PRED_DIR + "bifrost_data/cbh24/s0957_full/mesh")
    print(f"cbh24 line core mean {core['cbh24_s0957'].mean():.3f} / {core['cbh24_s0957full'].mean():.3f}", flush=True)
    data.append({"name": "cbh24_s0957", "super_resolution_name": "cbh24_s0957full", "lowres": core["cbh24_s0957"],
                 "highres": core["cbh24_s0957full"], "lowres_dx": lo_dx, "lowres_dy": lo_dy, "highres_dx": hi_dx, "highres_dy": hi_dy})
    return data


mpp.get_data_for_zero_shot_super_resolution_plots = with_cbh24

if __name__ == "__main__":
    mpp.make_zero_shot_super_resolution_plots()
