# The FFNO populations of run A (504 x 504) on every 4th column, as given populations for run "ffno":
# populations/<species> in Julia (level, z, y, x), i.e. NumPy (x, y, z, level), like inputs_s4/given_populations.h5.
import h5py
STRIDE = 4
with h5py.File("outputs/ffno_full/forward_atmosphere.h5", "r") as f, h5py.File("inputs_s4/ffno_populations.h5", "w") as g:
    for species in ("H", "CA"):
        p = f[f"populations/{species}"]
        print(species, p.shape)
        g[f"populations/{species}"] = p[::STRIDE, ::STRIDE, :, :]
