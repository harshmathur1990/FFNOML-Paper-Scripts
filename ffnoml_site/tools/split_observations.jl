# The observation file of an old-form inversion ([inputs] observation_file: its spectral regions one after the other on
# the wavelength axis, the weights as wavelength and spatial weights) as one group per line, which [[observations]] read
# with group = "<line>" and storage_order = "julia": intensity and sigma (Stokes, wavelength, y, x as HDF5.jl shows them) in
# units of the line's normalization, wavelength_m (air) and mask, the product of the weights. Prints, per line, the number
# of samples with weight (the observation's weight that keeps every sample's weight as before).
#
#   julia --project=FFNOInversion.jl split_observations.jl OLD.toml RUN_DIRECTORY OUT.h5 halpha,ca8542
#
# OLD.toml is the old configuration (its observation file and regions); RUN_DIRECTORY the directory its relative paths
# start from; the names are those of the regions, in order.
using FFNOInversion, HDF5
const SG = FFNOInversion
config_path, run_dir, out, names_csv = ARGS; names = split(names_csv, ",")
# the velocity controls by their present names (vz, vx, vy at mu = 1 are vlos, vx_sky, vy_sky), so that the old file loads
renamed(text) = replace(text, "variable = \"vz\"" => "variable = \"vlos\"", "variable = \"vx\"" => "variable = \"vx_sky\"",
    "variable = \"vy\"" => "variable = \"vy_sky\"")
copy_path = tempname() * ".toml"; write(copy_path, renamed(read(config_path, String)))
cd(run_dir) do
    c = SG.load_expanded_config(copy_path); o = SG._read_observation_file(c)
    scale = SG.output_intensity_scale(c.regions, c.outputs.intensity_units)
    I = o.intensity .* scale; σ = o.sigma .* scale; w = SG.build_inversion_weights(o.wavelength_weights, o.spatial_weights)
    starts = cumsum(vcat(0, [r.count for r in c.regions])); length(names) == length(c.regions) || error("give one name per region")
    isfile(out) && error("$out exists")
    h5open(out, "w") do f
        attributes(f)["source"] = "$(abspath(c.observed.file)), one group per line ($(join(names, ", ")))"
        for (k, (r, n)) in enumerate(zip(c.regions, names))
            q = starts[k]+1:starts[k+1]; g = create_group(f, String(n))
            lsxy(a) = permutedims(a[q, :, :, :], (2, 1, 4, 3))            # (λ, S, x, y) -> (S, λ, y, x)
            g["intensity"] = lsxy(I); g["sigma"] = lsxy(σ); g["mask"] = lsxy(w)
            g["wavelength_m"] = collect(SG.wavelengths(r))
            println("WEIGHTED ", n, " ", count(>(0), w[q, :, :, :]))
        end
    end
end
