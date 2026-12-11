"""Generate reproducible constant-metallicity FSPS emulator datasets.

Example: conda run --no-capture-output -n sed python generate.py \
    --sps-home /Users/bcjin/AstroSoftware/fsps --preset smoke
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
PRESETS = {"smoke": (8, 4, 4), "pilot": (1024, 256, 512), "full": (8192, 1024, 2048)}
SEEDS = {"train": 101, "validation": 202, "test": 303}
LOWER = np.array([-1.0, -1.0, -1.5])
UPPER = np.array([np.log10(12.0), 1.0, 0.3])
SETTINGS = dict(zcontinuous=1, sfh=4, imf_type=1, vactoair_flag=False,
                dust1=0.0, dust2=0.0, add_dust_emission=False, add_agb_dust_model=False,
                add_neb_emission=False, add_igm_absorption=False, fagn=0.0,
                const=0.0, fburst=0.0, sf_start=0.0, sf_trunc=0.0, zred=0.0,
                sigma_smooth=0.0, smooth_lsf=False, compute_light_ages=False,
                add_stellar_remnants=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="smoke")
    parser.add_argument("--sps-home", type=Path, help="FSPS data root; overrides SPS_HOME")
    parser.add_argument("--output", type=Path, help="Output directory; default: data/<preset>")
    parser.add_argument("--wave-min", type=float, default=3500.0)
    parser.add_argument("--wave-max", type=float, default=8000.0)
    parser.add_argument("--plan-only", action="store_true", help="Save parameter tables without importing FSPS")
    parser.add_argument("--max-new", type=int, help="Stop after this many newly generated spectra; resume later")
    args = parser.parse_args()
    if not 0 < args.wave_min < args.wave_max:
        parser.error("Require 0 < wave-min < wave-max")
    if args.max_new is not None and args.max_new < 1:
        parser.error("max-new must be positive")
    return args


def immutable_json(path, value):
    """Reject accidental reuse of output with a different configuration."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Configuration differs from {path}; use a new --output directory")
    else:
        path.write_text(json.dumps(value, indent=2) + "\n")


def plan(args, output):
    counts = dict(zip(SEEDS, PRESETS[args.preset]))
    config = {"schema_version": 1, "counts": counts, "seeds": SEEDS,
              "coordinates": ["log10_age_Gyr", "log10_tau_Gyr", "log10_Z_over_Zsun"],
              "lower": LOWER.tolist(), "upper": UPPER.tolist(), "fsps_settings": SETTINGS,
              "wavelength_interval_A": [args.wave_min, args.wave_max],
              "spectrum_units": "Lsun / Angstrom / Msun_formed", "sampling": "scrambled Sobol",
              "processing": "Native vacuum wavelengths, no resampling or added smoothing/noise",
              "scipy_version": importlib.metadata.version("scipy")}
    immutable_json(output / "config.json", config)
    tables = {}
    for split, count in counts.items():
        unit = qmc.Sobol(d=3, scramble=True, seed=SEEDS[split]).random_base2(int(np.log2(count)))
        tables[split] = qmc.scale(unit, LOWER, UPPER)
        path = output / f"{split}_parameters.npy"
        if path.exists():
            if not np.array_equal(np.load(path), tables[split]):
                raise ValueError(f"Parameter table mismatch: {path}")
        else:
            np.save(path, tables[split])
    joined = np.concatenate(list(tables.values()))
    if len(np.unique(joined, axis=0)) != len(joined):
        raise ValueError("Duplicate parameters within/across splits")
    return config, tables


def initialize(args, output):
    if args.sps_home:
        os.environ["SPS_HOME"] = str(args.sps_home.expanduser().resolve())
    home = Path(os.environ.get("SPS_HOME", "/nonexistent"))
    if not (home / "data" / "emlines_info.dat").is_file():
        raise RuntimeError("Set SPS_HOME or pass --sps-home pointing to the FSPS data installation")
    import fsps  # Import only after setting SPS_HOME.

    start = time.perf_counter()
    sp = fsps.StellarPopulation(**SETTINGS)
    supported = np.log10(sp.zlegend / sp.solar_metallicity)
    if LOWER[2] < supported.min() or UPPER[2] > supported.max():
        raise ValueError("Requested metallicity range exceeds the installed library")
    def git_output(*cmd):
        result = subprocess.run(["git", "-C", str(home), *cmd], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    provenance = {"python": sys.version, "python_fsps": fsps.__version__,
                  "numpy": np.__version__, "h5py": h5py.__version__, "sps_home": str(home.resolve()),
                  "fsps_data_git_revision": git_output("rev-parse", "HEAD"),
                  "fsps_data_git_status": git_output("status", "--porcelain", "--untracked-files=no"),
                  "libraries": [v.decode() for v in sp.libraries],
                  "solar_metallicity": float(sp.solar_metallicity),
                  "supported_logzsol": [float(supported.min()), float(supported.max())],
                  "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    immutable_json(output / "provenance.json", provenance)
    print(f"Libraries: {provenance['libraries']}; initialization {time.perf_counter() - start:.2f}s", flush=True)
    return sp


def spectrum(sp, x, args):
    sp.params["tau"], sp.params["logzsol"] = 10**x[1], x[2]
    wave, luminosity = sp.get_spectrum(tage=10**x[0], peraa=True)
    if not np.all(np.diff(wave) > 0) or wave[0] > args.wave_min or wave[-1] < args.wave_max:
        raise ValueError("FSPS wavelength grid does not cover the requested interval")
    keep = (wave >= args.wave_min) & (wave <= args.wave_max)
    mass = float(sp.formed_mass)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Invalid formed stellar mass")
    flux = np.asarray(luminosity[keep] / mass, dtype=np.float32)
    fraction = float(sp.stellar_mass) / mass
    if not np.all(np.isfinite(flux) & (flux > 0)) or not np.isfinite(fraction) or fraction <= 0:
        raise ValueError("Invalid luminosity or surviving mass fraction; no clipping applied")
    return wave[keep], flux, mass, fraction


def generate(args, output, config, tables, sp):
    path = output / "spectra.h5"
    new = 0
    with h5py.File(path, "a") as handle:
        for split, table in tables.items():
            group = handle.require_group(split)
            if "parameters" not in group:
                group.create_dataset("parameters", data=table)
            elif not np.array_equal(group["parameters"][:], table):
                raise ValueError(f"HDF5 parameter mismatch for {split}")
            for name, dtype in [("completed", bool), ("formed_mass", "f8"),
                                ("surviving_mass_fraction", "f8"), ("generation_seconds", "f8")]:
                if name not in group:
                    group.create_dataset(name, shape=(len(table),), dtype=dtype)
            for i in np.flatnonzero(~group["completed"][:]):
                start = time.perf_counter()
                wave, flux, mass, fraction = spectrum(sp, table[i], args)
                if "wavelength_A" not in handle:
                    handle.create_dataset("wavelength_A", data=wave)
                    for key, value in config.items():
                        handle.attrs[key] = json.dumps(value)
                    print(f"Keeping {len(wave)} native wavelength bins; no artificial upsampling", flush=True)
                elif not np.array_equal(handle["wavelength_A"][:], wave):
                    raise ValueError("Wavelength grid changed between spectra")
                if "luminosity" not in group:
                    group.create_dataset("luminosity", shape=(len(table), len(wave)), dtype="f4",
                                         chunks=(1, len(wave)), compression="gzip", shuffle=True)
                group["luminosity"][i] = flux
                group["formed_mass"][i], group["surviving_mass_fraction"][i] = mass, fraction
                group["generation_seconds"][i] = time.perf_counter() - start
                handle.flush()
                group["completed"][i] = True
                handle.flush()
                new += 1
                if new == 1 or new % 32 == 0:
                    print(f"{split}: {group['completed'][:].sum()}/{len(table)} complete", flush=True)
                if args.max_new is not None and new >= args.max_new:
                    print("Checkpoint saved; rerun the same command without --max-new to finish", flush=True)
                    return
    print(f"All splits complete: {path}", flush=True)


def main():
    args = arguments()
    output = (args.output or ROOT / "data" / args.preset).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config, tables = plan(args, output)
    print(f"Parameter counts: {config['counts']}; output: {output}", flush=True)
    if not args.plan_only:
        sp = initialize(args, output)
        generate(args, output, config, tables, sp)


if __name__ == "__main__":
    main()
