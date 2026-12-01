import subprocess
from pathlib import Path

import numpy as np

from libradtran_uvspec.paths import UVSPEC, LIBRADTRAN_DATA_FILES

def run_uvspec(inputs, uvspec_path=UVSPEC, save_input_to=None, verbose=True):
    """Simple wrapper around libRadtran's uvspec.

    inputs : dict or list of (keyword, value) tuples
        For most functionality use a (allows for multiple selection)
        list of tuples instead of a dict:
          [("mol_modify", "O3 300 DU"), ("mol_modify", "H2O 15 MM"), ...]
        Lines are written in the order given. Values of False are skipped.
    uvspec_path : str
        Path to the uvspec.
    save_input_to : str or Path or None
        the generated input file is written here (e.g. "run01.inp")
    verbose : bool
        Print stderr from uvspec.

    Returns
    -------
    stdout : str   (the raw uvspec output)
    input_text : str   (the exact input file that was sent)
    """
    items = inputs.items() if isinstance(inputs, dict) else inputs

    lines = []
    for key, val in items:
        if val is False: # check if actual input
            continue
        if val is None or val is True: # add line with no values (i.e. pseudospherical or quiet)
            lines.append(key)
        elif isinstance(val, (list, tuple)): # format both lists and tuples
            lines.append(f"{key} " + " ".join(str(v) for v in val))
        else:
            lines.append(f"{key} {val}")
    input_text = "\n".join(lines) + "\n"

    # if want to save input
    if save_input_to is not None:
        save_input_to = Path(save_input_to)
        save_input_to.parent.mkdir(parents=True, exist_ok=True)
        save_input_to.write_text(input_text)

    result = subprocess.run(
        [str(uvspec_path)], input=input_text, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"uvspec failed (code {result.returncode}):\n{result.stderr}\n--- input ---\n{input_text}"
        )
    if verbose and result.stderr.strip(): # if verbose and uvpsec returned output
        print(result.stderr)
    return result.stdout, input_text


def run_uvspec_batch(Q, pool, p_names, other):
    futs = [pool.submit(run_uvspec,
                        uvspec_inputs(q[0], q[1], q[2], dict(zip(p_names, q[3:])), other=other),
                        verbose=False) for q in Q]
    out = np.array([f.result()[0].split() for f in futs], dtype=float)  # lambda edir edn eup
    return np.column_stack([out[:, 1] / np.cos(np.deg2rad(Q[:, 0])), out[:, 2]])


def uvspec_inputs(zenith, doy, pressure, p, other):
    """uvspec input lines for one timestamp. p = {param name: value}."""
    aer = any(nm in p for nm in ("aod550", "ssa550", "angstrom"))
    return [
        ("data_files_path", LIBRADTRAN_DATA_FILES),
        ("atmosphere_file", "US-standard"),
        ("source", "solar"),
        ("rte_solver", "disort"),
        ("number_of_streams", 4),
        ("mol_abs_param", "Fu"),
        ("wavelength", (250, 4000)),
        ("sza", zenith),
        ("albedo", other["albedo"]),
        ("output_user", "lambda edir edn eup"),
        ("quiet", None),
        ("altitude", other["elevation"]),
        ("day_of_year", int(round(doy))),
        ("pressure", pressure),
        ("zout", "0"),
        ("output_process", "sum"),
        ("mol_modify", f"O3 {p['o3_du']} DU" if "o3_du" in p else False),
        ("mol_modify", f"H2O {p['h2o_mm']} MM" if "h2o_mm" in p else False),
        ("aerosol_default", None if aer else False),
        # tau(lambda) = beta * lambda_um**-alpha, so beta = aod550 * 0.55**alpha
        ("aerosol_angstrom", f"{p['angstrom']} {p['aod550'] * 0.55 ** p['angstrom']}"
                             if "angstrom" in p else False),
        ("aerosol_modify", f"tau550 set {p['aod550']}"
                           if "aod550" in p and "angstrom" not in p else False),
        ("aerosol_modify", f"ssa set {p['ssa550']}" if "ssa550" in p else False),
    ]