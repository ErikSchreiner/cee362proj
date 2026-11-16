"""Run libRadtran's uvspec from Python and save the result as a tidy .parquet file.

Needs only numpy, pandas and pyarrow (and of course libRadtran)

Usage:

    import shared

    df = shared.run(
        sza=30, albedo=0.2,
        zout=[0, 1, "toa"],              # several atmospheric levels
        umu=[-0.5, 0.5], phi=[0, 90],    # radiances [if using]
        aerosol_default=True,            # flag-only option
        aerosol_set_tau_at_wvl=(550, 0.2),
        mol_modify=[("H2O", 20, "MM"), ("O3", 300, "DU")],   # repeated option
        out="outputs/example.parquet",
    )
    df = shared.load("outputs/example.parquet")
    print(df.attrs["input"])             # the exact deck that produced it


    ANOTHER EXAMPLE:

    shared.run(
        latitude="S 23.561", longitude="E 15.042",
        time="2019 04 13 10 00 00",   # uvspec computes sza from this
        altitude=0.407,               # km
        atmosphere_file="tropics",
        albedo=0.26,
        zout=["sur", "toa"], output_process="sum",
    )


Lines are written in call order after DEFAULTS. Options such as
`aerosol_modify` must follow their base option, so pass them after it.

To sweep a parameter, run once per value and concatenate:

    pd.concat({a: shared.run(albedo=a, zout="toa") for a in (0, 0.3, 0.6)},
              names=["albedo_in"]).reset_index(level=0)
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

########################
# libRadtran install. Set LIBRADTRAN to your path
LIBRADTRAN = Path(Path.home() / "libRadtran-2.0.6") #! MAY HAVE TO CHANGE TO YOUR DOWNLOAD PATH
######################
UVSPEC = LIBRADTRAN / "bin" / "uvspec"
DATA_FILES = LIBRADTRAN / "data"

# Written first. A keyword overrides an entry; passing None removes it.
DEFAULTS = {
    "data_files_path": f"{DATA_FILES}/",
    "atmosphere_file": "midlatitude_summer", ##! Atmospheric profile
    "source": "solar",
    "mol_abs_param": "kato2",
    "rte_solver": "disort", # "mystic", ##! SOLVER i.e. disort, mystic
    "number_of_streams": 16,
    "wavelength": (250, 4000),
    "quiet": True,
}

# output_user tokens that name the wavelength or the level of a row.
_WAVE_TOKENS = {"lambda", "wavelength", "wavenumber"}
_LEVEL_TOKENS = {"zout", "zout_sur", "zout_sea", "cth"}

# Band models emit W/m2 per band; spectral models emit mW/(m2 nm) with the
# built-in solar spectrum.
_BAND_MODELS = {"kato", "kato2", "kato2andwandji", "kato2.96", "fu", "avhrr_kratz"}


def _fmt(value):
    """One option value -> the text after the keyword."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return " ".join(_fmt(v) for v in value)
    return str(value)


def _lines(key, value):
    """One keyword -> zero or more input lines."""
    if value is None or value is False:
        return []
    if value is True:
        return [key]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    # A list of lists/tuples repeats the option, one line per entry.
    if isinstance(value, (list, tuple)) and value and all(
        isinstance(v, (list, tuple, np.ndarray)) for v in value
    ):
        return [f"{key} {_fmt(v)}" for v in value]
    return [f"{key} {_fmt(value)}"]


def _floats(value):
    """`umu`/`phi` as given (scalar, list or "a b" string) -> list of floats."""
    if value is None or value is False:
        return []
    return [float(x) for x in _fmt(value).split()]


def _output_user(options):
    """The output_user token list actually sent to uvspec.

    Uses the caller's output_user if given, otherwise everything uvspec would
    print by default (plus `uu` when `umu` is set). A level column is always
    added, and a wavelength column unless output_process sums over wavelength,
    so every row says which level and band it belongs to.
    """
    user = options.get("output_user")
    if user:
        tokens = _fmt(user).split()
    else:
        tokens = ["edir", "edn", "eup", "uavgdir", "uavgdn", "uavgup"]
        if _floats(options.get("umu")):
            tokens.append("uu")
    if not _LEVEL_TOKENS & set(tokens):
        tokens.insert(1 if tokens and tokens[0] in _WAVE_TOKENS else 0, "zout")
    if (not _WAVE_TOKENS & set(tokens)
            and str(options.get("output_process")) not in ("sum", "integrate")):
        tokens.insert(0, "lambda")
    return tokens


def _unit_hint(options):
    """Best-effort unit label. Says so when it cannot tell."""
    quantity = str(options.get("output_quantity") or "")
    if quantity in ("transmittance", "reflectivity"):
        return "dimensionless"
    if quantity == "brightness":
        return "K (brightness temperature)"
    if str(options.get("source")).split() != ["solar"]:
        return "set by the source file / thermal source - see the libRadtran manual"
    model = str(options.get("mol_abs_param") or "").split()
    process = str(options.get("output_process") or "")
    if model and model[0] in _BAND_MODELS:
        return "W/m2 per band (radiance W/(m2 sr) per band); output_process sum -> broadband W/m2"
    if process == "integrate":
        return "mW/m2 (radiance mW/(m2 sr))"
    if process == "sum":
        return "sum of mW/(m2 nm) values over wavelength"
    return "mW/(m2 nm) (radiance mW/(m2 nm sr))"


def build_input(extra_lines=None, **options):
    """Return the uvspec input text for `options` (see module docstring)."""
    merged = {**DEFAULTS, **options}
    if merged.get("verbose"):
        merged["quiet"] = None             # verbose and quiet contradict each other

    umu = _floats(merged.get("umu"))
    if any(not -1 <= u <= 1 or u == 0 for u in umu):
        raise ValueError(f"umu must be in [-1, 1] and non-zero, got {umu}")
    if umu != sorted(umu):
        # DISORT wants ascending umu; the parser also labels radiance columns in
        # the order given, so an unsorted list would mislabel them.
        raise ValueError(f"umu must be ascending, got {umu}")

    merged["output_user"] = _output_user(merged)
    text = [line for key, value in merged.items() for line in _lines(key, value)]
    text += list(extra_lines or [])
    return "\n".join(text) + "\n"


def parse_output(stdout, output_user, umu=(), phi=()):
    """Parse uvspec stdout produced with `output_user` into a DataFrame.

    One row per (wavelength, level), with one column per output_user token
    named as in the manual (`lambda`, `zout`, `edir`, ...). uvspec loops over
    wavelength, then level, so every row also carries its own `lambda`/`zout`.

    Radiance (`uu`) has one value per (umu, phi), so with it the frame is long:
    one row per (wavelength, level, umu, phi), with the radiance in `uu` and
    the flux columns repeated on each angle's row. Filter on one angle,
    e.g. `df[(df.umu == -0.5) & (df.phi == 0)]`, before summing fluxes.
    """
    tokens = _fmt(output_user).split()
    umu = list(umu)
    phi = list(phi) or [0.0]               # umu without phi -> one radiance at phi=0
    if "uu" in tokens and not umu:
        raise ValueError("output_user `uu` needs `umu` to be set")
    width = {"uu": len(umu) * len(phi), "spher_alb": len(umu)}
    ncol = sum(width.get(t, 1) for t in tokens)

    rows = []
    for line in stdout.splitlines():
        parts = line.split()
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue                       # warnings / headers
        if not vals:
            continue
        if len(vals) != ncol:
            raise ValueError(
                f"uvspec printed a row of {len(vals)} numbers, expected {ncol} for "
                f"output_user {' '.join(tokens)!r} with {len(umu)} umu x {len(phi)} phi. "
                f"Offending line: {line.strip()!r}"
            )
        rows.append(vals)
    if not rows:
        raise ValueError(f"no output rows in uvspec stdout:\n{stdout[:2000]}")
    arr = np.array(rows)

    scalar, blocks, i = {}, {}, 0
    for t in tokens:
        w = width.get(t, 1)
        if t in width:
            blocks[t] = arr[:, i:i + w]
        else:
            scalar[t] = arr[:, i]
        i += w

    df = pd.DataFrame(scalar)
    if "uu" not in blocks and "spher_alb" not in blocks:
        return df

    # Long format. uvspec writes uu umu-major, phi-minor.
    n, nu, nphi = len(arr), len(umu), len(phi)
    has_uu = "uu" in blocks
    reps = nu * nphi if has_uu else nu
    long = df.loc[df.index.repeat(reps)].reset_index(drop=True)
    long.insert(len(scalar), "umu", np.tile(np.repeat(umu, nphi if has_uu else 1), n))
    if has_uu:
        long.insert(len(scalar) + 1, "phi", np.tile(phi, nu * n))
        long["uu"] = blocks["uu"].reshape(-1)
    if "spher_alb" in blocks:
        sa = blocks["spher_alb"]
        long["spher_alb"] = np.repeat(sa, nphi, axis=1).reshape(-1) if has_uu else sa.reshape(-1)
    return long


def run(out=None, extra_lines=None, **options):
    """Run uvspec with `options` and return the parsed DataFrame.

    out          : optional path; if given, the frame is also written there as
                   parquet (parent directories are created).
    extra_lines  : raw input lines appended verbatim, e.g. copied from the manual.
    **options    : any uvspec option, e.g. sza=30, zout=[0, "toa"].

    `df.attrs` (kept in the parquet file) holds the input deck, the options,
    the output_user tokens and a unit hint.
    """
    deck = build_input(extra_lines=extra_lines, **options)
    proc = subprocess.run([str(UVSPEC)], input=deck, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"uvspec failed:\n{proc.stderr}\n--- INPUT ---\n{deck}")

    merged = {**DEFAULTS, **options}
    tokens = _output_user(merged)
    try:
        df = parse_output(proc.stdout, tokens,
                          umu=_floats(merged.get("umu")), phi=_floats(merged.get("phi")))
    except ValueError as e:
        raise ValueError(f"{e}\n--- STDERR ---\n{proc.stderr[-2000:]}\n--- INPUT ---\n{deck}") from None

    df.attrs = {
        "input": deck,
        "options": json.dumps(options, default=lambda v: v.tolist()
                              if hasattr(v, "tolist") else str(v)),
        "output_user": " ".join(tokens),
        "units": _unit_hint(merged),
    }
    if out is not None:
        save(df, out)
    return df


def save(df, path):
    """Write `df` (and its attrs) to parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load(path):
    """Read a parquet file written by `run`/`save`; `df.attrs` is restored."""
    return pd.read_parquet(path)
