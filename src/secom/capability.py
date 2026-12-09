import numpy as np

from secom.spc import D2


def capability(values, lsl, usl):
    """Return Cp, Cpk (short-term sigma) and Pp, Ppk (overall sigma) for spec limits lsl and usl."""
    if lsl >= usl:
        raise ValueError(f"lsl must be below usl, got lsl={lsl}, usl={usl}")

    mean = values.mean()
    short_sigma = np.abs(np.diff(values)).mean() / D2
    overall_sigma = np.std(values, ddof=1)

    def index(sigma):
        spread = (usl - lsl) / (6 * sigma)
        nearer_wall = min(usl - mean, mean - lsl) / (3 * sigma)
        return spread, nearer_wall

    cp, cpk = index(short_sigma)
    pp, ppk = index(overall_sigma)
    return {"cp": cp, "cpk": cpk, "pp": pp, "ppk": ppk}


def proxy_spec_limits(reference, k=4):
    """Proxy spec limits from a reference period: mean ± k × overall sigma."""
    mean = reference.mean()
    sigma = np.std(reference, ddof=1)
    return {"lsl": mean - k * sigma, "usl": mean + k * sigma}