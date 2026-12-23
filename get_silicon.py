import numpy as np
import pandas as pd
from pathlib import Path

_CORNER_FILE = Path(__file__).resolve().with_name('cornerCoords_SN-C1.dat')
c1_corners = pd.read_csv(_CORNER_FILE, sep=r'\s+')
c1_field_center_ra = 54.2743
c1_field_center_dec = -27.1116

def get_ccd_deg_offsets(df):
    ccd_ra_centers = {}
    ccd_dec_centers = {}
    for ccd in range(1,63):
        ww = df['CCD'] == ccd
        ccd_ra_centers[ccd] = -1*(np.mean(df['RA'][ww].to_numpy()) - c1_field_center_ra)
        ccd_dec_centers[ccd] = -1*(np.mean(df['Dec'][ww].to_numpy()) - c1_field_center_dec)
    return ccd_ra_centers,ccd_dec_centers

# Offsets in RA/Dec degrees at the C1 declination (-27.1) only. Use field_center() for pointings.
raoff,decoff = get_ccd_deg_offsets(c1_corners)


def tangent_offsets(center_ra, center_dec, ra, dec):
    """East and north offsets (arcsec) of a position from the field center, in the tangent plane.

    The CCD footprint is fixed in this plane. In RA degrees it is not: it widens as 1/cos(dec).
    """
    dra = np.deg2rad(np.asarray(ra, dtype=float) - center_ra)
    dec, dec0 = np.deg2rad(np.asarray(dec, dtype=float)), np.deg2rad(center_dec)
    scale = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    # A position 90 deg or more away has no place in the tangent plane.
    scale = np.where(scale > 0, scale, np.nan)
    east = np.cos(dec) * np.sin(dra) / scale
    north = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / scale
    return np.rad2deg(east) * 3600.0, np.rad2deg(north) * 3600.0


def _ccd_footprints(df):
    """East and north limits (arcsec) of each CCD, from the measured corners of the C1 field."""
    footprints = {}
    for ccd in range(1, 63):
        ww = df['CCD'] == ccd
        east, north = tangent_offsets(c1_field_center_ra, c1_field_center_dec, df['RA'][ww], df['Dec'][ww])
        footprints[ccd] = (east.min(), east.max(), north.min(), north.max())
    return footprints


footprints = _ccd_footprints(c1_corners)


def field_center(ra, dec, ccd):
    """Field center (deg) that puts a position on the center of a CCD, at any declination."""
    east_min, east_max, north_min, north_max = footprints[int(ccd)]
    east, north = (east_min + east_max) / 2, (north_min + north_max) / 2
    center_ra, center_dec = float(ra), float(dec) - north / 3600.0
    for _ in range(50):
        if not abs(center_dec) < 89.0:
            break
        got_east, got_north = tangent_offsets(center_ra, center_dec, ra, dec)
        if np.hypot(got_east - east, got_north - north) < 1e-3:
            return center_ra % 360.0, center_dec
        center_ra += (got_east - east) / 3600.0 / np.cos(np.deg2rad(center_dec))
        center_dec += (got_north - north) / 3600.0
    raise ValueError(f'no field center puts Dec {float(dec):.3f} on CCD {int(ccd)}')


def get_field_center_for_target_on_specific_ccd(
    ras,
    decs,
    ccds,
    extra_offset_in_arcsec=50,
    seed=None,
):
    """Return field centers that place each target near its requested CCD center.

    The extra displacement is sampled uniformly by area inside a circle with
    radius ``extra_offset_in_arcsec``.  The previous implementation selected
    only +/- the requested offset on each axis, which restricted targets to
    four corners of a square.

    Parameters
    ----------
    ras, decs : array-like
        Target sky coordinates in degrees.
    ccds : array-like
        Requested DECam CCD numbers (1--62).
    extra_offset_in_arcsec : float, optional
        Radius of the circular displacement region, in arcseconds.
    seed : int or None, optional
        Seed for reproducible pointings.  With ``None``, fresh random offsets
        are generated on each call.
    """
    ras = np.asarray(ras, dtype=float)
    decs = np.asarray(decs, dtype=float)
    ccds = np.asarray(ccds, dtype=int)

    if not (ras.ndim == decs.ndim == ccds.ndim == 1):
        raise ValueError('ras, decs, and ccds must be one-dimensional')
    if not (len(ras) == len(decs) == len(ccds)):
        raise ValueError('ras, decs, and ccds must have the same length')
    if not np.isfinite(extra_offset_in_arcsec) or extra_offset_in_arcsec < 0:
        raise ValueError('extra_offset_in_arcsec must be a finite non-negative value')

    invalid_ccds = sorted(set(ccds) - set(footprints))
    if invalid_ccds:
        raise ValueError(f'CCD numbers must be between 1 and 62; got {invalid_ccds}')

    nominal = np.array([field_center(ra, dec, ccd) for ra, dec, ccd in zip(ras, decs, ccds)]).reshape(-1, 2)
    nominal_field_ras, nominal_field_decs = nominal[:, 0], nominal[:, 1]

    rng = np.random.default_rng(seed)
    radii_arcsec = extra_offset_in_arcsec * np.sqrt(rng.random(len(ras)))
    position_angles = rng.uniform(0.0, 2.0 * np.pi, len(ras))
    east_offsets_arcsec = radii_arcsec * np.cos(position_angles)
    north_offsets_arcsec = radii_arcsec * np.sin(position_angles)

    cos_dec = np.cos(np.deg2rad(nominal_field_decs))
    if np.any(np.isclose(cos_dec, 0.0)):
        raise ValueError('cannot convert an east-west offset at a celestial pole')

    field_cen_ras = nominal_field_ras + east_offsets_arcsec / (3600.0 * cos_dec)
    field_cen_decs = nominal_field_decs + north_offsets_arcsec / 3600.0
    return field_cen_ras % 360.0, field_cen_decs
        

def is_on_silicon(RApoints,DECpoints,RAcands,DECcands):
    """CCD under each position (NaN in a gap) and its distance to the nearest east-west and north-south edge, in arcsec on the sky."""
    ccds = []
    raminarcsecs = []
    decminarcsecs = []
    for RApoint,DECpoint,RAcand,DECcand in zip(RApoints,DECpoints,RAcands,DECcands):
        found = np.nan
        raminarcsec = np.nan
        decminarcsec = np.nan
        east, north = tangent_offsets(RApoint, DECpoint, RAcand, DECcand)
        for ccd, (east_min, east_max, north_min, north_max) in footprints.items():
            if east_min < east < east_max and north_min < north < north_max:
                found = ccd
                raminarcsec = float(min(east_max - east, east - east_min))
                decminarcsec = float(min(north_max - north, north - north_min))

        ccds.append(found)
        raminarcsecs.append(raminarcsec)
        decminarcsecs.append(decminarcsec)
    return np.array(ccds),np.array(raminarcsecs),np.array(decminarcsecs)
