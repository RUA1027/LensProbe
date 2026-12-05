"""Physical constants of the OmniLens++ / AODLibpro aberration-descriptor tables.

Everything the rest of the package assumes about the on-disk LensLib lives here,
so that a single place has to change if the released data differs.

Table layout
------------
``psf_sfr/<lens>.pth`` stores a float tensor of shape ``[N_FIELD, N_ANGLE, N_FEAT]``:

* axis 0 -- ``N_FIELD`` normalised radial fields of view, index 0 = optical axis
  (image centre), index ``N_FIELD-1`` = image corner.
* axis 1 -- ``N_ANGLE`` azimuth bins covering 360 deg of the image plane.
* axis 2 -- ``N_FEAT = N_SFR + N_TAIL`` descriptor dims.

**The SFR dims are stored two-sided.**  OmniLens++ describes ``N_p = n_p + 3``
with ``n_p`` the sampling resolution of the SFR curve, which reads naturally as
"64 MTF samples from DC to Nyquist plus three widths".  Measuring the released
tensors says otherwise:

* the mean of dims 0..63 over all (field, angle) is symmetric about index 31/32
  to 4 decimal places, peaking there at 0.9996 and falling to 0.1905 at both
  ends;
* folding the two halves together (``fold_sfr``) yields a curve that starts at
  0.9996 and is non-increasing 93 % of the time -- i.e. a textbook MTF.

So index 31/32 is DC and the axis runs -Nyquist .. +Nyquist.  ``fold_sfr``
averages the halves at load time, and everything downstream works on the
canonical **one-sided** curve of ``N_SFR // 2`` samples spanning [0, 0.5]
cycles/pixel.  ``data.sfr_layout`` selects the convention.

The trailing ``N_TAIL = 3`` dims are per-channel (R, G, B) and take values in
roughly [0, 0.21].  They correlate only weakly (r = 0.34) with a directly
measured PSF FWHM, so this project treats them as an **opaque per-channel
chromatic descriptor** and reports their error in native units rather than
claiming they are widths in pixels.

Every one of these statements is re-checked by ``python -m lensprobe.cli probe``
on whatever data is actually present.
"""

from __future__ import annotations

# --- table geometry ---------------------------------------------------------
N_FIELD = 64
N_ANGLE = 48
N_FEAT = 67

# --- descriptor semantics ---------------------------------------------------
N_SFR = 64  # leading dims: two-sided MTF profile, -Nyquist .. +Nyquist
N_FWHM = 3  # trailing dims: per-channel (R, G, B) chromatic descriptor

#: canonical one-sided length after folding a two-sided profile
N_SFR_FOLDED = N_SFR // 2

SFR_SLICE = slice(0, N_SFR)
FWHM_SLICE = slice(N_SFR, N_SFR + N_FWHM)

# --- source image geometry (MixLib "hybrid" renders) ------------------------
IMG_H = 1280
IMG_W = 1920

# --- on-disk layout ---------------------------------------------------------
# AODLibpro_lens/Train/{psf,psf_sfr,ill,distort}
LENS_SUBDIRS = ("psf_sfr", "psf", "ill", "distort")
# MixLib_32401l40i/hybrid/{ab,gt,label}
MIXLIB_SUBDIRS = ("ab", "gt", "label")

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

__all__ = [
    "N_FIELD",
    "N_ANGLE",
    "N_FEAT",
    "N_SFR",
    "N_SFR_FOLDED",
    "N_FWHM",
    "SFR_SLICE",
    "FWHM_SLICE",
    "IMG_H",
    "IMG_W",
    "LENS_SUBDIRS",
    "MIXLIB_SUBDIRS",
    "IMAGE_SUFFIXES",
]
