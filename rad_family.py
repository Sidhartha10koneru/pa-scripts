"""rad_family.py - 'current_plus' CPT families: the teammate's cpt_family, with CT/MR-based codes that his
ADVANCED_IMAGING_RANGES miss moved from RADIOLOGY_OTHER to RADIOLOGY_ADVANCED_IMAGING.

Chosen by tools/family_audit.py (leave-one-CPT-out, Jan 2025 - Apr 2026): current_plus beat current on every
measure (mae_cpt 0.0165 vs 0.0177, PA-heavy error 0.094 vs 0.099, hidden PA lines 3,271 vs 3,883).

His code is NOT edited: patch() replaces add_features.cpt_family in memory only, for the process that calls it.
load_cpt looks the function up at call time, so every later load_cpt call (training history, snapshots,
scoring) uses the amended families.

  import rad_family; rad_family.patch("<folder that holds shared_code/>")
"""
import os
import sys

EXTRA_ADVANCED = [(75580, 75580),   # coronary FFR from CT angiography data (CT heart)        - verify
                  (76376, 76377),   # 3D rendering of CT / MR / US images
                  (74261, 74263),   # CT colonography
                  (77011, 77014),   # CT guidance
                  (77021, 77022)]   # MR guidance
OTHER, ADVANCED = "RADIOLOGY_OTHER", "RADIOLOGY_ADVANCED_IMAGING"
_state = {}


def is_extra(cpt):
    c = str(cpt).strip()
    return c.isdigit() and any(lo <= int(c) <= hi for lo, hi in EXTRA_ADVANCED)


def patch(bo_code=None):
    """swap add_features.cpt_family for the current_plus version (idempotent); returns the module"""
    if bo_code:
        sys.path.insert(0, os.path.abspath(bo_code))
    from shared_code import add_features as af
    if getattr(af.cpt_family, "_rad_plus", False):
        return af
    orig = af.cpt_family

    def cpt_family_plus(c, *args, **kw):
        fam = orig(c, *args, **kw)
        return ADVANCED if fam == OTHER and is_extra(c) else fam

    cpt_family_plus._rad_plus = True
    af.cpt_family = cpt_family_plus
    _state["orig"] = orig
    # self-check: a moved code changes family, an untouched one does not
    assert af.cpt_family("76377") == ADVANCED, af.cpt_family("76377")
    assert af.cpt_family("71046") == orig("71046")
    print(f"rad_family: current_plus active ({len(EXTRA_ADVANCED)} ranges moved to {ADVANCED})", flush=True)
    return af
