"""rad_family_v2.py - CPT families for radiology assigned BY RULE from the code number (modality), not from data.

Why: the teammate's mapper (add_features.cpt_family) has two radiology families - RADIOLOGY_ADVANCED_IMAGING
(his MRI/CT/PET/nuclear ranges) and RADIOLOGY_OTHER. Codes his ranges miss (e.g. 76497 unlisted CT, 76380 limited
CT, 76390-1 MR spectroscopy/elastography, 75580 FFR-CT) fall into RADIOLOGY_OTHER, so an UNKNOWN code of that kind
inherits the X-ray/ultrasound PA rate. This module gives every code in 70010-79999 a modality from the CPT section
layout, and family = ADVANCED if the modality is CT / MR / PET / NUC (or 3D post-processing of them), else OTHER. Payer-independent: payer
differences still come from the family x payer history.

  - Inside 70010-79999: family from MODALITY_RANGES. Codes no range covers keep his family (and are listed by
    family_rule_check.py so the table can be completed).
  - Outside 70010-79999: his family, unchanged (Category III / HCPCS imaging is a separate, later step).
  - Family NAMES stay his two names, so snapshots and the model's history features keep the same meaning.

MODALITY_RANGES is a DRAFT from the CPT radiology section layout - a coder must review it before production use.
His code is NOT edited: patch() swaps add_features.cpt_family in memory, for the running process only.

  import rad_family_v2 as rf; rf.patch("<folder that holds shared_code/>")
"""
import os
import sys

ADVANCED, OTHER = "RADIOLOGY_ADVANCED_IMAGING", "RADIOLOGY_OTHER"
ADVANCED_MODALITIES = {"CT", "MR", "PET", "NUC", "POSTPROC"}   # POSTPROC = 3D rendering of CT/MR images (76376-7)
LO, HI = 70010, 79999

# (first, last, modality, what) - FIRST MATCH WINS, so specific ranges come before the block they sit in.
MODALITY_RANGES = [
    # ---- head & neck 70010-70559
    (70336, 70336, "MR", "TMJ MRI"),
    (70450, 70498, "CT", "head / neck CT, CTA"),
    (70540, 70559, "MR", "head / neck MRI, MRA"),
    (70010, 70015, "FLUORO", "myelography / cisternography"),
    (70030, 70390, "XRAY", "head / neck radiography, sialography"),
    # ---- chest 71045-71555
    (71250, 71275, "CT", "chest CT, CTA, low-dose screening"),
    (71550, 71555, "MR", "chest MRI, MRA"),
    (71045, 71130, "XRAY", "chest radiography"),
    # ---- spine & pelvis 72020-72295
    (72125, 72133, "CT", "spine CT"),
    (72141, 72159, "MR", "spine MRI, MRA"),
    (72191, 72194, "CT", "pelvis CT, CTA"),
    (72195, 72198, "MR", "pelvis MRI, MRA"),
    (72240, 72295, "FLUORO", "myelography, epidurography, discography"),
    (72020, 72220, "XRAY", "spine / pelvis radiography"),
    # ---- upper extremity 73000-73225
    (73200, 73206, "CT", "upper extremity CT, CTA"),
    (73218, 73225, "MR", "upper extremity MRI, MRA"),
    (73000, 73199, "XRAY", "upper extremity radiography, arthrography"),
    # ---- lower extremity 73501-73725
    (73700, 73706, "CT", "lower extremity CT, CTA"),
    (73718, 73725, "MR", "lower extremity MRI, MRA"),
    (73501, 73699, "XRAY", "lower extremity radiography, arthrography"),
    # ---- abdomen, GI, urinary, gynecology/obstetrics 74018-74775
    (74150, 74178, "CT", "abdomen (+pelvis) CT, CTA"),
    (74181, 74185, "MR", "abdomen MRI, MRA"),
    (74261, 74263, "CT", "CT colonography"),
    (74712, 74713, "MR", "fetal MRI"),
    (74018, 74022, "XRAY", "abdomen radiography"),
    (74190, 74775, "FLUORO", "GI / urinary / gyn contrast studies"),
    # ---- heart 75557-75580
    (75557, 75565, "MR", "cardiac MRI"),
    (75571, 75580, "CT", "cardiac CT, coronary CTA, CT-FFR"),
    # ---- vascular 75600-75989
    (75635, 75635, "CT", "CTA aorto-iliofemoral"),
    (75600, 75989, "IR", "angiography / interventional"),
    # ---- other diagnostic radiology 76000-76499 (unlisted codes keep their modality)
    (76376, 76377, "POSTPROC", "3D rendering of CT/MR/US"),
    (76380, 76380, "CT", "CT limited / follow-up"),
    (76390, 76391, "MR", "MR spectroscopy, MR elastography"),
    (76496, 76496, "FLUORO", "unlisted fluoroscopic procedure"),
    (76497, 76497, "CT", "unlisted CT procedure"),
    (76498, 76498, "MR", "unlisted MR procedure"),
    (76499, 76499, "XRAY", "unlisted diagnostic radiographic procedure"),
    (76000, 76495, "FLUORO", "fluoroscopy, other radiography"),
    # ---- ultrasound 76506-76999
    (76506, 76999, "US", "diagnostic ultrasound (incl. guidance, elastography, unlisted)"),
    # ---- guidance, breast, bone/joint 77001-77092
    (77011, 77014, "CT", "CT guidance"),
    (77021, 77022, "MR", "MR guidance"),
    (77001, 77003, "FLUORO", "fluoroscopic guidance"),
    (77046, 77049, "MR", "breast MRI"),
    (77053, 77067, "MAMMO", "mammography, galactography"),
    (77084, 77084, "MR", "bone marrow MRI"),
    (77078, 77078, "BONE_DENSITY", "CT bone density (QCT) - review: CT, but rarely PA"),
    (77080, 77086, "BONE_DENSITY", "DXA bone density"),
    (77071, 77077, "XRAY", "bone / joint radiography"),
    # ---- radiation oncology 77261-77799
    (77261, 77799, "RADONC", "radiation oncology"),
    # ---- nuclear medicine 78012-79999 (PET is nuclear too; therapy separate)
    (78429, 78434, "PET", "cardiac PET"), (78459, 78459, "PET", "cardiac PET"), (78491, 78492, "PET", "cardiac PET"),
    (78608, 78609, "PET", "brain PET"), (78811, 78816, "PET", "PET / PET-CT"),
    (78012, 78999, "NUC", "diagnostic nuclear medicine (incl. SPECT, unlisted)"),
    (79005, 79999, "NUC_THERAPY", "radiopharmaceutical therapy"),
]


def _num(cpt):
    c = str(cpt).strip().upper()
    if c.endswith(".0"):
        c = c[:-2]
    return int(c) if c.isdigit() and len(c) == 5 else None


def modality(cpt):
    """(modality, description) for a 70010-79999 code; (None, None) if outside the range or not covered"""
    n = _num(cpt)
    if n is None or not LO <= n <= HI:
        return None, None
    for lo, hi, mod, what in MODALITY_RANGES:
        if lo <= n <= hi:
            return mod, what
    return None, None


def family_rule(cpt, his_family):
    """rule family for one code: by modality inside 70010-79999, his family otherwise / if not covered"""
    mod, _ = modality(cpt)
    if mod is None:
        return his_family
    return ADVANCED if mod in ADVANCED_MODALITIES else OTHER


_state = {}


def patch(bo_code=None):
    """swap add_features.cpt_family for the rule version (idempotent); returns the module"""
    if bo_code:
        sys.path.insert(0, os.path.abspath(bo_code))
    from shared_code import add_features as af
    if getattr(af.cpt_family, "_rad_v2", False):
        return af
    orig = af.cpt_family

    def cpt_family_rule(c, *args, **kw):
        return family_rule(c, orig(c, *args, **kw))

    cpt_family_rule._rad_v2 = True
    af.cpt_family = cpt_family_rule
    _state["orig"] = orig
    assert af.cpt_family("76497") == ADVANCED and af.cpt_family("71046") == OTHER
    print("rad_family_v2: modality-rule families active for CPT 70010-79999", flush=True)
    return af
