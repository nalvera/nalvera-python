"""A small threaded stand-in for the Nalvera.AI /api/v1 server.

It follows the real server's answers (Platform backend/routes/api_v1.py and
the upload protocol of backend/routes/uploads.py) closely enough to test the
package: resumable uploads with offsets, checksums and Upload-Complete,
every error shape `{"detail", "code", ...}`, idempotent task submits, queue
positions that change between polls, a rejected scan, result downloads, the
estimate by `shape`, the budget `free` (`no_free_tasks`), `cancel_requested`,
`GET /tasks?name=`, encrypted (NVLT) uploads with the account's
`encryption_required` switch, and the radiomic features of a task (asked for
with it or once it is done, paid beside it, computed after it).

Faults are scripted with ``inject()``: a fixed answer (status, body,
headers), a dropped connection, or a body cut short, before or after the
request is handled. Every request is logged in ``requests`` for assertions.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
GZIP_MAGIC = b"\x1f\x8b"
NVLT_MAGIC = b"NVLT"
_IDEMPOTENCY_RX = re.compile(r"[A-Za-z0-9_-]{1,80}")
_LABEL_RX = re.compile(r"[A-Za-z0-9 ._-]{1,60}")
_LAB_RX = re.compile(r"lab:([1-9][0-9]{0,17})")

# Radiomic features: Platform backend/radiomics.py (PRICE_CREDITS, SETS, IMAGE).
RADIOMICS_CREDITS = {"basic": 1.0, "full": 2.0}
RADIOMICS_SETS = tuple(RADIOMICS_CREDITS)
RADIOMICS_IMAGE = "nalvera_radiomics_v1"
RADIOMICS_KEYS = ("original_shape_MeshVolume", "original_shape_Sphericity",
                  "original_firstorder_Mean", "original_glcm_JointEntropy")


def _base62(number: int, width: int) -> str:
    digits = []
    while number:
        number, rem = divmod(number, 62)
        digits.append(ALPHABET[rem])
    return "".join(reversed(digits)).rjust(width, "0")


def make_key() -> str:
    """A well-formed key, built the way backend/api_keys.py builds one
    (independently of the package's own code)."""
    body = "nvk_" + "".join(secrets.choice(ALPHABET) for _ in range(51))
    return body + _base62(zlib.crc32(body.encode("ascii")), 6)


@dataclass
class Fault:
    method: str
    path: str                      # a substring of the path
    status: Optional[int] = None
    body: Any = None
    headers: Dict[str, str] = field(default_factory=dict)
    drop: bool = False             # close the connection without answering
    after: bool = False            # handle the request first, then apply the fault
    truncate: bool = False         # (with after) announce the whole body, send half, close
    times: int = 1
    skip: int = 0                  # let this many matching requests through first


def error_body(code: str, detail: Optional[str] = None, **extra: Any) -> Dict[str, Any]:
    return {"detail": detail or f"server text for {code}", "code": code, **extra}


DEFAULT_MODELS: List[Dict[str, Any]] = [
    {"id": "totalsegmentator_ct", "name": "TotalSegmentator CT", "version": "3.1.0-pre",
     "modality": ["CT"], "type": "img3-seg3", "generative": False, "needs_scan": True,
     "price_eur_per_mvoxel": 0.006,
     "tasks": [
         {"id": "total", "name": "Total: full body", "default": True, "modality": ["CT"],
          "price_eur_per_mvoxel": 0.006, "needs_text": False, "generation": None},
         {"id": "lung_vessels", "name": "Lung vessels", "default": False, "modality": ["CT"],
          "price_eur_per_mvoxel": 0.006, "needs_text": False, "generation": None},
     ]},
    {"id": "merlin", "name": "Merlin", "version": "1", "modality": ["CT"], "type": "img3-txt",
     "generative": False, "needs_scan": True, "price_eur_per_mvoxel": 0.01,
     "tasks": [{"id": "contrastive", "name": "Contrastive", "default": True, "modality": ["CT"],
                "price_eur_per_mvoxel": 0.01, "needs_text": True, "generation": None}]},
    {"id": "nv_generate_ctmr", "name": "NV-Generate", "version": "2", "modality": [],
     "type": "img3-img3", "generative": True, "needs_scan": False, "price_eur_per_mvoxel": 0.01,
     "tasks": [
         {"id": "rflow-ct", "name": "CT", "default": True, "modality": ["CT"],
          "price_eur_per_mvoxel": 0.01, "needs_text": False,
          "generation": {"xy_sizes": [256, 384, 512], "z_sizes": [128, 256],
                         "spacing_mm": {"min": 0.5, "max": 5.0},
                         "modes": ["image-only", "image-mask"],
                         "rules": ["output_size is [X, Y, Z] with X equal to Y"],
                         "defaults": {"num_output_samples": 1, "seed": 0}}},
         {"id": "rflow-mr-brain", "name": "MR brain", "default": False, "modality": ["MR"],
          "price_eur_per_mvoxel": 0.01, "needs_text": False,
          "generation": {"modes": ["image-only", "cross-contrast"], "contrasts": ["t1", "t2"]}},
     ]},
]

# Each GET of a task moves it one step along its script.
DEFAULT_SCRIPT: List[Tuple[str, Optional[int]]] = [
    ("queued", 3), ("queued", 2), ("queued", 1), ("processing", None), ("completed", None)]

# ── The live catalog (``use_catalog()``), for the examples ────────────────────
# Platform models/catalog/registry/*.json as GET /api/v1/models lists them
# (backend/routes/api_v1.py::_model_public): (model id, name, version,
# modality, type, tasks); a task is (id, name, default, its own modality or
# None, price in EUR per million voxels, the result file's extension).
CATALOG: List[Tuple[str, str, str, str, str, List[Tuple[str, str, bool, Optional[str],
                                                         float, str]]]] = [
    ("totalsegmentator_ct", "TotalSegmentator CT", "3.1.0-pre", "CT", "img3-seg3", [
        ("total", "Whole body", True, None, 0.012, ".nii.gz"),
        ("lung_vessels", "Lung vessels & airways", False, None, 0.01, ".nii.gz"),
        ("body", "Body outline", False, None, 0.01, ".nii.gz"),
        ("cerebral_bleed", "Cerebral bleed", False, None, 0.01, ".nii.gz"),
        ("hip_implant", "Hip implant", False, None, 0.012, ".nii.gz"),
        ("pleural_pericard_effusion", "Pleural / pericardial effusion", False, None, 0.01,
         ".nii.gz"),
        ("head_glands_cavities", "Head glands & cavities", False, None, 0.01, ".nii.gz"),
        ("head_muscles", "Head muscles", False, None, 0.01, ".nii.gz"),
        ("headneck_bones_vessels", "Head/neck bones & vessels", False, None, 0.01, ".nii.gz"),
        ("headneck_muscles", "Head/neck muscles", False, None, 0.01, ".nii.gz"),
        ("liver_vessels", "Liver vessels & tumor", False, None, 0.01, ".nii.gz"),
        ("oculomotor_muscles", "Oculomotor muscles", False, None, 0.01, ".nii.gz"),
        ("lung_nodules", "Lung nodules", False, None, 0.01, ".nii.gz"),
        ("kidney_cysts", "Kidney cysts", False, None, 0.01, ".nii.gz"),
        ("breasts", "Breasts", False, None, 0.01, ".nii.gz"),
        ("liver_segments", "Liver segments (Couinaud)", False, None, 0.01, ".nii.gz"),
        ("craniofacial_structures", "Craniofacial structures", False, None, 0.01, ".nii.gz"),
        ("abdominal_muscles", "Abdominal muscles", False, None, 0.012, ".nii.gz"),
        ("teeth", "Teeth", False, None, 0.01, ".nii.gz"),
        ("trunk_cavities", "Trunk cavities", False, None, 0.01, ".nii.gz"),
        ("ventricle_parts", "Cerebral ventricle parts", False, None, 0.01, ".nii.gz"),
        ("liver_lesions", "Liver lesions", False, None, 0.01, ".nii.gz"),
        ("vertebrae_pp", "Vertebral bodies", False, "CT", 0.01, ".nii.gz"),
        ("vertebrae_pp_refined", "Vertebral bodies (refined borders)", False,
         "CT", 0.012, ".nii.gz"),
    ]),
    ("totalsegmentator_mr", "TotalSegmentator MRI", "3.1.0-pre", "MRI", "img3-seg3", [
        ("total_mr", "Whole body", True, None, 0.012, ".nii.gz"),
        ("body_mr", "Body outline", False, None, 0.012, ".nii.gz"),
        ("vertebrae_mr", "Vertebrae", False, None, 0.01, ".nii.gz"),
        ("liver_segments_mr", "Liver segments", False, None, 0.01, ".nii.gz"),
        ("liver_lesions_mr", "Liver lesions", False, None, 0.01, ".nii.gz"),
    ]),
    ("moose_v3_clinical", "MOOSE CT", "3.1.5", "CT", "img3-seg3", [
        ("clin_ct_organs", "Organs", True, None, 0.01, ".nii.gz"),
        ("clin_ct_body", "Body outline", False, None, 0.01, ".nii.gz"),
        ("clin_ct_cardiac", "Cardiac & great vessels", False, None, 0.01, ".nii.gz"),
        ("clin_ct_digestive", "Digestive tract", False, None, 0.01, ".nii.gz"),
        ("clin_ct_lungs", "Lung lobes", False, None, 0.01, ".nii.gz"),
        ("clin_ct_muscles", "Trunk & hip muscles", False, None, 0.01, ".nii.gz"),
        ("clin_ct_peripheral_bones", "Peripheral bones", False, None, 0.01, ".nii.gz"),
        ("clin_ct_ribs", "Ribs & sternum", False, None, 0.01, ".nii.gz"),
        ("clin_ct_vertebrae", "Vertebrae & pelvis", False, None, 0.01, ".nii.gz"),
        ("clin_ct_body_composition", "Body composition", False, None, 0.01, ".nii.gz"),
    ]),
    ("nv_segment_ct", "NV-Segment-CT", "0.6.0", "CT", "img3-seg3", [
        ("everything", "Whole body", True, None, 0.01, ".nii.gz"),
        ("airway", "Airway", False, None, 0.01, ".nii.gz"),
        ("liver_vessels", "Liver vessels", False, None, 0.01, ".nii.gz"),
    ]),
    ("mrsegmentator", "MRSegmentator", "2.0.0", "MRI", "img3-seg3", [
        ("anatomy", "Anatomy (MRI)", True, "MRI", 0.01, ".nii.gz"),
        ("anatomy_ct", "Anatomy (CT)", False, "CT", 0.01, ".nii.gz"),
        ("body_comp", "Body composition", False, "MRI", 0.01, ".nii.gz"),
    ]),
    ("fennecseg", "FennecSeg", "0.3.1", "CT", "img3-seg3", [
        ("abdomen", "Abdominal organs", True, "CT", 0.006, ".nii.gz"),
        ("spine", "Vertebrae", False, "CT", 0.006, ".nii.gz"),
        ("thorax", "Lungs, trachea and heart", False, "CT", 0.006, ".nii.gz"),
        ("ribs", "Ribs and sternum", False, "CT", 0.006, ".nii.gz"),
        ("skeleton", "Large bones", False, "CT", 0.006, ".nii.gz"),
        ("muscles", "Hip and back muscles", False, "CT", 0.006, ".nii.gz"),
        ("vessels", "Neck, chest and pelvic vessels", False, "CT", 0.006, ".nii.gz"),
        ("organs", "Brain, bowel and other organs", False, "CT", 0.006, ".nii.gz"),
        ("limbs", "Arm and leg bones", False, "CT", 0.006, ".nii.gz"),
    ]),
    ("fastsurfer", "FastSurfer", "2.6.1", "MRI", "img3-seg3", [
        ("brain", "Whole brain", True, "MRI", 0.03, ".nii.gz"),
        ("cerebellum", "Cerebellum", False, "MRI", 0.03, ".nii.gz"),
        ("hypothalamus", "Hypothalamus", False, "MRI", 0.03, ".nii.gz"),
    ]),
    ("musclemap", "MuscleMap MRI", "2.0", "MRI", "img3-seg3", [
        ("wholebody", "Whole body", True, None, 0.01, ".nii.gz"),
    ]),
    ("nv_generate_ctmr", "MAISI-v2", "1.1", "CT", "img3-img3", [
        ("rflow-ct", "Synthetic CT", True, "CT", 0.008, ".nii.gz"),
        ("rflow-mr-brain", "Synthetic brain MRI", False, "MRI", 0.008,
         ".nii.gz"),
        ("rflow-mask", "Body mask", False, "CT", 0.008, ".nii.gz"),
    ]),
    ("merlin", "Merlin", "1.0", "CT", "img3-txt", [
        ("report", "Radiology report", False, None, 0.008, ".txt"),
        ("image_embedding", "Image embedding", False, None, 0.008, ".npy"),
        ("contrastive", "Image-text similarity", False, None, 0.008, ".npy"),
        ("phenotype", "Phenotype findings", True, None, 0.008, ".txt"),
        ("five_year_prediction", "5-year disease risk", False, None, 0.008, ".txt"),
    ]),
    ("nv_reason_ct", "NV-Reason-CT", "0.1", "CT",
     "img3-txt", [
         ("chest_report", "Structured chest report", True, None, 0.008, ".txt"),
         ("abdomen_report", "Structured abdominal report", False, None, 0.008, ".txt"),
         ("chest_reasoning", "Chest reasoning walkthrough", False, None, 0.008, ".txt"),
         ("abdomen_reasoning", "Abdominal reasoning walkthrough", False, None, 0.008, ".txt"),
     ]),
]
GENERATIVE_MODELS = ("nv_generate_ctmr",)
#: The kind of result (api_v1 ``output_kind``) by the result file's extension.
OUTPUT_KINDS = {".nii.gz": "volume", ".npy": "vector", ".txt": "text"}

# What a generation accepts: backend/routes/jobs.py (_NVGEN_*), the MR
# contrasts of backend/gen_outputs.py, and api_v1._generation_help, which
# lists them under GET /api/v1/models.
NVGEN_XY_SIZES = [128, 256, 384, 512]
NVGEN_Z_SIZES = [128, 256]
NVGEN_SPACING_MM = {"min": 0.5, "max": 5.0}
NVGEN_CT_MODES = ["image-only", "image-mask"]
NVGEN_MR_MODES = ["image-only", "cross-contrast"]
NVGEN_CT_REGIONS = ["head", "chest", "thorax", "abdomen", "pelvis", "lower"]
NVGEN_CT_TUMOURS = ["hepatic tumor", "bone lesion", "lung tumor", "colon cancer primaries",
                    "pancreatic tumor"]
NVGEN_CT_TUMOURS_BY_REGION = {
    "head": [], "chest": ["lung tumor", "bone lesion"], "thorax": ["lung tumor", "bone lesion"],
    "abdomen": ["hepatic tumor", "pancreatic tumor", "colon cancer primaries", "bone lesion"],
    "pelvis": ["colon cancer primaries", "bone lesion"],
    "lower": ["colon cancer primaries", "bone lesion"],
}
NVGEN_MR_CONTRASTS = ["T1", "T2", "FLAIR", "SWI"]
NVGEN_MR_CFG_DEFAULT = 2.0
# The Body mask (rflow-mask): jobs.py _NVGEN_MASK_*. One size, its own spacing
# limits, one organ or tumour size, and the person's values.
NVGEN_MASK_SIZE = [256, 256, 256]
NVGEN_MASK_XY_SPACING = [1.5, 3.0]
NVGEN_MASK_Z_SPACING = [0.5, 5.0]
NVGEN_MASK_ANATOMY = ["liver", "spleen", "stomach", "pancreas", "colon", "left kidney",
                      "right kidney", "lung", "gallbladder", "lung tumor", "pancreatic tumor",
                      "hepatic tumor", "colon cancer primaries", "bone lesion"]
#: name → (min, max, trained range); sex is "M" or "F".
NVGEN_MASK_DEMOGRAPHICS = {"age": (0, 120, (19, 87)), "weight": (0, 200, (22, 144)),
                           "bmi": (0, 75, (18, 63)), "height": (0, 200, (160, 190))}
NVGEN_MASK_SEX = ["M", "F"]
NVGEN_MASK_DEMOG_ORDER = ["age", "sex", "weight", "bmi", "height"]
#: Limits of backend/schemas.py::GenerateJobRequest that the listing does not name.
GENERATION_LIMITS = {"num_output_samples": (1, 64), "seed": (0, 2147483647),
                     "num_inference_steps": (1, 1000), "cfg_guidance_scale": (0.0, 20.0)}
#: What one generation task may ask for: GEN_MAX_STEPS and GEN_MAX_VOLUMES of
#: backend/job_submission.py. (X and Y, Z): (images, images with a mask or masks alone).
GENERATION_MAX_STEPS = {"rflow-ct": 60, "rflow-mr-brain": 60, "rflow-mask": 200}
GENERATION_MAX_VOLUMES = {(128, 128): (64, 32), (128, 256): (64, 32), (256, 128): (40, 20),
                          (256, 256): (20, 10), (384, 128): (16, 8), (384, 256): (8, 4),
                          (512, 128): (10, 5), (512, 256): (5, 2)}
#: GenerateJobRequest's own defaults for the fields the listing gives none for.
GENERATION_SCHEMA_DEFAULTS = {"body_region": [], "anatomy_list": [], "contrasts": [],
                              "skull_stripped": False, "controllable_anatomy_size": [],
                              "demographics": None}
GENERATION_REQUIRED = ("mode", "output_size", "spacing")
#: GET /api/v1/tasks: the accepted ``state`` values and ``limit`` range.
TASK_LIST_STATES = ("active", "finished", "all")
TASK_LIST_LIMIT = (1, 100)


def generation_help(task: str) -> Optional[Dict[str, Any]]:
    """``tasks[].generation`` of GET /api/v1/models (jobs.generation_help)."""
    def volumes(kind: int, sizes: Any = tuple(GENERATION_MAX_VOLUMES)) -> Dict[str, Any]:
        return {f"{xy} x {xy} x {z}": GENERATION_MAX_VOLUMES[(xy, z)][kind] for xy, z in sizes}

    steps = {"min": 1, "max": GENERATION_MAX_STEPS.get(task)}
    base: Dict[str, Any] = {
        "xy_sizes": list(NVGEN_XY_SIZES), "z_sizes": list(NVGEN_Z_SIZES),
        "spacing_mm": dict(NVGEN_SPACING_MM),
        "rules": ["output_size is [X, Y, Z] with X equal to Y",
                  "spacing is [X, Y, Z] in mm with X equal to Y"],
        "defaults": {"num_output_samples": 1, "seed": 0, "num_inference_steps": 30},
    }
    if task == "rflow-ct":
        base.update(modes=list(NVGEN_CT_MODES), body_regions=list(NVGEN_CT_REGIONS),
                    tumours=list(NVGEN_CT_TUMOURS),
                    tumours_by_region={k: list(v) for k, v in NVGEN_CT_TUMOURS_BY_REGION.items()},
                    num_inference_steps=steps,
                    max_volumes={"image-only": volumes(0), "image-mask": volumes(1)})
        base["rules"] += ["X times its spacing must be at least 256 mm",
                          "image-mask needs one body_region; anatomy_list may name tumors "
                          "available in that region"]
        return base
    if task == "rflow-mr-brain":
        base.update(modes=list(NVGEN_MR_MODES), contrasts=list(NVGEN_MR_CONTRASTS),
                    skull_stripped=[False, True], num_inference_steps=steps,
                    max_volumes={**volumes(0, [(xy, z) for xy, z in GENERATION_MAX_VOLUMES
                                               if z == 128 or xy == 256]),
                                 "counted as": "num_output_samples times contrasts"})
        base["defaults"]["cfg_guidance_scale"] = NVGEN_MR_CFG_DEFAULT
        base["rules"] += ["image-only takes exactly one contrast; cross-contrast at least two",
                          "at Z 256 the size must be 256 x 256 x 256"]
        return base
    if task == "rflow-mask":
        demographics: Dict[str, Any] = {}
        for name in NVGEN_MASK_DEMOG_ORDER:
            if name == "sex":
                demographics[name] = list(NVGEN_MASK_SEX)
            else:
                low, high, trained = NVGEN_MASK_DEMOGRAPHICS[name]
                demographics[name] = {"min": low, "max": high, "trained": list(trained)}
        return {
            "modes": ["mask-only"],
            "xy_sizes": [NVGEN_MASK_SIZE[0]], "z_sizes": [NVGEN_MASK_SIZE[2]],
            "spacing_mm": {"xy": dict(zip(("min", "max"), NVGEN_MASK_XY_SPACING)),
                           "z": dict(zip(("min", "max"), NVGEN_MASK_Z_SPACING))},
            "anatomy": list(NVGEN_MASK_ANATOMY),
            "anatomy_size": {"min": 0.0, "max": 1.0},
            "demographics": demographics,
            "num_inference_steps": steps, "max_volumes": volumes(1, [(256, 256)]),
            "rules": ["output_size is [256, 256, 256]",
                      "spacing is [X, Y, Z] in mm with X equal to Y",
                      "controllable_anatomy_size holds at most one [name, size] entry",
                      "demographics takes one of weight and bmi",
                      "trained is the range the model learned from; "
                      "values outside it are accepted"],
            "defaults": {"output_size": list(NVGEN_MASK_SIZE), "spacing": [1.5, 1.5, 2.0],
                         "num_output_samples": 1, "seed": 0,
                         "num_inference_steps": 100, "cfg_guidance_scale": 2.0},
        }
    return None


def _check_body_mask(p: Dict[str, Any], size: List[int], sxy: float) -> Optional[str]:
    """The rflow-mask branch of jobs._build_gen_params: the refusal or None."""
    if p["mode"] != "mask-only":
        return "mode for rflow-mask must be 'mask-only'."
    if size != NVGEN_MASK_SIZE:
        return "The Body mask is 256 × 256 × 256 voxels."
    if not NVGEN_MASK_XY_SPACING[0] <= sxy <= NVGEN_MASK_XY_SPACING[1]:
        return ("Body mask spacing X and Y must be between {} and {} mm."
                .format(*NVGEN_MASK_XY_SPACING))

    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) \
            and value == value and abs(value) != float("inf")

    anatomy = p.get("controllable_anatomy_size") or []
    if len(anatomy) > 1:
        return "The Body mask takes at most one organ or tumour size."
    for entry in anatomy:
        if not isinstance(entry, list) or len(entry) != 2 or entry[0] not in NVGEN_MASK_ANATOMY:
            return f"The organ or tumour must be one of {NVGEN_MASK_ANATOMY}."
        if not number(entry[1]) or not 0.0 <= entry[1] <= 1.0:
            return f"The {entry[0]} size must be a number from 0 to 1."
    demographics = p.get("demographics") or {}
    if not isinstance(demographics, dict):
        return "params.demographics: a mapping"
    for name, value in demographics.items():
        if name not in NVGEN_MASK_DEMOG_ORDER:
            return "demographics takes age, sex, weight, bmi and height."
        if name == "sex":
            if not isinstance(value, str) or value.upper() not in NVGEN_MASK_SEX:
                return "sex must be 'M' or 'F'."
        else:
            low, high, _trained = NVGEN_MASK_DEMOGRAPHICS[name]
            if not number(value) or not low <= value <= high:
                return f"{name} must be a number from {low} to {high}."
    if "weight" in demographics and "bmi" in demographics:
        return "demographics takes one of weight and bmi."
    return None


def catalog_models() -> List[Dict[str, Any]]:
    """The catalog as GET /api/v1/models lists it."""
    out = []
    for model_id, name, version, modality, kind, tasks in CATALOG:
        generative = model_id in GENERATIVE_MODELS
        listed = [{"id": t[0], "name": t[1], "default": t[2], "modality": [t[3] or modality],
                   "price_eur_per_mvoxel": t[4], "needs_text": t[0] == "contrastive",
                   "generation": generation_help(t[0]) if generative else None}
                  for t in tasks]
        default = next(t for t in listed if t["default"])
        out.append({"id": model_id, "name": name, "version": version, "modality": [modality],
                    "type": kind, "generative": generative, "needs_scan": not generative,
                    "price_eur_per_mvoxel": default["price_eur_per_mvoxel"], "tasks": listed})
    return out


def catalog_outputs() -> Dict[Tuple[str, str], str]:
    """(model, task) → the result file's extension."""
    return {(model_id, t[0]): t[5] for model_id, *_, tasks in CATALOG for t in tasks}


def check_generation(task: str, params: Any) -> Tuple[Optional[str], List[str]]:
    """jobs._build_gen_params and schemas.GenerateJobRequest, for the fake:
    (the refusal's explanation or None, the result's parts). Parts follow
    backend/gen_outputs.py: the first image, the masks, the other images; a
    result with one file has none."""
    p = dict(params) if isinstance(params, dict) else {}
    for name in GENERATION_REQUIRED:
        if name not in p:
            return f"params.{name}: Field required", []

    def numbers(value: Any, kind: tuple) -> bool:
        return isinstance(value, list) and len(value) == 3 and all(
            isinstance(v, kind) and not isinstance(v, bool) for v in value)

    if not numbers(p["output_size"], (int,)):
        return "params.output_size: three whole numbers", []
    if not numbers(p["spacing"], (int, float)):
        return "params.spacing: three numbers", []
    for name, (low, high) in GENERATION_LIMITS.items():
        value = p.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not low <= value <= high):
            return f"params.{name}: from {low} to {high}", []
    x, y, z = p["output_size"]
    sx, sy, sz = (float(v) for v in p["spacing"])
    if x != y:
        return "X and Y must be equal.", []
    if x not in NVGEN_XY_SIZES:
        return f"X/Y must be one of {NVGEN_XY_SIZES}.", []
    if z not in NVGEN_Z_SIZES:
        return f"Z must be one of {NVGEN_Z_SIZES}.", []
    if not all(NVGEN_SPACING_MM["min"] <= s <= NVGEN_SPACING_MM["max"] for s in (sx, sy, sz)):
        return "Spacing must be between 0.5 and 5.0 mm.", []
    if sx != sy:
        return "X and Y spacing must be equal.", []
    samples = max(1, int(p.get("num_output_samples") or 1))
    mode = p["mode"]
    steps, most = p.get("num_inference_steps") or 1, GENERATION_MAX_STEPS.get(task, 1)
    if steps > most:
        return f"num_inference_steps must be from 1 to {most} for {task} (got {steps}).", []
    contrasts = set(p.get("contrasts") or []) if mode == "cross-contrast" else ()
    volumes = samples * max(1, len(contrasts))
    most = GENERATION_MAX_VOLUMES[(x, z)][mode in ("image-mask", "mask-only")]
    if volumes > most:
        return f"One task makes at most {most} volumes of {x} × {y} × {z} voxels.", []
    if task == "rflow-ct":
        if mode not in NVGEN_CT_MODES:
            return "mode for rflow-ct must be 'image-only' or 'image-mask'.", []
        if x * sx < 256:
            return "CT field of view X·spacing must be ≥ 256 mm.", []
        regions = list(p.get("body_region") or [])
        if any(r not in NVGEN_CT_REGIONS for r in regions):
            return f"body_region must be from {NVGEN_CT_REGIONS}.", []
        masks = 0
        if mode == "image-mask":
            if not regions:
                return "image+mask needs a body_region.", []
            for tumour in p.get("anatomy_list") or []:
                if tumour not in NVGEN_CT_TUMOURS_BY_REGION.get(regions[0], []):
                    return f"{tumour!r} is not available in the {regions[0]!r} region.", []
            masks = samples
        images = samples
    elif task == "rflow-mr-brain":
        if z == 256 and x != 256:
            return "MR brain at Z=256 must be 256×256×256.", []
        if mode not in NVGEN_MR_MODES:
            return "mode for rflow-mr-brain must be 'image-only' or 'cross-contrast'.", []
        contrasts = list(dict.fromkeys(p.get("contrasts") or []))
        if not contrasts:
            return "select at least one MR contrast.", []
        if any(c not in NVGEN_MR_CONTRASTS for c in contrasts):
            return f"contrast must be one of {NVGEN_MR_CONTRASTS}.", []
        if mode == "image-only" and len(contrasts) != 1:
            return "image-only MR generates exactly one contrast.", []
        if mode == "cross-contrast" and len(contrasts) < 2:
            return "cross-contrast MR needs at least two contrasts.", []
        images, masks = samples * len(contrasts), 0
    elif task == "rflow-mask":
        refusal = _check_body_mask(p, [x, y, z], sx)
        if refusal:
            return refusal, []
        # A mask-only result (gen_outputs._mask_only_parts): a mask per sample,
        # then the label table.
        return None, [f"mask{n if n > 1 else ''}" for n in range(1, samples + 1)] + ["labels"]
    else:
        return f"model task {task!r} is not a known generative task.", []
    if demographics_given(p):
        return "demographics apply to the Body mask task (rflow-mask) only.", []
    keys = ["image"] + [f"mask{n if n > 1 else ''}" for n in range(1, masks + 1)] \
        + [f"image{n}" for n in range(2, images + 1)]
    return None, keys if len(keys) > 1 else []


def demographics_given(p: Dict[str, Any]) -> bool:
    return bool(p.get("demographics"))


class FakeNalvera:
    """The fake server. Change its attributes to set the scene for a test."""

    def __init__(self) -> None:
        self.key = make_key()
        self.email = "Researcher@Lab.example.edu"
        self.scopes = ["tasks:read", "results:read", "tasks:write"]
        self.terms_reaccept_required = False
        self.auth_refusal: Optional[Tuple[int, str, Dict[str, Any]]] = None
        self.limits = {"requests_per_minute": 120, "task_submits_per_minute": 20,
                       "max_active_tasks": 50, "max_uploads_in_progress": 4,
                       "max_file_bytes": 1024 * 1024 * 1024, "chunk_bytes": 32 * 1024 * 1024,
                       "min_poll_seconds": 5}
        self.chunk_bytes = 1000                       # small parts so tests see several
        self.models = json.loads(json.dumps(DEFAULT_MODELS))
        self.minimum_client_version = "0.1.0"
        self.key_expires_at = "2027-11-15T10:00:00Z"
        self.date_header: Optional[str] = None        # the server's clock, when a test sets it
        self.free_tasks_left = 0
        self.free_period = False
        self.personal_credits = 100.0
        # A platform from before 20 Nov 2026: euro rates only, no fee, and the
        # two personal balances under their old names only.
        self.before_new_pricing = False
        self.labs: List[Dict[str, Any]] = []
        self.credits_per_task = 1.25
        self.credits_by_shape: Dict[Tuple[int, ...], float] = {}
        self.cancel_steps = 2                         # polls a running task needs to stop
        # Encryption: off until enable_encryption().
        self.encryption_available = False
        self.encryption_required = False
        self.private_key: Optional[bytes] = None
        self.public_keys: List[bytes] = []
        #: The account an encrypted upload is made for; None: a platform from
        #: before container version 3.
        self.account: Optional[str] = "K7Q2M9XA"
        self.max_active = 50
        # Radiomic features: "on"; "off" (the platform's switch: 403
        # radiomics_unavailable); None, a platform from before them, which ignores
        # the field and names none of their figures. Each GET of a completed task
        # moves its features one step along the script.
        self.radiomics: Optional[str] = "on"
        self.radiomics_script = ["requested", "computing", "done"]
        self.max_radiomics = 200
        self.calculations = 0                     # each gets a time of its own
        self.complete_mode = "inline"                 # or "service": 202 uploaded, then polls
        self.script = list(DEFAULT_SCRIPT)
        self.result_bytes = GZIP_MAGIC + b"segmentation" * 100
        self.result_filename = "job_result_seg.nii.gz"
        self.result_disposition: Optional[str] = None     # a whole header, for tests
        # use_catalog(): result extensions by (model, task), the server's own
        # checks of a generation and of the text a task needs, and result
        # files by (model, task) as (bytes, file name).
        self.outputs: Dict[Tuple[str, str], str] = {}
        self.strict = False
        self.results: Dict[Tuple[str, str], Tuple[bytes, str]] = {}
        self.uploads: Dict[str, Dict[str, Any]] = {}
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.order: List[str] = []
        self.idempotency: Dict[str, str] = {}
        self.faults: List[Fault] = []
        self.requests: List[Dict[str, Any]] = []
        self.patch_delay = 0.0                         # seconds each PATCH takes (real time)
        self.active_patches = 0
        self.max_active_patches = 0
        self.lock = threading.RLock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.url = ""

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def start(self) -> FakeNalvera:
        server = self

        class Handler(_Handler):
            fake = server

        class Server(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                # A client that hung up mid-answer (a test that stops a
                # request on purpose) is no error of the fake.
                if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
                    super().handle_error(request, client_address)

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, args=(0.02,),
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()

    # ── scene helpers ─────────────────────────────────────────────────────────
    def inject(self, method: str, path: str, **kwargs: Any) -> Fault:
        fault = Fault(method=method, path=path, **kwargs)
        with self.lock:
            self.faults.append(fault)
        return fault

    def enable_encryption(self, required: bool = False) -> bytes:
        """Give the platform a key pair (the fake keeps the private key) and
        set the account's switch. Returns the public key."""
        import nvlt_reference
        private, public = nvlt_reference.new_key_pair()
        self.private_key, self.public_keys = private, [public]
        self.encryption_available, self.encryption_required = True, required
        return public

    def _encryption(self) -> Dict[str, Any]:
        named = ({"format": "NVLT/2"} if self.account is None
                 else {"format": "NVLT/3", "account": self.account})
        return {"available": self.encryption_available,
                "required": self.encryption_required, **named,
                "keys": [{"public_key": base64.b64encode(k).decode("ascii"),
                          "sha256": hashlib.sha256(k).hexdigest()} for k in self.public_keys]}

    def use_catalog(self) -> None:
        """List the live catalog's models (``CATALOG``) and check requests as
        the real server does: generation settings, the text a task needs."""
        self.models = catalog_models()
        self.outputs = catalog_outputs()
        self.strict = True

    def add_lab(self, lab_id: int, name: str, balance: float, status: str = "active",
                spending_limit: Optional[float] = None) -> None:
        self.labs.append({"id": lab_id, "name": name, "balance": balance, "member_status": status,
                          "spending_limit": spending_limit, "spent": 0.0})

    def calls(self, method: Optional[str] = None, path: Optional[str] = None) -> List[Dict]:
        with self.lock:
            return [r for r in self.requests if (method is None or r["method"] == method)
                    and (path is None or path in r["path"])]

    def add_task(self, state: str = "completed", **fields: Any) -> str:
        """A task made elsewhere (the website), for listing and downloads."""
        with self.lock:
            task_id = secrets.token_hex(6)
            self.tasks[task_id] = self._task_record(task_id, model="totalsegmentator_ct",
                                                    task="total", name="website-scan.nii.gz",
                                                    source="web", script=[(state, None)],
                                                    **fields)
            self.order.append(task_id)
            return task_id

    def features(self, set_: str = "basic", *script: str, **fields: Any) -> Dict[str, Any]:
        """The radiomic features of a task made with ``add_task(radiomics=)``: the
        set, their states along the GETs (default: done), and `credits`,
        `outdated` or `error`."""
        self.calculations += 1
        return {"set": set_, "script": list(script or ("done",)), "step": 0,
                "credits": RADIOMICS_CREDITS[set_], "outdated": False, "error": None, "key": None,
                "computed_at": f"2026-12-21T10:{self.calculations:02d}:00+00:00", **fields}

    # ── state ─────────────────────────────────────────────────────────────────
    def _models_answer(self) -> Dict[str, Any]:
        """GET /api/v1/models: each rate in credits beside the euro rate (a
        credit is worth EUR 0.20 there), and the fee of one task."""
        if self.before_new_pricing:
            return {"models": self.models}

        def in_credits(row: Dict[str, Any]) -> Dict[str, Any]:
            eur = row.get("price_eur_per_mvoxel")
            return {**row, "price_credits_per_mvoxel": None if eur is None else round(eur / 0.2, 6)}

        return {"fee_credits": 1.0,
                "models": [{**in_credits(m), "tasks": [in_credits(t) for t in m.get("tasks") or []]}
                           for m in self.models]}

    def _budgets(self) -> Dict[str, Any]:
        active = [lab for lab in self.labs if lab["member_status"] == "active"]
        best = min(active, key=lambda lab: (-lab["balance"], lab["name"])) if active else None
        personal = {"monthly_left": 0.0, "topup": self.personal_credits,
                    "available_credits": self.personal_credits,
                    "period_end": "2026-12-01T00:00:00Z"}
        if not self.before_new_pricing:
            personal.update(plan_credits=0.0, topup_credits=self.personal_credits,
                            plan_credits_next_at="2026-12-01T00:00:00Z", plan_credits_end_at=None)
        return {"free": {"period_active": self.free_period,
                         "free_tasks_left": self.free_tasks_left},
                "personal": personal,
                "labs": [dict(lab) for lab in self.labs],
                "suggested": f"lab:{best['id']}" if best else "personal"}

    def _task_record(self, task_id: str, *, model: str, task: str, name: str, source: str,
                     script: Optional[List] = None, **fields: Any) -> Dict[str, Any]:
        record = {"id": task_id, "name": name, "model": model, "model_version": "1",
                  "task": task, "task_label": task, "source": source, "step": 0,
                  "script": list(script or self.script), "created_at": "2026-11-15T10:00:00Z",
                  "error": None, "upload": None, "budget": None, "charged": None,
                  "cancel_requested": False}
        record.update(fields)
        return record

    def _task_object(self, record: Dict[str, Any]) -> Dict[str, Any]:
        state, position = record["script"][min(record["step"], len(record["script"]) - 1)]
        finished = state in ("completed", "failed", "cancelled")
        return {"id": record["id"], "name": record["name"], "model": record["model"],
                "model_version": record["model_version"], "task": record["task"],
                "task_label": record["task_label"], "state": state,
                "queue_position": position if state == "queued" else None,
                "created_at": record["created_at"],
                "started_at": "2026-11-15T10:01:00Z" if state != "queued" else None,
                "completed_at": "2026-11-15T10:03:00Z" if finished else None,
                "waited_seconds": 12.0 * (record["step"] + 1),
                "running_seconds": 30.0 if state in ("processing", "completed") else None,
                "error": record["error"] if state == "failed" else None,
                "output_ready": state == "completed",
                "output_kind": record.get("output_kind") or "volume",
                "parts": (record.get("parts") or None) if state == "completed" else None,
                "source": record["source"],
                "cancel_requested": bool(record.get("cancel_requested")),
                **({} if self.radiomics is None else {"radiomics": self._features_object(record)})}

    def _features_state(self, record: Dict[str, Any]) -> Optional[str]:
        """requested, computing, done or failed; None when none were asked for."""
        block = record.get("radiomics")
        if not block:
            return None
        state = block["script"][min(block["step"], len(block["script"]) - 1)]
        if state in ("requested", "computing") and self._state(record) in ("failed", "cancelled"):
            return "failed"                      # nothing computes them any more
        return state

    def _features_object(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """``radiomics`` of a task object (api_v1._radiomics)."""
        state, block = self._features_state(record), record.get("radiomics") or {}
        if state is None:
            return None
        lost = self._state(record) in ("failed", "cancelled")
        # In the queue once the task is finished, one place further at each GET.
        to_come = block["script"][min(block["step"], len(block["script"]) - 1):]
        waits = state == "requested" and self._state(record) == "completed"
        return {"state": state, "set": block["set"], "image": RADIOMICS_IMAGE,
                "queue_position": next((i for i, s in enumerate(to_come) if s != "requested"),
                                       len(to_come)) if waits else None,
                "outdated": state == "done" and block["outdated"],
                "computed_at": block["computed_at"] if state == "done" else None,
                "error": None if state != "failed" else "The task did not complete." if lost
                else block["error"] or "The calculation stopped.",
                "credits": 0.0 if state == "failed" else block["credits"]}

    def _advance(self, record: Dict[str, Any]) -> None:
        state = record["script"][min(record["step"], len(record["script"]) - 1)][0]
        if state not in ("completed", "failed", "cancelled"):
            record["step"] = min(record["step"] + 1, len(record["script"]) - 1)
        elif state == "completed" and record.get("radiomics"):
            record["radiomics"]["step"] += 1

    # ── radiomic features ─────────────────────────────────────────────────────
    def _features_refusal(self, asked: Any, model: Dict[str, Any], task: Optional[str]):
        """api_v1._check_radiomics: the answer that refuses ``asked`` (a set, or None
        for none) for this model and task, else None."""
        if asked is None or self.radiomics is None:
            return None
        if self.radiomics == "off":
            return 403, error_body("radiomics_unavailable"), {}
        chosen = next((t for t in model["tasks"]
                       if t["id"] == task or (task is None and t["default"])), {})
        modality = (chosen.get("modality") or model["modality"] or [None])[0]
        if asked not in RADIOMICS_SETS or model["type"] != "img3-seg3" \
                or modality not in ("CT", "MR", "MRI"):
            return 400, error_body("radiomics_invalid"), {}
        return None

    def _charge(self, credits: float, budget: str, lab: Optional[Dict[str, Any]]
                ) -> Optional[Dict[str, Any]]:
        """Pay ``credits``: nothing in a free period, then a free task, then ``budget``
        (``lab``: its lab). None when it cannot be paid."""
        if self.free_period or self.free_tasks_left > 0:
            if not self.free_period:
                self.free_tasks_left -= 1
            return {"source": "free", "lab_id": None, "credits": 0.0}
        if budget == "free":
            return None
        if lab is not None:
            if lab["balance"] < credits:
                return None
            lab["balance"] -= credits
            return {"source": "lab", "lab_id": lab["id"], "credits": credits}
        if self.personal_credits < credits:
            return None
        self.personal_credits -= credits
        return {"source": "personal", "lab_id": None, "credits": credits}

    def _state(self, record: Dict[str, Any]) -> str:
        return record["script"][min(record["step"], len(record["script"]) - 1)][0]

    def _upload_status(self, up: Dict[str, Any]) -> Dict[str, Any]:
        status = {"upload_id": up["id"], "kind": "nifti", "policy": "raw", "state": up["state"],
                  "size": up["size"], "offset": len(up["data"])}
        if up["state"] in ("processing", "uploaded"):
            status["poll_after_ms"] = 1000 if up["state"] == "processing" else 2000
        if up["state"] == "ready":
            status["receipt"] = {"valid": True, "shape": up.get("shape") or [4, 4, 4]}
        if up["state"] == "rejected":
            status["receipt"] = {"valid": False, "error": up["error"]}
            status["error"] = up["error"]
        return status

    def _process(self, up: Dict[str, Any]) -> None:
        data = bytes(up["data"])
        if data.startswith(NVLT_MAGIC):
            # Decrypted at ingest, as backend/vault_crypto.py does; the
            # plaintext then passes every normal check.
            import nvlt_reference
            try:
                if self.private_key is None:
                    raise nvlt_reference.NotDecryptable("no key")
                data = nvlt_reference.decrypt(data, self.private_key, self.account)
            except nvlt_reference.NotDecryptable:
                up["state"], up["error"] = "rejected", "The encrypted file could not be read."
                return
            up["plaintext"] = data
            if not data.startswith(GZIP_MAGIC):
                up["state"], up["error"] = "rejected", "The file is not gzip-compressed."
                return
        if b"REJECT" in data:
            up["state"], up["error"] = "rejected", "This file holds a label mask, not a scan."
        else:
            up["state"] = "ready"
            up["shape"] = shape_marker(data)


def shape_marker(data: bytes) -> List[int]:
    """The voxel grid a test wrote into a scan as ``SHAPE=AxBxC;`` (the
    stand-in anonymizer reads the same marker), else [4, 4, 4]."""
    match = re.search(rb"SHAPE=(\d+)x(\d+)x(\d+);", data)
    return [int(g) for g in match.groups()] if match else [4, 4, 4]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    fake: FakeNalvera

    def log_message(self, *args: Any) -> None:       # quiet
        pass

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    # ── plumbing ──────────────────────────────────────────────────────────────
    def _handle(self, method: str) -> None:
        fake = self.fake
        parts = urlsplit(self.path)
        path, query = parts.path, parse_qs(parts.query)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        with fake.lock:
            fake.requests.append({"method": method, "path": path, "query": parts.query,
                                  "headers": dict(self.headers.items()), "body_length": len(body),
                                  "json": self._json(body) if method == "POST" else None})
            fault = next((f for f in fake.faults if f.method == method and f.path in path
                          and f.times > 0), None)
            if fault is not None and fault.skip > 0:
                fault.skip -= 1
                fault = None
            elif fault is not None:
                fault.times -= 1
        if fault is not None and not fault.after:
            return self._apply(fault)
        if method == "PATCH" and fake.patch_delay:
            with fake.lock:
                fake.active_patches += 1
                fake.max_active_patches = max(fake.max_active_patches, fake.active_patches)
            time.sleep(fake.patch_delay)
            with fake.lock:
                fake.active_patches -= 1
        status, payload, headers = self._route(method, path, query, body)
        if fault is not None and fault.truncate:
            return self._send_short(status, payload, headers)
        if fault is not None:
            return self._apply(fault)
        self._send(status, payload, headers, head=method == "HEAD")

    def _send_short(self, status: int, payload: Any, headers: Dict[str, str]) -> None:
        """Announce the whole body, send half of it, close the connection."""
        data = bytes(payload) if isinstance(payload, (bytes, bytearray)) else \
            json.dumps(payload).encode()
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data[:len(data) // 2])
        self.wfile.flush()
        self.close_connection = True

    def _apply(self, fault: Fault) -> None:
        if fault.drop:
            self.close_connection = True
            try:
                self.connection.close()
            except OSError:
                pass
            return
        self._send(fault.status or 500, fault.body, fault.headers)

    def _send(self, status: int, payload: Any, headers: Optional[Dict[str, str]] = None,
              head: bool = False) -> None:
        headers = dict(headers or {})
        if isinstance(payload, (bytes, bytearray)):
            data = bytes(payload)
            headers.setdefault("Content-Type", "application/octet-stream")
        elif payload is None:
            data = b""
        else:
            data = json.dumps(payload).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        self.send_response_only(status)
        self.send_header("Server", self.version_string())
        headers.setdefault("Date", self.fake.date_header or self.date_time_string())
        headers.setdefault("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(0 if head else len(data)))
        self.end_headers()
        if not head and data:
            self.wfile.write(data)

    # ── routes ────────────────────────────────────────────────────────────────
    def _route(self, method: str, path: str, query: Dict[str, List[str]], body: bytes):
        fake = self.fake
        auth = self.headers.get("Authorization", "")
        email = self.headers.get("X-Nalvera-Email", "")
        if auth != f"Bearer {fake.key}" or email.strip().lower() != fake.email.lower():
            return 401, error_body("invalid_credentials"), {}
        if fake.auth_refusal is not None:
            status, code, extra = fake.auth_refusal
            return status, error_body(code, **extra), {}
        with fake.lock:
            return self._dispatch(method, path, query, body)

    def _need(self, scope: str):
        if scope not in self.fake.scopes:
            return 403, error_body("scope_missing", required_scope=scope), {}
        return None

    def _json(self, body: bytes) -> Dict[str, Any]:
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            data = None
        return data if isinstance(data, dict) else {}

    def _dispatch(self, method: str, path: str, query: Dict[str, List[str]], body: bytes):
        fake = self.fake
        if method == "GET" and path == "/api/v1/me":
            return 200, {"email": fake.email.lower(), "plan": "tier1", "plan_label": "Guest",
                         "key": {"prefix": fake.key[:12], "name": "laptop", "scopes": fake.scopes,
                                 "expires_at": fake.key_expires_at},
                         "limits": dict(fake.limits),
                         "minimum_client_version": fake.minimum_client_version,
                         "terms_reaccept_required": fake.terms_reaccept_required,
                         "encryption": fake._encryption()}, {}
        if method == "GET" and path == "/api/v1/models":
            return 200, fake._models_answer(), {}
        if method == "GET" and path == "/api/v1/budgets":
            return 200, fake._budgets(), {}
        if method == "POST" and path == "/api/v1/estimate":
            data = self._json(body)
            budgets = fake._budgets()
            model = next((m for m in fake.models if m["id"] == data.get("model")), None)
            if model is None:
                return 400, error_body("invalid_request", detail="No model with that id."), {}
            refused = fake._features_refusal(data.get("radiomics"), model, data.get("task"))
            if refused:
                return refused
            credits = fake.credits_per_task
            shape = data.get("shape")
            if shape is not None:
                # api_v1._credits: a 2-3 axis grid of whole numbers 1..100000,
                # never for a generation.
                if model["generative"] or not isinstance(shape, list) \
                        or not 2 <= len(shape) <= 3 \
                        or any(isinstance(n, bool) or not isinstance(n, int)
                               or not 1 <= n <= 100000 for n in shape):
                    return 400, error_body("invalid_request"), {}
                credits = fake.credits_by_shape.get(tuple(shape), fake.credits_per_task)
            elif data.get("upload_id"):
                if data["upload_id"] not in fake.uploads:
                    return 404, error_body("not_found"), {}
            elif not model["generative"]:
                return 400, error_body("invalid_request"), {}
            elif fake.strict:
                task = data.get("task") or next(t["id"] for t in model["tasks"] if t["default"])
                refusal, _parts = check_generation(task, data.get("params"))
                if refusal:
                    return 400, error_body("invalid_request", detail=refusal), {}
            features = data.get("radiomics") if fake.radiomics is not None else None
            task_credits, features_credits = credits, RADIOMICS_CREDITS.get(features, 0.0)
            credits, needed = round(credits + features_credits, 2), 2 if features else 1
            options = [{"budget": "personal", "name": "Personal",
                        "available_credits": fake.personal_credits,
                        "sufficient": fake.personal_credits >= credits}]
            for lab in fake.labs:
                if lab["member_status"] == "active":
                    options.append({"budget": f"lab:{lab['id']}", "name": lab["name"],
                                    "available_credits": lab["balance"],
                                    "sufficient": lab["balance"] >= credits})
            free_source = "global" if fake.free_period else (
                "wallet" if fake.free_tasks_left >= needed else None)
            free = {"available": free_source is not None, "source": free_source,
                    "free_tasks_left": fake.free_tasks_left}
            answer = {"credits": credits, "free": free, "budgets": options,
                      "suggested": budgets["suggested"]}
            if fake.radiomics is not None:
                answer.update(task_credits=task_credits, radiomics_credits=features_credits)
                free["tasks_needed"] = needed
            return 200, answer, {}
        if path == "/api/v1/uploads" or path.startswith("/api/v1/uploads/"):
            refused = self._need("tasks:write")
            return refused or self._uploads(method, path, body)
        if method == "POST" and path == "/api/v1/tasks":
            refused = self._need("tasks:write")
            return refused or self._submit(body)
        if method == "GET" and path == "/api/v1/tasks":
            return self._list(query)
        match = re.fullmatch(r"/api/v1/tasks/([0-9a-f]+)(/cancel|/result|/radiomics)?", path)
        if match:
            record = fake.tasks.get(match.group(1))
            if record is None:
                return 404, error_body("not_found"), {}
            action = match.group(2)
            if method == "GET" and action is None:
                fake._advance(record)
                return 200, fake._task_object(record), {}
            if method == "POST" and action == "/cancel":
                refused = self._need("tasks:write")
                if refused:
                    return refused
                current = fake._state(record)
                if current in ("completed", "failed", "cancelled"):
                    return 409, error_body("not_cancellable"), {}
                if not record["cancel_requested"]:
                    record["cancel_requested"] = True
                    # A running task stops at the worker's next check: it stays
                    # "processing" for a few polls (api_v1._task).
                    record["script"] = ([("processing", None)] * fake.cancel_steps
                                        if current == "processing" else []) \
                        + [("cancelled", None)]
                    record["step"] = 0
                return 200, fake._task_object(record), {}
            if method == "POST" and action == "/radiomics" and fake.radiomics is not None:
                refused = self._need("tasks:write")
                return refused or self._ask_features(record, body)
            if method == "GET" and action == "/result":
                refused = self._need("results:read")
                if refused:
                    return refused
                state = fake._state(record)
                if state != "completed":
                    return 409, error_body("not_ready", state=state), {}
                part = (query.get("part") or [None])[0]
                if part in ("radiomics", "radiomics-json") and fake.radiomics is not None:
                    return self._features_result(record, part)
                if record.get("parts"):
                    return self._parts_result(record, part)
                data, name = record.get("result") or fake.results.get(
                    (record["model"], record["task"]), (fake.result_bytes, fake.result_filename))
                name = name if not part else f"job_result_{part}.nii.gz"
                return 200, data, {
                    "Content-Disposition": fake.result_disposition
                    or f'attachment; filename="{name}"',
                    "Content-Type": "application/gzip"}
        if method == "GET":
            return 404, error_body("not_found"), {}
        return 405, error_body("invalid_request"), {}

    def _uploads(self, method: str, path: str, body: bytes):
        fake = self.fake
        if method == "POST" and path == "/api/v1/uploads":
            data = self._json(body)
            filename, size = data.get("filename"), data.get("size")
            if not isinstance(filename, str) or not filename.endswith((".nii.gz",
                                                                       ".nii.gz.nvlt")):
                return 400, error_body("invalid_request"), {}
            if not isinstance(size, int) or size <= 0:
                return 400, error_body("invalid_request", errors=[{"field": "size"}]), {}
            if size > fake.limits["max_file_bytes"]:
                return 413, error_body("too_large", max_bytes=fake.limits["max_file_bytes"]), {}
            live = [u for u in fake.uploads.values() if u["state"] == "receiving"]
            if len(live) >= fake.limits["max_uploads_in_progress"]:
                return 429, error_body("too_many_uploads", retry_after=3,
                                       limit=fake.limits["max_uploads_in_progress"]), \
                    {"Retry-After": "3"}
            upload_id = secrets.token_hex(8)
            fake.uploads[upload_id] = {"id": upload_id, "filename": filename, "size": size,
                                       "data": bytearray(), "state": "receiving", "error": None}
            return 201, {"upload_id": upload_id, "state": "receiving", "offset": 0,
                         "chunk_bytes": fake.chunk_bytes, "expires_after_secs": 21600}, {}
        match = re.fullmatch(r"/api/v1/uploads/([0-9a-f]{16})(/complete)?", path)
        up = fake.uploads.get(match.group(1)) if match else None
        if up is None:
            return 404, error_body("not_found"), {}
        if method == "HEAD":
            return 204, None, {"Upload-Offset": str(len(up["data"])),
                               "Upload-Length": str(up["size"]), "Upload-State": up["state"]}
        if method == "GET" and not match.group(2):
            if up["state"] == "uploaded":
                up["state"] = "processing"
            elif up["state"] == "processing":
                fake._process(up)
            return 200, fake._upload_status(up), {}
        if method == "DELETE":
            cancelled = up["state"] in ("receiving", "uploaded", "processing", "ready")
            if cancelled:
                up["state"] = "cancelled"
            return 200, {"cancelled": cancelled}, {}
        if method == "PATCH":
            if up["state"] != "receiving":
                return 404, error_body("not_found"), {}
            if self.headers.get("Content-Type") != "application/offset+octet-stream":
                return 415, error_body("invalid_request"), {}
            offset = int(self.headers.get("Upload-Offset", "-1"))
            committed = len(up["data"])
            if offset == 0 and committed == 0 and fake.encryption_required \
                    and body[:4] != NVLT_MAGIC:
                # The account's switch: checked on the first bytes, before any
                # byte is stored; the upload session is cancelled.
                up["state"] = "cancelled"
                return 422, error_body("encryption_required"), {}
            if offset != committed:
                return 409, error_body("offset_mismatch", offset=committed), {}
            checksum = self.headers.get("Upload-Checksum")
            if checksum is not None:
                algo, _, b64 = checksum.partition(" ")
                if algo != "sha256" or base64.b64decode(b64) != hashlib.sha256(body).digest():
                    return 460, error_body("checksum_mismatch", offset=committed), {}
            if committed + len(body) > up["size"]:
                return 413, error_body("too_large", max_bytes=fake.limits["max_file_bytes"]), {}
            if committed == 0 and body[:2] != GZIP_MAGIC and body[:4] != NVLT_MAGIC:
                up["state"], up["error"] = "rejected", "The file is not gzip-compressed."
                return 422, error_body("scan_rejected", reason=up["error"]), {}
            up["data"] += body
            if self.headers.get("Upload-Complete") == "?1" and len(up["data"]) == up["size"]:
                return self._complete(up)
            return 200, {"offset": len(up["data"])}, {}
        if method == "POST" and match.group(2):
            if up["state"] != "receiving":
                if up["state"] == "uploaded":
                    return 202, {"upload_id": up["id"], "state": "uploaded",
                                 "poll_after_ms": 2000}, {}
                return 200, fake._upload_status(up), {}
            if len(up["data"]) < up["size"]:
                return 409, error_body("offset_mismatch", offset=len(up["data"])), {}
            return self._complete(up)
        return 405, error_body("invalid_request"), {}

    def _complete(self, up: Dict[str, Any]):
        fake = self.fake
        if fake.complete_mode == "service":
            up["state"] = "uploaded"
            return 202, {"upload_id": up["id"], "state": "uploaded", "poll_after_ms": 2000}, {}
        fake._process(up)
        return 200, fake._upload_status(up), {}

    def _parts_result(self, record: Dict[str, Any], part: Optional[str]):
        """A generation with several files: one ZIP, or one file with ?part=
        (jobs.download_result through gen_outputs.list_output_parts)."""
        import io
        import zipfile
        stem = f"NV-Generate_{record['task']}_{record['id']}"
        # The label table of a mask-only result is a CSV (jobs._serve_label_table).
        table = b"label,name\n1,liver\n200,body (other tissue)\n"
        if part is not None:
            if part not in record["parts"]:
                return 404, error_body("not_found"), {}
            if part == "labels":
                return 200, table, {
                    "Content-Disposition": f'attachment; filename="{stem}_labels.csv"',
                    "Content-Type": "text/csv; charset=utf-8"}
            return 200, self.fake.result_bytes, {
                "Content-Disposition": f'attachment; filename="{stem}_{part}.nii.gz"',
                "Content-Type": "application/gzip"}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for key in record["parts"]:
                if key == "labels":
                    archive.writestr(f"{stem}_labels.csv", table)
                else:
                    archive.writestr(f"{stem}_{key}.nii.gz", self.fake.result_bytes)
        return 200, buffer.getvalue(), {
            "Content-Disposition": f'attachment; filename="{stem}.zip"',
            "Content-Type": "application/zip"}

    def _features_result(self, record: Dict[str, Any], part: str):
        """?part=radiomics (the table) and radiomics-json (jobs.download_result)."""
        state = self.fake._features_state(record)
        if state in ("requested", "computing"):
            return 409, error_body("not_ready", state=state), {}
        if state != "done":
            return 404, error_body("not_found"), {}
        stem = record["name"].replace(".nii.gz", "")
        head = {"task": record["id"], "set": record["radiomics"]["set"],
                "settings_version": "ct.v1", "image": RADIOMICS_IMAGE}
        structures = [(5, "liver", "ok", (1504321.7, 0.49, 62.4, 8.11)),
                      (1, "spleen", "ok", (201334.5, 0.71, 48.9, 7.42)),
                      (9, "adrenal_gland_left", "too small", None)]
        if part == "radiomics-json":
            data = json.dumps({"format": "nalvera-radiomics/2.0", **head, "structures": [
                {"label": label, "name": name, "status": status,
                 "features": dict(zip(RADIOMICS_KEYS, values)) if values else None}
                for label, name, status, values in structures]}).encode()
        else:
            rows = [["task", "label", "structure", "status", "set", "settings_version", "image",
                     *RADIOMICS_KEYS]]
            rows += [[head["task"], label, name, status, head["set"], head["settings_version"],
                      head["image"], *(values or [""] * len(RADIOMICS_KEYS))]
                     for label, name, status, values in structures]
            data = "".join(",".join(str(v) for v in row) + "\n" for row in rows).encode()
        kind = "json" if part == "radiomics-json" else "csv"
        return 200, data, {
            "Content-Disposition": f'attachment; filename="{stem}_radiomics.{kind}"',
            "Content-Type": "application/json" if kind == "json" else "text/csv; charset=utf-8"}

    def _ask_features(self, record: Dict[str, Any], body: bytes):
        """POST /tasks/{id}/radiomics (api_v1.request_radiomics)."""
        fake, data = self.fake, self._json(body)
        key = self.headers.get("Idempotency-Key", "")
        if not _IDEMPOTENCY_RX.fullmatch(key):
            return 400, error_body("invalid_request"), {}
        budget = data.get("budget") or "personal"
        lab = None
        block = record.get("radiomics")
        if block and block["key"] == key:
            return 202, {"task": fake._task_object(record), "charged": block["charged"],
                         "idempotent_replay": True}, {}
        if budget not in ("personal", "free"):
            lab = next((x for x in fake.labs if f"lab:{x['id']}" == budget
                        and x["member_status"] == "active"), None)
            if lab is None:
                return 403, error_body("lab_not_allowed"), {}
        if fake.radiomics == "off":
            return 403, error_body("radiomics_unavailable"), {}
        if fake._state(record) != "completed":
            return 409, error_body("not_ready", state=fake._state(record)), {}
        model = next(m for m in fake.models if m["id"] == record["model"])
        refused = fake._features_refusal(data.get("radiomics") or "", model, record["task"])
        if refused:
            return refused
        if fake._features_state(record) in ("requested", "computing"):
            return 409, error_body("not_ready", state=fake._features_state(record)), {}
        waiting = sum(1 for r in fake.tasks.values()
                      if fake._features_state(r) in ("requested", "computing"))
        if waiting >= fake.max_radiomics:
            return 429, error_body("too_many_active_tasks", retry_after=60,
                                   limit=fake.max_radiomics), {"Retry-After": "60"}
        charged = fake._charge(RADIOMICS_CREDITS[data["radiomics"]], budget, lab)
        if charged is None:
            return 402, error_body("no_free_tasks" if budget == "free" else "insufficient_credits",
                                   budget=budget), {}
        record["radiomics"] = fake.features(data["radiomics"], *fake.radiomics_script,
                                            credits=charged["credits"], key=key, charged=charged)
        return 202, {"task": fake._task_object(record), "charged": charged,
                     "idempotent_replay": False}, {}

    def _submit(self, body: bytes):
        fake = self.fake
        key = self.headers.get("Idempotency-Key", "")
        if not _IDEMPOTENCY_RX.fullmatch(key):
            return 400, error_body("invalid_request"), {}
        data = self._json(body)
        if key in fake.idempotency:
            record = fake.tasks[fake.idempotency[key]]
            return 202, {"task": fake._task_object(record), "charged": record["charged"],
                         "idempotent_replay": True}, {}
        model = next((m for m in fake.models if m["id"] == data.get("model")), None)
        if model is None:
            return 400, error_body("invalid_request", detail="No model with that id."), {}
        task_ids = [t["id"] for t in model["tasks"]]
        task = data.get("task") or next(t["id"] for t in model["tasks"] if t["default"])
        if task not in task_ids:
            return 400, error_body("invalid_request", detail="No task with that id."), {}
        refused = fake._features_refusal(data.get("radiomics"), model, task)
        if refused:
            return refused
        label = data.get("label")
        if label is not None and not _LABEL_RX.fullmatch(label.strip()):
            return 400, error_body("invalid_request"), {}
        budget = data.get("budget") if data.get("budget") is not None else "personal"
        lab = None
        if budget not in ("personal", "free"):
            if not isinstance(budget, str) or not _LAB_RX.fullmatch(budget):
                return 400, error_body("invalid_request"), {}
            lab = next((x for x in fake.labs if f"lab:{x['id']}" == budget
                        and x["member_status"] == "active"), None)
            if lab is None:
                return 403, error_body("lab_not_allowed"), {}
        parts: List[str] = []
        if data.get("upload_id"):
            up = fake.uploads.get(data["upload_id"])
            if up is None or up["state"] in ("consumed", "cancelled"):
                return 404, error_body("not_found"), {}
            if up["state"] in ("receiving", "uploaded", "processing"):
                return 409, error_body("not_ready", state=up["state"]), {}
            if up["state"] == "rejected":
                return 422, error_body("scan_rejected", reason=up["error"]), {}
            if fake.strict and model["generative"]:
                return 400, error_body("invalid_request"), {}
            if fake.strict and task == "contrastive" and not (data.get("text") or "").strip():
                # jobs.submit_scan_task: the contrastive task needs its query.
                return 400, error_body("invalid_request"), {}
        elif data.get("params") is None:
            return 400, error_body("invalid_request"), {}
        elif not isinstance(data["params"].get("output_size"), list):
            return 400, error_body("invalid_request",
                                   detail="params.output_size: Field required"), {}
        elif fake.strict:
            refusal, parts = check_generation(task, data["params"])
            if refusal:
                return 400, error_body("invalid_request", detail=refusal), {}
        active = sum(1 for r in fake.tasks.values() if r["source"] == "api"
                     and fake._state(r) in ("queued", "processing"))
        if active >= fake.max_active:
            return 429, error_body("too_many_active_tasks", retry_after=60,
                                   limit=fake.max_active), {"Retry-After": "60"}
        credits_due = fake.credits_per_task
        if data.get("upload_id"):
            shape = tuple((fake.uploads[data["upload_id"]].get("shape") or [4, 4, 4])[:3])
            credits_due = fake.credits_by_shape.get(shape, fake.credits_per_task)
        # The AI task, then its radiomic features, each paid by a free task while one
        # is left (radiomics.charge). When either cannot be paid nothing is queued or
        # charged and the upload is kept.
        before = fake.free_tasks_left, fake.personal_credits, lab["balance"] if lab else None
        charged = fake._charge(credits_due, budget, lab)
        asked = data.get("radiomics") if fake.radiomics is not None else None
        features = (fake._charge(RADIOMICS_CREDITS[asked], budget, lab)
                    if charged and asked else None)
        if charged is None or (asked and features is None):
            fake.free_tasks_left, fake.personal_credits = before[:2]
            if lab is not None:
                lab["balance"] = before[2]
            return 402, error_body("no_free_tasks" if budget == "free" else "insufficient_credits",
                                   budget=budget), {}
        if features is not None:
            charged = {**charged, "credits": round(charged["credits"] + features["credits"], 2),
                       "radiomics": features}
        if data.get("upload_id"):
            fake.uploads[data["upload_id"]]["state"] = "consumed"
            name = label.replace(" ", "_") + ".nii.gz" if label else (
                data.get("name") or f"upload-{data['upload_id']}.nii.gz")
            if name.endswith(".nvlt"):
                name = name[:-len(".nvlt")]
        else:
            # jobs.queue_generation: the label as given, else a name of its own.
            name = label.strip() if label else \
                f"NV-Generate {task} ({data['params'].get('mode')})"
        task_id = secrets.token_hex(6)
        extension = fake.outputs.get((model["id"], task), ".nii.gz")
        record = fake._task_record(task_id, model=model["id"], task=task, name=name,
                                   source="api", budget=budget, charged=charged,
                                   upload=data.get("upload_id"), body=data,
                                   output_kind=OUTPUT_KINDS.get(extension, "file"), parts=parts)
        if features is not None:
            record["radiomics"] = fake.features(asked, *fake.radiomics_script,
                                                credits=features["credits"], charged=features)
        fake.tasks[task_id] = record
        fake.order.append(task_id)
        fake.idempotency[key] = task_id
        return 202, {"task": fake._task_object(record), "charged": charged,
                     "idempotent_replay": False}, {}

    def _list(self, query: Dict[str, List[str]]):
        fake = self.fake
        state = (query.get("state") or ["all"])[0]
        limit = int((query.get("limit") or ["50"])[0])
        offset = int((query.get("offset") or ["0"])[0])
        name = (query.get("name") or [None])[0]
        if state not in TASK_LIST_STATES or not TASK_LIST_LIMIT[0] <= limit <= TASK_LIST_LIMIT[1]:
            return 400, error_body("invalid_request"), {}
        newest = list(reversed(fake.order))
        chosen = []
        for task_id in newest:
            record = fake.tasks[task_id]
            if name is not None and record["name"] != name:
                continue                       # an exact match, no wildcard
            current = fake._state(record)
            if state == "active" and current not in ("queued", "processing"):
                continue
            if state == "finished" and current not in ("completed", "failed", "cancelled"):
                continue
            chosen.append(record)
        page = chosen[offset:offset + limit]
        for record in page:
            fake._advance(record)
        return 200, {"tasks": [fake._task_object(r) for r in page], "total": len(chosen)}, {}
