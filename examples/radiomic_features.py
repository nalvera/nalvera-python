"""Segment a CT scan, compute the radiomic features of every structure and print two of them.

Spends credits: the task and its features, budget "personal" (free tasks are used first).
Radiomic features are research measurements. Run: python radiomic_features.py
"""
import csv

import nalvera

SCAN = "ct_scan.nii.gz"

tasks = nalvera.run(
    SCAN,
    model="totalsegmentator_ct",   # required. See: nalvera.models()
    budget="personal",             # default: None (free tasks first, then personal, or asks).
                                   # Options: "personal" | "lab:<id>" | "free" | "ask"
    radiomics="basic",             # default: None (no radiomic features).
                                   # Options: "basic" | "full"
)
finished = nalvera.wait(tasks)     # until the segmentation and its features are ready
nalvera.download(finished, out="results")    # default: "results"
tables = nalvera.download(
    finished,
    part="radiomics",              # default: None (the label map). Options: "radiomics" (CSV) |
                                   # "radiomics-json" (with the settings used)
)
for table in tables:               # with pandas: pandas.read_csv(table)
    with open(table, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):       # one row per structure, one column per feature
            if row["status"] == "ok":        # an empty or too small structure has no values
                print(row["structure"], "sphericity", row["original_shape_Sphericity"],
                      "entropy", row["original_glcm_JointEntropy"])
