"""Generate a synthetic CT body mask: a label map with no image (MAISI-v2, task rflow-mask).

The mask holds the CT task's anatomy labels and the rest of the body as one label (200). The
result has two files, the mask and its label table (CSV), saved in one .zip.
Spends credits: one task, budget "personal". Run: python generate_body_mask.py
"""
import nalvera

task = nalvera.generate(
    model="nv_generate_ctmr",           # required. See: nalvera.models()
    task="rflow-mask",                  # required. Options: "rflow-ct" | "rflow-mr-brain" |
                                        # "rflow-mask"
    params={
        "mode": "mask-only",            # required. Options: "mask-only"
        "output_size": [256, 256, 256],  # required. Options: [256, 256, 256]
        "spacing": [1.5, 1.5, 2.0],     # required. Options: [S, S, Sz] in mm, S 1.5 to 3.0,
                                        # Sz 0.5 to 5.0
        "controllable_anatomy_size": [["liver", 0.6]],  # default: [] (none). Options:
                                                        # one [name, size], size 0 to 1,
                                                        # a name from nalvera.models()
        "demographics": {               # default: None (no values). Each value is optional:
            "age": 55,                  # 0 to 120 (trained on 19 to 87)
            "sex": "F",                 # "M" | "F"
            "bmi": 27.5,                # 0 to 75 (trained on 18 to 63); or "weight" in kg,
                                        # 0 to 200 (trained on 22 to 144), never both
            "height": 168,              # 0 to 200 cm (trained on 160 to 190)
        },
        "seed": 3,                      # default: 0. Options: 0 to 2147483647
    },
    budget="personal",                  # default: None (free tasks first, then personal, or
                                        # asks). Options: "personal" | "lab:<id>" | "free" | "ask"
    label="body-mask-01",               # default: None (the file name starts with the task id)
)
finished = nalvera.wait([task])
print(finished[0].parts)                # ['mask', 'labels']
print(nalvera.download(finished, out="generated"))  # default: "results"
