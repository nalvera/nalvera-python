# Changelog

## Unreleased

- FastSurfer (`fastsurfer`) is on the platform: brain segmentation on T1-weighted MRI in three tasks, the whole brain (`brain`), the cerebellum (`cerebellum`) and the hypothalamus with the small structures around it (`hypothalamus`). It runs like any other segmentation model, and `nalvera.models()` lists it. The package's code is unchanged.
- The steps to an API key follow the website's menu: click your initials, then Settings → API.
- A generation task takes at most 60 inference steps (a Body mask 200), and fewer volumes at a large size. `nalvera.models()` lists both limits for each generation task (`num_inference_steps`, `max_volumes`). The package's code is unchanged.
- An encrypted scan (`encrypt=True`) opens only in the account it was made for: the account's email address is part of the file's key (container version 3). Nalvera.AI will stop reading files encrypted by version 0.2.0 and earlier; upgrade the package to go on encrypting: `pip install --upgrade nalvera`.

## 0.2.0

- Radiomic features. `nalvera.run(..., radiomics="basic")` computes first-order, shape and texture features for every structure of a segmentation, `"full"` on filtered images too, and `nalvera.compute_radiomics(tasks)` does so for tasks that have finished. `nalvera.wait` follows them, `Task.radiomics` holds their state, `download(part="radiomics")` saves the table (CSV), and `radiomics=` in `estimate_run` and `estimate` adds their cost. On the command line: the option `--radiomics` of `nalvera run` and `nalvera estimate`, `--part radiomics` of `nalvera download`, and the command `nalvera radiomics`. The MCP tools `estimate_cost`, `run_scan` and `download_result` take them too. Examples: `examples/radiomic_features.py` and `examples/notebooks/radiomic_features.ipynb`.
- FennecSeg (`fennecseg`) is on the platform: nine CT tasks that each outline a group of structures (abdominal organs, vertebrae, lungs and heart, ribs, large bones, hip and back muscles, vessels, brain and bowel, arm and leg bones). It runs like any other segmentation model, and `nalvera.models()` lists it. The package's code is unchanged.
- `nalvera.generate` runs MAISI-v2's Body mask task, `rflow-mask`: a synthetic CT label map with no image, shaped by an optional organ or tumour size and the person's age, sex, weight or BMI, and height. `download` saves the mask and its label table (CSV) in one ZIP, or one of them with `part="mask"` or `part="labels"`. Example: `examples/generate_body_mask.py`. The package's code is unchanged; the platform added the task.
- Credits follow Nalvera.AI's pricing of November 2026. `nalvera whoami` and `budgets()` name the two personal balances: plan credits, spent first, with the date they renew or end, and top-up credits, which never expire. `budgets()["personal"]` has `plan_credits`, `topup_credits`, `plan_credits_next_at` and `plan_credits_end_at`; `monthly_left` and `topup` stay.
- `nalvera models` and `models()` show each task's rate in credits per million voxels, and the processing fee every task adds. The MCP tools `list_models` and `get_budgets` return the same.
- When a web server in front of Nalvera.AI refuses a request without the platform's own answer (HTTP 413), the message says so and suggests trying again later. It used to say the file was larger than the platform accepts, even when the file was within the limit.
- The README links each model to its page on Nalvera.AI, and its Links add the models overview and the browser tools. The package's code is unchanged.

## 0.1.1

Documentation only. The package's functions are unchanged.

- The README's introduction is shorter, and it says which account may use the API: any verified Nalvera.AI account.
- `examples/list_models_and_tasks.py` prints the table `nalvera.models()` returns, in two lines.

## 0.1.0

First release.

### Run AI tasks from Python

- `nalvera.login(email, api_key)` signs in. `nalvera.run`, `wait`, `download`, `models`, `budgets`, `estimate` and the other functions take the same arguments as the methods of `nalvera.Client`.
- `nalvera.models()` lists the models and tasks the platform offers.
- Tasks run on NIfTI files, folders of NIfTI files and DICOM folders.
- `nalvera.generate` makes a synthetic CT or brain MRI volume with MAISI-v2, with no input scan.
- `nalvera.wait` shows the queue position, the time waited and the time running. `nalvera.download` saves results under the original scan names.
- `nalvera.run_in_background` runs without blocking.
- The same call again queues, charges and downloads nothing twice; `force=True` queues the work again.
- The package keeps its requests below the key's limits and waits when the platform asks it to.

### Privacy

- Each scan is anonymized on your computer before upload: a new NIfTI header from an allow-list, and a neutral code as the file name.
- DICOM is converted to NIfTI on your computer. No DICOM tag is uploaded.
- The record that links each code to its original file stays on your computer, in the package's configuration folder.
- `nalvera.save_anonymized(paths, out)` writes the files a run would upload. It sends nothing and needs no key.
- The anonymizer removes nothing from the image: a face in a head scan and text burned in stay.
- Encrypted uploads (`encrypt=True`) are a second layer on top of HTTPS. When the package cannot encrypt, nothing is uploaded.

### Credits and budgets

- Free tasks are used first. `budget=` names what pays after them: `"personal"` or `"lab:<id>"`. `"free"` uses free tasks only.
- A run is priced from each scan's size before anything is uploaded. `nalvera.estimate_run` shows the cost without uploading.
- `max_credits` caps what a run may charge.

### Notebooks and the command line

- In a Jupyter notebook each call shows its progress in one display, and the values the functions return show as tables.
- `nalvera.login()` with no arguments asks for the email and the key with hidden input, and saves nothing in the notebook.
- The `nalvera` command does the same work from a terminal or a shell script, with stable exit statuses.
- `examples/` holds Python scripts, three notebooks and command-line files.

### AI assistants

- `python -m nalvera.mcp` starts a local MCP server (`pip install "nalvera[mcp]"`). It reads and writes only the folders in `NALVERA_MCP_ALLOWED_DIRS`, and it spends credits only with a budget and a `max_credits` cap.
- `skills/nalvera/SKILL.md` in the repository holds the instructions for assistants that load skills.

### Keys

- `nalvera.login(..., remember=True)` stores the key in the system keychain with `nalvera[keyring]`, else in the package's configuration folder.
- `SECURITY.md` says how the package stores and sends the key, what leaves your computer and what stays.

### Requirements

- Python 3.10 or later.
- `requests`, `urllib3`, `numpy`, `nibabel` and `cryptography`. `dcm2niix` converts DICOM and is installed with the package where a build of it exists.
