# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

## What this is

Code of "Ensemble-Based Event Camera Place Recognition Under Varying Illumination" (Joseph, Fischer, Milford, RA-L 2026,
DOI 10.1109/LRA.2025.3641119, arXiv 2509.01968). Python. Events are binned, turned into frames (event count with and
without polarity, time surface, E2VID), described with pretrained VPR networks (MixVPR, MegaLoc, CosPlace, NetVLAD),
compared by negative squared L2 distance, sequence-matched, and the score matrices are averaged. Nothing is trained.

## Pipeline

| Step | File | Output (relative to the working directory) |
| --- | --- | --- |
| events to frames | `load_and_save.py`, `reconstruction/*.py`, `datasets/{brisbane_events,nsvap}.py` | `<dataset_path>/image_reconstructions/fixed_timebins_<dt>/<recon>/<sequence>/@E@N@frame_i@.jpg` |
| one method | `testing.py`, `vpr_methods_evaluation/main.py` (`run_vpr`) | raw similarity matrix `logs/fixed_timebins_<dt>/<ref>_vs_<qry>_<method>_l2_reconstruct_<recon>_<dt>_frame.npy` |
| ensemble | `ablate_ensembles.py` | a row in `results/ablate_ensemble_combination.csv` |
| tables and figures | `evaluate.ipynb` | reads `results/*.csv` and `hpc/*.csv` (the latter only in the git history, commit 605d820) |

Facts worth knowing:

- Ground truth: a reference within 25 m of the query (hard-coded in `run_vpr` and `ablate_ensembles.py`; the `dist_thresh`
  of 10 m in `parser_config.py` is not used by them). Positions are read from the image file names.
- `ablate_ensembles.py` keeps every `int(1 / dt)`-th row and column (1 Hz), applies sequence matching to each member
  (z-score per column, then per row, in the window of the last L queries) and averages. All members weigh the same.
- `--ensemble_over all` uses the full product of methods, reconstructions and time resolutions.
- Sequence folders that hold any file are taken as finished: delete a partly written folder before a new run.
- `testing.py --dataset_path` stops with an argparse error, because `vpr_methods_evaluation/parse.py` parses the same
  command line and does not know the option. Set the path in `parser_config.py`.
- The Brisbane loader needs `paraquet_data/<sequence>/{events.parquet,<sequence>_gps.txt,hot_pixels.txt}`; there is no
  converter from the public hdf5 files. Complete sequences need more than 30 GB of RAM in `load_events`.
- MegaLoc's hub code needs `huggingface_hub` and `safetensors`, which `pixi.toml` does not list.

## Docker (replication)

- `Dockerfile`: Python 3.10, versions of `pixi.toml`, PyTorch 2.5.1 for CUDA 11.8 (works on Pascal GPUs). Usage in its header.
- `docker/run_demo.sh results` (default command): recompute Tables I and II and the single-method means from the authors'
  csv files, CPU only.
- `docker/fetch_data.sh sample|full <data>`: download the sample pieces, or the complete sunset1 and night sequences.
- `docker/run_demo.sh sample`: README commands on the sample set.
- `docker/run_demo.sh full`: Table I, day-night Brisbane. `prepare_full.py` (hdf5 to memory-mapped columns),
  `full_pair.py` (authors' reconstruction and networks), `evaluate_full.py` (independent recall), then the authors'
  `ablate_ensembles.py` with all 64 members.
- `docker/run_demo.sh colour`: repeats the coloured members with the frames of README step 1. `process_and_save_sequence()` saves blue/green
  frames (as in the paper), `load_save_data()` (used by `testing.py`) red/green ones; the published numbers belong to blue/green.
- The scripts run in a copy of the repository under `/work`, so tracked files are never changed.
- `GPU_LOCK` (a file to lock) and `GPU_TURN` (seconds) are optional, for a GPU shared by several jobs.
