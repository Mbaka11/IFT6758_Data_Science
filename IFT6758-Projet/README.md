# IFT6758 — NHL Data Science

Our project collects NHL play-by-play data, converts it into event tables, and explores shots and goals through notebooks and interactive visualizations. Reusable code lives in the `ift6758` package.

The project is based on the [course repository template](https://github.com/milarobotlearningcourse/data_science_project). Its original `Question 1 sample.ipynb` and `get_player_stats()` helper demonstrate Hockey-Reference player tables; they are not our NHL play-by-play acquisition workflow.

The repository also includes an image of the NHL ice rink.
It has the correct location of lines, faceoff dots, and length/width ratio as the real NHL rink.
Note that the rink is 200 feet long and 85 feet wide, with the goal line 11 feet from the nearest edge of the rink, and the blue line 75 feet from the nearest edge of the rink.

<p align="center">
<img src="./figures/nhl_rink.png" alt="NHL Rink is 200ft x 85ft." width="400"/>
<p>

The image can be found in [`./figures/nhl_rink.png`](./figures/nhl_rink.png).

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python, dependencies and the virtual environment.
Install it by following the [installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Then, from the root of the repository:

    uv sync

This creates a `.venv/` folder with a compatible Python version (see `requires-python` in `pyproject.toml`), installs the dependencies locked in `uv.lock`, and installs the `ift6758` package in editable mode (changes to the code are picked up without reinstalling).

Run anything inside the environment with `uv run`:

    uv run jupyter lab
    uv run python my_script.py

Jupyter launched this way already uses the project environment, so there is no kernel to register.
If you use another editor, point its Python interpreter / notebook kernel to the `.venv/` environment.

### Managing dependencies

Add or remove packages with `uv` rather than `pip`, so that `pyproject.toml` and `uv.lock` stay up to date:

    uv add scikit-learn          # runtime dependency
    uv add --dev pytest          # development-only dependency
    uv remove scikit-learn

Commit both `pyproject.toml` and `uv.lock`; teammates then just run `uv sync` to get the exact same environment.

## Notebooks

- [`notebooks/milestone_1/`](notebooks/milestone_1/): Milestone 1 notebooks, including the original course samples and Qwen setup.
- [`notebooks/milestone_2/`](notebooks/milestone_2/): Milestone 2 notebooks, added as each section is developed.

Start Jupyter from the project root with `uv run jupyter lab`. Notebooks that use local project files find the root by searching their working directory and its parents for `pyproject.toml` and `ift6758/`. Keep reusable Python code in the package rather than duplicating it across milestones.

The original submission layout remains available in the [`milestone-1` release](https://github.com/Facu-alfaro/IFT6758-Projet/releases/tag/milestone-1).

## Section 1 — Data acquisition

1. Copy `.env.example` to `.env` if you want to change `NHL_DATA_DIR` (default: `data/raw/nhl`). Relative paths are resolved against the project root. Neither `.env` nor raw data belongs in Git.
2. Open [`1_1_Data_Acquisition.ipynb`](notebooks/milestone_1/1_1_Data_Acquisition.ipynb). All download flags are off by default. Start with the single-game example or the two-game pilot before enabling the full eight-season download.
3. Completed files are reused on later runs. Inspect failures before claiming full coverage. An offline audit verified 10,395 local games across 2016–17 to 2023–24, with no missing or extra files relative to the cached season lists.

For the RAG comparison, section 7 of [`1_2_RAG_Data_Acquisition.ipynb`](notebooks/milestone_1/1_2_RAG_Data_Acquisition.ipynb) summarizes the **saved results without loading Qwen**. The original documentation snapshots, prompts, responses and local test records are retained separately, not versioned in this repository. To create a new generation, use the Colab setup below and sections 1–6 of the RAG notebook.

**AI assistance and reference provenance.** AI assistance was used in developing the acquisition reference and workflow helpers, and for reviews. Historical comparison files call the local implementation `manual`; this is a historical label, not a claim that the code was written without LLM-generated code. The course's independent-manual-reference requirement remains to be clarified with the course staff. The reported technical tests do not resolve that requirement.

## LLM setup

All LLM tasks must use [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
A loading function is provided in [`ift6758/llm/qwen.py`](./ift6758/llm/qwen.py):

```python
from ift6758.llm import load_model

model, tokenizer = load_model()
```

Running it with a GPU is recommended.
See the [model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for how to prompt the model and the recommended generation settings.

### Running locally

The LLM dependencies (`torch`, `transformers`, ...) are an optional extra, so install them with:

    uv sync --extra llm

To check that everything works (the first run downloads ~8 GB of weights to the Hugging Face cache):

    uv run python -m ift6758.llm.qwen

### Running on Google Colab

The suggested environment is a Colab T4 GPU.
Colab notebooks run in Colab's own Python environment rather than uv.
[`notebooks/milestone_1/LLM setup.ipynb`](./notebooks/milestone_1/LLM%20setup.ipynb) installs the same package versions as `uv.lock` on Colab, clones your repository, and loads the model; use it as a starting point for your LLM notebooks.
