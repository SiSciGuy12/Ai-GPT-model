# Ai-GPT-model (`SemanticPredictor`)

A zero-dependency, pure-Python statistical language model that combines **n-gram grammar prediction** with **co-occurrence semantic vectors** to generate context-aware text from any `.txt` dataset.

---

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage & Interactive Commands](#usage--interactive-commands)
- [Configuration & Tuning](#configuration--tuning)
- [How It Works](#how-it-works)
- [Changelog](#changelog)
- [License](#license)

---

## Overview

Unlike deep learning models that require GPUs and heavy external frameworks, `Ai-GPT-model` runs using only the **Python Standard Library**. It learns from plain-text files (including automatic header/footer stripping for Project Gutenberg eBooks) and stores its learned vocabulary, grammar patterns, and word-meaning vectors in a compressed `brain.json.gz` file.

---

## Features

- **Zero External Dependencies:** Built 100% with Python's built-in libraries (`collections`, `difflib`, `gzip`, `hashlib`, `json`, `math`, `os`, `random`, `re`).
- **Dual-Layer Learning:**
  - **Grammar Layer:** Learns variable-length word chains (up to `CONTEXT_SIZE`) to maintain local phrasing and syntax.
  - **Semantic Meaning Layer:** Tracks nearby content words within a sliding window (`SEMANTIC_WINDOW`) and uses cosine similarity to steer word choices toward the active topic.
- **Duplicate File Protection:** Uses SHA-256 hashing so re-running `/folder` or `/file` skips already-learned books automatically.
- **Project Gutenberg Ready:** Automatically strips standard Project Gutenberg license headers and footers during file ingestion.
- **Anti-Copying Guardrail:** Enforces `MIN_CHOICES` on longer word chains to prevent verbatim memorization and encourage original phrasing.
- **Compressed Persistent Memory:** Saves and loads its trained state to `brain.json.gz`.

---

## Project Structure

```text
Ai-GPT-model/
├── ai.py               # Core SemanticPredictor class, training logic, and interactive CLI
├── brain.json.gz       # Auto-generated compressed model memory (created after training)
├── LICENSE             # MIT License
└── README.md           # Project documentation
```

---

## Prerequisites

- **Python 3.7+** (No `pip install` or external packages required)
- One or more UTF-8 `.txt` files for training

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Ai-GPT-model
   ```

2. **Run the interactive CLI:**
   ```bash
   python ai.py
   ```

---

## Usage & Interactive Commands

Once `python ai.py` is running, use the following commands inside the prompt:

| Command | Description | Example |
| :--- | :--- | :--- |
| `/file <path.txt>` | Train on a single `.txt` file (skips if already learned) | `/file story.txt` |
| `/folder <path>` | Recursively train on all new `.txt` files in a directory | `/folder ./books` |
| `/prompt <topic>` | Generate a themed response steered by your prompt's topic | `/prompt adventure at sea` |
| `/gen <start>` | Generate text continuing directly from your starting words | `/gen Once upon a time` |
| `/cont` | Continue generating from the most recent output | `/cont` |
| `/meaning <word>` | Inspect learned context clues and semantically similar words | `/meaning forest` |
| `/save` | Manually save current memory to `brain.json.gz` | `/save` |
| `/reset` | Wipe all learned patterns, meanings, and delete the brain file | `/reset` |
| `/quit` | Save any unsaved changes and exit | `/quit` |

---

## Configuration & Tuning

You can adjust the model's behavior by editing the constants at the top of `ai.py`:

### Training Settings *(Requires `/reset` + retrain if changed)*

| Constant | Default | Description |
| :--- | :--- | :--- |
| `CONTEXT_SIZE` | `4` | Number of previous words used for grammar n-gram matching |
| `SEMANTIC_WINDOW` | `10` | Range of nearby content words used to learn word-meaning vectors |

### Generation Settings *(Takes effect immediately)*

| Constant | Default | Description |
| :--- | :--- | :--- |
| `TOPIC_BOOST` | `3.0` | How strongly scene topic similarity boosts candidate word weights (`0.0` = off) |
| `CREATIVITY` | `1.0` | Sampling temperature (`0.5` = safer/focused, `1.0` = balanced, `1.5` = wilder) |
| `MIN_CHOICES` | `2` | Minimum branching options required for 3+ word chains (`1` = allow exact quotes) |
| `MAX_WORDS` | `500` | Maximum number of words generated per turn |
| `MIN_WORDS_BEFORE_STOP` | `100` | Minimum new words generated before stopping at `.`, `!`, or `?` |
| `TOPIC_MEMORY` | `25` | Number of recent words tracked to define the active scene topic |

### File Settings

| Constant | Default | Description |
| :--- | :--- | :--- |
| `MEMORY_FILE` | `"brain.json.gz"` | Filename used to save and load the compressed model state |

---

## How It Works

1. **Tokenization & Content Filtering:** Text is split into words and punctuation while automatically filtering out high-frequency stop words (`> 0.2%` frequency once `total_words > 1000`) without any hardcoded stop-word lists.
2. **Co-Occurrence Meaning Vectors:** Content words within `SEMANTIC_WINDOW` receive inverse-distance weighted links (`1.0 / distance`), pruning to the top 40 neighbors per word on save to keep `brain.json.gz` compact.
3. **Topic-Steered Sampling:** During generation, `SemanticPredictor` backs off from `CONTEXT_SIZE` down to unigrams, boosts candidates whose meaning vectors align with the active `TOPIC_MEMORY` via cosine similarity, and samples using temperature scaling.

---

## Changelog
### v1.0.1
#### Added
- Added this README file
- Added a License file
- Added a Placeholder training data (its not good or enough data. replace it)
### v1.0.0
#### Added
- Initial release of `SemanticPredictor` in `ai.py` using only the Python Standard Library.
- Dual-layer learning combining variable-length n-gram grammar chains (`CONTEXT_SIZE`) and inverse-distance co-occurrence semantic vectors (`SEMANTIC_WINDOW`).
- Interactive CLI with `/file`, `/folder`, `/prompt`, `/gen`, `/cont`, `/meaning`, `/save`, `/reset`, and `/quit` commands.
- Automatic Project Gutenberg header/footer stripping and SHA-256 duplicate file detection.
- Compressed persistent storage via `brain.json.gz` with top-40 neighbor pruning.
- Configurable generation controls (`TOPIC_BOOST`, `CREATIVITY`, `MIN_CHOICES`, `MAX_WORDS`, `MIN_WORDS_BEFORE_STOP`, `TOPIC_MEMORY`).

---

## License

This project is licensed under the [MIT License](LICENSE).

## License

This project is licensed under the [MIT License](LICENSE).
