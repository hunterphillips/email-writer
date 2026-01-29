# Email Writer

Educational tool for fine-tuning OpenAI models to write emails in a personal style, using Gmail .mbox exports as training data.

**Design principle**: Simplicity and learnability over production features. Scripts are self-contained with no databases or complex frameworks.

## Stack

- Python 3.12+
- OpenAI API (fine-tuning + chat completions)
- Streamlit (web UI)
- BeautifulSoup4 (HTML parsing for email extraction)

## Structure

- `prepare_data.py` — CLI: parse mbox, clean emails, enhance prompts, split dataset
- `finetune.py` — CLI: upload data to OpenAI, create and monitor fine-tuning job
- `test_model.py` — CLI: interactive testing with `/compare` command
- `streamlit_app.py` — Web UI wrapping all 3 steps in tabs
- `lib/config.py` — All tunable constants (models, thresholds, costs, file names)
- `lib/email_cleaner.py` — Mbox parsing, MIME extraction, text cleaning, filtering, conversation pairing
- `lib/prompt_enhancer.py` — Batched OpenAI calls to replace generic prompts with specific instructions
- `ui/` — Streamlit tab modules (`prepare_data_ui.py`, `finetune_ui.py`, `test_model_ui.py`, `shared.py`)

## Development

### Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY
```

### Running

```bash
# Web UI
streamlit run streamlit_app.py

# CLI workflow
python prepare_data.py path/to/Sent.mbox your.email@gmail.com
python finetune.py
python test_model.py
```

### Verification

No test suite exists. Verify changes manually via the CLI workflow or Streamlit UI.

## Architecture Notes

- **Dual interfaces**: Every workflow step has both a CLI script and a Streamlit UI tab. Changes to core logic in `lib/` apply to both, but `ui/shared.py` duplicates some helpers from the CLI scripts (`estimate_cost`, `split_dataset`, `write_jsonl`, `generate_email`). Keep both in sync.
- **Generated files** (gitignored): `training.jsonl`, `validation.jsonl`, `model_info.json`, `current_finetuning_job.json`
- **Graceful degradation**: If prompt enhancement fails, the pipeline continues with original prompts.

## Additional Context

- `README.md` — Detailed usage guide, cost estimates, FAQ, troubleshooting
- `lib/config.py` — All configurable settings and their defaults
