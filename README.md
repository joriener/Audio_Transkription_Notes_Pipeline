# Audio Transcription & Notes Pipeline v5.0

**Local audio/video transcription with speaker diarization and AI-generated meeting or webinar notes.**
Powered by WhisperX (large-v3), Anthropic Claude or Ollama (local), with map-reduce summarisation for long recordings.

---

## What is new in v5.0

- **`large-v3` model** — best transcription accuracy for technical content (GC/MS terminology)
- **CUDA auto-detect** — automatically uses GPU if available, falls back to CPU with int8
- **Transcript cache** — skips whisperx re-run if `*_transcript_speakers.txt` already exists
- **`--whisper-model`** CLI flag — override model per run without editing config
- **`--mode`** CLI flag — switch between `meeting` and `webinar` prompt per run
- **`--force-retranscribe`** CLI flag — ignore cache and re-run whisperx
- **`db.py`** — SQLite transcript log for cross-session tracking
- **`vocabulary.py.example`** — committed example; copy to `vocabulary.py` and extend
- **`install.ps1`** — one-shot installer with GPU/CPU/Verify flags

---

## Usage

```powershell
# Single file (GUI picker if no path given)
python pipeline.py "D:\Videos\meeting.mp4"

# Force language
python pipeline.py "D:\Videos\webinar.mp4" en

# Override mode and model
python pipeline.py --mode webinar --whisper-model medium "file.mp4"

# Quick draft (fast model, no notes)
python pipeline.py --whisper-model base --no-summary "file.mp4"

# Re-transcribe ignoring cache
python pipeline.py --force-retranscribe "file.mp4"

# Transcript only, no notes
python pipeline.py --no-summary "file.mp4"

# Generate notes from existing transcript
python pipeline.py --notes-only "file_transcript_speakers.txt"

# Batch: all *_transcript_speakers.txt in a folder
python pipeline.py --notes-batch "D:\Videos"

# Batch from list file
python pipeline.py --file-list "list.txt"
```

---

## Installation

```powershell
# CPU install (default)
.\install.ps1

# CUDA GPU install (recommended if you have an NVIDIA GPU)
.\install.ps1 -GPU

# Verify installation
.\install.ps1 -Verify
```

---

## Configuration

### 1. `keys.cfg` — secrets

```powershell
Copy-Item keys.cfg.example keys.cfg
# Edit keys.cfg: set LLM_BACKEND, OLLAMA_MODEL, HF_TOKEN
```

Recommended Ollama model for notes: `qwen2.5:14b` (128K context, strong format following).

```powershell
ollama pull qwen2.5:14b
```

### 2. `vocabulary.py` — domain vocabulary

```powershell
Copy-Item vocabulary.py.example vocabulary.py
# Edit vocabulary.py: add your instrument names, acronyms, terms
python vocabulary.py   # preview the prompt
```

### 3. `config` block in `pipeline.py`

| Key | Default | Description |
|---|---|---|
| `whisper_model` | `large-v3` | ASR model size |
| `language` | `auto` | `en`, `de`, or `auto` |
| `batch_size` | `16` | Parallel chunks (reduce on low VRAM) |
| `use_vocabulary` | `True` | Inject domain vocabulary |
| `mode` | `meeting` | `meeting` or `webinar` |
| `single_pass_limit` | `20000` | Chars below which single-pass LLM is used |
| `chunk_size` | `12000` | Chars per map-reduce chunk |

---

## Output files

All output written next to the source file:

| File | Description |
|---|---|
| `*_transcript_speakers.txt` | Full timestamped transcript with speaker labels |
| `*_text.txt` | Plain text grouped by speaker |
| `*_transcript.srt` | SRT subtitle file |
| `*_notes.txt` | Structured meeting/webinar notes |
| `*_notes.docx` | Word document (requires Node.js + docx) |

---

## Transcript log

```powershell
# View all processed files
python db.py
```

---

## Prompt templates

- `meeting_prompt.txt` — structured meeting notes format
- `webinar_prompt.txt` — structured webinar summary format (7 sections)

Both are editable and tracked in Git. The LLM follows these formats strictly via assistant prefill and map-reduce chunking.

---

## Requirements

- Python 3.11
- ffmpeg in PATH
- Ollama running locally (`ollama serve`) — or Anthropic API key
- Node.js — for Word (.docx) output
- HuggingFace token — optional, for speaker diarization
