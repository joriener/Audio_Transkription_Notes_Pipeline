# Audio Transcription & Notes Pipeline

Automatic audio and video transcription with speaker diarization and AI-generated meeting or webinar notes.

## Stack

- [WhisperX](https://github.com/m-bain/whisperX) — large-v3 model, GPU-accelerated
- [Pyannote](https://github.com/pyannote/pyannote-audio) — speaker diarization
- LLM backend: Anthropic Claude (cloud) or Ollama (local)
- Word output via Node.js [docx](https://www.npmjs.com/package/docx) package

## Project Files

| File | Purpose | In Git |
|---|---|---|
| `pipeline.py` | Main script | yes |
| `keys.cfg` | API keys and backend settings | no |
| `keys.cfg.example` | Template for keys.cfg | yes |
| `meeting_prompt.txt` | LLM prompt for meeting mode | yes |
| `webinar_prompt.txt` | LLM prompt for webinar mode | yes |

## Installation

Requirements: Windows 10/11, NVIDIA GPU with CUDA, Python 3.11, Node.js v18+.

### Step 1: Check prerequisites

```powershell
# Requires PowerShell 7+
C:\Python\Python311\python.exe --version    # expected: Python 3.11.x
nvidia-smi                                   # shows GPU and CUDA version
node --version                               # expected: v18 or higher
npm --version
```

Node.js download if not installed: https://nodejs.org (LTS version)

### Step 2: Install CUDA Toolkit (if not already present)

PyTorch and WhisperX require CUDA 11.8 or 12.1.
Download: https://developer.nvidia.com/cuda-downloads

```powershell
# Requires PowerShell 7+
nvcc --version
```

### Step 3: Install PyTorch with CUDA

```powershell
# Requires PowerShell 7+
# CUDA 12.1 (recommended for current GPUs):
C:\Python\Python311\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 (older GPUs):
# C:\Python\Python311\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify GPU is detected:
C:\Python\Python311\python.exe -c "import torch; print(torch.cuda.is_available())"
# Output must be: True
```


### Step 4: Install WhisperX and dependencies

```powershell
# Requires PowerShell 7+
C:\Python\Python311\python.exe -m pip install whisperx
C:\Python\Python311\python.exe -m pip install pyannote.audio
```

### Step 5: Install LLM backend

```powershell
# Requires PowerShell 7+
# Option A: Anthropic Claude (cloud, requires API key)
C:\Python\Python311\python.exe -m pip install anthropic

# Option B: Ollama (local, no API key needed)
# Download: https://ollama.com/download/windows
# After installation, pull a model:
ollama pull llama3
# Start the Ollama service:
ollama serve
```

### Step 6: Install Node.js package for Word output

```powershell
# Requires PowerShell 7+
# Run inside the project folder:
cd D:\Claude\Audio_Transkriptor_Summary
npm install docx
```

### Step 7: Get a HuggingFace token (for speaker diarization)

1. Create an account: https://huggingface.co/join
2. Generate a token: https://huggingface.co/settings/tokens (Read token is sufficient)
3. Request model access: https://huggingface.co/pyannote/speaker-diarization-3.1
   (one-time acceptance of the terms of use required)

### Step 8: Configure keys

```powershell
# Requires PowerShell 7+
cd D:\Claude\Audio_Transkriptor_Summary
Copy-Item keys.cfg.example keys.cfg
notepad keys.cfg
```

### Step 9: First run

```powershell
# Requires PowerShell 7+
C:\Python\Python311\python.exe pipeline.py "D:\Videos\test.mp4"
```

On the first run WhisperX downloads the large-v3 model (approx. 3 GB). This may take a few minutes.

### Troubleshooting

| Problem | Solution |
|---|---|
| `torch.cuda.is_available()` returns `False` | PyTorch installed without CUDA; repeat Step 3 |
| `whisperx` not found | Run `pip install whisperx` using Python 3.11 |
| `DOCX OK` not printed | Run `npm install docx` inside the project folder |
| Pyannote token error | Request model access in Step 7 |
| `ollama: command not found` | Reinstall Ollama and restart PowerShell |

*Table 1. Common installation problems and solutions.*


## Usage

```powershell
# Requires PowerShell 7+

# GUI file selection
C:\Python\Python311\python.exe pipeline.py

# Direct file path
C:\Python\Python311\python.exe pipeline.py "D:\Videos\meeting.mp4"

# Force language
C:\Python\Python311\python.exe pipeline.py "D:\Videos\meeting.mp4" de

# Generate notes from an existing transcript
C:\Python\Python311\python.exe pipeline.py --notes-only "transcript.txt"

# Batch: generate notes for all *_transcript_speakers.txt in a folder
C:\Python\Python311\python.exe pipeline.py --notes-batch "D:\Videos"

# Transcript only, skip notes
C:\Python\Python311\python.exe pipeline.py --no-summary "video.mp4"

# Batch from file list
C:\Python\Python311\python.exe pipeline.py --file-list "D:\Videos\list.txt"
```

### Batch list format (list.txt)

```
D:\Videos\meeting_en.mp4
D:\Videos\webinar_de.mp4|de
D:\Videos\mixed.mp4|auto
# Lines starting with # are ignored
```

## Output Files

| File | Content |
|---|---|
| `*_transcript_speakers.txt` | Full transcript with timestamps and speaker labels |
| `*_text.txt` | Plain text grouped by speaker |
| `*_transcript.srt` | Subtitle file |
| `*_notes.txt` | Meeting or webinar notes as plain text |
| `*_notes.docx` | Meeting or webinar notes as a formatted Word document |

## Switching LLM Backend

Edit `keys.cfg`:

```
LLM_BACKEND=ollama
OLLAMA_MODEL=llama3.1:8b
```

Ollama must be running locally: `ollama serve`

## Meeting vs. Webinar Mode

In `pipeline.py`, CONFIG block:

```python
"mode": "meeting"   # or: "webinar"
```

The active prompt file is selected automatically:
- meeting mode: `meeting_prompt.txt`
- webinar mode: `webinar_prompt.txt`

Both files are plain text and can be edited at any time without touching the script.

## Security

- No credentials in code or in Git.
- `keys.cfg` is listed in `.gitignore` and will never be committed.
- `keys.cfg.example` is the safe template without real keys.
- Prompts are versioned as plain text files and editable at any time.

## License

MIT
