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

