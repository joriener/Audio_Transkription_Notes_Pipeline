"""
=============================================================
  AUDIO TRANSCRIPTION & NOTES PIPELINE  v5.0
  Single-file configuration and entry point.
  v5.0: large-v3, CUDA auto-detect, transcript cache,
        --whisper-model/--mode/--force-retranscribe CLI,
        SQLite transcript log, vocabulary.py.example.
=============================================================
USAGE:
  python pipeline.py                                    (GUI file selection)
  python pipeline.py "C:/Videos/meeting.mp4"           (direct path)
  python pipeline.py "C:/Videos/meeting.mp4" en        (force language)
  python pipeline.py --mode webinar "webinar.mp4"      (override mode)
  python pipeline.py --whisper-model base "file.mp4"   (faster model)
  python pipeline.py --force-retranscribe "file.mp4"   (ignore cache)
  python pipeline.py --notes-only "transcript.txt"     (notes from existing transcript)
  python pipeline.py --notes-batch "D:/Videos"         (notes for all *_transcript_speakers.txt)
  python pipeline.py --no-summary "video.mp4"          (transcript only, no notes)
  python pipeline.py --file-list "list.txt"            (batch: one file per line)
  python pipeline.py --file-list "list.txt" --no-summary

FORMAT list.txt (pipe separator for language is optional):
  D:\\Videos\\meeting_en.mp4
  D:\\Videos\\webinar_de.mp4|de
  D:\\Videos\\mixed.mp4|auto
  # Lines starting with # are ignored

OUTPUT FILES (written next to the source file):
  *_transcript_speakers.txt   Full transcript with timestamps and speakers
  *_text.txt                  Plain text grouped by speaker
  *_transcript.srt            Subtitle file
  *_notes.txt                 Meeting/Webinar notes as text  (unless --no-summary)
  *_notes.docx                Meeting/Webinar notes as Word  (unless --no-summary)

CONFIGURATION FILES (all in the same folder as this script):
  keys.cfg            API keys and backend settings (excluded from Git)
  keys.cfg.example    Template for keys.cfg
  vocabulary.py       Domain vocabulary for improved ASR accuracy
  meeting_prompt.txt  LLM prompt for meeting mode  (editable, tracked in Git)
  webinar_prompt.txt  LLM prompt for webinar mode  (editable, tracked in Git)
"""
# =============================================================
#  CONFIGURATION - adjust here, no credentials in this file!
# =============================================================
CONFIG = {
    # --- Whisper model ---
    "whisper_model":    "large-v3",     # tiny | base | small | medium | large-v3
    "language":         "auto",         # de | en | auto  (overridden per file in list.txt)
    "batch_size":       16,             # reduce to 4-8 on CPU or low VRAM
    "compute_type":     "float16",      # float16 (GPU) | int8 (CPU / low VRAM)

    # --- Domain vocabulary for improved ASR accuracy ---
    # Biases Whisper towards GC/MS and analytical instrumentation terms.
    # Set False to disable. See vocabulary.py to extend.
    "use_vocabulary":   True,

    # --- Anthropic Claude model (used when LLM_BACKEND=anthropic) ---
    "claude_model":     "claude-sonnet-4-20250514",

    # --- Pipeline mode ---
    "mode":             "meeting",      # meeting | webinar

    # --- Map-reduce chunking for long transcripts ---
    # Transcripts shorter than single_pass_limit are summarised in one LLM call.
    # Longer transcripts are split into chunks, each summarised independently,
    # then merged. This prevents hallucination from context overflow.
    "single_pass_limit":  20_000,       # chars — below this: single pass
    "chunk_size":         12_000,       # chars per chunk in map-reduce

    # --- Prompt files (relative to script directory) ---
    "meeting_prompt_file": "meeting_prompt.txt",
    "webinar_prompt_file": "webinar_prompt.txt",
}

# =============================================================
#  CODE - no changes needed below this line
# =============================================================
import sys
import os
import gc
import json
import subprocess
import traceback
import warnings
from pathlib import Path
from datetime import datetime

# Suppress noisy warnings before any heavy imports
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*Lightning automatically upgraded.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")

import logging
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("whisperx").setLevel(logging.WARNING)


def load_keys():
    """Load keys.cfg from the script directory. Missing file: warning only."""
    base = Path(__file__).parent
    cfg_path = base / "keys.cfg"
    if not cfg_path.exists():
        print(f"  NOTICE: keys.cfg not found in {base}")
        print(f"  Template: copy keys.cfg.example and fill in your values.")
        return
    with open(cfg_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())


def load_prompt(filename):
    """Load a prompt from a .txt file in the script directory."""
    path = Path(__file__).parent / filename
    if not path.exists():
        print(f"  ERROR: Prompt file not found: {path}")
        sys.exit(1)
    return path.read_text(encoding="utf-8")


def get_llm_config():
    """Read LLM configuration from environment variables (loaded from keys.cfg)."""
    backend = os.environ.get("LLM_BACKEND", "ollama").lower()
    return {
        "backend":          backend,
        "anthropic_key":    os.environ.get("ANTHROPIC_API_KEY", ""),
        "ollama_base_url":  os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model":     os.environ.get("OLLAMA_MODEL", "qwen2.5:14b"),
        "hf_token":         os.environ.get("HF_TOKEN", ""),
    }


def get_vocabulary_prompt(language: str | None) -> str | None:
    """
    Load domain vocabulary from vocabulary.py and return a prompt string.
    Returns None if vocabulary.py is missing or use_vocabulary is False.
    """
    if not CONFIG.get("use_vocabulary"):
        return None
    try:
        from vocabulary import build_initial_prompt, SUPPORTED_LANGUAGES
        lang = language if language and language != "auto" else None
        prompt = build_initial_prompt(lang)
        print(f"  Vocabulary: {len(prompt.split())} words loaded for language '{lang or 'en'}'.")
        return prompt
    except ImportError:
        print("  Vocabulary: vocabulary.py not found — transcribing without domain hints.")
        return None


def select_audio_file():
    """Open a GUI file picker when no file argument is given."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        file = filedialog.askopenfilename(
            title="Select audio or video file",
            filetypes=[
                ("Audio/Video", "*.mp4 *.mp3 *.wav *.m4a *.ogg *.flac *.mov *.avi *.mkv *.webm"),
                ("All files", "*.*")
            ]
        )
        root.destroy()
        return file
    except Exception:
        print("GUI not available. Provide the file path as a command-line argument.")
        sys.exit(1)


def transcribe(file, output_prefix, language_override=None, whisper_model_override=None,
               force_retranscribe=False):
    """Steps 1-4: WhisperX transcription + word alignment + speaker diarization.
    Uses transcript cache: skips whisperx if *_transcript_speakers.txt exists.
    Pass force_retranscribe=True to ignore the cache.
    """
    import whisperx

    # Transcript cache: skip re-transcription if file already exists
    speakers_file = output_prefix + "_transcript_speakers.txt"
    text_file     = output_prefix + "_text.txt"
    if Path(speakers_file).exists() and not force_retranscribe:
        print(f"  Transcript cache found — skipping whisperx ({Path(speakers_file).name}).")
        print(f"  Delete the file or use --force-retranscribe to re-transcribe.")
        return speakers_file, text_file

    llm = get_llm_config()
    language = language_override if language_override else CONFIG["language"]
    model_size = whisper_model_override or CONFIG["whisper_model"]

    # GPU auto-detect: use CUDA if available, fall back to CPU gracefully
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            compute_type = CONFIG["compute_type"]   # float16 on GPU
            print(f"  GPU detected: CUDA ({torch.cuda.get_device_name(0)})")
        else:
            device = "cpu"
            compute_type = "int8"                   # int8 on CPU
            print(f"  No GPU detected: using CPU with int8.")
    except ImportError:
        device = "cpu"
        compute_type = "int8"

    print(f"\n{'='*60}")
    print(f"  STEP 1/4: Loading Whisper model ({model_size})")
    print(f"  Language: {language}  |  Device: {device}  |  Compute: {compute_type}")
    print(f"{'='*60}")

    model = whisperx.load_model(
        model_size, device,
        compute_type=compute_type,
        language=language if language != "auto" else None
    )

    # Inject domain vocabulary into model options before transcription
    vocab_prompt = get_vocabulary_prompt(language if language != "auto" else None)
    if vocab_prompt and hasattr(model, "options"):
        try:
            model.options = model.options._replace(initial_prompt=vocab_prompt)
            print(f"  Vocabulary injected via model.options.initial_prompt.")
        except Exception as e:
            print(f"  Vocabulary injection skipped: {e}")

    print(f"\n  STEP 2/4: Transcribing audio...")
    audio = whisperx.load_audio(file)
    result = model.transcribe(audio, batch_size=CONFIG["batch_size"])
    detected_language = result["language"]
    print(f"  Detected language: {detected_language}")
    del model; gc.collect()

    print(f"\n  STEP 3/4: Word-level alignment...")
    model_a, metadata = whisperx.load_align_model(
        language_code=detected_language, device=device
    )
    result = whisperx.align(
        result["segments"], model_a, metadata, audio, device,
        return_char_alignments=False
    )
    del model_a; gc.collect()

    if llm["hf_token"] and not llm["hf_token"].startswith("hf_..."):
        print(f"\n  STEP 4/4: Speaker diarization...")
        from whisperx.diarize import DiarizationPipeline
        diarize_model = DiarizationPipeline(token=llm["hf_token"], device=device)
        diarize_segments = diarize_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)
        print(f"  Speaker diarization complete.")
    else:
        print(f"\n  No HF_TOKEN set — skipping speaker diarization.")

    return _write_transcript_files(file, result, output_prefix)

def _write_transcript_files(file, result, output_prefix):
    """Write transcript, text, and SRT files from whisperx result."""
    speakers_file = output_prefix + "_transcript_speakers.txt"
    text_file     = output_prefix + "_text.txt"
    srt_file      = output_prefix + "_transcript.srt"

    with open(speakers_file, "w", encoding="utf-8") as f:
        f.write(f"Transcript: {Path(file).name}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 60 + "\n\n")
        current_speaker = None
        for seg in result["segments"]:
            speaker = seg.get("speaker", "SPEAKER")
            start, end = seg["start"], seg["end"]
            text = seg["text"].strip()
            ts = f"[{int(start//60):02d}:{int(start%60):02d} - {int(end//60):02d}:{int(end%60):02d}]"
            if speaker != current_speaker:
                f.write(f"\n{speaker}:\n")
                current_speaker = speaker
            f.write(f"  {ts} {text}\n")

    with open(text_file, "w", encoding="utf-8") as f:
        current_speaker = None
        for seg in result["segments"]:
            speaker = seg.get("speaker", "SPEAKER")
            if speaker != current_speaker:
                f.write(f"\n{speaker}:\n")
                current_speaker = speaker
            f.write(f"  {seg['text'].strip()}\n")

    def fmt_srt(t):
        return f"{int(t//3600):02d}:{int((t%3600)//60):02d}:{int(t%60):02d},{int((t-int(t))*1000):03d}"

    with open(srt_file, "w", encoding="utf-8") as f:
        for i, seg in enumerate(result["segments"], 1):
            s, e = seg["start"], seg["end"]
            speaker = seg.get("speaker", "")
            text = seg["text"].strip()
            f.write(f"{i}\n{fmt_srt(s)} --> {fmt_srt(e)}\n")
            f.write(f"[{speaker}] {text}\n\n" if speaker else f"{text}\n\n")

    print(f"\n  Transcript saved: {speakers_file}")

    # Log to SQLite transcript database
    try:
        from db import TranscriptDB
        segs = result.get("segments", [])
        dur = segs[-1]["end"] if segs else 0
        TranscriptDB().log(
            file_path=file,
            whisper_model=CONFIG["whisper_model"],
            language=result.get("language", "auto"),
            segment_count=len(segs),
            duration_sec=dur,
        )
    except Exception as e:
        pass  # DB logging is non-critical

    return speakers_file, text_file


# =============================================================
#  LLM NOTES GENERATION — with map-reduce for long transcripts
# =============================================================

def _chat_ollama(system: str, user: str, llm: dict,
                 num_predict: int = 4096, prefill: str = "") -> str:
    """
    POST to Ollama /api/chat with optional assistant prefill.
    Returns assistant content or raises on error.
    """
    import urllib.request
    url = llm["ollama_base_url"].rstrip("/") + "/api/chat"
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
    if prefill:
        messages.append({"role": "assistant", "content": prefill})
    payload = json.dumps({
        "model":   llm["ollama_model"],
        "messages": messages,
        "stream":  False,
        "options": {"num_predict": num_predict, "temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "").strip()
    if prefill:
        return prefill + content
    return content


def _chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text into chunks at newline boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        split_at = text.rfind("\n", start, end)
        if split_at <= start:
            split_at = end
        chunks.append(text[start:split_at])
        start = split_at + 1
    return chunks


def _summarise_chunk_ollama(chunk: str, chunk_num: int, total: int, llm: dict) -> str:
    """Extract bullet-point notes from a single transcript chunk."""
    system = (
        "You are a precise note-taker. Extract key facts, topics, decisions, "
        "quotes, questions, answers, and action items from the transcript excerpt. "
        "Output only concise bullet points. Do not invent content. "
        f"This is part {chunk_num} of {total}."
    )
    user = f"---EXCERPT---\n{chunk}\n---END---"
    notes = _chat_ollama(system, user, llm, num_predict=1024)
    print(f"  Chunk {chunk_num}/{total} summarised ({len(notes)} chars).")
    return notes


def _build_strict_system(system_prompt: str, first_heading: str) -> str:
    """Add mandatory format enforcement to the system prompt."""
    return (
        system_prompt
        + f"\n\nCRITICAL: Your response MUST begin with exactly '{first_heading}'."
        + "\nDo NOT write any introduction or preamble before that heading."
        + "\nOutput ALL sections in the exact order shown. No deviations."
    )


def llm_request(system_prompt: str, user_prompt: str,
                first_heading: str = "") -> str | None:
    """
    Send a request to the configured LLM backend.
    For long transcripts (Ollama), uses map-reduce chunking to prevent
    hallucination from context window overflow.

    Args:
        system_prompt:  The prompt template (meeting_prompt.txt or webinar_prompt.txt)
        user_prompt:    The full transcript text with filename/date header
        first_heading:  Expected first line of structured output (used for prefill)

    Returns:
        Notes text or None on error.
    """
    llm = get_llm_config()
    backend = llm["backend"]

    if backend == "anthropic":
        if not llm["anthropic_key"] or llm["anthropic_key"].startswith("sk-ant-..."):
            print("\n  ANTHROPIC_API_KEY not set in keys.cfg — skipping notes generation.")
            return None
        import anthropic
        client = anthropic.Anthropic(api_key=llm["anthropic_key"])
        message = client.messages.create(
            model=CONFIG["claude_model"],
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        return message.content[0].text

    elif backend == "ollama":
        # Extract transcript text from user_prompt for length check
        transcript_start = user_prompt.find("TRANSCRIPT:\n")
        if transcript_start >= 0:
            transcript_text = user_prompt[transcript_start + 12:]
        else:
            transcript_text = user_prompt

        single_pass_limit = CONFIG.get("single_pass_limit", 20_000)
        chunk_size        = CONFIG.get("chunk_size", 12_000)

        strict_system = _build_strict_system(system_prompt, first_heading) if first_heading else system_prompt

        if len(transcript_text) <= single_pass_limit:
            # Short transcript: single-pass summarisation
            print(f"  Transcript: {len(transcript_text):,} chars — single-pass mode.")
            try:
                return _chat_ollama(
                    strict_system, user_prompt, llm,
                    num_predict=4096,
                    prefill=first_heading + "\n" if first_heading else "",
                )
            except Exception as e:
                print(f"\n  Ollama error: {e}")
                return None
        else:
            # Long transcript: map-reduce chunking
            print(f"  Transcript: {len(transcript_text):,} chars — map-reduce mode "
                  f"(chunk size: {chunk_size:,} chars).")
            chunks = _chunk_text(transcript_text, chunk_size)
            print(f"  Map phase: {len(chunks)} chunks to summarise...")
            chunk_notes = []
            for i, chunk in enumerate(chunks, 1):
                try:
                    notes = _summarise_chunk_ollama(chunk, i, len(chunks), llm)
                    chunk_notes.append(notes)
                except Exception as e:
                    print(f"  Chunk {i} failed: {e} — skipping.")

            if not chunk_notes:
                print("  All chunks failed — aborting notes generation.")
                return None

            # Reduce: merge chunk notes into structured output
            combined = "\n\n".join(
                f"--- Notes from part {i+1} ---\n{n}"
                for i, n in enumerate(chunk_notes)
            )
            merge_user = (
                "The following are concise notes from different parts of a transcript. "
                "Consolidate into the structured format. Remove duplicates. "
                f"Begin your response with {first_heading}.\n\n"
                f"---NOTES---\n{combined}\n---END---"
            )
            print(f"  Reduce phase: merging {len(chunk_notes)} chunk summaries...")
            try:
                return _chat_ollama(
                    strict_system, merge_user, llm,
                    num_predict=4096,
                    prefill=first_heading + "\n" if first_heading else "",
                )
            except Exception as e:
                print(f"\n  Ollama merge error: {e}")
                return None
    else:
        print(f"\n  Unknown LLM_BACKEND: '{backend}'. Set 'anthropic' or 'ollama' in keys.cfg.")
        return None


def generate_notes(transcript_file, output_prefix, filename):
    """Send transcript to LLM and write notes as .txt and .docx."""
    llm = get_llm_config()
    print(f"\n{'='*60}")
    print(f"  NOTES: LLM backend '{llm['backend']}'")
    if llm["backend"] == "ollama":
        print(f"  Model: {llm['ollama_model']}  |  URL: {llm['ollama_base_url']}")
    else:
        print(f"  Model: {CONFIG['claude_model']}")
    print(f"{'='*60}")

    with open(transcript_file, "r", encoding="utf-8") as f:
        transcript = f.read()

    # Determine prompt file and expected first heading for prefill
    is_webinar = CONFIG["mode"] == "webinar"
    prompt_file = CONFIG["webinar_prompt_file"] if is_webinar else CONFIG["meeting_prompt_file"]
    first_heading = "## WEBINAR SUMMARY" if is_webinar else "## MEETING SUMMARY"
    system_prompt = load_prompt(prompt_file)

    user_prompt = (
        f"Filename: {filename}\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"TRANSCRIPT:\n{transcript}"
    )

    notes_text = llm_request(system_prompt, user_prompt, first_heading=first_heading)
    if not notes_text:
        return None

    print(f"  Notes generated ({len(notes_text):,} characters).")
    notes_txt = output_prefix + "_notes.txt"
    with open(notes_txt, "w", encoding="utf-8") as f:
        f.write(f"Notes: {filename}\n")
        f.write(f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"LLM backend: {llm['backend']}")
        if llm["backend"] == "ollama":
            f.write(f" ({llm['ollama_model']})")
        f.write("\n" + "=" * 60 + "\n\n")
        f.write(notes_text)

    return notes_txt, notes_text


def create_word_document(notes_text, output_prefix, filename):
    """Convert notes text to a formatted Word document via Node.js docx package."""
    print(f"\n  Creating Word document...")
    sections = []
    current_section = None
    current_items = []
    for line in notes_text.split("\n"):
        line = line.strip()
        if line.startswith("## "):
            if current_section:
                sections.append({"title": current_section, "items": current_items})
            current_section = line[3:].strip()
            current_items = []
        elif line.startswith("- "):
            current_items.append({"type": "bullet", "text": line[2:].strip()})
        elif line:
            current_items.append({"type": "text", "text": line})
    if current_section:
        sections.append({"title": current_section, "items": current_items})

    data = {
        "title": filename,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "mode": CONFIG["mode"],
        "sections": sections
    }
    json_file   = output_prefix + "_notes_data.json"
    docx_script = output_prefix + "_make_docx.mjs"
    docx_output = output_prefix + "_notes.docx"

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    script = f"""
import {{ Document, Packer, Paragraph, TextRun, HeadingLevel,
         AlignmentType, LevelFormat, BorderStyle, PageNumber,
         Header, Footer, TabStopType, TabStopPosition }} from 'docx';
import {{ readFileSync, writeFileSync }} from 'fs';
const data = JSON.parse(readFileSync({json.dumps(json_file)}, 'utf8'));
const BLUE  = "1F5C99";
const LBLUE = "D6E4F0";
const GREY  = "666666";
function para(text, opts={{}}) {{
  return new Paragraph({{ children: [new TextRun({{ text, ...opts }})], spacing: {{ after: 80 }} }});
}}
function bullet(text) {{
  return new Paragraph({{
    numbering: {{ reference: "bullets", level: 0 }},
    children: [new TextRun({{ text, size: 22 }})],
    spacing: {{ after: 60 }}
  }});
}}
const children = [];
children.push(new Paragraph({{
  children: [new TextRun({{ text: data.mode === 'webinar' ? 'WEBINAR NOTES' : 'MEETING NOTES',
    size: 36, bold: true, color: BLUE, font: "Arial" }})],
  spacing: {{ after: 80 }},
  border: {{ bottom: {{ style: BorderStyle.SINGLE, size: 12, color: BLUE, space: 4 }} }}
}}));
children.push(new Paragraph({{
  children: [
    new TextRun({{ text: data.title, size: 26, bold: true, font: "Arial" }}),
    new TextRun({{ text: "\\t" + data.date, size: 20, color: GREY, font: "Arial" }})
  ],
  tabStops: [{{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }}],
  spacing: {{ after: 400 }}
}}));
for (const section of data.sections) {{
  children.push(new Paragraph({{
    heading: HeadingLevel.HEADING_2,
    children: [new TextRun({{ text: section.title, font: "Arial", size: 26, bold: true, color: BLUE }})],
    spacing: {{ before: 320, after: 120 }},
    shading: {{ fill: LBLUE }}
  }}));
  for (const item of section.items) {{
    if (item.type === 'bullet') {{ children.push(bullet(item.text)); }}
    else {{ children.push(para(item.text, {{ size: 22, font: "Arial" }})); }}
  }}
}}
const doc = new Document({{
  styles: {{ default: {{ document: {{ run: {{ font: "Arial", size: 22 }} }} }} }},
  numbering: {{ config: [{{ reference: "bullets", levels: [{{
    level: 0, format: LevelFormat.BULLET, text: "\\u2022",
    alignment: AlignmentType.LEFT,
    style: {{ paragraph: {{ indent: {{ left: 720, hanging: 360 }} }} }}
  }}] }}] }},
  sections: [{{ properties: {{ page: {{
    size: {{ width: 11906, height: 16838 }},
    margin: {{ top: 1134, right: 1134, bottom: 1134, left: 1134 }}
  }} }}, children }}]
}});
Packer.toBuffer(doc).then(buf => {{
  writeFileSync({json.dumps(docx_output)}, buf);
  console.log("DOCX OK: " + {json.dumps(docx_output)});
}});
"""
    with open(docx_script, "w", encoding="utf-8") as f:
        f.write(script)

    result = subprocess.run(["node", docx_script], capture_output=True, text=True, timeout=60)
    for tmp in [json_file, docx_script]:
        try: os.remove(tmp)
        except Exception: pass

    if "DOCX OK" in result.stdout:
        print(f"  Word document: {docx_output}")
        return docx_output
    else:
        print(f"  Word creation failed: {result.stderr[:300]}")
        return None


def process_file(file, no_summary=False, language_override=None,
                 whisper_model_override=None, force_retranscribe=False, mode_override=None):
    """Transcribe a single file, optionally generate notes."""
    if not Path(file).exists():
        print(f"  ERROR: File not found: {file}")
        return False
    filename = Path(file).name
    output_prefix = str(Path(file).parent / Path(file).stem)
    lang_display = language_override if language_override else CONFIG["language"]
    mode = mode_override or CONFIG["mode"]
    print(f"\n{'='*60}")
    print(f"  PROCESSING: {filename}")
    print(f"  Language: {lang_display}  |  Mode: {mode}")
    if no_summary:
        print(f"  Notes: disabled (--no-summary)")
    print(f"{'='*60}")
    transcript_file, _ = transcribe(
        file, output_prefix,
        language_override=language_override,
        whisper_model_override=whisper_model_override,
        force_retranscribe=force_retranscribe,
    )
    if not no_summary:
        # Temporarily override mode if specified
        original_mode = CONFIG["mode"]
        if mode_override:
            CONFIG["mode"] = mode_override
        notes_result = generate_notes(transcript_file, output_prefix, filename)
        CONFIG["mode"] = original_mode
        if notes_result:
            notes_txt, notes_text = notes_result
            create_word_document(notes_text, output_prefix, filename)
    print(f"\n  DONE: {filename}")
    print(f"  Output files:")
    print(f"    {output_prefix}_transcript_speakers.txt")
    print(f"    {output_prefix}_text.txt")
    print(f"    {output_prefix}_transcript.srt")
    if not no_summary:
        print(f"    {output_prefix}_notes.txt")
        print(f"    {output_prefix}_notes.docx")
    return True


def write_log(log_file, entry):
    """Append a line to the batch log file."""
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(entry + "\n")


def main():
    load_keys()
    llm = get_llm_config()
    print(f"\n{'='*60}")
    print(f"  Audio Transcription & Notes Pipeline v5.0")
    print(f"  LLM backend: {llm['backend']}", end="")
    if llm["backend"] == "ollama":
        print(f" | model: {llm['ollama_model']} | url: {llm['ollama_base_url']}", end="")
    else:
        print(f" | model: {CONFIG['claude_model']}", end="")
    print(f"\n  Mode: {CONFIG['mode']} | Vocabulary: {CONFIG.get('use_vocabulary', False)}")
    print(f"{'='*60}")

    args = sys.argv[1:]
    no_summary = "--no-summary" in args
    if no_summary: args.remove("--no-summary")
    force_retranscribe = "--force-retranscribe" in args
    if force_retranscribe: args.remove("--force-retranscribe")

    # --mode webinar|meeting
    mode_override = None
    if "--mode" in args:
        idx = args.index("--mode")
        if idx + 1 < len(args) and args[idx+1] in ("meeting", "webinar"):
            mode_override = args[idx+1]
            CONFIG["mode"] = mode_override
            args.pop(idx); args.pop(idx)
            print(f"  Mode overridden: {mode_override}")

    # --whisper-model base|medium|large-v3|...
    whisper_model_override = None
    if "--whisper-model" in args:
        idx = args.index("--whisper-model")
        if idx + 1 < len(args):
            whisper_model_override = args[idx+1]
            args.pop(idx); args.pop(idx)
            print(f"  Whisper model overridden: {whisper_model_override}")

    # Mode: --notes-batch
    if "--notes-batch" in args:
        idx = args.index("--notes-batch")
        folder = Path(args[idx + 1]) if idx + 1 < len(args) else None
        if not folder or not folder.is_dir():
            print("Usage: --notes-batch D:/Videos"); sys.exit(1)
        transcripts = sorted(folder.glob("*_transcript_speakers.txt"))
        if not transcripts:
            print(f"No *_transcript_speakers.txt files found in: {folder}"); sys.exit(0)
        log_file = folder / f"notes_batch_log_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt"
        print(f"\n  NOTES BATCH: {len(transcripts)} transcript(s)")
        write_log(log_file, f"Notes batch: {datetime.now()} | {folder}")
        ok, errors = 0, 0
        for i, tf in enumerate(transcripts, 1):
            print(f"\n[{i}/{len(transcripts)}] {tf.name}")
            notes_file = Path(str(tf).replace("_transcript_speakers.txt", "_notes.txt"))
            if notes_file.exists():
                print(f"  Skipped: _notes.txt already exists.")
                write_log(log_file, f"[{i}] SKIPPED: {tf.name}"); continue
            output_prefix = str(tf).replace("_transcript_speakers.txt", "")
            t_start = datetime.now()
            try:
                result = generate_notes(str(tf), output_prefix, tf.name)
                if result:
                    create_word_document(result[1], output_prefix, tf.name)
                dur = (datetime.now() - t_start).seconds
                write_log(log_file, f"[{i}] OK ({dur}s): {tf.name}"); ok += 1
            except Exception as e:
                dur = (datetime.now() - t_start).seconds
                print(f"\n  ERROR: {e}")
                write_log(log_file, f"[{i}] ERROR ({dur}s): {tf.name} -- {e}")
                write_log(log_file, traceback.format_exc()); errors += 1
        write_log(log_file, f"Done: OK={ok} Errors={errors}")
        print(f"\n  BATCH DONE: OK={ok}  Errors={errors}\n  Log: {log_file}\n")
        return

    # Mode: --notes-only
    if "--notes-only" in args:
        idx = args.index("--notes-only")
        tf = args[idx + 1] if idx + 1 < len(args) else None
        if not tf:
            print("Usage: --notes-only path/to/transcript.txt"); sys.exit(1)
        output_prefix = str(Path(tf).parent / Path(tf).stem)
        print(f"\nGenerating notes from: {tf}")
        result = generate_notes(tf, output_prefix, Path(tf).name)
        if result:
            create_word_document(result[1], output_prefix, Path(tf).name)
        return

    # Mode: --file-list
    if "--file-list" in args:
        idx = args.index("--file-list")
        list_file = args[idx + 1] if idx + 1 < len(args) else None
        if not list_file or not Path(list_file).exists():
            print("Usage: --file-list path/to/list.txt"); sys.exit(1)
        entries = []
        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"): continue
                parts = line.split("|", 1)
                entries.append((parts[0].strip(), parts[1].strip() if len(parts) > 1 else None))
        log_file = Path(list_file).parent / f"batch_log_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt"
        print(f"\n  BATCH: {len(entries)} file(s)")
        write_log(log_file, f"Batch: {datetime.now()} | {list_file} | {len(entries)} files")
        ok, errors = 0, 0
        for i, (file, lang) in enumerate(entries, 1):
            print(f"\n[{i}/{len(entries)}] {file}")
            t_start = datetime.now()
            try:
                success = process_file(file, no_summary=no_summary, language_override=lang)
                dur = (datetime.now() - t_start).seconds
                status = "OK" if success else "NOT FOUND"
                write_log(log_file, f"[{i}] {status} ({dur}s): {file}")
                if success: ok += 1
                else: errors += 1
            except Exception as e:
                dur = (datetime.now() - t_start).seconds
                print(f"\n  ERROR: {e}")
                write_log(log_file, f"[{i}] ERROR ({dur}s): {file} -- {e}")
                write_log(log_file, traceback.format_exc()); errors += 1
        write_log(log_file, f"Done: OK={ok} Errors={errors}")
        print(f"\n  BATCH DONE: OK={ok}  Errors={errors}\n")
        return

    # Mode: single file
    if args and not args[0].startswith("--"):
        file = args[0]
        language_override = args[1] if len(args) > 1 and args[1] in ["de", "en", "auto"] else None
    else:
        file = select_audio_file()
        language_override = None
    if not file:
        print("No file selected."); sys.exit(0)
    process_file(
        file, no_summary=no_summary, language_override=language_override,
        whisper_model_override=whisper_model_override,
        force_retranscribe=force_retranscribe,
        mode_override=mode_override,
    )


if __name__ == "__main__":
    main()
