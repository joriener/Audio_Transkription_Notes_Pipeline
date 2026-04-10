"""
=============================================================
  AUDIO TRANSCRIPTION & NOTES PIPELINE  v3.0
  Single-file configuration and entry point
=============================================================
USAGE:
  python pipeline.py                                    (GUI file selection)
  python pipeline.py "C:/Videos/meeting.mp4"           (direct path)
  python pipeline.py "C:/Videos/meeting.mp4" en        (force language)
  python pipeline.py --notes-only "transcript.txt"     (notes from existing transcript)
  python pipeline.py --notes-batch "D:/Videos"         (notes for all *_transcript_speakers.txt in folder)
  python pipeline.py --no-summary "video.mp4"          (transcript only, no notes)
  python pipeline.py --file-list "list.txt"            (batch: one file per line)
  python pipeline.py --file-list "list.txt" --no-summary  (batch without notes)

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
  meeting_prompt.txt  LLM prompt for meeting mode  (editable, tracked in Git)
  webinar_prompt.txt  LLM prompt for webinar mode  (editable, tracked in Git)

  keys.cfg is loaded automatically on startup.
  Template: copy keys.cfg.example and fill in your values.
"""
# =============================================================
#  CONFIGURATION - adjust here, no credentials in this file!
# =============================================================
CONFIG = {
    # --- Whisper model ---
    "whisper_model":    "large-v3",     # tiny | base | small | medium | large-v3
    "language":         "auto",         # de | en | auto  (overridden per file in list.txt)
    "batch_size":       16,
    "compute_type":     "float16",      # float16 (GPU) | int8 (CPU / low VRAM)
    # --- Anthropic Claude model (used when LLM_BACKEND=anthropic) ---
    "claude_model":     "claude-sonnet-4-20250514",
    # --- Pipeline mode ---
    "mode":             "meeting",      # meeting | webinar
    # --- Maximum transcript length sent to LLM (characters) ---
    "max_transcript_chars": 150000,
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
from pathlib import Path
from datetime import datetime


def load_keys():
    """Load keys.cfg from the script directory. Missing file: warning only, no exit."""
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
    """Load a prompt from a .txt file in the script directory. Exits if not found."""
    path = Path(__file__).parent / filename
    if not path.exists():
        print(f"  ERROR: Prompt file not found: {path}")
        sys.exit(1)
    return path.read_text(encoding="utf-8")


def get_llm_config():
    """Read LLM configuration from environment variables."""
    backend = os.environ.get("LLM_BACKEND", "anthropic").lower()
    return {
        "backend":          backend,
        "anthropic_key":    os.environ.get("ANTHROPIC_API_KEY", ""),
        "ollama_base_url":  os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model":     os.environ.get("OLLAMA_MODEL", "llama3"),
        "hf_token":         os.environ.get("HF_TOKEN", ""),
    }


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


def transcribe(file, output_prefix, language_override=None):
    """Steps 1-4: WhisperX transcription + word alignment + speaker diarization."""
    import whisperx
    llm = get_llm_config()
    device = "cuda"
    language = language_override if language_override else CONFIG["language"]
    print(f"\n{'='*60}")
    print(f"  STEP 1/4: Loading Whisper model ({CONFIG['whisper_model']})")
    print(f"  Language: {language}")
    print(f"{'='*60}")
    model = whisperx.load_model(
        CONFIG["whisper_model"], device,
        compute_type=CONFIG["compute_type"],
        language=language if language != "auto" else None
    )
    print(f"\n  STEP 2/4: Transcribing audio...")
    audio = whisperx.load_audio(file)
    result = model.transcribe(audio, batch_size=CONFIG["batch_size"])
    detected_language = result["language"]
    print(f"  Detected language: {detected_language}")
    del model; gc.collect()
    print(f"\n  STEP 3/4: Word-level alignment...")
    model_a, metadata = whisperx.load_align_model(language_code=detected_language, device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    del model_a; gc.collect()
    if llm["hf_token"]:
        print(f"\n  STEP 4/4: Speaker diarization...")
        from whisperx.diarize import DiarizationPipeline
        diarize_model = DiarizationPipeline(token=llm["hf_token"], device=device)
        diarize_segments = diarize_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)
        print(f"  Speaker diarization complete.")
    else:
        print(f"\n  No HF_TOKEN set - skipping speaker diarization.")
    # Write output files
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
            text = seg["text"].strip()
            if speaker != current_speaker:
                f.write(f"\n{speaker}:\n")
                current_speaker = speaker
            f.write(f"  {text}\n")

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
    return speakers_file, text_file


def llm_request(system_prompt, user_prompt):
    """
    Send a request to the configured LLM backend.
    Supported backends: anthropic, ollama (OpenAI-compatible endpoint).
    Returns the response text or None on error.
    """
    llm = get_llm_config()
    backend = llm["backend"]

    if backend == "anthropic":
        if not llm["anthropic_key"]:
            print("\n  ANTHROPIC_API_KEY not set - skipping notes generation.")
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
        import urllib.request
        url = llm["ollama_base_url"].rstrip("/") + "/v1/chat/completions"
        payload = json.dumps({
            "model": llm["ollama_model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            "stream": False
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"\n  Ollama error: {e}")
            return None

    else:
        print(f"\n  Unknown LLM_BACKEND: '{backend}'. Allowed values: anthropic, ollama")
        return None


def generate_notes(transcript_file, output_prefix, filename):
    """Send transcript to LLM and write notes as .txt."""
    llm = get_llm_config()
    print(f"\n{'='*60}")
    print(f"  NOTES: LLM backend '{llm['backend']}' analyzing transcript...")
    if llm["backend"] == "ollama":
        print(f"  Model: {llm['ollama_model']}  |  URL: {llm['ollama_base_url']}")
    else:
        print(f"  Model: {CONFIG['claude_model']}")
    print(f"{'='*60}")
    with open(transcript_file, "r", encoding="utf-8") as f:
        transcript = f.read()
    if len(transcript) > CONFIG["max_transcript_chars"]:
        transcript = transcript[:CONFIG["max_transcript_chars"]]
        transcript += "\n\n[... transcript truncated ...]"
        print(f"  Transcript truncated to {CONFIG['max_transcript_chars']:,} characters.")
    system_prompt = load_prompt(
        CONFIG["webinar_prompt_file"] if CONFIG["mode"] == "webinar"
        else CONFIG["meeting_prompt_file"]
    )
    user_prompt = (
        f"Filename: {filename}\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"TRANSCRIPT:\n{transcript}"
    )
    notes_text = llm_request(system_prompt, user_prompt)
    if not notes_text:
        return None
    print(f"  Notes generated ({len(notes_text)} characters).")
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
    json_file = output_prefix + "_notes_data.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    docx_script = output_prefix + "_make_docx.mjs"
    docx_output = output_prefix + "_notes.docx"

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
  children.push(new Paragraph({{ children: [new TextRun("")], spacing: {{ after: 160 }} }}));
}}
const doc = new Document({{
  styles: {{
    default: {{ document: {{ run: {{ font: "Arial", size: 22 }} }} }},
    paragraphStyles: [{{
      id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: {{ size: 26, bold: true, font: "Arial", color: BLUE }},
      paragraph: {{ spacing: {{ before: 320, after: 120 }}, outlineLevel: 1 }}
    }}]
  }},
  numbering: {{
    config: [{{
      reference: "bullets",
      levels: [{{ level: 0, format: LevelFormat.BULLET, text: "\\u2022",
        alignment: AlignmentType.LEFT,
        style: {{ paragraph: {{ indent: {{ left: 720, hanging: 360 }} }} }} }}]
    }}]
  }},
  sections: [{{
    properties: {{ page: {{
      size: {{ width: 11906, height: 16838 }},
      margin: {{ top: 1134, right: 1134, bottom: 1134, left: 1134 }}
    }} }},
    headers: {{ default: new Header({{ children: [new Paragraph({{
      children: [
        new TextRun({{ text: data.mode === 'webinar' ? 'Webinar Notes' : 'Meeting Notes', size: 18, color: GREY }}),
        new TextRun({{ text: "\\t" + data.title, size: 18, color: GREY }})
      ],
      tabStops: [{{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }}],
      border: {{ bottom: {{ style: BorderStyle.SINGLE, size: 4, color: "CCCCCC", space: 4 }} }}
    }})] }}) }},
    footers: {{ default: new Footer({{ children: [new Paragraph({{
      children: [
        new TextRun({{ text: "Created with WhisperX + LLM  \\t", size: 16, color: GREY }}),
        new TextRun({{ text: "Page ", size: 16, color: GREY }}),
        new TextRun({{ children: [PageNumber.CURRENT], size: 16, color: GREY }})
      ],
      tabStops: [{{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }}],
      border: {{ top: {{ style: BorderStyle.SINGLE, size: 4, color: "CCCCCC", space: 4 }} }}
    }})] }}) }},
    children
  }}]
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


def process_file(file, no_summary=False, language_override=None):
    """Transcribe a single file, optionally generate notes. Returns True/False."""
    if not Path(file).exists():
        print(f"  ERROR: File not found: {file}")
        return False
    filename = Path(file).name
    output_prefix = str(Path(file).parent / Path(file).stem)
    lang_display = language_override if language_override else CONFIG["language"]
    print(f"\n{'='*60}")
    print(f"  PROCESSING: {filename}")
    print(f"  Language: {lang_display}  |  Mode: {CONFIG['mode']}")
    if no_summary:
        print(f"  Notes: disabled (--no-summary)")
    print(f"{'='*60}")
    transcript_file, _ = transcribe(file, output_prefix, language_override=language_override)
    if not no_summary:
        notes_result = generate_notes(transcript_file, output_prefix, filename)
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
    load_keys()  # load keys.cfg
    llm = get_llm_config()
    print(f"\n  LLM backend: {llm['backend']}", end="")
    if llm["backend"] == "ollama":
        print(f" | model: {llm['ollama_model']} | url: {llm['ollama_base_url']}", end="")
    print()

    args = sys.argv[1:]
    no_summary = "--no-summary" in args
    if no_summary:
        args.remove("--no-summary")

    # Mode: --notes-batch (process all *_transcript_speakers.txt in a folder)
    if "--notes-batch" in args:
        idx = args.index("--notes-batch")
        folder = Path(args[idx + 1]) if idx + 1 < len(args) else None
        if not folder or not folder.is_dir():
            print("Usage: --notes-batch D:/Videos")
            sys.exit(1)
        transcripts = sorted(folder.glob("*_transcript_speakers.txt"))
        if not transcripts:
            print(f"No *_transcript_speakers.txt files found in: {folder}")
            sys.exit(0)
        log_file = folder / f"notes_batch_log_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt"
        print(f"\n{'='*60}")
        print(f"  NOTES BATCH: {len(transcripts)} transcript(s) in {folder}")
        print(f"  Log: {log_file}")
        print(f"{'='*60}")
        write_log(log_file, f"Notes batch started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        write_log(log_file, f"Folder: {folder}  |  Files: {len(transcripts)}")
        write_log(log_file, "=" * 60)
        ok, errors = 0, 0
        for i, tf in enumerate(transcripts, 1):
            print(f"\n[{i}/{len(transcripts)}] {tf.name}")
            notes_file = Path(str(tf).replace("_transcript_speakers.txt", "_notes.txt"))
            if notes_file.exists():
                print(f"  Skipped: _notes.txt already exists.")
                write_log(log_file, f"[{i}/{len(transcripts)}] SKIPPED (notes exist): {tf.name}")
                continue
            output_prefix = str(tf).replace("_transcript_speakers.txt", "")
            t_start = datetime.now()
            try:
                result = generate_notes(str(tf), output_prefix, tf.name)
                if result:
                    create_word_document(result[1], output_prefix, tf.name)
                dur = (datetime.now() - t_start).seconds
                write_log(log_file, f"[{i}/{len(transcripts)}] OK ({dur}s): {tf.name}")
                ok += 1
            except Exception as e:
                dur = (datetime.now() - t_start).seconds
                print(f"\n  ERROR: {e}")
                write_log(log_file, f"[{i}/{len(transcripts)}] ERROR ({dur}s): {tf.name} -- {e}")
                write_log(log_file, traceback.format_exc())
                errors += 1
        write_log(log_file, "=" * 60)
        write_log(log_file, f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  OK: {ok}  |  Errors: {errors}")
        print(f"\n  NOTES BATCH DONE: OK={ok}  Errors={errors}\n  Log: {log_file}\n")
        return


    # Mode: --notes-only (single transcript)
    if "--notes-only" in args:
        idx = args.index("--notes-only")
        tf = args[idx + 1] if idx + 1 < len(args) else None
        if not tf:
            print("Usage: --notes-only path/to/transcript.txt")
            sys.exit(1)
        output_prefix = str(Path(tf).parent / Path(tf).stem)
        print(f"\nGenerating notes from: {tf}")
        result = generate_notes(tf, output_prefix, Path(tf).name)
        if result:
            create_word_document(result[1], output_prefix, Path(tf).name)
        return

    # Mode: --file-list (batch with error tolerance and log)
    if "--file-list" in args:
        idx = args.index("--file-list")
        list_file = args[idx + 1] if idx + 1 < len(args) else None
        if not list_file or not Path(list_file).exists():
            print("Usage: --file-list path/to/list.txt")
            sys.exit(1)
        entries = []
        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|", 1)
                path = parts[0].strip()
                lang = parts[1].strip() if len(parts) > 1 else None
                entries.append((path, lang))
        log_file = Path(list_file).parent / f"batch_log_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt"
        print(f"\n{'='*60}")
        print(f"  BATCH: {len(entries)} file(s) from {list_file}")
        if no_summary:
            print(f"  Notes: disabled")
        print(f"  Log: {log_file}")
        print(f"{'='*60}")
        write_log(log_file, f"Batch started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        write_log(log_file, f"List: {list_file}  |  Files: {len(entries)}  |  no-summary: {no_summary}")
        write_log(log_file, "=" * 60)
        ok, errors = 0, 0
        for i, (file, lang) in enumerate(entries, 1):
            print(f"\n[{i}/{len(entries)}] {file}" + (f"  [language: {lang}]" if lang else ""))
            t_start = datetime.now()
            try:
                success = process_file(file, no_summary=no_summary, language_override=lang)
                dur = (datetime.now() - t_start).seconds
                status = "OK" if success else "ERROR (file not found)"
                write_log(log_file, f"[{i}/{len(entries)}] {status} ({dur}s): {file}")
                if success: ok += 1
                else: errors += 1
            except Exception as e:
                dur = (datetime.now() - t_start).seconds
                print(f"\n  ERROR processing {Path(file).name}: {e}")
                write_log(log_file, f"[{i}/{len(entries)}] ERROR ({dur}s): {file} -- {e}")
                write_log(log_file, traceback.format_exc())
                errors += 1
                print(f"  Continuing with next file...")
        write_log(log_file, "=" * 60)
        write_log(log_file, f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  OK: {ok}  |  Errors: {errors}")
        print(f"\n  BATCH DONE: OK={ok}  Errors={errors}\n  Log: {log_file}\n")
        return

    # Mode: single file (argument or GUI)
    if args and not args[0].startswith("--"):
        file = args[0]
        language_override = args[1] if len(args) > 1 and args[1] in ["de", "en", "auto"] else None
    else:
        file = select_audio_file()
        language_override = None
    if not file:
        print("No file selected.")
        sys.exit(0)
    process_file(file, no_summary=no_summary, language_override=language_override)


if __name__ == "__main__":
    main()
