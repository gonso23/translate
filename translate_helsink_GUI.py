import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText

import setCache # need to be included before transformers
import torch
from transformers import MarianTokenizer, MarianMTModel

# Supported languages can be extended https://huggingface.co/Helsinki-NLP
# https://huggingface.co/models?search=opus-mt-
# Unterstützte Sprachpaare -> Helsinki-NLP Modell
LANGS = ["Deutsch", "Englisch", "Italienisch", "Rumänisch"]
MODEL_MAP = {
    ("Deutsch", "Englisch"):    "Helsinki-NLP/opus-mt-de-en",
    ("Englisch", "Deutsch"):    "Helsinki-NLP/opus-mt-en-de",
    ("Deutsch", "Italienisch"): "Helsinki-NLP/opus-mt-de-it",
    ("Italienisch", "Deutsch"): "Helsinki-NLP/opus-mt-it-de",
    ("Deutsch", "Rumänisch"):   "Helsinki-NLP/opus-mt-de-ro",
    ("Rumänisch", "Deutsch"):   "Helsinki-NLP/opus-mt-ro-de",
}

# Verzögerungs-Optionen (Sekunden) – Anzeige mit deutschem Komma
DELAY_CHOICES_SEC = [0.5, 1.0, 1.5, 2.0, 3.5, 7.0, 12.0]
DEFAULT_DELAY_SEC = 0.5

# ------------------------------------------------------------
# Hilfsfunktionen
# ------------------------------------------------------------
def format_delay_label(sec: float) -> str:
    """z.B. 0.5 -> '0,5 s'  /  2.0 -> '2 s'"""
    s = f"{sec:.3g}"  # kompakt
    s = s.replace(".", ",")
    return f"{s} s"

def parse_delay_label(label: str) -> int:
    """'0,5 s' -> 500 (ms)"""
    txt = label.strip().lower().replace("s", "").strip()
    txt = txt.replace(",", ".")
    try:
        sec = float(txt)
    except ValueError:
        sec = DEFAULT_DELAY_SEC
    return max(0, int(round(sec * 1000)))

def split_text_into_chunks(text: str, target_len_chars: int = 600):
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for p in paragraphs:
        if len(p) <= target_len_chars:
            chunks.append(p)
        else:
            sentences = split_sentences_basic(p)
            cur = ""
            for s in sentences:
                if len(cur) + len(s) + 1 <= target_len_chars:
                    cur = (cur + " " + s).strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = s
            if cur:
                chunks.append(cur)
    return chunks

def split_sentences_basic(text: str):
    import re
    parts = re.split(r'([\.!?]+)\s+', text)
    if len(parts) == 1:
        return [text.strip()]
    sentences = []
    cur = ""
    for i, part in enumerate(parts):
        if i % 2 == 0:
            cur += part
        else:
            cur += part
            sentences.append(cur.strip())
            cur = ""
    if cur.strip():
        sentences.append(cur.strip())
    return [s for s in sentences if s]

def join_chunks(chunks):
    return "\n\n".join(chunks)

# ------------------------------------------------------------
# Modell-Manager
# ------------------------------------------------------------
class ModelManager:
    def __init__(self):
        self.loaded = {}  # model_name -> (tokenizer, model)
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self, model_name, on_progress=None):
        with self.lock:
            if model_name in self.loaded:
                return self.loaded[model_name]

            if on_progress:
                on_progress(f"Lade Modell: {model_name} …")

            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)
            model.to(self.device)

            self.loaded[model_name] = (tokenizer, model)
            if on_progress:
                on_progress("Modell geladen.")
            return tokenizer, model

    def translate(self, model_name, text, max_length=512, on_progress=None):
        tokenizer, model = self.load(model_name, on_progress=on_progress)

        if on_progress:
            on_progress("Übersetzen …")

        chunks = split_text_into_chunks(text, target_len_chars=600)

        translated_chunks = []
        for ch in chunks:
            inputs = tokenizer(
                ch,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(**inputs)
            out = tokenizer.decode(generated[0], skip_special_tokens=True)
            translated_chunks.append(out)

        result = join_chunks(translated_chunks)
        if on_progress:
            on_progress("Fertig.")
        return result

# ------------------------------------------------------------
# GUI
# ------------------------------------------------------------
class TranslatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Helsinki-NLP Übersetzer")
        self.mm = ModelManager()
        self.current_model_name = None
        self.translating = False

        # Optionen (beide standardmäßig AN)
        self.auto_var = tk.BooleanVar(value=True)       # Auto-Translate beim Tippen
        self.paste_auto_var = tk.BooleanVar(value=True) # Paste: sofort übersetzen & kopieren

        # Delay-State (ms)
        self.autotranslate_delay_ms = int(DEFAULT_DELAY_SEC * 1000)
        self.auto_job = None
        self.just_pasted = False

        # Statusvariablen
        self.status_var = tk.StringVar(value="Bereit.")
        self.model_state_var = tk.StringVar(value="Modell: –  •  Gerät: –  •  Status: –")

        self._build_widgets()
        self._bind_paste_events()
        self._bind_typing_autotranslate()

        # Status synchronisieren
        self._apply_auto_state_to_status()
        self._apply_paste_state_to_status()
        self._apply_delay_state_to_status()

        # Modell vorladen (ohne Übersetzung)
        self._on_lang_change()

    def _build_widgets(self):
        # Oberer Bereich
        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        # Zeile 1: Quelle/Ziel + Swap + Translate + (rechts) Status
        left_top = ttk.Frame(top)
        left_top.pack(side=tk.LEFT, fill=tk.X, expand=True)
        right_top = ttk.Frame(top)
        right_top.pack(side=tk.RIGHT)

        ttk.Label(left_top, text="Quelle:").pack(side=tk.LEFT)
        self.src_var = tk.StringVar(value="Deutsch")
        self.src_cb = ttk.Combobox(left_top, textvariable=self.src_var, values=LANGS, state="readonly", width=12)
        self.src_cb.pack(side=tk.LEFT, padx=(4, 12))
        self.src_cb.bind("<<ComboboxSelected>>", lambda e: self._on_lang_change())

        ttk.Label(left_top, text="Ziel:").pack(side=tk.LEFT)
        self.tgt_var = tk.StringVar(value="Englisch")
        self.tgt_cb = ttk.Combobox(left_top, textvariable=self.tgt_var, values=LANGS, state="readonly", width=12)
        self.tgt_cb.pack(side=tk.LEFT, padx=(4, 12))
        self.tgt_cb.bind("<<ComboboxSelected>>", lambda e: self._on_lang_change())

        self.swap_btn = ttk.Button(left_top, text="↔", width=3, command=self._swap_languages)
        self.swap_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.translate_btn = ttk.Button(left_top, text="Translate", command=self.translate_clicked)
        self.translate_btn.pack(side=tk.LEFT, padx=(0, 8))

        # Rechts die allgemeine Statuszeile (für Laufzeit-Meldungen)
        self.status_lbl = ttk.Label(right_top, textvariable=self.status_var, foreground="#555")
        self.status_lbl.pack(side=tk.RIGHT)

        # Zeile 2: (NEU) Modell-Zustand unter Quelle/Ziel
        model_state_row = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        model_state_row.pack(side=tk.TOP, fill=tk.X)
        self.model_state_lbl = ttk.Label(model_state_row, textvariable=self.model_state_var, foreground="#666")
        self.model_state_lbl.pack(anchor="w")

        # Zeile 3: Auto-Translate + (rechts daneben) Verzögerung-Dropdown + abgesetzt Paste-Checkbox + Copy-Button
        options_row = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        options_row.pack(side=tk.TOP, fill=tk.X)

        # Auto-Translate Checkbox
        self.auto_chk = ttk.Checkbutton(
            options_row,
            text="Auto-Translate beim Tippen",
            variable=self.auto_var,
            command=self._on_auto_toggle
        )
        self.auto_chk.pack(side=tk.LEFT)

        # Direkt rechts daneben: "Verzögerung:" + Dropdown
        ttk.Label(options_row, text="  Verzögerung:").pack(side=tk.LEFT, padx=(6, 0))  # kleine Lücke
        self.delay_var = tk.StringVar(value=format_delay_label(DEFAULT_DELAY_SEC))
        delay_values = [format_delay_label(s) for s in DELAY_CHOICES_SEC]
        self.delay_cb = ttk.Combobox(options_row, textvariable=self.delay_var, values=delay_values, state="readonly", width=7)
        self.delay_cb.pack(side=tk.LEFT, padx=(4, 12))
        self.delay_cb.bind("<<ComboboxSelected>>", self._on_delay_change)

        # Etwas abgesetzt: Paste-Auto Checkbox
        self.paste_chk = ttk.Checkbutton(
            options_row,
            text="Paste: auto übersetzen & kopieren",
            variable=self.paste_auto_var,
            command=self._on_paste_toggle
        )
        self.paste_chk.pack(side=tk.LEFT, padx=(16, 8))

        # Button: Copy translation
        self.copy_btn = ttk.Button(options_row, text="Copy translation", command=self.copy_translation_clicked)
        self.copy_btn.pack(side=tk.LEFT)

        # Mittelteil mit Textfeldern
        mid = ttk.Frame(self.root, padding=8)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(mid)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
        ttk.Label(left_frame, text="Eingabe").pack(anchor="w")
        self.input_txt = ScrolledText(left_frame, wrap=tk.WORD, height=18)
        self.input_txt.pack(fill=tk.BOTH, expand=True)

        right_frame = ttk.Frame(mid)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 0))
        ttk.Label(right_frame, text="Übersetzung").pack(anchor="w")
        self.output_txt = ScrolledText(right_frame, wrap=tk.WORD, height=18)
        self.output_txt.pack(fill=tk.BOTH, expand=True)
        self._set_output_readonly(True)

        # Fußzeile (kleiner Tipp)
        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(
            bottom,
            text="Tipp: Einfügen (Paste) kann automatisch übersetzen & kopieren (umschaltbar über die Checkbox)."
        ).pack(anchor="w")

    def _bind_paste_events(self):
        for seq in ("<<Paste>>", "<Control-v>", "<Control-V>", "<Shift-Insert>", "<Command-v>"):
            self.input_txt.bind(seq, self._on_paste_event)

    def _bind_typing_autotranslate(self):
        self.input_txt.bind("<KeyRelease>", self._on_key_release)

    # ---------------------------
    # Statushelfer
    # ---------------------------
    def _apply_auto_state_to_status(self):
        self._set_status(f"Auto-Translate: {'AN' if self.auto_var.get() else 'AUS'}")

    def _apply_paste_state_to_status(self):
        self._set_status(f"Paste-Auto: {'AN' if self.paste_auto_var.get() else 'AUS'}")

    def _apply_delay_state_to_status(self):
        self._set_status(f"Verzögerung: {self.delay_var.get()}")

    def _update_model_state(self, name: str, status: str):
        device = self.mm.device.upper()
        self.model_state_var.set(f"Modell: {name}  •  Gerät: {device}  •  Status: {status}")

    # ---------------------------
    # Event-Handler
    # ---------------------------
    def _on_key_release(self, event=None):
        if not self.auto_var.get():
            return

        if self.just_pasted:
            self.just_pasted = False
            return

        ignore_syms = {
            "Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R",
            "Caps_Lock", "Tab", "Escape", "Left", "Right", "Up", "Down",
            "Home", "End", "Prior", "Next", "Insert"
        }
        if event and getattr(event, "keysym", None) in ignore_syms:
            return

        self._schedule_autotranslate()

    def _schedule_autotranslate(self):
        if self.auto_job is not None:
            try:
                self.root.after_cancel(self.auto_job)
            except Exception:
                pass
            self.auto_job = None

        def run():
            self._translate_from_input(copy_to_clipboard=False)

        self.auto_job = self.root.after(self.autotranslate_delay_ms, run)

    def _on_paste_event(self, event=None):
        if not self.paste_auto_var.get():
            return None  # Normales Paste, kein Auto-Trigger

        self.just_pasted = True
        self.root.after(30, self._translate_from_input_and_copy)
        self.root.after(200, lambda: setattr(self, "just_pasted", False))
        return None

    def _on_auto_toggle(self):
        if not self.auto_var.get() and self.auto_job is not None:
            try:
                self.root.after_cancel(self.auto_job)
            except Exception:
                pass
            self.auto_job = None
        self._apply_auto_state_to_status()

        if self.auto_var.get() and self.input_txt.get("1.0", tk.END).strip():
            self._schedule_autotranslate()

    def _on_paste_toggle(self):
        self._apply_paste_state_to_status()

    def _on_delay_change(self, event=None):
        self.autotranslate_delay_ms = parse_delay_label(self.delay_var.get())
        self._apply_delay_state_to_status()
        # Falls ein Auto-Job aussteht, neu schedulen
        if self.auto_var.get() and self.auto_job is not None:
            try:
                self.root.after_cancel(self.auto_job)
            except Exception:
                pass
            self.auto_job = None
            self._schedule_autotranslate()

    def _swap_languages(self):
        # 1) Ausstehende Auto-Translate-Jobs abbrechen, um Doppel-Trigger zu vermeiden
        if self.auto_job is not None:
            try:
                self.root.after_cancel(self.auto_job)
            except Exception:
                pass
            self.auto_job = None
        self.just_pasted = False  # sicherheitshalber zurücksetzen
    
        # 2) Sprachen tauschen (Quelle <-> Ziel)
        src = self.src_var.get()
        tgt = self.tgt_var.get()
        self.src_var.set(tgt)
        self.tgt_var.set(src)
    
        # 3) Übersetzung (rechts) -> Eingabe (links), falls vorhanden
        out_text = self.output_txt.get("1.0", tk.END).strip()
        if out_text:
            self.input_txt.delete("1.0", tk.END)
            self.input_txt.insert("1.0", out_text)
            # Optional: rechte Seite leeren, damit klar ist, dass neu übersetzt wird
            self._set_output_text("")
    
        # 4) Modellwechsel triggern (UI-Status aktualisieren, Modell ggf. vorladen)
        self._on_lang_change()
    
        # 5) Übersetzung automatisch starten (ohne Clipboard-Kopie)
        #    Kurze Verzögerung, damit die UI den neuen Status zeigen kann.
        self.root.after(50, self.translate_clicked)

    # ---------------------------
    # UI/Übersetzung
    # ---------------------------
    def _set_status(self, msg: str):
        self.status_var.set(msg)
        self.status_lbl.update_idletasks()

    def _set_output_readonly(self, ro: bool):
        self.output_txt.configure(state=tk.NORMAL if not ro else tk.DISABLED)

    def _set_output_text(self, text: str):
        self._set_output_readonly(False)
        self.output_txt.delete("1.0", tk.END)
        self.output_txt.insert("1.0", text)
        self._set_output_readonly(True)

    def _ensure_model_available(self, silent=False):
        pair = (self.src_var.get(), self.tgt_var.get())
        if pair not in MODEL_MAP:
            msg = f"Für {pair[0]} → {pair[1]} ist kein Helsinki-Modell hinterlegt."
            if not silent:
                messagebox.showwarning("Sprachpaar nicht verfügbar", msg)
            self.current_model_name = None
            return None
        return MODEL_MAP[pair]

    def _on_lang_change(self):
        model_name = self._ensure_model_available(silent=True)
        if not model_name:
            self._set_status("Sprachpaar nicht verfügbar.")
            self.translate_btn.configure(state=tk.DISABLED)
            self._update_model_state("–", "nicht verfügbar")
            return
        self.translate_btn.configure(state=tk.NORMAL)

        def loader():
            try:
                self._update_model_state(model_name, "lädt …")
                self._set_status(f"Lade Modell: {model_name} …")
                self.mm.load(model_name, on_progress=None)
                self.current_model_name = model_name
                self._update_model_state(model_name, "geladen")
                self._set_status("Modell geladen.")
            except Exception as ex:
                self._update_model_state(model_name, "Fehler")
                self._set_status("Fehler beim Laden.")
                messagebox.showerror("Fehler", f"Modell konnte nicht geladen werden:\n{ex}")

        threading.Thread(target=loader, daemon=True).start()

    def translate_clicked(self):
        self._translate_from_input(copy_to_clipboard=False)

    def copy_translation_clicked(self):
        text = self.output_txt.get("1.0", tk.END).strip()
        if not text:
            self._set_status("Keine Übersetzung zum Kopieren.")
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.root.update()
            self._set_status("Übersetzung in die Zwischenablage kopiert.")
        except Exception:
            self._set_status("Kopieren in Zwischenablage nicht möglich.")

    def _translate_from_input_and_copy(self):
        self._translate_from_input(copy_to_clipboard=True)

    def _translate_from_input(self, copy_to_clipboard=False):
        if self.translating:
            return  # Parallel-Übersetzungen vermeiden

        model_name = self._ensure_model_available(silent=False)
        if not model_name:
            return

        text = self.input_txt.get("1.0", tk.END).strip()
        if not text:
            return

        def worker():
            try:
                self.translating = True
                self.translate_btn.configure(state=tk.DISABLED)
                self._set_status("Übersetzen …")
                out = self.mm.translate(model_name, text, on_progress=None)
                self._set_output_text(out)
                if copy_to_clipboard:
                    try:
                        self.root.clipboard_clear()
                        self.root.clipboard_append(out)
                        self.root.update()  # Clipboard behalten
                        self._set_status("Fertig. (In Zwischenablage kopiert)")
                    except Exception:
                        self._set_status("Fertig (Kopieren in Zwischenablage nicht möglich).")
                else:
                    self._set_status("Fertig.")
            except Exception as ex:
                self._set_status("Fehler.")
                messagebox.showerror("Fehler bei der Übersetzung", str(ex))
            finally:
                self.translate_btn.configure(state=tk.NORMAL)
                self.translating = False

        threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = TranslatorGUI(root)
    root.mainloop()
