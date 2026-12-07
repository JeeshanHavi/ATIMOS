"""ATIMOS GUI — point-and-click operator interface.

Wraps the ATIMOS command-line tools (ATICM, AMIMM, AGSOM, ADFS,
visualization) so non-technical users can run the full pipeline
without touching a terminal.

Run from the repository root:

    python ATIMOS_GUI.py

Requires the project dependencies (numpy, Pillow, torch, torchvision).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"

ENV = dict(os.environ)
ENV["PYTHONPATH"] = str(SRC) + os.pathsep + ENV.get("PYTHONPATH", "")

MODELS = {
    "ATICM (terrain images)": "ATICM",
    "AMIMM (mineral spectra)": "AMIMM",
    "AGSOM (change pairs)": "AGSOM",
}

DEFAULT_DATA = {
    "ATICM": "data/processed/terrain_synth",
    "AMIMM": "data/processed/spectral_synth",
    "AGSOM": "data/processed/observations_synth",
}


class ATIMOSGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ATIMOS — Asteroid Terrain Imaging, Mapping, Observance and Surveillance")
        self.geometry("980x680")
        self.minsize(820, 560)

        style = ttk.Style(self)
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self.log_queue: list[str] = []
        self.busy = False

        self._build_generate_tab(notebook)
        self._build_train_tab(notebook)
        self._build_predict_tab(notebook)
        self._build_fuse_tab(notebook)
        self._build_report_tab(notebook)
        self._build_log_pane()

    # ------------------------------------------------------------------
    # Shared widgets
    # ------------------------------------------------------------------
    def _frame(self, notebook: ttk.Notebook, title: str) -> ttk.Frame:
        frame = ttk.Frame(notebook, padding=12)
        notebook.add(frame, text=title)
        return frame

    def _label_entry(self, parent, row: int, label: str, default: str = "",
                     browse: str | None = None, save: bool = False) -> tk.StringVar:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        var = tk.StringVar(value=default)
        entry = ttk.Entry(parent, textvariable=var, width=64)
        entry.grid(row=row, column=1, sticky="we", padx=6, pady=4)
        if browse == "file":
            ttk.Button(parent, text="Browse…", command=lambda: self._pick_file(var)).grid(row=row, column=2, pady=4)
        elif browse == "dir":
            ttk.Button(parent, text="Browse…", command=lambda: self._pick_dir(var)).grid(row=row, column=2, pady=4)
        elif browse == "save":
            ttk.Button(parent, text="Save as…", command=lambda: self._pick_save(var)).grid(row=row, column=2, pady=4)
        parent.columnconfigure(1, weight=1)
        return var

    def _pick_file(self, var: tk.StringVar, filetypes=None) -> None:
        path = filedialog.askopenfilename(filetypes=filetypes or [("All files", "*.*")])
        if path:
            var.set(path)

    def _pick_dir(self, var: tk.StringVar) -> None:
        path = filedialog.askdirectory()
        if path:
            var.set(path)

    def _pick_save(self, var: tk.StringVar) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json")
        if path:
            var.set(path)

    def _run(self, args: list[str], cwd: Path = PROJECT_ROOT) -> None:
        """Run a subprocess on a background thread, streaming output to the log."""
        if self.busy:
            messagebox.showinfo("Busy", "Another job is already running. Please wait.")
            return
        self.busy = True
        self._log(f"\n>>> {' '.join(args)}\n")
        threading.Thread(target=self._worker, args=(args, cwd), daemon=True).start()

    def _worker(self, args: list[str], cwd: Path) -> None:
        try:
            proc = subprocess.run(
                [sys.executable, *args],
                cwd=cwd, env=ENV,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            output = proc.stdout or ""
            self._log(output)
            self._log(f"<<< exit code {proc.returncode}\n")
            self.after(0, lambda: self._finish(proc.returncode))
        except Exception as exc:  # noqa: BLE001
            self._log(f"ERROR running command: {exc}\n")
            self.after(0, lambda: self._finish(1))

    def _finish(self, code: int) -> None:
        self.busy = False
        if code != 0:
            messagebox.showerror("Command failed", f"The command exited with code {code}.\nSee the log below for details.")

    def _log(self, text: str) -> None:
        self.log_queue.append(text)
        self.after(0, self._flush_log)

    def _flush_log(self) -> None:
        if not self.log_queue:
            return
        chunk = "".join(self.log_queue)
        self.log_queue.clear()
        self.log_text.configure(state="normal")
        self.log_text.insert("end", chunk)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Tab builders
    # ------------------------------------------------------------------
    def _build_generate_tab(self, notebook: ttk.Notebook) -> None:
        frame = self._frame(notebook, "1 · Generate Data")
        ttk.Label(frame, text="Create training datasets (synthetic or staging).",
                  font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 10))

        box = ttk.LabelFrame(frame, text="Synthetic datasets (for testing the pipeline)", padding=10)
        box.pack(fill="x", pady=6)
        ttk.Button(box, text="Generate all synthetic datasets",
                   command=lambda: self._run(["scripts/generate_synthetic.py"])).pack(anchor="w")
        ttk.Label(box, text="Creates terrain_synth, spectral_synth and pairs_synth under data/processed/",
                  foreground="#555").pack(anchor="w", pady=(6, 0))

        box2 = ttk.LabelFrame(frame, text="Real images → staging (labelling)", padding=10)
        box2.pack(fill="x", pady=6)
        src = self._label_entry(box2, 0, "Raw images folder:", str(PROJECT_ROOT / "data/raw/terrain_img"), browse="dir")
        out = self._label_entry(box2, 1, "Output folder:", str(PROJECT_ROOT / "data/processed/staging"), browse="dir")
        ttk.Button(box2, text="Normalize images",
                   command=lambda: self._run(["scripts/prepare_staging.py", "--source", src.get(), "--output", out.get()])).grid(row=2, column=0, columnspan=3, sticky="w", pady=8)
        ttk.Label(box2, text="Then fill the 'label' column in index.csv and sort images into train/<class>/ folders.",
                  foreground="#555").grid(row=3, column=0, columnspan=3, sticky="w")

    def _build_train_tab(self, notebook: ttk.Notebook) -> None:
        frame = self._frame(notebook, "2 · Train Model")
        top = ttk.Frame(frame)
        top.pack(fill="x")

        ttk.Label(top, text="Model:").grid(row=0, column=0, sticky="w", pady=4)
        self.train_model = ttk.Combobox(top, values=list(MODELS), state="readonly", width=30)
        self.train_model.current(0)
        self.train_model.grid(row=0, column=1, sticky="w", padx=6, pady=4)
        self.train_model.bind("<<ComboboxSelected>>", lambda e: self._sync_train_defaults())

        self.train_data = self._label_entry(top, 1, "Training data folder:", DEFAULT_DATA["ATICM"], browse="dir")
        self.train_out = self._label_entry(top, 2, "Output folder:", str(PROJECT_ROOT / "models/aticm_synth"), browse="dir")
        self.train_epochs = tk.StringVar(value="8")
        ttk.Label(top, text="Epochs:").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Spinbox(top, from_=1, to=200, textvariable=self.train_epochs, width=8).grid(row=3, column=1, sticky="w", padx=6, pady=4)

        ttk.Button(frame, text="Start Training",
                   command=self._start_training).pack(anchor="w", pady=12)
        ttk.Label(frame, text="Training runs in the background — watch the log below. CPU training is slow; synthetic data is small.",
                  foreground="#555").pack(anchor="w")

    def _sync_train_defaults(self) -> None:
        module = MODELS[self.train_model.get()]
        self.train_data.set(DEFAULT_DATA[module])
        self.train_out.set(str(PROJECT_ROOT / "models" / f"{module.lower()}_synth"))

    def _start_training(self) -> None:
        module = MODELS[self.train_model.get()]
        data_dir = Path(self.train_data.get())
        if not data_dir.is_dir():
            messagebox.showerror("Missing data", f"Data folder not found:\n{data_dir}")
            return
        args = ["-m", f"{module}.main", "train",
                "--data-dir", str(data_dir),
                "--output-dir", self.train_out.get(),
                "--epochs", self.train_epochs.get()]
        if module == "AMIMM":
            band_count = self._detect_band_count(data_dir)
            if band_count:
                args += ["--band-count", str(band_count)]
        self._run(args)

    @staticmethod
    def _detect_band_count(data_dir: Path) -> int | None:
        """Count columns in the first spectral CSV found under data_dir."""
        for csv_path in sorted(data_dir.rglob("*.csv")):
            try:
                with csv_path.open("r", encoding="utf-8", errors="replace") as handle:
                    header = handle.readline().strip()
                count = len([c for c in header.split(",") if c])
                if count > 1:
                    return count
            except OSError:
                continue
        return None

    def _build_predict_tab(self, notebook: ttk.Notebook) -> None:
        frame = self._frame(notebook, "3 · Predict")
        top = ttk.Frame(frame)
        top.pack(fill="x")

        ttk.Label(top, text="Model:").grid(row=0, column=0, sticky="w", pady=4)
        self.pred_model = ttk.Combobox(top, values=list(MODELS), state="readonly", width=30)
        self.pred_model.current(0)
        self.pred_model.grid(row=0, column=1, sticky="w", padx=6, pady=4)
        self.pred_model.bind("<<ComboboxSelected>>", lambda e: self._sync_predict_defaults())

        self.pred_ckpt = self._label_entry(top, 1, "Checkpoint (.pt):", str(PROJECT_ROOT / "models/aticm_synth/best.pt"), browse="file")
        self.pred_input1 = self._label_entry(top, 2, "Input file:", "", browse="file")
        self.pred_input2 = self._label_entry(top, 3, "Second file (AGSOM 'after' image):", "", browse="file")
        self.pred_spectrum_note = ttk.Label(top, text="AMIMM accepts a multi-row CSV via 'Input file' too.", foreground="#555")
        self.pred_spectrum_note.grid(row=4, column=1, sticky="w", padx=6)
        self.pred_topk = tk.StringVar(value="3")
        ttk.Label(top, text="Top-k:").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Spinbox(top, from_=1, to=10, textvariable=self.pred_topk, width=8).grid(row=5, column=1, sticky="w", padx=6, pady=4)
        self.pred_finding = self._label_entry(top, 6, "Findings output (optional):", "", browse="save")

        ttk.Button(frame, text="Run Prediction",
                   command=self._start_predict).pack(anchor="w", pady=12)
        ttk.Label(frame, text="Results print to the log below. If a findings file is set, it can be used in the Fuse tab.",
                  foreground="#555").pack(anchor="w")

    def _sync_predict_defaults(self) -> None:
        module = MODELS[self.pred_model.get()]
        self.pred_ckpt.set(str(PROJECT_ROOT / "models" / f"{module.lower()}_synth/best.pt"))

    def _start_predict(self) -> None:
        module = MODELS[self.pred_model.get()]
        input1 = Path(self.pred_input1.get())
        if not input1.is_file():
            messagebox.showerror("Missing input", f"Input file not found:\n{input1}")
            return
        args = ["-m", f"{module}.main", "predict",
                "--checkpoint", self.pred_ckpt.get(),
                "--top-k", self.pred_topk.get()]
        if module == "ATICM":
            args += ["--image", str(input1)]
        elif module == "AMIMM":
            args += ["--spectrum", str(input1)]
        else:
            input2 = Path(self.pred_input2.get())
            if not input2.is_file():
                messagebox.showerror("Missing input", f"AGSOM needs a second ('after') image:\n{input2}")
                return
            args += ["--before", str(input1), "--after", str(input2)]
        if self.pred_finding.get():
            args += ["--finding-output", self.pred_finding.get()]
        self._run(args)

    def _build_fuse_tab(self, notebook: ttk.Notebook) -> None:
        frame = self._frame(notebook, "4 · Fuse → AUDP")
        ttk.Label(frame, text="Combine finding JSON files (from the Predict tab) into a Unified Asteroid Data Package.",
                  wraplength=700).pack(anchor="w", pady=(0, 10))

        self.finding_files: list[tk.StringVar] = []
        self.finding_list_frame = ttk.Frame(frame)
        self.finding_list_frame.pack(fill="x")

        def add_row(path: str = "") -> None:
            row = len(self.finding_files)
            var = tk.StringVar(value=path)
            ttk.Entry(self.finding_list_frame, textvariable=var, width=80).grid(row=row, column=0, sticky="we", pady=2)
            ttk.Button(self.finding_list_frame, text="Browse…", command=lambda v=var: self._pick_file(v)).grid(row=row, column=1, padx=4)
            ttk.Button(self.finding_list_frame, text="✕", width=3, command=lambda r=row: self._remove_finding(r)).grid(row=row, column=2)
            self.finding_files.append(var)
            self.finding_list_frame.columnconfigure(0, weight=1)

        self._add_finding_row = add_row
        ttk.Button(frame, text="+ Add finding file", command=lambda: add_row()).pack(anchor="w", pady=6)
        add_row()
        add_row()
        add_row()

        bottom = ttk.Frame(frame)
        bottom.pack(fill="x", pady=6)
        self.audp_out = self._label_entry(bottom, 0, "AUDP output (.json):", str(PROJECT_ROOT / "audp.json"), browse="save")
        ttk.Button(frame, text="Build AUDP",
                   command=self._start_fuse).pack(anchor="w", pady=10)

    def _remove_finding(self, row: int) -> None:
        if row < len(self.finding_files):
            self.finding_files[row].set("")

    def _start_fuse(self) -> None:
        paths = [v.get().strip() for v in self.finding_files if v.get().strip()]
        existing = [p for p in paths if Path(p).is_file()]
        if not existing:
            messagebox.showerror("No findings", "Add at least one valid findings JSON file.")
            return
        args = ["-m", "ADFS.main", "build"]
        for p in existing:
            args += ["--finding", p]
        args += ["--output", self.audp_out.get()]
        self._run(args)

    def _build_report_tab(self, notebook: ttk.Notebook) -> None:
        frame = self._frame(notebook, "5 · Report")
        top = ttk.Frame(frame)
        top.pack(fill="x")
        self.report_audp = self._label_entry(top, 0, "AUDP file (.json):", str(PROJECT_ROOT / "audp_synth.json"), browse="file")
        self.report_out = self._label_entry(top, 1, "HTML output:", str(PROJECT_ROOT / "report.html"), browse="save")
        ttk.Button(frame, text="Generate HTML report",
                   command=self._start_report).pack(anchor="w", pady=10)
        ttk.Button(frame, text="Print text summary to log",
                   command=lambda: self._run(["-m", "visualization.main", "summary", "--audp", self.report_audp.get()])).pack(anchor="w", pady=4)

    def _start_report(self) -> None:
        audp = Path(self.report_audp.get())
        if not audp.is_file():
            messagebox.showerror("Missing AUDP", f"AUDP file not found:\n{audp}")
            return
        self._run(["-m", "visualization.main", "report", "--audp", str(audp), "--output", self.report_out.get()])

    def _build_log_pane(self) -> None:
        pane = ttk.LabelFrame(self, text="Activity Log", padding=6)
        pane.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.log_text = tk.Text(pane, height=12, wrap="word", state="disabled",
                                font=("Consolas", 9), background="#1e1e1e", foreground="#d4d4d4",
                                insertbackground="#d4d4d4")
        scrollbar = ttk.Scrollbar(pane, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._log("ATIMOS GUI ready.\n"
                  "Typical flow: 1 Generate Data → 2 Train → 3 Predict → 4 Fuse → 5 Report\n\n")


def main() -> None:
    app = ATIMOSGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
