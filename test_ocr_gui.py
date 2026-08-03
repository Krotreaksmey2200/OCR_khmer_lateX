"""
OCR Test GUI - Easy-to-use interface for testing Khmer + LaTeX OCR model.
Run: python test_ocr_gui.py
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import torch
import threading


class OCRTestGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Khmer + LaTeX OCR Test")
        self.root.geometry("900x700")

        self.model = None
        self.tokenizer = None
        self.device = None
        self.current_image_path = None

        self._build_ui()

    def _build_ui(self):
        # --- Top frame: Model loading ---
        top = ttk.LabelFrame(self.root, text="Model", padding=10)
        top.pack(fill=tk.X, padx=10, pady=(10, 5))

        ttk.Label(top, text="Checkpoint:").pack(side=tk.LEFT)
        self.ckpt_var = tk.StringVar(value="best_model.pt")
        ttk.Entry(top, textvariable=self.ckpt_var, width=40).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Browse", command=self._browse_checkpoint).pack(side=tk.LEFT, padx=2)
        self.load_btn = ttk.Button(top, text="Load Model", command=self._load_model)
        self.load_btn.pack(side=tk.LEFT, padx=10)

        self.device_var = tk.StringVar(value="auto")
        ttk.Label(top, text="Device:").pack(side=tk.LEFT, padx=(10, 0))
        device_menu = ttk.Combobox(top, textvariable=self.device_var, values=["auto", "cpu", "mps", "cuda"], width=8, state="readonly")
        device_menu.pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="No model loaded")
        ttk.Label(top, textvariable=self.status_var, foreground="gray").pack(side=tk.RIGHT)

        # --- Middle frame: Image selection + preview ---
        mid = ttk.Frame(self.root, padding=10)
        mid.pack(fill=tk.BOTH, expand=True)

        # Left: controls
        left = ttk.LabelFrame(mid, text="Test Image", padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))

        ttk.Button(left, text="Open Image...", command=self._browse_image).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Open Folder...", command=self._browse_folder).pack(fill=tk.X, pady=2)

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(left, text="Temperature:").pack()
        self.temp_var = tk.DoubleVar(value=0.5)
        ttk.Scale(left, from_=0.1, to=2.0, variable=self.temp_var, orient=tk.HORIZONTAL).pack(fill=tk.X)
        ttk.Label(left, textvariable=self.temp_var).pack()

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        self.predict_btn = ttk.Button(left, text="Predict", command=self._predict, state=tk.DISABLED)
        self.predict_btn.pack(fill=tk.X, pady=5)

        self.batch_predict_btn = ttk.Button(left, text="Predict All in Folder", command=self._predict_all, state=tk.DISABLED)
        self.batch_predict_btn.pack(fill=tk.X, pady=5)

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(left, text="Ground Truth (optional):").pack()
        self.gt_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.gt_var, width=25).pack(fill=tk.X, pady=2)

        # Right: image preview
        right = ttk.LabelFrame(mid, text="Preview", padding=10)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(right, bg="#f0f0f0")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # --- Bottom frame: Results ---
        bottom = ttk.LabelFrame(self.root, text="Results", padding=10)
        bottom.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))

        self.result_text = tk.Text(bottom, height=12, font=("Courier", 13), wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(bottom, orient=tk.VERTICAL, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # --- Folder list (hidden by default) ---
        self.folder_files = []
        self.folder_idx = 0

    def _browse_checkpoint(self):
        path = filedialog.askopenfilename(
            title="Select Model Checkpoint",
            filetypes=[("PyTorch", "*.pt *.pth"), ("All", "*.*")],
            initialdir=os.path.dirname(os.path.abspath(self.ckpt_var.get())) or ".",
        )
        if path:
            self.ckpt_var.set(path)

    def _browse_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"), ("All", "*.*")],
        )
        if path:
            self.folder_files = [path]
            self.folder_idx = 0
            self._show_image(path)

    def _browse_folder(self):
        folder = filedialog.askdirectory(title="Select Folder of Images")
        if folder:
            exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
            self.folder_files = sorted([
                os.path.join(folder, f) for f in os.listdir(folder)
                if f.lower().endswith(exts)
            ])
            self.folder_idx = 0
            if self.folder_files:
                self._show_image(self.folder_files[0])
                self.result_text.insert(tk.END, f"Loaded {len(self.folder_files)} images from:\n{folder}\n")

    def _show_image(self, path):
        try:
            img = Image.open(path)
            self.canvas.update_idletasks()
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw < 10:
                cw, ch = 400, 200
            img.thumbnail((cw - 20, ch - 20), Image.LANCZOS)
            self._tk_img = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self._tk_img)
            self.current_image_path = path
        except Exception as e:
            self.canvas.delete("all")
            self.canvas.create_text(200, 100, text=f"Error: {e}", fill="red")

    def _load_model(self):
        ckpt = self.ckpt_var.get()
        if not os.path.exists(ckpt):
            messagebox.showerror("Error", f"Checkpoint not found: {ckpt}")
            return

        if self.device_var.get() == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = self.device_var.get()

        self.status_var.set("Loading...")
        self.load_btn.configure(state=tk.DISABLED)

        def _load():
            try:
                from test_ocr import load_model
                self.model, self.tokenizer = load_model(ckpt, self.device)
                self.root.after(0, self._on_model_loaded)
            except Exception as e:
                self.root.after(0, lambda: self._on_load_error(str(e)))

        threading.Thread(target=_load, daemon=True).start()

    def _on_model_loaded(self):
        self.status_var.set(f"Loaded on {self.device} | Vocab: {len(self.tokenizer)}")
        self.load_btn.configure(state=tk.NORMAL)
        self.predict_btn.configure(state=tk.NORMAL)
        self.batch_predict_btn.configure(state=tk.NORMAL)
        self.result_text.insert(tk.END, f"Model loaded on {self.device}\n")

    def _on_load_error(self, msg):
        self.status_var.set("Load failed")
        self.load_btn.configure(state=tk.NORMAL)
        messagebox.showerror("Load Error", msg)

    def _predict(self):
        if not self.model:
            messagebox.showwarning("Warning", "Load a model first!")
            return
        if not self.current_image_path:
            messagebox.showwarning("Warning", "Select an image first!")
            return
        self._run_prediction(self.current_image_path)

    def _predict_all(self):
        if not self.model:
            messagebox.showwarning("Warning", "Load a model first!")
            return
        if not self.folder_files:
            messagebox.showwarning("Warning", "No images loaded!")
            return

        self.predict_btn.configure(state=tk.DISABLED)
        self.batch_predict_btn.configure(state=tk.DISABLED)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, f"Predicting {len(self.folder_files)} images...\n\n")

        def _run():
            from test_ocr import predict_image
            for i, path in enumerate(self.folder_files):
                pred_text, _ = predict_image(
                    self.model, self.tokenizer, path, self.device, self.temp_var.get()
                )
                fname = os.path.basename(path)
                line = f"{i+1:3d}. {fname:<30s} => {pred_text}\n"
                self.root.after(0, lambda l=line: self.result_text.insert(tk.END, l))
                self.root.after(0, lambda p=path: self._show_image(p))
            self.root.after(0, self._on_predict_done)

        threading.Thread(target=_run, daemon=True).start()

    def _run_prediction(self, path):
        self.predict_btn.configure(state=tk.DISABLED)

        def _run():
            from test_ocr import predict_image
            pred_text, img = predict_image(
                self.model, self.tokenizer, path, self.device, self.temp_var.get()
            )
            gt = self.gt_var.get()
            self.root.after(0, lambda: self._show_result(path, pred_text, gt))

        threading.Thread(target=_run, daemon=True).start()

    def _show_result(self, path, pred_text, gt_text):
        self.predict_btn.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, f"Image: {path}\n")
        self.result_text.insert(tk.END, f"{'=' * 60}\n")
        self.result_text.insert(tk.END, f"Predict: {pred_text}\n\n")

        if gt_text:
            self.result_text.insert(tk.END, f"Ground Truth: {gt_text}\n\n")
            if pred_text == gt_text:
                self.result_text.insert(tk.END, "Status: MATCH ✓\n", "match")
            else:
                self.result_text.insert(tk.END, "Status: MISMATCH ✗\n", "mismatch")
            self.result_text.tag_config("match", foreground="green")
            self.result_text.tag_config("mismatch", foreground="red")

    def _on_predict_done(self):
        self.predict_btn.configure(state=tk.NORMAL)
        self.batch_predict_btn.configure(state=tk.NORMAL)
        self.result_text.insert(tk.END, f"\n{'=' * 60}\nDone!\n")


def main():
    root = tk.Tk()
    OCRTestGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
