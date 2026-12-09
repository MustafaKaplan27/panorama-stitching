"""Panorama Stitcher: basit masaüstü arayüzü (Tkinter).

    python app.py
    pyinstaller --onefile --windowed --name PanoramaStitcher app.py   (exe için)

Arayüz yalnızca ekip modüllerini çağırır; hiçbir algoritmayı değiştirmez:
  features/homography (Kişi 1) -> registration (Kişi 2) -> blend (Kişi 3)
"""
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from utils import load_set
from homography import estimate_homography, draw_inlier_matches
from registration import register
from blend import blend

BACKENDS = {
    "Our LO-RANSAC": "ours_lo",
    "Our RANSAC": "ours",
    "OpenCV RANSAC": "cv2_ransac",
    "MAGSAC++": "magsac",
}
WARPS = {"Cylindrical": "cylindrical", "Planar": "plane"}
BLENDS = {"Multi-band": "multiband", "Feather": "feather", "Average": "average", "Naive": "naive"}
GAINS = {"Off": False, "On": True, "Per channel": "per_channel"}


def app_dir():
    """Exe olarak çalışınca exe'nin klasörü, yoksa bu dosyanın klasörü."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def default_folder():
    """data/set1 bulunursa onu öner (exe repo içinde ya da yanında olabilir)."""
    base = app_dir()
    for cand in (os.path.join(base, "data", "set1"),
                 os.path.join(base, "..", "data", "set1"),
                 os.path.join(base, "panorama-stitching", "data", "set1")):
        if os.path.isdir(cand):
            return os.path.normpath(cand)
    return ""


def to_photo(img_bgr, max_w, max_h):
    """OpenCV görüntüsünü alana sığacak şekilde Tk resmine çevir."""
    h, w = img_bgr.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img).resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    return ImageTk.PhotoImage(pil)


class ImageView(ttk.Frame):
    """Pencere boyutuna göre ölçeklenen basit görüntü alanı."""

    def __init__(self, parent, placeholder):
        super().__init__(parent)
        self.label = ttk.Label(self, text=placeholder, anchor="center")
        self.label.pack(fill="both", expand=True)
        self.img = None
        self.photo = None
        self.bind("<Configure>", lambda e: self.redraw())

    def show(self, img_bgr):
        self.img = img_bgr
        self.redraw()

    def redraw(self):
        if self.img is None:
            return
        w, h = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        self.photo = to_photo(self.img, w - 4, h - 4)
        self.label.configure(image=self.photo, text="")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Panorama Stitcher - Group 6")
        self.geometry("1200x780")
        self.minsize(900, 600)
        self.msgs = queue.Queue()      # arka plan iş parçacığından gelen mesajlar
        self.pano = None
        self.pair_vis = {}
        self.running = False
        self._build()
        self.set_folder(default_folder())
        self.after(100, self._poll)

    # ------------------------------------------------------------ arayüz
    def _build(self):
        side = ttk.Frame(self, padding=10)
        side.pack(side="left", fill="y")

        ttk.Label(side, text="Panorama Stitcher", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(side, text="Matching → Homography → Registration → Blending",
                  foreground="gray").pack(anchor="w", pady=(0, 10))

        ttk.Label(side, text="Image folder (left to right order)").pack(anchor="w")
        row = ttk.Frame(side)
        row.pack(fill="x")
        self.folder_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.folder_var, width=30).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse…", command=self.browse).pack(side="left", padx=(4, 0))
        self.count_var = tk.StringVar(value="No folder selected")
        ttk.Label(side, textvariable=self.count_var, foreground="gray").pack(anchor="w", pady=(2, 10))

        self.backend_var = self._combo(side, "Homography estimation", BACKENDS)
        self.warp_var = self._combo(side, "Warp model", WARPS)
        self.blend_var = self._combo(side, "Blending", BLENDS)
        self.gain_var = self._combo(side, "Gain compensation", GAINS)

        self.matches_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Show pairwise matches", variable=self.matches_var).pack(anchor="w", pady=(6, 0))

        self.run_btn = ttk.Button(side, text="Create panorama", command=self.run)
        self.run_btn.pack(fill="x", pady=(14, 4))
        self.save_btn = ttk.Button(side, text="Save panorama…", command=self.save, state="disabled")
        self.save_btn.pack(fill="x")
        self.progress = ttk.Progressbar(side, mode="indeterminate")
        self.progress.pack(fill="x", pady=(10, 4))
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(side, textvariable=self.status_var, wraplength=260).pack(anchor="w")

        ttk.Label(side, text="Pairwise results", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(14, 2))
        self.pairs = ttk.Treeview(side, columns=("p", "m", "i", "r"), show="headings", height=7)
        for col, txt, w in (("p", "Pair", 50), ("m", "Matches", 65), ("i", "Inliers", 65), ("r", "Ratio", 55)):
            self.pairs.heading(col, text=txt)
            self.pairs.column(col, width=w, anchor="center")
        self.pairs.pack(fill="x")
        self.pairs.bind("<<TreeviewSelect>>", self.show_pair)

        # sağ taraf: sekmeler
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        self.pano_view = ImageView(self.tabs, "The panorama will appear here")
        self.match_view = ImageView(self.tabs, "Select a pair on the left (green: inlier, red: outlier)")
        log_frame = ttk.Frame(self.tabs)
        self.log = tk.Text(log_frame, wrap="word", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)
        self.tabs.add(self.pano_view, text="Panorama")
        self.tabs.add(self.match_view, text="Matches")
        self.tabs.add(log_frame, text="Log")

    def _combo(self, parent, label, options):
        ttk.Label(parent, text=label).pack(anchor="w", pady=(6, 0))
        var = tk.StringVar(value=next(iter(options)))
        ttk.Combobox(parent, textvariable=var, values=list(options), state="readonly").pack(fill="x")
        return var

    # ------------------------------------------------------------ olaylar
    def browse(self):
        folder = filedialog.askdirectory(initialdir=self.folder_var.get() or app_dir())
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder):
        self.folder_var.set(folder)
        if not folder or not os.path.isdir(folder):
            self.count_var.set("No folder selected")
            return
        n = len([f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        self.count_var.set(f"{n} images found" if n else "No images in this folder")

    def log_line(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def run(self):
        if self.running:
            return
        folder = self.folder_var.get()
        if not os.path.isdir(folder):
            messagebox.showwarning("Panorama", "Please choose an image folder first.")
            return
        opts = dict(folder=folder,
                    backend=BACKENDS[self.backend_var.get()],
                    warp=WARPS[self.warp_var.get()],
                    method=BLENDS[self.blend_var.get()],
                    gain=GAINS[self.gain_var.get()],
                    matches=self.matches_var.get())
        self.running = True
        self.run_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self.pairs.delete(*self.pairs.get_children())
        self.pair_vis.clear()
        self.progress.start(12)
        self.log_line(f"--- {os.path.basename(folder)}: " +
                      ", ".join(f"{k}={v}" for k, v in opts.items() if k != "folder"))
        threading.Thread(target=self._worker, args=(opts,), daemon=True).start()

    def _worker(self, o):
        """Ağır iş burada (arayüz donmasın diye ayrı iş parçacığında)."""
        put = self.msgs.put
        try:
            t0 = time.time()
            put(("status", "Loading images…"))
            images = load_set(o["folder"])
            put(("log", f"{len(images)} images loaded ({images[0].shape[1]}×{images[0].shape[0]})"))
            if len(images) < 2:
                raise ValueError("At least 2 images are needed.")

            if o["matches"]:
                for i in range(len(images) - 1):
                    put(("status", f"Matching pair {i + 1}-{i + 2}…"))
                    H, mask, info = estimate_homography(images[i], images[i + 1], backend=o["backend"])
                    n_m, n_i = info["n_matches"], info.get("n_inliers", 0)
                    vis = draw_inlier_matches(images[i], images[i + 1], info, mask) if len(mask) else None
                    put(("pair", (f"{i + 1}-{i + 2}", n_m, n_i, vis)))
                    put(("log", f"pair {i + 1}-{i + 2}: {n_m} matches, {n_i} inliers"))

            put(("status", "Registration and warping…"))
            t1 = time.time()
            warped, masks, info = register(images, warp=o["warp"], backend=o["backend"])
            t2 = time.time()
            extra = f", f = {info['focal']:.0f} px" if "focal" in info else ""
            put(("log", f"registration: reference = image {info['ref'] + 1}, "
                        f"canvas = {info['canvas'][1]}×{info['canvas'][0]}{extra} ({t2 - t1:.1f} s)"))

            put(("status", "Blending…"))
            pano = blend(warped, masks, method=o["method"], gain=o["gain"])
            t3 = time.time()
            put(("log", f"blending: {t3 - t2:.1f} s, total: {t3 - t0:.1f} s"))
            put(("done", pano))
        except Exception as e:                      # hata mesajını kullanıcıya göster
            put(("error", str(e)))

    def _poll(self):
        """Arka plandan gelen mesajları arayüze uygula."""
        try:
            while True:
                kind, data = self.msgs.get_nowait()
                if kind == "status":
                    self.status_var.set(data)
                elif kind == "log":
                    self.log_line(data)
                elif kind == "pair":
                    name, n_m, n_i, vis = data
                    ratio = f"{100 * n_i / n_m:.0f}%" if n_m else "-"
                    self.pairs.insert("", "end", iid=name, values=(name, n_m, n_i, ratio))
                    if vis is not None:
                        self.pair_vis[name] = vis
                elif kind == "done":
                    self.pano = data
                    self.pano_view.show(data)
                    self.tabs.select(self.pano_view)
                    self._finish("Done. Panorama size: %d×%d" % (data.shape[1], data.shape[0]))
                    self.save_btn.configure(state="normal")
                elif kind == "error":
                    self.log_line("ERROR: " + data)
                    self._finish("Failed (see Log)")
                    messagebox.showerror("Panorama", data)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self, status):
        self.running = False
        self.progress.stop()
        self.run_btn.configure(state="normal")
        self.status_var.set(status)

    def show_pair(self, _event=None):
        sel = self.pairs.selection()
        if sel and sel[0] in self.pair_vis:
            self.match_view.show(self.pair_vis[sel[0]])
            self.tabs.select(self.match_view)

    def save(self):
        if self.pano is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".jpg", initialfile="panorama.jpg",
                                            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if path:
            ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", self.pano)
            if ok:
                buf.tofile(path)                    # Türkçe karakterli yollarda da çalışır
                self.status_var.set("Saved: " + path)


def selftest(folder, out_path):
    """Arayüzsüz kontrol (exe'nin çalıştığını doğrulamak için):
    PanoramaStitcher.exe --selftest <klasör> <çıktı.jpg>"""
    images = load_set(folder)
    warped, masks, _ = register(images, warp="cylindrical", backend="ours_lo")
    cv2.imwrite(out_path, blend(warped, masks, method="multiband"))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2], sys.argv[3])
    else:
        App().mainloop()
