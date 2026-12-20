"""wikimpacts_gui.py - run with:  python wikimpacts_gui.py
Needs wikimpacts_pipeline.py in the same folder."""
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from wikimpacts_pipeline import run_pipeline


def build_gui():
    root = tk.Tk()
    root.title("Wikimpacts vs EM-DAT: TC-flood comparison")
    root.geometry("900x700")

    rows = [("db", "Wikimpacts database (.db)",
             lambda: filedialog.askopenfilename(filetypes=[("SQLite", "*.db *.sqlite"), ("All", "*.*")])),
            ("emdat", "EM-DAT file (.xlsx/.csv)",
             lambda: filedialog.askopenfilename(filetypes=[("EM-DAT", "*.xlsx *.xls *.csv"), ("All", "*.*")])),
            ("out", "Output folder", filedialog.askdirectory)]
    paths = {}
    for r, (key, label, choose) in enumerate(rows):
        paths[key] = tk.StringVar()
        tk.Label(root, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=3)
        tk.Entry(root, textvariable=paths[key], width=60).grid(row=r, column=1)
        tk.Button(root, text="Browse",
                  command=lambda v=paths[key], c=choose: v.set(c() or v.get())).grid(row=r, column=2, padx=6)

    run_btn = tk.Button(root, text="Run", width=12)
    run_btn.grid(row=3, column=1, pady=6)
    tabs = ttk.Notebook(root)
    tabs.grid(row=4, column=0, columnspan=3, sticky="nsew", padx=6, pady=4)
    root.rowconfigure(4, weight=1); root.columnconfigure(1, weight=1)
    log_box = scrolledtext.ScrolledText(tabs)
    tabs.add(log_box, text="Log")

    def log(msg):                                   # safe to call from the worker thread
        root.after(0, lambda: (log_box.insert("end", msg + "\n"), log_box.see("end")))

    def show(comparison, figs):                     # runs on the main thread
        for tab in tabs.tabs()[1:]:
            tabs.forget(tab)
        frame = tk.Frame(tabs)
        tabs.add(frame, text=f"Matches ({len(comparison)})")
        cols = list(comparison.columns[:9])
        tree = ttk.Treeview(frame, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c); tree.column(c, width=100, anchor="center")
        for _, row in comparison[cols].iterrows():
            tree.insert("", "end", values=[round(v, 3) if isinstance(v, float) else v for v in row])
        tree.pack(fill="both", expand=True)
        for title, fig in figs:
            frame = tk.Frame(tabs)
            tabs.add(frame, text=title)
            canvas = FigureCanvasTkAgg(fig, master=frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
        tabs.select(1)

    def work():
        try:
            comparison, figs = run_pipeline(paths["db"].get(), paths["emdat"].get(), paths["out"].get(), log)
            root.after(0, lambda: show(comparison, figs))
        except Exception as exc:
            root.after(0, lambda: messagebox.showerror("Error", f"{type(exc).__name__}: {exc}"))
        finally:
            root.after(0, lambda: run_btn.config(state="normal"))

    def on_run():
        if not all(v.get() for v in paths.values()):
            messagebox.showwarning("Missing input", "Choose both files and an output folder.")
            return
        run_btn.config(state="disabled")
        log_box.delete("1.0", "end")
        threading.Thread(target=work, daemon=True).start()

    run_btn.config(command=on_run)
    return root


if __name__ == "__main__":
    build_gui().mainloop()
