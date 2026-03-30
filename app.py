"""
app.py – Tkinter drawing canvas GUI for real-time handwritten equation solving.

IMPROVEMENTS over basic GUI:
    • Dark theme with modern colour palette
    • Adjustable pen thickness slider
    • Undo support (Ctrl+Z)
    • Status bar showing recognised expression and result
"""

import argparse
import io
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageGrab

from inference import EquationSolver


# ── Colour palette (dark theme) ─────────────────────────────────
BG_DARK = "#1e1e2e"
BG_CANVAS = "#2d2d44"
FG_TEXT = "#cdd6f4"
ACCENT = "#89b4fa"
ACCENT_HOVER = "#74c7ec"
SUCCESS = "#a6e3a1"
ERROR = "#f38ba8"
BUTTON_BG = "#45475a"


class EquationApp:
    """Tkinter GUI for drawing and solving handwritten equations."""

    def __init__(self, model_path: str):
        self.solver = EquationSolver(model_path)

        # ── Root window ──────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title("✏️ Handwritten Equation Solver")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)

        # ── Drawing state ────────────────────────────────────────
        self.pen_colour = "white"
        self.pen_thickness = 8
        self.strokes = []          # list of stroke coords for undo
        self.current_stroke = []
        self.canvas_width = 700
        self.canvas_height = 250

        # Off-screen PIL image for inference (white background)
        self.pil_image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        self._build_ui()
        self._bind_events()

    # ── UI construction ──────────────────────────────────────────
    def _build_ui(self):
        # Title
        title = tk.Label(
            self.root, text="✏️  Draw an Equation", font=("Segoe UI", 18, "bold"),
            bg=BG_DARK, fg=ACCENT,
        )
        title.pack(pady=(15, 5))

        subtitle = tk.Label(
            self.root, text="e.g.  3 × 4 + 2      then click  Solve",
            font=("Segoe UI", 10), bg=BG_DARK, fg=FG_TEXT,
        )
        subtitle.pack()

        # Canvas
        canvas_frame = tk.Frame(self.root, bg=ACCENT, bd=2)
        canvas_frame.pack(padx=20, pady=10)

        self.canvas = tk.Canvas(
            canvas_frame, width=self.canvas_width, height=self.canvas_height,
            bg=BG_CANVAS, cursor="pencil", highlightthickness=0,
        )
        self.canvas.pack()

        # Controls row
        ctrl = tk.Frame(self.root, bg=BG_DARK)
        ctrl.pack(pady=5)

        tk.Label(ctrl, text="Pen size:", bg=BG_DARK, fg=FG_TEXT,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 5))
        self.thickness_var = tk.IntVar(value=self.pen_thickness)
        slider = tk.Scale(
            ctrl, from_=2, to=20, orient=tk.HORIZONTAL,
            variable=self.thickness_var, bg=BG_DARK, fg=FG_TEXT,
            troughcolor=BUTTON_BG, highlightthickness=0, length=120,
            command=lambda v: setattr(self, "pen_thickness", int(v)),
        )
        slider.pack(side=tk.LEFT, padx=(0, 20))

        # Buttons
        btn_style = dict(font=("Segoe UI", 11, "bold"), bd=0,
                         relief=tk.FLAT, cursor="hand2", padx=16, pady=6)

        self.solve_btn = tk.Button(
            ctrl, text="🧮  Solve", bg=ACCENT, fg=BG_DARK,
            activebackground=ACCENT_HOVER, command=self._solve, **btn_style,
        )
        self.solve_btn.pack(side=tk.LEFT, padx=5)

        self.undo_btn = tk.Button(
            ctrl, text="↩ Undo", bg=BUTTON_BG, fg=FG_TEXT,
            activebackground="#585b70", command=self._undo, **btn_style,
        )
        self.undo_btn.pack(side=tk.LEFT, padx=5)

        self.clear_btn = tk.Button(
            ctrl, text="🗑 Clear", bg=BUTTON_BG, fg=FG_TEXT,
            activebackground="#585b70", command=self._clear, **btn_style,
        )
        self.clear_btn.pack(side=tk.LEFT, padx=5)

        # Result display
        self.result_var = tk.StringVar(value="Draw an equation and click Solve")
        result_label = tk.Label(
            self.root, textvariable=self.result_var,
            font=("Segoe UI", 14), bg=BG_DARK, fg=SUCCESS,
            wraplength=650, justify=tk.CENTER,
        )
        result_label.pack(pady=(10, 5))

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = tk.Label(
            self.root, textvariable=self.status_var,
            font=("Segoe UI", 9), bg="#181825", fg="#6c7086",
            anchor=tk.W, padx=10, pady=3,
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ── Event bindings ───────────────────────────────────────────
    def _bind_events(self):
        self.canvas.bind("<Button-1>", self._start_stroke)
        self.canvas.bind("<B1-Motion>", self._draw)
        self.canvas.bind("<ButtonRelease-1>", self._end_stroke)
        self.root.bind("<Control-z>", lambda e: self._undo())

    def _start_stroke(self, event):
        self.current_stroke = []
        self.last_x, self.last_y = event.x, event.y

    def _draw(self, event):
        x, y = event.x, event.y
        t = self.pen_thickness

        # Draw on canvas
        line_id = self.canvas.create_line(
            self.last_x, self.last_y, x, y,
            fill=self.pen_colour, width=t,
            capstyle=tk.ROUND, smooth=True,
        )
        self.current_stroke.append(line_id)

        # Draw on PIL image for inference (black stroke)
        self.pil_draw.line(
            [(self.last_x, self.last_y), (x, y)],
            fill=0, width=t,
        )

        self.last_x, self.last_y = x, y

    def _end_stroke(self, event):
        if self.current_stroke:
            self.strokes.append(list(self.current_stroke))
            self.current_stroke = []

    # ── Actions ──────────────────────────────────────────────────
    def _solve(self):
        """Capture the canvas drawing and run inference."""
        self.status_var.set("Processing …")
        self.root.update_idletasks()

        # Convert PIL image to numpy array for inference
        img_array = np.array(self.pil_image)

        # Save temp image for the solver pipeline
        import tempfile, os, cv2
        tmp_path = os.path.join(tempfile.gettempdir(), "_eq_solver_tmp.png")
        cv2.imwrite(tmp_path, img_array)

        out = self.solver.solve_image(tmp_path, visualise=False)

        if "error" in out:
            self.result_var.set(f"❌  {out['error']}")
            self.status_var.set("No symbols detected – try drawing larger")
        else:
            expr = out["expression"]
            res = out["result"]
            self.result_var.set(f"{expr}  =  {res}")
            self.status_var.set(f"Detected {len(out['symbols'])} symbols: {out['symbols']}")

        # Cleanup
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    def _undo(self):
        """Remove the last stroke."""
        if self.strokes:
            last = self.strokes.pop()
            for line_id in last:
                self.canvas.delete(line_id)
            # Redraw PIL image from remaining strokes
            self._rebuild_pil_image()
            self.status_var.set("Undo ✓")

    def _clear(self):
        """Clear the entire canvas."""
        self.canvas.delete("all")
        self.strokes.clear()
        self.pil_image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.pil_draw = ImageDraw.Draw(self.pil_image)
        self.result_var.set("Draw an equation and click Solve")
        self.status_var.set("Canvas cleared")

    def _rebuild_pil_image(self):
        """Rebuild the PIL image by re-querying canvas items (approximate)."""
        self.pil_image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.pil_draw = ImageDraw.Draw(self.pil_image)
        for stroke in self.strokes:
            for line_id in stroke:
                coords = self.canvas.coords(line_id)
                if len(coords) >= 4:
                    self.pil_draw.line(
                        [(coords[0], coords[1]), (coords[2], coords[3])],
                        fill=0, width=self.pen_thickness,
                    )

    def run(self):
        self.root.mainloop()


# ── Entry point ──────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Handwritten Equation Solver GUI")
    p.add_argument("--model", default="saved_models/CNN_best.keras",
                   help="Path to trained model (.keras)")
    args = p.parse_args()

    app = EquationApp(args.model)
    app.run()


if __name__ == "__main__":
    main()
