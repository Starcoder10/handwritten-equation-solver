"""
inference.py – EquationSolver class for segmenting, classifying,
and evaluating handwritten arithmetic equations from images.
"""

import argparse
import re
import sys

import cv2
import numpy as np
import tensorflow as tf

from model import LABELS, IMG_SIZE
from data_pipeline import segment_equation, preprocess_symbol


# ── Operator symbol → Python operator mapping ───────────────────
SYMBOL_TO_OPERATOR = {
    "+": "+",
    "-": "-",
    "times": "*",
    "div": "/",
    "dec": ".",
}


class EquationSolver:
    """Load a trained model and solve handwritten equations from images."""

    def __init__(self, model_path: str):
        print(f"Loading model from {model_path} …")
        self.model = tf.keras.models.load_model(model_path)
        print("Model loaded ok")

    def predict_symbol(self, symbol_img: np.ndarray) -> str:
        """Classify a single 32×32 normalised symbol image."""
        inp = symbol_img.reshape(1, IMG_SIZE, IMG_SIZE, 1)
        probs = self.model.predict(inp, verbose=0)
        idx = int(np.argmax(probs))
        return LABELS[idx]

    def solve_image(self, image_path: str, visualise: bool = False) -> dict:
        """
        Full pipeline: load image → segment → classify → evaluate.

        Returns dict with keys:
            symbols  – list of predicted symbol strings
            expression – reconstructed infix expression
            result   – numeric result (or error string)
            boxes    – list of (x, y, w, h) bounding boxes
        """
        img = cv2.imread(image_path)
        if img is None:
            return {"error": f"Cannot read image: {image_path}"}

        boxes = segment_equation(img)
        if not boxes:
            return {"error": "No symbols detected in image"}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        symbols = []
        for box in boxes:
            sym_img = preprocess_symbol(gray, box)
            label = self.predict_symbol(sym_img)
            symbols.append(label)

        expr_display = _build_expression_display(symbols)
        expr_eval = _build_expression_eval(symbols)
        result = safe_eval(expr_eval)

        if visualise:
            _draw_visualisation(img, boxes, symbols, expr_display, result)

        return {
            "symbols": symbols,
            "expression": expr_display,
            "result": result,
            "boxes": boxes,
        }


# ── Expression building ─────────────────────────────────────────
def _build_expression_display(symbols: list[str]) -> str:
    """Build a human-readable expression string."""
    parts = []
    for s in symbols:
        op = SYMBOL_TO_OPERATOR.get(s)
        if op:
            parts.append(f" {_display_op(s)} " if s != "dec" else op)
        else:
            parts.append(s)
    return "".join(parts).replace(" . ", ".")


def _display_op(symbol: str) -> str:
    """Return a display-friendly operator character."""
    return {"times": "×", "div": "÷", "+": "+", "-": "−", "dec": "."}.get(symbol, symbol)


def _build_expression_eval(symbols: list[str]) -> str:
    """Build a Python-evaluable expression string."""
    parts = []
    for s in symbols:
        op = SYMBOL_TO_OPERATOR.get(s)
        if op:
            parts.append(f" {op} " if s != "dec" else op)
        else:
            parts.append(s)
    return "".join(parts)


# ── Safe evaluation ─────────────────────────────────────────────
_SAFE_EXPR_RE = re.compile(r"^[\d\s\+\-\*/\.\(\)]+$")


def safe_eval(expression: str):
    """
    IMPROVEMENT: Validate the expression before evaluation.
    Only allows digits, basic arithmetic operators, spaces, and parentheses.
    Prevents code injection via arbitrary eval().
    """
    expression = expression.strip()
    if not expression:
        return "Empty expression"

    if not _SAFE_EXPR_RE.match(expression):
        return f"Invalid expression: {expression}"

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        # Return int if the result is a whole number
        if isinstance(result, float) and result == int(result):
            return int(result)
        return round(result, 6) if isinstance(result, float) else result
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error: {e}"


# ── Visualisation ────────────────────────────────────────────────
def _draw_visualisation(img, boxes, symbols, expression, result):
    """Draw bounding boxes and labels on the image and display it."""
    vis = img.copy()
    for (x, y, w, h), label in zip(boxes, symbols):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        display = _display_op(label) if label in SYMBOL_TO_OPERATOR else label
        cv2.putText(vis, display, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

    # Add result text at bottom
    cv2.putText(vis, f"{expression} = {result}",
                (10, vis.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 100, 0), 2)

    cv2.imshow("Equation Solver", vis)
    print("Press any key to close …")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── CLI ──────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Solve a handwritten equation image")
    p.add_argument("image", help="Path to the equation image")
    p.add_argument("--model", default="saved_models/CNN_best.keras",
                   help="Path to trained model (.keras)")
    p.add_argument("--visualise", action="store_true",
                   help="Show annotated image with bounding boxes")
    args = p.parse_args()

    solver = EquationSolver(args.model)
    out = solver.solve_image(args.image, visualise=args.visualise)

    if "error" in out:
        print(f"❌ {out['error']}")
        sys.exit(1)

    print(f"\nSymbols detected : {out['symbols']}")
    print(f"Expression       : {out['expression']}")
    print(f"Result           : {out['result']}")


if __name__ == "__main__":
    main()
