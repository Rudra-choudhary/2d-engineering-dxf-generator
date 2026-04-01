#!/usr/bin/env python3
"""
generate_dxf.py — Convert 2D engineering sketches/images to DXF files using Gemini API.

Usage:
    # Single-shot (one image, no examples)
    python generate_dxf.py --image samples/sketch.png

    # Multi-shot (provide example pairs for better accuracy)
    python generate_dxf.py --image samples/target.png \
        --examples samples/ex1_img.png:samples/ex1.json \
                   samples/ex2_img.png:samples/ex2.json

    # Chain-of-thought mode
    python generate_dxf.py --image samples/sketch.png --mode cot

    # Code generation mode (model writes ezdxf Python code directly)
    python generate_dxf.py --image samples/sketch.png --mode codegen

Environment:
    GEMINI_API_KEY  — your Google AI Studio API key
"""

import argparse
import json
import os
import re
import sys
import datetime

from google import genai
from google.genai import types
import ezdxf

from prompt_templates import (
    SINGLE_SHOT_PROMPT,
    MULTISHOT_INTRO,
    EXAMPLE_SEPARATOR,
    EXAMPLE_OUTPUT_PREFIX,
    TARGET_SEPARATOR,
    COT_PROMPT,
    CODE_GEN_PROMPT,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_image_part(image_path: str) -> types.Part:
    """Load an image file as a Gemini Part."""
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    ext = os.path.splitext(image_path)[1].lower()
    mime = mime_map.get(ext, "image/png")
    with open(image_path, "rb") as f:
        return types.Part.from_bytes(data=f.read(), mime_type=mime)


def extract_json_from_response(text: str) -> dict:
    """Extract JSON from model response, handling markdown code blocks."""
    # Try to find JSON in code blocks first
    json_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if json_match:
        return json.loads(json_match.group(1))
    # Try parsing the entire response as JSON
    return json.loads(text)


def extract_python_from_response(text: str) -> str:
    """Extract Python code from model response."""
    code_match = re.search(r"```(?:python)?\s*\n(.*?)\n```", text, re.DOTALL)
    if code_match:
        return code_match.group(1)
    return text


# ---------------------------------------------------------------------------
# DXF Generation
# ---------------------------------------------------------------------------

def json_to_dxf(data: dict, output_path: str) -> str:
    """Convert entity JSON to a DXF file using ezdxf."""
    doc = ezdxf.new(dxfversion="R2010")
    msp = doc.modelspace()

    # Create common layers
    for layer_name, color in [("walls", 1), ("features", 3), ("dimensions", 5),
                               ("annotations", 7), ("outline", 2)]:
        doc.layers.add(layer_name, color=color)

    entity_count = 0
    for entity in data.get("entities", []):
        etype = entity.get("type", "")
        layer = entity.get("layer", "0")

        try:
            if etype == "line":
                msp.add_line(
                    tuple(entity["start"]),
                    tuple(entity["end"]),
                    dxfattribs={"layer": layer},
                )
            elif etype == "circle":
                msp.add_circle(
                    tuple(entity["center"]),
                    entity["radius"],
                    dxfattribs={"layer": layer},
                )
            elif etype == "arc":
                msp.add_arc(
                    center=tuple(entity["center"]),
                    radius=entity["radius"],
                    start_angle=entity.get("start_angle", 0),
                    end_angle=entity.get("end_angle", 360),
                    dxfattribs={"layer": layer},
                )
            elif etype == "rectangle":
                x, y = entity["corner"]
                w, h = entity["width"], entity["height"]
                points = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
                msp.add_lwpolyline(points, dxfattribs={"layer": layer})
            elif etype == "polyline":
                points = [tuple(p) for p in entity["points"]]
                poly = msp.add_lwpolyline(points, dxfattribs={"layer": layer})
                if entity.get("closed", False):
                    poly.close()
            elif etype == "text":
                msp.add_text(
                    entity.get("content", ""),
                    height=entity.get("height", 10),
                    dxfattribs={
                        "layer": layer,
                        "insert": tuple(entity["position"]),
                    },
                )
            elif etype == "dimension":
                # Add dimension as text annotation (simplified)
                pos = entity.get("position") or entity.get("start", [0, 0])
                msp.add_text(
                    entity.get("text", ""),
                    height=8,
                    dxfattribs={"layer": "dimensions", "insert": tuple(pos)},
                )
            else:
                print(f"  ⚠  Unknown entity type: {etype}")
                continue

            entity_count += 1
        except Exception as e:
            print(f"  ⚠  Error adding {etype}: {e}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    doc.saveas(output_path)
    print(f"  ✅ Saved DXF with {entity_count} entities → {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Prompting Modes
# ---------------------------------------------------------------------------

def build_single_shot(image_path: str) -> list[types.Part]:
    """Build parts for a single-shot prompt."""
    return [
        load_image_part(image_path),
        types.Part.from_text(text=SINGLE_SHOT_PROMPT),
    ]


def build_multishot(image_path: str, example_pairs: list[tuple[str, str]]) -> list[types.Part]:
    """Build parts for a multi-shot prompt with example pairs."""
    parts: list[types.Part] = [types.Part.from_text(text=MULTISHOT_INTRO)]

    for i, (ex_img, ex_json_path) in enumerate(example_pairs, 1):
        parts.append(types.Part.from_text(text=EXAMPLE_SEPARATOR.format(n=i)))
        parts.append(load_image_part(ex_img))
        with open(ex_json_path) as f:
            expected = f.read()
        parts.append(types.Part.from_text(
            text=f"{EXAMPLE_OUTPUT_PREFIX}\n```json\n{expected}\n```"
        ))

    parts.append(types.Part.from_text(text=TARGET_SEPARATOR))
    parts.append(load_image_part(image_path))
    return parts


def build_cot(image_path: str) -> list[types.Part]:
    """Build parts for chain-of-thought prompting."""
    return [
        load_image_part(image_path),
        types.Part.from_text(text=COT_PROMPT),
    ]


def build_codegen(image_path: str) -> list[types.Part]:
    """Build parts for code-generation mode."""
    return [
        load_image_part(image_path),
        types.Part.from_text(text=CODE_GEN_PROMPT),
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert 2D engineering images to DXF using Gemini API"
    )
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument(
        "--examples",
        nargs="*",
        help="Example pairs as img_path:json_path (for multi-shot mode)",
    )
    parser.add_argument(
        "--mode",
        choices=["single", "multishot", "cot", "codegen"],
        default=None,
        help="Prompting mode (auto-detected if --examples is provided)",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.0-flash",
        help="Gemini model to use (default: gemini-2.0-flash)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output DXF path (default: output/<input_name>.dxf)",
    )
    args = parser.parse_args()

    # Resolve API key
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("❌ Set GEMINI_API_KEY environment variable first.")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    # Determine mode
    mode = args.mode
    if mode is None:
        mode = "multishot" if args.examples else "single"

    # Build prompt parts
    if mode == "multishot":
        if not args.examples:
            print("❌ --examples required for multishot mode. Format: img:json img:json")
            sys.exit(1)
        pairs = []
        for ex in args.examples:
            img, js = ex.split(":")
            pairs.append((img, js))
        parts = build_multishot(args.image, pairs)
    elif mode == "cot":
        parts = build_cot(args.image)
    elif mode == "codegen":
        parts = build_codegen(args.image)
    else:
        parts = build_single_shot(args.image)

    print(f"🔧 Mode: {mode} | Model: {args.model}")
    print(f"📷 Input: {args.image}")
    print(f"⏳ Sending to Gemini...")

    # Call the model
    response = client.models.generate_content(
        model=args.model,
        contents=[types.Content(parts=parts)],
    )

    response_text = response.text
    print(f"✅ Got response ({len(response_text)} chars)")

    # Determine output path
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    output_path = args.output or f"output/{base_name}.dxf"

    # Handle codegen mode differently
    if mode == "codegen":
        code = extract_python_from_response(response_text)
        code_path = f"output/{base_name}_codegen.py"
        os.makedirs("output", exist_ok=True)
        with open(code_path, "w") as f:
            f.write(code)
        print(f"  💾 Saved generated code → {code_path}")
        print(f"  Run it with: python {code_path}")
    else:
        # Parse JSON and generate DXF
        try:
            data = extract_json_from_response(response_text)
        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse JSON from response: {e}")
            # Save raw response for debugging
            raw_path = f"output/{base_name}_raw_response.txt"
            os.makedirs("output", exist_ok=True)
            with open(raw_path, "w") as f:
                f.write(response_text)
            print(f"  💾 Raw response saved → {raw_path}")
            sys.exit(1)

        # Save parsed JSON
        json_path = f"output/{base_name}_entities.json"
        os.makedirs("output", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  💾 Entities JSON → {json_path}")

        # Generate DXF
        json_to_dxf(data, output_path)

    # Log the experiment
    log_experiment(args, mode, response_text, output_path)
    print("✨ Done!")


def log_experiment(args, mode, response_text, output_path):
    """Append a row to the experiments log."""
    log_path = "output/experiments_log.md"
    os.makedirs("output", exist_ok=True)

    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("# Experiment Log\n\n")
            f.write("| # | Date | Model | Mode | Input | Output | Response Length | Notes |\n")
            f.write("|---|------|-------|------|-------|--------|----------------|-------|\n")

    # Count existing rows to get experiment number
    with open(log_path) as f:
        row_count = sum(1 for line in f if line.startswith("|") and not line.startswith("| #") and not line.startswith("|--"))

    with open(log_path, "a") as f:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        f.write(
            f"| {row_count + 1} | {now} | {args.model} | {mode} | "
            f"{os.path.basename(args.image)} | {os.path.basename(output_path)} | "
            f"{len(response_text)} | |\n"
        )


if __name__ == "__main__":
    main()
