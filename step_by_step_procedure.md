# Step-by-Step Procedure: Generating 2D Engineering DXF Files Using AI

> **Goal**: Use AI models (Gemini, GPT, Claude) via API to convert simple images/sketches into accurate 2D engineering drawings in DXF format, refined through multi-shot prompting with real drawing samples.

---

## Phase 1 — Environment Setup

### Step 1: Install Python Dependencies

```bash
pip install google-genai ezdxf Pillow matplotlib opencv-python
```

| Package | Purpose |
|---------|---------|
| `google-genai` | Gemini API client |
| `ezdxf` | Create & manipulate DXF files |
| `Pillow` | Image loading & preprocessing |
| `matplotlib` | Visualization of generated drawings |
| `opencv-python` | Image preprocessing (edge detection, cleanup) |

### Step 2: Get API Keys

| Model | Where to get the key |
|-------|----------------------|
| **Gemini** | [Google AI Studio](https://aistudio.google.com/apikey) |
| **GPT-4o** | [OpenAI Platform](https://platform.openai.com/api-keys) |
| **Claude** | [Anthropic Console](https://console.anthropic.com/) |

```bash
export GEMINI_API_KEY="your-gemini-key"
# optional for comparison:
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
```

### Step 3: Create Project Folder Structure

```
2d-engg-dxf-gen/
├── samples/          # Input images & reference drawing pairs
├── output/           # Generated DXF files
├── generate_dxf.py   # Main generation script
└── prompt_templates.py
```

---

## Phase 2 — Collect & Prepare Sample Data

### Step 4: Gather Real Engineering Drawings

Collect **image ↔ drawing pairs** — each pair should include:

1. **A photo/sketch** of the object (e.g., a hand-drawn floor plan, a photo of a mechanical part)
2. **The corresponding correct DXF/CAD drawing** (the ground truth)

> [!TIP]
> Start with simple shapes (rectangles, L-shapes, basic floor plans) before moving to complex assemblies.

**Where to find samples:**
- GrabCAD (grabcad.com) — free engineering drawings
- University CAD labs — existing student work
- Simple hand-drawn sketches — draw them yourself and create reference DXFs manually

### Step 5: Preprocess Input Images

Before sending to the AI, clean up images:

```python
import cv2

img = cv2.imread("samples/sketch.png", cv2.IMREAD_GRAYSCALE)
# Increase contrast
img = cv2.equalizeHist(img)
# Edge detection for cleaner lines
edges = cv2.Canny(img, 50, 150)
cv2.imwrite("samples/sketch_processed.png", edges)
```

---

## Phase 3 — Single-Shot Prompting (Baseline)

### Step 6: Send a Single Image to Gemini and Ask for DXF Coordinates

**Strategy**: Send one image, ask the model to extract geometric entities (lines, arcs, circles) with coordinates, then convert that to DXF using `ezdxf`.

```python
from google import genai
from google.genai import types
import json

client = genai.Client(api_key="YOUR_KEY")

prompt = """
You are a CAD engineer. Analyze this image of a 2D engineering drawing/sketch.

Extract ALL geometric entities with precise coordinates. Return a JSON object:
{
  "units": "mm",
  "entities": [
    {"type": "line", "start": [x1,y1], "end": [x2,y2]},
    {"type": "circle", "center": [cx,cy], "radius": r},
    {"type": "arc", "center": [cx,cy], "radius": r, "start_angle": a1, "end_angle": a2},
    {"type": "rectangle", "corner": [x,y], "width": w, "height": h},
    {"type": "dimension", "text": "value", "position": [x,y]}
  ]
}

Be precise. Use the image scale. Return ONLY valid JSON.
"""

with open("samples/sketch.png", "rb") as f:
    image_data = f.read()

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=[
        types.Content(parts=[
            types.Part.from_bytes(data=image_data, mime_type="image/png"),
            types.Part.from_text(text=prompt),
        ])
    ]
)

# Parse and convert to DXF (see generate_dxf.py)
```

### Step 7: Convert JSON Output to DXF

```python
import ezdxf
import json

def json_to_dxf(entities_json, output_path="output/drawing.dxf"):
    doc = ezdxf.new(dxfversion="R2010")
    msp = doc.modelspace()

    data = json.loads(entities_json)

    for entity in data["entities"]:
        if entity["type"] == "line":
            msp.add_line(entity["start"], entity["end"])
        elif entity["type"] == "circle":
            msp.add_circle(entity["center"], entity["radius"])
        elif entity["type"] == "arc":
            msp.add_arc(
                center=entity["center"],
                radius=entity["radius"],
                start_angle=entity["start_angle"],
                end_angle=entity["end_angle"]
            )
        elif entity["type"] == "rectangle":
            x, y = entity["corner"]
            w, h = entity["width"], entity["height"]
            points = [(x,y), (x+w,y), (x+w,y+h), (x,y+h), (x,y)]
            msp.add_lwpolyline(points)

    doc.saveas(output_path)
    print(f"Saved DXF to {output_path}")
```

---

## Phase 4 — Multi-Shot Prompting (Key Refinement)

### Step 8: Build Few-Shot Examples

The idea: **show the model example image→DXF pairs** so it learns the expected output format and accuracy level.

```python
def build_multishot_prompt(example_pairs, target_image_path):
    """
    example_pairs: list of dicts with keys:
        - "image_path": path to example image
        - "expected_json": the correct JSON output for that image
    """
    contents = []

    # System instruction
    system_text = """You are an expert CAD engineer specializing in converting 
    2D sketches/images into precise engineering drawings. 

    I will show you example image-to-drawing conversions first, 
    then ask you to convert a new image. Follow the exact same JSON format.
    """
    contents.append(types.Part.from_text(text=system_text))

    # Add each example pair
    for i, pair in enumerate(example_pairs):
        contents.append(types.Part.from_text(
            text=f"\n--- EXAMPLE {i+1} ---\nInput image:"
        ))
        with open(pair["image_path"], "rb") as f:
            contents.append(types.Part.from_bytes(
                data=f.read(), mime_type="image/png"
            ))
        contents.append(types.Part.from_text(
            text=f"Correct output:\n```json\n{pair['expected_json']}\n```"
        ))

    # Add the target image
    contents.append(types.Part.from_text(
        text="\n--- YOUR TURN ---\nConvert this image to the same JSON format:"
    ))
    with open(target_image_path, "rb") as f:
        contents.append(types.Part.from_bytes(
            data=f.read(), mime_type="image/png"
        ))

    return contents
```

### Step 9: Create Example Pairs

For each example pair, manually create the ground truth JSON:

```
samples/
├── example1_image.png          # Photo of a simple rectangle room
├── example1_expected.json      # Hand-crafted correct JSON
├── example2_image.png          # L-shaped floor plan
├── example2_expected.json
├── example3_image.png          # Mechanical part with circles
├── example3_expected.json
└── target_sketch.png           # The new image to convert
```

**Example `example1_expected.json`:**
```json
{
  "units": "mm",
  "entities": [
    {"type": "line", "start": [0, 0], "end": [5000, 0]},
    {"type": "line", "start": [5000, 0], "end": [5000, 3000]},
    {"type": "line", "start": [5000, 3000], "end": [0, 3000]},
    {"type": "line", "start": [0, 3000], "end": [0, 0]},
    {"type": "dimension", "text": "5000", "position": [2500, -200]},
    {"type": "dimension", "text": "3000", "position": [5200, 1500]}
  ]
}
```

### Step 10: Run with Multi-Shot Prompting

```python
example_pairs = [
    {
        "image_path": "samples/example1_image.png",
        "expected_json": open("samples/example1_expected.json").read()
    },
    {
        "image_path": "samples/example2_image.png",
        "expected_json": open("samples/example2_expected.json").read()
    }
]

contents = build_multishot_prompt(example_pairs, "samples/target_sketch.png")

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=[types.Content(parts=contents)]
)
```

---

## Phase 5 — Iterative Refinement

### Step 11: Compare Output Against Ground Truth

```python
def compare_drawings(generated_json, expected_json, tolerance=50):
    """Compare generated entities against expected, report accuracy."""
    gen = json.loads(generated_json)
    exp = json.loads(expected_json)

    matched = 0
    total = len(exp["entities"])

    for exp_entity in exp["entities"]:
        for gen_entity in gen["entities"]:
            if exp_entity["type"] == gen_entity["type"]:
                if entities_match(exp_entity, gen_entity, tolerance):
                    matched += 1
                    break

    accuracy = matched / total * 100
    print(f"Accuracy: {accuracy:.1f}% ({matched}/{total} entities matched)")
    return accuracy
```

### Step 12: Refine the Prompt Based on Errors

Common issues and fixes:

| Problem | Prompt Fix |
|---------|------------|
| Missing entities | Add: "Make sure to capture ALL lines, including short segments" |
| Wrong scale | Add: "The image is drawn on A4 paper. Use the dimension markings to calibrate coordinates" |
| Inaccurate coordinates | Add: "Use pixel positions relative to the image dimensions and scale proportionally" |
| Missing dimensions | Add: "Include ALL dimension annotations visible in the drawing" |
| Extra/phantom entities | Add: "Only include entities that are clearly visible. Do not hallucinate" |

### Step 13: Try Different Models and Compare

```python
# Compare across models
models_to_test = {
    "gemini": "gemini-2.0-flash",
    "gemini_pro": "gemini-2.5-pro-preview-03-25",
}

results = {}
for name, model in models_to_test.items():
    response = client.models.generate_content(
        model=model, contents=[types.Content(parts=contents)]
    )
    results[name] = response.text
    accuracy = compare_drawings(response.text, expected_json)
    print(f"{name}: {accuracy:.1f}% accuracy")
```

For OpenAI and Anthropic, use their respective Python SDKs with the same prompt structure.

---

## Phase 6 — Documentation & Logging

### Step 14: Document All Experiments

Maintain a log of every experiment run:

```markdown
| # | Date | Model | Prompt Version | Input Image | Accuracy | Notes |
|---|------|-------|----------------|-------------|----------|-------|
| 1 | 2026-03-23 | gemini-2.0-flash | v1 (single-shot) | rect_room.png | 60% | Missed dimensions |
| 2 | 2026-03-23 | gemini-2.0-flash | v2 (2-shot) | rect_room.png | 85% | Much better |
| 3 | 2026-03-24 | gemini-2.5-pro | v2 (2-shot) | l_shape.png | 78% | Struggled with arcs |
```

### Step 15: Save All Artifacts

For every run, save:
- The input image
- The prompt used (version-tracked)
- The raw model response
- The parsed JSON
- The generated DXF file
- The accuracy score

---

## Phase 7 — Advanced Techniques (Future Weeks)

### Step 16: Chain-of-Thought Prompting
Ask the model to **explain its reasoning** before outputting JSON:
> "First describe what you see in the image (shapes, dimensions, labels). Then extract the entities as JSON."

### Step 17: Two-Stage Pipeline
1. **Stage 1**: Image → structured description (text)
2. **Stage 2**: Structured description → DXF coordinates (JSON)

This reduces errors because each stage focuses on one task.

### Step 18: Use Vision + Code Generation
Instead of asking for JSON, ask the model to **generate Python code** that creates the DXF directly:
> "Write Python code using ezdxf to recreate this engineering drawing exactly."

### Step 19: Fine-tuning (Advanced)
If results plateau, consider fine-tuning a model on your image→JSON pairs using Google's tuning API.

---

## Summary Checklist

- [ ] Set up Python environment with all dependencies
- [ ] Get Gemini API key (and optionally OpenAI, Anthropic)
- [ ] Collect 3-5 image ↔ drawing pairs as examples
- [ ] Run single-shot baseline and record accuracy
- [ ] Build multi-shot prompt with example pairs
- [ ] Run multi-shot and compare improvement
- [ ] Iterate on prompt wording based on error patterns
- [ ] Test across multiple AI models
- [ ] Document all experiments in a log table
- [ ] Save all artifacts (images, prompts, responses, DXFs)
