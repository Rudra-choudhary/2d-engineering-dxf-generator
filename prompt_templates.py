"""
Prompt templates for multi-shot prompting when generating DXF from images.
These templates are used by generate_dxf.py.
"""

# --- System Prompt ---
SYSTEM_PROMPT = """You are an expert CAD engineer who converts 2D images and sketches 
into precise engineering drawings. You analyze images to extract geometric entities 
(lines, circles, arcs, rectangles, polylines, dimensions) with accurate coordinates.

Rules:
1. Use millimeters as the default unit unless the image indicates otherwise.
2. Identify ALL visible geometric entities — do not skip small segments.
3. Use dimension annotations in the image to calibrate your coordinate system.
4. If no dimensions are visible, estimate proportions relative to the largest entity.
5. Return ONLY valid JSON — no commentary outside the JSON block.
6. Do NOT hallucinate entities that are not clearly visible in the image.
"""

# --- Output Format Specification ---
OUTPUT_FORMAT = """\
Return a JSON object in this exact format:
```json
{
  "units": "mm",
  "scale_reference": "description of how you determined the scale",
  "entities": [
    {"type": "line", "start": [x1, y1], "end": [x2, y2], "layer": "walls"},
    {"type": "circle", "center": [cx, cy], "radius": r, "layer": "features"},
    {"type": "arc", "center": [cx, cy], "radius": r, "start_angle": a1, "end_angle": a2, "layer": "features"},
    {"type": "rectangle", "corner": [x, y], "width": w, "height": h, "layer": "walls"},
    {"type": "polyline", "points": [[x1,y1], [x2,y2], ...], "closed": true, "layer": "outline"},
    {"type": "dimension", "text": "value", "start": [x1,y1], "end": [x2,y2], "layer": "dimensions"},
    {"type": "text", "content": "label", "position": [x, y], "height": 10, "layer": "annotations"}
  ]
}
```
"""

# --- Single-Shot Prompt ---
SINGLE_SHOT_PROMPT = f"""{SYSTEM_PROMPT}

Analyze the provided image of a 2D engineering drawing or sketch.
Extract ALL geometric entities with precise coordinates.

{OUTPUT_FORMAT}
"""

# --- Multi-Shot Wrapper ---
MULTISHOT_INTRO = f"""{SYSTEM_PROMPT}

I will show you example conversions of images to engineering drawing JSON. 
Study the examples carefully, then convert the final image in the same format.

{OUTPUT_FORMAT}
"""

EXAMPLE_SEPARATOR = "\n--- EXAMPLE {n} ---\nInput image:"
EXAMPLE_OUTPUT_PREFIX = "Correct output for the above image:"
TARGET_SEPARATOR = "\n--- YOUR TURN ---\nConvert this new image to the same JSON format. Be precise and complete:"

# --- Chain-of-Thought Prompt (Advanced) ---
COT_PROMPT = f"""{SYSTEM_PROMPT}

Analyze the provided image step by step:

1. **Describe** what you see: shapes, labels, dimensions, annotations.
2. **Identify** a coordinate origin (e.g., bottom-left corner of the drawing).
3. **List** each geometric entity with its type and approximate position.
4. **Assign precise coordinates** using any dimension labels as calibration.
5. **Output** the final JSON.

Show your reasoning for steps 1-4, then provide the JSON output.

{OUTPUT_FORMAT}
"""

# --- Code Generation Prompt (Alternative approach) ---
CODE_GEN_PROMPT = f"""{SYSTEM_PROMPT}

Instead of returning JSON, write a complete Python script using the `ezdxf` library 
that recreates this engineering drawing exactly.

The script should:
1. Create a new DXF document (R2010 version)
2. Set up appropriate layers (walls, dimensions, features, annotations)
3. Add all geometric entities visible in the image
4. Save to "output/generated_drawing.dxf"

Return ONLY the Python code, no other text.
"""

# --- Refinement Prompt (for iterating on a previous result) ---
REFINEMENT_PROMPT = """I previously sent you an image and you generated the following 
entities JSON, but it has some issues:

Previous output:
```json
{previous_output}
```

Issues found:
{issues}

Please fix these issues and return the corrected complete JSON. 
Do not omit any entities from the previous output that were correct.
"""
