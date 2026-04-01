# 2D Engineering Layout → DXF Generation using AI

Generate 2D engineering drawings (DXF files) from simple images/sketches using AI models (Gemini, GPT, Claude) via API with multi-shot prompting.

## Project Structure

```
2d-engg-dxf-gen/
├── README.md                     # This file
├── step_by_step_procedure.md     # Full procedure document
├── generate_dxf.py               # Main Python script (Gemini API)
├── prompt_templates.py           # Multi-shot prompt templates
├── requirements.txt              # Python dependencies
├── samples/                      # Place sample images & drawings here
│   └── .gitkeep
└── output/                       # Generated DXF files go here
    └── .gitkeep
```

## Quick Start

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key-here"
python generate_dxf.py --image samples/your_sketch.png
```
