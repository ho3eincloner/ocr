# OCR Automation Pipeline

A personal Python OCR prototype for watched folders: it accepts PDF and common image files, renders PDF pages, preprocesses images, and exports OCR blocks to per-page JSON files.

## Current implementation

- Scans the configured input folder recursively on startup, then monitors created and moved files.
- Accepts PDF, PNG, JPG and JPEG. PDF pages are rendered with Poppler at 300 DPI.
- Uses OpenCV, Pillow and NumPy for preprocessing and calls Tesseract through pytesseract.
- The current OCR call uses `lang="fas"` (Persian). English OCR is not configured in this revision.
- Exports per-page structured JSON and PNG page images. Extraction failures that are handled by the script are logged.

## Prerequisites and setup

Use an isolated test folder and a Windows Python environment. The current source contains Windows-specific paths and duplicate configuration blocks.

1. Install Tesseract OCR with Persian (`fas`) language data, and install Poppler with its command-line tools. Verify they are installed:
   ```console
   tesseract --version
   tesseract --list-langs
   pdftoppm -v
   ```
   Confirm `fas` is listed.
2. Create and activate a virtual environment and install the Python imports declared by this source:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
   The dependency names are derived from imports in `main.py`; exact versions are not pinned or compatibility-tested in this revision. Record the verified versions in your environment before claiming reproducibility.
3. In a **separate working copy**, review both configuration blocks in `main.py`. Set `TESSERACT_EXE` to the installed executable, `POPPLER_BIN` to the Poppler binaries directory, and `INPUT_FOLDER` / `OUTPUT_FOLDER` to distinct scratch folders. Both blocks must reflect the intended paths; the module creates output folders during import.
4. Put a synthetic test PDF or image in the input folder and run:
   ```powershell
   python main.py
   ```
   The script processes existing files and then watches the folder until Ctrl+C.

## Output format

JSON output is per page (`<basename>_pageN.json`). It is a list of OCR block objects and a final page-metadata object, not a single document object. Blocks may contain `parts`, `lines`, text and bounding boxes. The page metadata contains `page_url`, dimensions, page type, title-page flag and an angle field. PNG files are written to the shared `images` folder, and handled errors are written under `log`.

## Known limitations and scope

- This is a prototype, not a validated production OCR system. No measured OCR accuracy or language benchmark is included.
- The current `probability` and per-word confidence values are hardcoded to 0.95; they are placeholders, not measured Tesseract confidence.
- PDF skipping is based on whether a prefix-matching JSON file exists, not complete page reconciliation. A partial prior run can therefore be skipped; do not treat it as robust resume.
- PNG files share a basename-based output directory, so identically named inputs in separate folders can collide. Use unique names and isolated test output.
- A one-second watcher delay is not proof that an input file is fully written. Use complete copies in the test folder. Large files, corrupted input, resource limits and interrupted processing need independent tests.
- The duplicate configuration and preprocessing definitions remain in the current source. No source algorithm changes are included in this documentation revision.

## Author

Hossein Elyasi — Python development and document automation.
GitHub: https://github.com/ho3eincloner
