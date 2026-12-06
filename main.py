import os
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
import re

import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from pdf2image import convert_from_path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from PIL import Image

############################################
# CONFIG
############################################

TESSERACT_EXE = r"E:\New folder (4)\tesseract.exe"
POPPLER_BIN = r"E:\Release-24.08.0-0\poppler-24.08.0\Library\bin"

INPUT_FOLDER = r"E:\input"
OUTPUT_FOLDER = r"E:\output"
LOG_FOLDER = os.path.join(OUTPUT_FOLDER, "log")

############################################
# UTILS
############################################

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def log_error(input_path: str, exc: Exception):
    ensure_dir(LOG_FOLDER)
    base = os.path.splitext(os.path.basename(input_path))[0]
    log_path = os.path.join(LOG_FOLDER, f"{base}_error.log")

    with open(log_path, "a", encoding="utf-8") as f:
        f.write("==== ERROR ====\n")
        f.write(f"Time: {datetime.now().isoformat()}\n")
        f.write(f"File: {input_path}\n")
        f.write(f"Error: {repr(exc)}\n")
        f.write("Traceback:\n")
        f.write(traceback.format_exc())
        f.write("\n\n")


def get_output_dir(input_path: str) -> str:
    rel = os.path.relpath(os.path.dirname(input_path), INPUT_FOLDER)
    if rel in (".", ""):
        out_dir = OUTPUT_FOLDER
    else:
        out_dir = os.path.join(OUTPUT_FOLDER, rel)
    ensure_dir(out_dir)
    return out_dir


def source_signature(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def source_run_dir(path, signature):
    # The relative input directory and full filename (including extension)
    # identify a source; distinct input versions never share page files.
    return (Path(get_output_dir(path)) / ".ocr-results" / Path(path).name
            / f"{signature['size']}-{signature['mtime_ns']}")


def page_paths(run_dir, index):
    return run_dir / f"page{index}.json", run_dir / f"page{index}.png"


def atomic_write(path, write):
    temporary = None
    try:
        # Keep the temporary file on the same filesystem and close before
        # os.replace (on Windows an open file cannot be replaced).
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            write(handle)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda handle: handle.write(
        json.dumps(data, ensure_ascii=False, indent=4).encode("utf-8")
    ))


def already_processed(run_dir, signature):
    try:
        marker = json.loads((run_dir / "complete.json").read_text(encoding="utf-8"))
        count = marker["page_count"]
        if marker["source"] != signature or type(count) is not int or count < 1:
            return False
        return all(
            path.is_file() and path.stat().st_size > 0
            for index in range(1, count + 1)
            for path in page_paths(run_dir, index)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


############################################
# TEXT NORMALIZATION
############################################

_FA_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ئ": "ی",
    "ك": "ک",
    "ۀ": "ه", "ة": "ه",
    "ؤ": "و",
    "أ": "ا", "إ": "ا", "ٱ": "ا",
})

def normalize_fa(text: str) -> str:
    if not text:
        return ""
    text = text.translate(_FA_MAP)
    text = re.sub(r"[\u200c-\u200f\u202a-\u202e]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


############################################
# IMAGE PREPROCESS BASE
############################################

def hough_deskew(gray):
    try:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

        angle = 0
        if lines is not None:
            angles = []
            for rho, theta in lines[:, 0]:
                ang = (theta - np.pi / 2) * 180 / np.pi
                if -20 < ang < 20:
                    angles.append(ang)
            if angles:
                angle = float(np.median(angles))

        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
        return cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    except:
        return gray


def preprocess_base(pil_img):
    img = np.array(pil_img.convert("RGB"))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    kernel_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    gray = cv2.filter2D(gray, -1, kernel_sharp)

    gray = cv2.fastNlMeansDenoising(gray, h=13)

    gray = hough_deskew(gray)
    return gray


############################################
# PAGE TYPE DETECTION (book/admin/title)
############################################

def detect_page_type(gray):
    h, w = gray.shape
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - th

    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return "book"

    areas = [cv2.contourArea(c) for c in cnts]
    heights = [cv2.boundingRect(c)[3] for c in cnts]

    density = sum(areas) / (h * w)
    avg_h = np.mean(heights)
    num = len(cnts)

    if num < 250 and avg_h > 24 and density < 0.38:
        return "admin"

    if density > 0.45 and num > 320:
        return "book"

    return "book"


############################################
# TITLE PAGE + LOGO REMOVAL
############################################

def detect_title_page(gray):
    h, w = gray.shape
    white_ratio = np.sum(gray > 240) / (h * w)
    if white_ratio > 0.65:
        return True

    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(255 - thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cnts) < 25:
        return True

    return False


def remove_logo(gray):
    h, w = gray.shape
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = h * w
    mask = np.zeros_like(gray)

    for c in cnts:
        x, y, w0, h0 = cv2.boundingRect(c)
        area = w0 * h0
        cy = y + h0 / 2
        if 0.05 < area / img_area < 0.4 and (h * 0.2 < cy < h * 0.8):
            cv2.rectangle(mask, (x, y), (x + w0, y + h0), 255, -1)

    result = gray.copy()
    result[mask == 255] = 255
    return result


############################################
# *** STAMP ENGINE – Enhanced ***
############################################

def enhance_stamp(gray):
    """ تقویت مخصوص مهر، حتی با امضا و خط خوردگی """

    img = gray.copy()

    # 1. افزایش کنتراست محلی فقط ناحیه‌های مشکوک به مهر
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(16, 16))
    img = clahe.apply(img)

    # 2. تقویت لبه‌ها (برای دیده‌شدن نوشته داخل مهر)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.Laplacian(img, cv2.CV_8U)

    # 3. حذف خطوط امضا از روی مهر
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.erode(edges, np.ones((3, 3), np.uint8), iterations=1)
    img[mask > 0] = 255

    # 4. باینری‌سازی خیلی دقیق مخصوص مهر
    img = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        35, 7
    )
    return img


############################################
# OCR ENGINE
############################################

def threshold(gray):
    _, o = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    a = cv2.adaptiveThreshold(gray, 255,
                              cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY,
                              31, 11)
    return cv2.bitwise_or(o, a)


def ocr_blocks(img, page_type, is_title):
    config = "--oem 1 --psm 6 -c preserve_interword_spaces=1"

    if page_type == "book":
        config = "--oem 1 --psm 4 -c preserve_interword_spaces=1"

    if is_title:
        config = "--oem 1 --psm 6"

    data = pytesseract.image_to_data(
        img,
        output_type=Output.DICT,
        lang="fas",
        config=config
    )

    blocks = {}
    N = len(data["text"])

    for i in range(N):
        txt = normalize_fa(data["text"][i])
        if not txt:
            continue

        b = data["block_num"][i]
        p = data["par_num"][i]
        l = data["line_num"][i]

        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]

        key = (b, p)
        blocks.setdefault(key, [])
        blocks[key].append((l, txt, x, y, w, h))

    output = []

    for key, items in blocks.items():
        line_map = {}
        for (ln, txt, x, y, w, h) in items:
            line_map.setdefault(ln, [])
            line_map[ln].append((txt, x, y, w, h))

        lines = []
        for ln, words in sorted(line_map.items()):
            xs = [x for (_, x, _, _, _) in words]
            ys = [y for (_, _, y, _, _) in words]
            x2 = [x + w for (_, x, _, w, _) in words]
            y2 = [y + h for (_, _, y, _, h) in words]

            box = f"{min(xs)} {min(ys)} {max(x2)-min(xs)} {max(y2)-min(ys)}"

            line_text = " ".join(w[0] for w in words)
            line_text = normalize_fa(line_text)

            word_list = []
            for (txt, x, y, w, h) in words:
                word_list.append([txt, 0.95, f"{x} {y} {w} {h}"])

            lines.append({
                "box": box,
                "label": ln,
                "is_header": 0,
                "words": word_list,
                "probability": 0.95,
                "text": line_text
            })

        if not lines:
            continue

        xs = []
        ys = []
        xe = []
        ye = []

        for ln in lines:
            x, y, w, h = map(int, ln["box"].split())
            xs.append(x)
            ys.append(y)
            xe.append(x+w)
            ye.append(y+h)

        part = {
            "lines": lines,
            "box": f"{min(xs)} {min(ys)} {max(xe)-min(xs)} {max(ye)-min(ys)}",
            "text": "\n".join(l["text"] for l in lines),
            "direction": "rtl",
            "type": "text"
        }

        output.append({
            "parts": [part],
            "text": part["text"],
            "direction": "rtl",
            "type": "text"
        })

    return output


############################################
# PROCESS PDF
############################################

def write_page(pil, run_dir, index):
    json_path, png_path = page_paths(run_dir, index)
    base_gray = preprocess_base(pil)
    page_type = detect_page_type(base_gray)
    is_title = detect_title_page(base_gray)
    gray = remove_logo(base_gray) if is_title else base_gray
    final = threshold(enhance_stamp(gray) if page_type == "admin" else gray)
    h, w = final.shape
    blocks = ocr_blocks(final, page_type, is_title)
    blocks.append({
        "page_url": png_path.as_posix(),
        "width": w,
        "height": h,
        "angle": 0,
        "page_type": page_type,
        "is_title_page": int(is_title),
    })
    atomic_write(png_path, lambda handle: pil.save(handle, "PNG"))
    write_json(json_path, blocks)
    print("[OK] Saved:", json_path)


def process_document(path, render_pages):
    try:
        signature = source_signature(path)
        run_dir = source_run_dir(path, signature)
        if already_processed(run_dir, signature):
            print("[SKIP] Already processed:", path)
            return
        run_dir.mkdir(parents=True, exist_ok=True)
        marker = run_dir / "complete.json"
        marker.unlink(missing_ok=True)

        count = 0
        pages = render_pages(path)
        try:
            for count, page in enumerate(pages, start=1):
                write_page(page, run_dir, count)
        finally:
            pages.close()
        if not count:
            raise ValueError("No pages were rendered")
        if source_signature(path) != signature:
            raise OSError("Source changed during OCR; retry once copying finishes")

        write_json(marker, {"source": signature, "page_count": count})
    except Exception as exc:
        # Keep the watcher alive. With no marker, the next event or startup
        # scan retries every page of the failed source.
        log_error(path, exc)


def pdf_pages(path):
    for page in convert_from_path(path, dpi=300, poppler_path=POPPLER_BIN):
        try:
            yield page
        finally:
            page.close()


def image_pages(path):
    with Image.open(path) as page:
        yield page


def process_pdf(path):
    process_document(path, pdf_pages)


def process_image(path):
    process_document(path, image_pages)


############################################
# AUTO PROCESS
############################################

def process_existing():
    for root, _, files in os.walk(INPUT_FOLDER):
        for file in files:
            fp = os.path.join(root, file)
            if file.lower().endswith(".pdf"):
                process_pdf(fp)
            elif file.lower().endswith((".png", ".jpg", ".jpeg")):
                process_image(fp)


############################################
# WATCHDOG
############################################

class FileHandler(FileSystemEventHandler):
    def on_created(self, e):
        if e.is_directory:
            return
        time.sleep(1)
        path = e.src_path
        if path.lower().endswith(".pdf"):
            process_pdf(path)
        elif path.lower().endswith((".png", ".jpg", ".jpeg")):
            process_image(path)

    def on_moved(self, e):
        if e.is_directory:
            return
        time.sleep(1)
        path = e.dest_path
        if path.lower().endswith(".pdf"):
            process_pdf(path)
        elif path.lower().endswith((".png", ".jpg", ".jpeg")):
            process_image(path)


def start_watch():
    obs = Observer()
    handler = FileHandler()
    obs.schedule(handler, INPUT_FOLDER, recursive=True)
    obs.start()
    print("[WATCH] Folder:", INPUT_FOLDER)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()


############################################
# MAIN
############################################

if __name__ == "__main__":
    if os.path.isfile(TESSERACT_EXE):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
    else:
        print("[WARN] Configured Tesseract path not found; using PATH:", TESSERACT_EXE)
    print("[START] Smart OCR v4.0 (Enhanced + Stamp Engine)")
    process_existing()
    start_watch()

