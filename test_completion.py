"""Entry-point regression tests using synthetic sources and mocked OCR/rendering."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def load_pipeline():
    stubs = {name: ModuleType(name) for name in (
        "cv2", "numpy", "pytesseract", "pdf2image", "watchdog",
        "watchdog.observers", "watchdog.events", "PIL",
    )}
    stubs["pytesseract"].Output = object()
    stubs["pdf2image"].convert_from_path = None
    stubs["watchdog.observers"].Observer = object()
    stubs["watchdog.events"].FileSystemEventHandler = object
    stubs["PIL"].Image = SimpleNamespace(open=None)
    spec = importlib.util.spec_from_file_location(
        "ocr_pipeline_for_tests", Path(__file__).with_name("main.py")
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", stubs):
        spec.loader.exec_module(module)
    return module


class FakePage:
    def __init__(self):
        self.closed = False

    def save(self, handle, fmt):
        assert fmt == "PNG"
        handle.write(b"synthetic-image")

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.ocr = load_pipeline()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "in"
        self.output = self.root / "out"
        self.source.mkdir()
        self.output.mkdir()
        self.ocr.INPUT_FOLDER = str(self.source)
        self.ocr.OUTPUT_FOLDER = str(self.output)
        self.ocr.LOG_FOLDER = str(self.output / "log")
        self.ocr.preprocess_base = lambda _: SimpleNamespace(shape=(100, 200))
        self.ocr.detect_page_type = lambda _: "book"
        self.ocr.detect_title_page = lambda _: False
        self.ocr.threshold = lambda page: page
        self.ocr.ocr_blocks = lambda *_: [{"text": "آزمایشی"}]

    def make_source(self, relative_path):
        path = self.source / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic-source")
        return path

    def run_dir(self, path):
        return self.ocr.source_run_dir(path, self.ocr.source_signature(path))

    def test_partial_legacy_json_and_similar_name_cannot_skip_pdf(self):
        source = self.make_source("book.pdf")
        (self.output / "booklet_page1.json").write_text("[]")
        (self.output / "book_page1.json").write_text("[]")
        pages = [FakePage(), FakePage()]
        with patch.object(self.ocr, "convert_from_path", return_value=pages) as render:
            self.ocr.process_pdf(source)
            self.ocr.process_pdf(source)
        render.assert_called_once()
        run = self.run_dir(source)
        self.assertEqual(json.loads((run / "complete.json").read_text())["page_count"], 2)
        self.assertTrue(all(page.closed for page in pages))
        self.assertEqual(json.loads((run / "page2.json").read_text())[-1]["page_url"],
                         (run / "page2.png").as_posix())

    def test_failure_after_first_page_leaves_no_marker_then_startup_retries(self):
        source = self.make_source("book.pdf")
        self.ocr.convert_from_path = lambda *_a, **_kw: [FakePage(), FakePage()]
        with patch.object(self.ocr, "ocr_blocks", side_effect=[[], RuntimeError("failed")]):
            self.ocr.process_existing()
        run = self.run_dir(source)
        self.assertTrue((run / "page1.json").exists())
        self.assertFalse((run / "complete.json").exists())
        self.ocr.process_existing()
        self.assertTrue((run / "complete.json").exists())
        self.assertTrue((run / "page2.json").exists())

    def test_missing_page_invalidates_marker_and_triggers_retry(self):
        source = self.make_source("book.pdf")
        self.ocr.convert_from_path = lambda *_a, **_kw: [FakePage(), FakePage()]
        self.ocr.process_pdf(source)
        run = self.run_dir(source)
        (run / "page2.png").unlink()
        self.ocr.process_pdf(source)
        self.assertTrue((run / "page2.png").exists())
        self.assertTrue((run / "complete.json").exists())

    def test_same_stem_images_and_pdf_as_well_as_nested_sources_are_isolated(self):
        paths = [self.make_source(name) for name in
                 ("book.pdf", "book.jpg", "book.png", "sub/book.pdf")]
        self.ocr.convert_from_path = lambda *_a, **_kw: [FakePage()]
        with patch.object(self.ocr.Image, "open", side_effect=lambda _: FakePage()):
            self.ocr.process_existing()
        directories = {self.run_dir(path) for path in paths}
        self.assertEqual(len(directories), len(paths))
        self.assertTrue(all((run / "complete.json").is_file() for run in directories))

    def test_empty_or_changed_pdf_cannot_be_marked_complete(self):
        source = self.make_source("book.pdf")
        run = self.run_dir(source)
        self.ocr.convert_from_path = lambda *_a, **_kw: []
        self.ocr.process_pdf(source)
        self.assertFalse((run / "complete.json").exists())

        def change_source(*_args, **_kwargs):
            source.write_bytes(b"new-synthetic-source")
            return [FakePage()]

        self.ocr.convert_from_path = change_source
        self.ocr.process_pdf(source)
        self.assertFalse((run / "complete.json").exists())
        self.assertFalse((self.run_dir(source) / "complete.json").exists())
        self.ocr.convert_from_path = lambda *_a, **_kw: [FakePage()]
        self.ocr.process_pdf(source)
        self.assertTrue((self.run_dir(source) / "complete.json").exists())


if __name__ == "__main__":
    unittest.main()
