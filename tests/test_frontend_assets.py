"""
The page's CSS and fonts are served from the repo (frontend/vendor/), not from a CDN, so the
interface keeps its layout without internet (a viva room or a library with weak Wi-Fi).

frontend/vendor/tailwind.css is built once with the Tailwind CLI (command in
frontend/tailwind.config.js). These tests catch a class name added to the page without
rebuilding that file, which would otherwise show up only as a broken layout.
"""

import re
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from tests.support import EnvTestCase

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
HTML = (FRONTEND / "index.html").read_text(encoding="utf-8")
CSS = (FRONTEND / "vendor" / "tailwind.css").read_text(encoding="utf-8")

# Tailwind utilities as this page writes them (optional variants, then a utility with a value),
# plus the bare utilities it uses. Words in Malay or English prose do not match.
VARIANTS = r"(?:(?:sm|md|lg|hover|focus|active|disabled):)*"
UTILITY = re.compile(
    rf"^{VARIANTS}-?(?:bg|text|border|rounded|p[xytrbl]?|m[xytrbl]?|w|h|min-w|max-w|min-h|max-h|gap|"
    r"space-[xy]|grid-cols|col-span|font|leading|tracking|shadow|opacity|ring|divide|inset|top|left|"
    r"right|bottom|z|cursor|select|overflow|overflow-[xy]|whitespace|break|object|items|justify|self|"
    r"transition|duration|ease|animate|outline|accent|decoration|flex)(?:-[a-z0-9./%\[\]#]+)+$"
    rf"|^{VARIANTS}(?:flex|grid|hidden|block|inline|inline-flex|inline-block|uppercase|normal-case|"
    r"italic|sr-only|truncate|underline|relative|absolute|fixed|sticky|shadow|rounded|border|transition)$"
)
# The page's own classes: styled in its <style> block or used only as JavaScript hooks.
OWN_CLASSES = {
    "jawi", "jawi-inline", "fade-in", "spin", "stage-line", "agent-row", "tech-only", "reader-only",
    "unknown-word", "no-print", "mode-tab", "upload-only", "review-btn", "upload-export",
}


def page_class_names(html: str) -> set[str]:
    """Class names in class="..." attributes and in the string literals of the page script."""
    names = set()
    for value in re.findall(r'class="([^"]*)"', html):
        names.update(value.split())
    script = html.split("<script>", 1)[1]
    for single, backtick, double in re.findall(r"'([^'\n]*)'|`([^`]*)`|\"([^\"\n]*)\"", script):
        literal = re.sub(r"\$\{[^}]*\}", " ", single or backtick or double)
        names.update(literal.split())
    return {name for name in names if UTILITY.match(name) and name not in OWN_CLASSES}


def in_css(name: str, css: str) -> bool:
    escaped = re.sub(r"([:/.\[\]%#])", r"\\\1", name)
    return re.search(r"\." + re.escape(escaped) + r"(?=[\s,:{>.)\\])", css) is not None


class VendoredAssetTests(EnvTestCase):
    def test_page_loads_no_cdn(self):
        for host in ("cdn.tailwindcss.com", "fonts.googleapis.com", "fonts.gstatic.com"):
            self.assertNotIn(host, HTML)
        self.assertIn('<link rel="stylesheet" href="/assets/vendor/tailwind.css" />', HTML)
        self.assertIn('<link rel="stylesheet" href="/assets/vendor/fonts.css" />', HTML)

    def test_every_tailwind_class_on_the_page_is_in_the_built_css(self):
        names = page_class_names(HTML)
        self.assertGreater(len(names), 150)  # the scan really finds the page's classes
        missing = sorted(name for name in names if not in_css(name, CSS))
        self.assertEqual(missing, [], "Rebuild frontend/vendor/tailwind.css (see frontend/tailwind.config.js)")

    def test_the_check_notices_a_class_that_was_not_built(self):
        self.assertIn("bg-pink-900", page_class_names(HTML + '<div class="bg-pink-900"></div>'))
        self.assertFalse(in_css("bg-pink-900", CSS))
        self.assertTrue(in_css("hover:bg-blue-50", CSS))
        self.assertTrue(in_css("sm:grid-cols-2", CSS))

    def test_fonts_are_served_with_their_licences(self):
        client = TestClient(app)
        fonts_css = client.get("/assets/vendor/fonts.css")
        self.assertEqual(fonts_css.status_code, 200)
        files = re.findall(r"url\((fonts/[^)]+)\)", fonts_css.text)
        self.assertTrue(any("inter" in name for name in files))
        self.assertTrue(any("scheherazade-new" in name and "arabic" in name for name in files))
        for name in set(files):
            response = client.get(f"/assets/vendor/{name}")
            self.assertEqual(response.status_code, 200, name)
            self.assertGreater(len(response.content), 1000, name)
        for licence in ("OFL-Inter.txt", "OFL-ScheherazadeNew.txt"):
            self.assertIn("SIL Open Font License", (FRONTEND / "vendor" / "fonts" / licence).read_text(encoding="utf-8"))
        self.assertEqual(client.get("/assets/vendor/tailwind.css").status_code, 200)


if __name__ == "__main__":
    unittest.main()
