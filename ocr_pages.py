#!/usr/bin/env python3
"""A document's pages as pictures: the only part of the OCR lane that opens what its clients send.

ocr-server.py runs it once a document, in a container of its own with no network, nothing to write to and no rights, that ends
with the document: what a file made to attack its reader could reach is that container. PDFs are opened by PDFium (Chrome's
library, through pypdfium2, a wheel pinned by its sha256), pictures by Pillow.

stdin: a line of JSON, then the file's bytes to the end:
  {"pages": [0, 2] or null, "dpi": 200, "side": 2880, "pixels": 8294400, "view": 1400}
stdout, for each page asked, in order: a line of JSON, then the bytes of two JPEGs, the one the model reads and the one people do:
  {"page": 0, "of": 12, "width": 1654, "height": 2339, "dpi": 200, "read": 812345, "view": 201234}
or {"page": 0, "of": 12, "error": "..."} with nothing after it; then {"end": true}. A file it cannot open: {"error": "..."}.
"""
import io
import json
import os
import signal
import sys

MAX_PAGES = 1000            # of one document
PAGE_S = 30                 # a page is given up after
MAX_IMAGE_PIXELS = 150_000_000      # of one picture as its file says it: an A3 sheet at 600 dpi is 70 million


class Unreadable(Exception):
    """A file this lane does not read, in words for its client."""


class Slow(Exception):
    """A page that takes too long."""


def kind(head):
    """What a file is by its first bytes, never by its name: "pdf", "png", "jpeg", "webp", "tiff", or None."""
    if b"%PDF-" in head[:1024]:         # PDF readers allow bytes before it
        return "pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "webp"
    if head[:4] in (b"II*\0", b"MM\0*"):
        return "tiff"
    return None


def scale(width, height, wanted, side, pixels):
    """`wanted`, or the largest scale under it that keeps the longest side and the area within bounds."""
    return min(wanted, side / max(width, height), (pixels / (width * height)) ** 0.5)


def wanted_pages(pages, count):
    """The pages to read, in the order asked, those the document has; all of them when none is named."""
    if count < 1:
        raise Unreadable("it has no page")
    if pages is None:
        if count > MAX_PAGES:
            raise Unreadable(f"it has {count} pages, over {MAX_PAGES}: ask for some of them (pages)")
        return list(range(count))
    out = [p for p in dict.fromkeys(pages) if 0 <= p < count]
    if not out:
        raise Unreadable(f"it has {count} page{'s' if count > 1 else ''}, and none of those asked")
    return out[:MAX_PAGES]


def jpeg(im, quality, **more):
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, **more)
    return out.getvalue()


def pictures(im, ask):
    """A page's two JPEGs: the one the model reads, as fine as it is, and a lighter one for the page that shows it."""
    from PIL import Image
    view = im
    if max(im.size) > ask["view"]:
        s = ask["view"] / max(im.size)
        view = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return jpeg(im, 95, subsampling=0), jpeg(view, 82)


def flat(im):
    """A picture upright, in RGB, on white where it is transparent."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I;16") or im.mode in ("I", "F"):      # a scanner's 16 bits: its range brought to 8
        low, high = im.getextrema()
        im = im.convert("F").point(lambda v: (v - low) * (255.0 / ((high - low) or 1))).convert("L")
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return im.convert("RGB")


class Pdf:
    def __init__(self, data):
        import pypdfium2
        try:
            self.pdf = pypdfium2.PdfDocument(data)
            self.count = len(self.pdf)
            self.pdf.init_forms()           # what a filled form's fields hold is drawn too
        except pypdfium2.PdfiumError as e:
            word = "password" in str(e).lower()
            raise Unreadable("it is locked by a password" if word else f"this PDF does not open ({str(e)[:120]})") from None

    def page(self, i, ask):
        """The page's picture and the dots per inch it was drawn at."""
        page = self.pdf[i]
        try:
            width, height = page.get_size()
            if width <= 0 or height <= 0:
                raise Unreadable("this page has no size")
            s = scale(width, height, ask["dpi"] / 72, ask["side"], ask["pixels"])
            return page.render(scale=s, may_draw_forms=True).to_pil().convert("RGB"), round(72 * s)
        finally:
            page.close()


class Picture:
    def __init__(self, data):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        import warnings
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            self.im = Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP", "TIFF"))
            # an animated picture is its first image; a TIFF's frames are a fax's or a scanner's pages
            self.count = getattr(self.im, "n_frames", 1) if self.im.format == "TIFF" else 1
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise Unreadable(f"it is over {MAX_IMAGE_PIXELS // 1_000_000} million pixels") from None
        except Exception as e:      # noqa: BLE001 (Pillow's plugins raise what they like on a broken file)
            raise Unreadable(f"this picture does not open ({type(e).__name__})") from None

    def page(self, i, ask):
        from PIL import Image
        try:
            self.im.seek(i)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise Unreadable(f"it is over {MAX_IMAGE_PIXELS // 1_000_000} million pixels") from None
        width, height = self.im.size          # each frame is checked as it is seeked, before it is decoded
        if width * height > MAX_IMAGE_PIXELS:
            raise Unreadable(f"it is over {MAX_IMAGE_PIXELS // 1_000_000} million pixels")
        if max(width, height) < 1:
            raise Unreadable("this picture has no size")
        s = scale(*self.im.size, 1.0, ask["side"], ask["pixels"])
        if self.im.format == "JPEG" and s < 1:      # decoded smaller, when it is far larger than what is read
            self.im.draft("RGB", (max(1, int(self.im.width * s)), max(1, int(self.im.height * s))))
        im = flat(self.im)
        s = scale(*im.size, 1.0, ask["side"], ask["pixels"])
        if s < 1:
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        # the file's own word, when it gives one a scanner would: a TIFF without one says 1, a camera's JPEG 72
        try:
            dpi = float((self.im.info.get("dpi") or (0, 0))[0])
        except (TypeError, ValueError, OverflowError, IndexError):
            dpi = 0.0
        return im, round(dpi * s) if 100 <= dpi <= 2400 else 0


def main():
    sys.path.insert(0, os.environ.get("OCR_PDF_DIR", "/pdf"))
    out = sys.stdout.buffer

    def say(obj, *blobs):
        out.write(json.dumps(obj).encode() + b"\n")
        for b in blobs:
            out.write(b)
        out.flush()

    def late(*_):
        raise Slow
    signal.signal(signal.SIGALRM, late)
    try:
        ask = json.loads(sys.stdin.buffer.readline(65536))
        data = sys.stdin.buffer.read()
        what = kind(data[:1024])
        if what is None:
            raise Unreadable("it is no PDF, PNG, JPEG, WebP or TIFF")
        signal.alarm(PAGE_S)
        doc = Pdf(data) if what == "pdf" else Picture(data)
        pages = wanted_pages(ask.get("pages"), doc.count)
        signal.alarm(0)
    except Unreadable as e:
        return say({"error": str(e)})
    except Slow:
        return say({"error": f"it did not open in {PAGE_S} s"})
    except Exception as e:      # noqa: BLE001 (said, never a trace)
        return say({"error": f"it does not open ({type(e).__name__})"})
    for i in pages:
        at = {"page": i, "of": doc.count}
        try:
            signal.alarm(PAGE_S)
            im, dpi = doc.page(i, ask)
            read, view = pictures(im, ask)
            signal.alarm(0)
        except Unreadable as e:
            say({**at, "error": str(e)})
        except Slow:
            say({**at, "error": f"this page did not draw in {PAGE_S} s"})
        except Exception as e:  # noqa: BLE001
            say({**at, "error": f"this page does not draw ({type(e).__name__})"})
        else:
            say({**at, "width": im.width, "height": im.height, "dpi": dpi, "read": len(read), "view": len(view)}, read, view)
        finally:
            signal.alarm(0)
    say({"end": True})


if __name__ == "__main__":
    main()
