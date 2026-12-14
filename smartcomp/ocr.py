"""Text recognition for screen regions.

Tesseract 5 is the engine this box can actually run today: its wheel-free binary
is installed and works offline in ~100 ms for a region. RapidOCR (the PP-OCR
ONNX pipeline the design document asks for) is used automatically when it is
importable -- it was blocked here by a 27 MB download that never finished, so the
tesseract path is what ships. Both return the same structure, so swapping the
engine later is a one-line change.
"""

from __future__ import annotations

import csv
import io
import os
import statistics
import subprocess
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from . import native as native_mod


@dataclass
class TextLine:
    x: int  # pixel coords inside the crop that was recognized
    y: int
    w: int
    h: int
    text: str
    conf: float  # 0-100


def _rapidocr():
    try:
        from rapidocr import RapidOCR  # type: ignore

        return RapidOCR(
            params={
                "Global.use_cls": False,  # upright UI text needs no angle model
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )
    except Exception:
        return None


class Ocr:
    """Engine selection: tesseract by default, RapidOCR when asked for.

    Both were measured on this box (see README): tesseract does a 700x300
    region of dense text in ~0.9 s, RapidOCR needs ~3.9 s for a 400x120 crop.
    The design document's 82 ms RapidOCR figure does not reproduce on this
    hardware, so the faster engine is the default and SMARTCOMP_OCR chooses.
    """

    def __init__(self, engine: str | None = None) -> None:
        chosen = (engine or os.environ.get("SMARTCOMP_OCR") or "tesseract").lower()
        self._rapid = None
        if chosen == "rapidocr":
            self._rapid = _rapidocr()
            chosen = "rapidocr" if self._rapid is not None else "tesseract"
        self.engine = chosen if chosen != "auto" else "tesseract"
        self.last_ms = 0.0

    def available(self) -> bool:
        return self.engine == "rapidocr" or _tesseract_ok()

    def read(self, crop_bgr: np.ndarray, deep: bool = False) -> list[TextLine]:
        t0 = time.perf_counter()
        if self.engine == "rapidocr":
            lines = self._read_rapid(crop_bgr)
        else:
            lines = self._read_tesseract(crop_bgr, deep=deep)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return lines

    def _read_rapid(self, crop_bgr: np.ndarray) -> list[TextLine]:
        result = self._rapid(crop_bgr)  # type: ignore[misc]
        out: list[TextLine] = []
        for box, text, conf in _rapid_items(result):
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append(
                TextLine(
                    x=int(min(xs)),
                    y=int(min(ys)),
                    w=int(max(xs) - min(xs)),
                    h=int(max(ys) - min(ys)),
                    text=str(text).strip(),
                    conf=float(conf) * 100.0,
                )
            )
        return [line for line in out if line.text and line.conf >= config.OCR_MIN_CONFIDENCE]

    def _read_tesseract(self, crop_bgr: np.ndarray, deep: bool = False) -> list[TextLine]:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if config.OCR_SCALE != 1.0:
            gray = cv2.resize(
                gray, None, fx=config.OCR_SCALE, fy=config.OCR_SCALE,
                interpolation=cv2.INTER_CUBIC,
            )
        lines = self._tesseract_words(gray, config.OCR_SCALE)
        gate = config.OCR_MIN_CONFIDENCE
        passed = [line for line in lines if line.conf >= gate]

        # Second opinion for readback-style crops. Tesseract's per-word
        # confidence on this box wobbles with the preprocessing path: the same
        # editor line scored mean 48.9 (dropped) in raw grey and 60-96 (kept)
        # after 2x + Otsu on the inverted image. A line that fails the gate in
        # one path but clears it in the other is real text; a row that fails
        # in both is the toolbar noise the gate exists for.
        #
        # The budget: a whole-image 2x rescue is only cheap on small crops.
        # Rescue when the main pass has failed lines, at any window size: a
        # failed line means the main pass read badly there, and reading it
        # differently is the whole point of the rescue. Small crops get the
        # whole-image 2x+Otsu alt pass; over-budget crops (maximized
        # Firefox pages) get the strip-based rescue, which costs a fraction
        # of a full 2x pass. Measured on synthetic dense text (8 px):
        # alt/strip rescue never changed CER vs the main pass (0.514) -- the
        # gain is for busy pages the main pass reads poorly, not for the
        # clean cases the plain pass already handles.
        failed = [line for line in lines if line.conf < gate]
        dark_empty = (not lines) and float(gray.mean()) < 115.0
        if failed or dark_empty:
            if gray.shape[0] * gray.shape[1] > config.OCR_ALT_PASS_MAX_PIXELS and failed:
                alt_ok = self._strip_rescue(gray, failed, gate)
            else:
                scale = 2.0 if gray.shape[0] * gray.shape[1] <= config.OCR_ALT_PASS_MAX_PIXELS else 1.0
                big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else gray
                _, bw = cv2.threshold(255 - big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                alt = self._tesseract_words(bw, scale)
                alt_ok = [a for a in alt if a.conf >= gate]
        else:
            alt_ok = []

        # Colored UI pills (Amazon orange #ff6200, LinkedIn blue #0a66c2, CTA greens)
        # collapse white-on-color text into faint gray under single-pass luma OCR;
        # extract bright text inside saturated pill regions into crisp black-on-white strips.
        if crop_bgr.ndim == 3 and crop_bgr.shape[2] >= 3:
            pill_lines = self._colored_pill_rescue(crop_bgr, gate, passed + alt_ok)
            if pill_lines:
                alt_ok.extend(pill_lines)
        if not alt_ok:
            return passed

        def overlaps(a: TextLine, b: TextLine) -> float:
            x1, y1 = max(a.x, b.x), max(a.y, b.y)
            x2 = min(a.x + a.w, b.x + b.w)
            y2 = min(a.y + a.h, b.y + b.h)
            if x2 <= x1 or y2 <= y1:
                return 0.0
            return ((x2 - x1) * (y2 - y1)) / float(max(1, a.w * a.h))

        for a in alt_ok:  # lines only the alternate path found
            if not any(overlaps(a, other) > 0.3 for other in lines):
                passed.append(a)
        for f in failed:
            alts = [a for a in alt_ok if overlaps(a, f) > 0.3]
            if alts:  # rescued by the alternate path
                passed.append(max(alts, key=lambda a: a.conf))
        return passed

    def _strip_rescue(self, gray: np.ndarray, failed: list[TextLine],
                      gate: float) -> list[TextLine]:
        """Re-OCR narrow strips around the failed rows at 2x on the inverted image.

        A maximized window is over the whole-image alt-pass budget, but the
        words that failed sit in a few rows. Cropping each failed row with a
        small pad and running the same 2x + Otsu path on that strip gives the
        identical rescue for a fraction of the cost of upscaling the entire
        window (a 1920x1039 readback re-OCRs a few 2000x40 strips, not a
        3840x2078 image). Lines come back in `gray`'s coordinate space.

        The strips are stacked into one tall image and recognized in a single
        tesseract process: a busy screen fails 20-25 rows, and one process per
        row is 22 process starts plus 22 model loads (measured 3.8 s for 22
        strips) for the handful of words the rescue actually recovers. One
        composite call does the same work in ~0.6 s. Batches are capped so a
        pathological screen cannot build a single enormous image.
        """
        scale = config.OCR_SCALE
        strips: list[tuple[int, int, np.ndarray]] = []
        for line in failed:
            pad_x, pad_y = 3 * max(line.h, 10), 2 * max(line.h, 10)
            x0 = max(0, int(line.x * scale) - pad_x)
            y0 = max(0, int(line.y * scale) - pad_y)
            x1 = min(gray.shape[1], int((line.x + line.w) * scale) + pad_x)
            y1 = min(gray.shape[0], int((line.y + line.h) * scale) + pad_y)
            strip = gray[y0:y1, x0:x1]
            if strip.size == 0:
                continue
            big = cv2.resize(strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            _, bw = cv2.threshold(255 - big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            strips.append((x0, y0, bw))

        seen: list[TextLine] = []
        for i in range(0, len(strips), config.OCR_STRIP_BATCH):
            for a in self._rescue_batch(strips[i : i + config.OCR_STRIP_BATCH], gate, scale):
                if any(a.text == s.text and abs(a.x - s.x) < 8 and abs(a.y - s.y) < 8
                       for s in seen):
                    continue  # two failed fragments can share one strip row
                seen.append(a)
        return seen

    def _colored_pill_rescue(self, crop_bgr: np.ndarray, gate: float,
                             existing: list[TextLine]) -> list[TextLine]:
        """Recover white/bright text inside saturated colored buttons (orange/blue/green pills)."""
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        sat_mask = ((hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 90)).astype(np.uint8) * 255
        if int(np.count_nonzero(sat_mask)) < 400:
            return []
        kernel = np.ones((3, 9), np.uint8)
        closed = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, kernel)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        H, W = crop_bgr.shape[:2]
        scale = config.OCR_SCALE
        strips: list[tuple[int, int, np.ndarray]] = []
        candidates: list[tuple[int, int, int, int, int]] = []
        for idx in range(1, n_labels):
            rx, ry, rw, rh, area = (int(stats[idx, i]) for i in range(5))
            if rw < 28 or rh < 14 or rw > int(W * 0.65) or rh > 130 or area < 400:
                continue
            # Skip pills already read cleanly by the main OCR pass.
            rx_s, ry_s = rx / scale if False else rx, ry
            already = any(
                e.x < rx + rw and e.x + e.w > rx and e.y < ry + rh and e.y + e.h > ry and e.conf >= 70.0
                for e in existing
            )
            if not already:
                candidates.append((area, rx, ry, rw, rh))
        candidates.sort(key=lambda t: t[0], reverse=True)
        for _, rx, ry, rw, rh in candidates[:12]:
            x0, y0 = max(0, rx + 2), max(0, ry + 2)
            x1, y1 = min(W, rx + rw - 2), min(H, ry + rh - 2)
            if x1 - x0 < 16 or y1 - y0 < 10:
                continue
            roi = crop_bgr[y0:y1, x0:x1]
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            hi = roi.max(axis=2)
            med_hi = float(np.median(hi))
            med_gray = float(np.median(roi_gray))
            if med_gray >= 200.0:
                continue
            fg = (hi >= max(170, int(med_hi) + 32)) | (roi_gray >= max(165, int(med_gray) + 30))
            if int(np.count_nonzero(fg)) < 12:
                continue
            mask = np.where(fg, np.uint8(0), np.uint8(255))
            big = cv2.resize(mask, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            _, bw = cv2.threshold(big, 128, 255, cv2.THRESH_BINARY)
            strips.append((int(x0 * scale), int(y0 * scale), bw))
        if not strips:
            return []
        seen: list[TextLine] = []
        for i in range(0, len(strips), config.OCR_STRIP_BATCH):
            for a in self._rescue_batch(strips[i : i + config.OCR_STRIP_BATCH], gate, scale):
                if any(a.text == s.text and abs(a.x - s.x) < 8 and abs(a.y - s.y) < 8 for s in seen):
                    continue
                seen.append(a)
        return seen

    def _rescue_batch(self, part: list[tuple[int, int, np.ndarray]], gate: float,
                      scale: float) -> list[TextLine]:
        """One tesseract pass over several strips stacked vertically.

        Strips are padded to a common width and separated by white bands, so
        words never touch across strips. Every recognized word is assigned to
        the strip whose band contains its centre, then mapped back into
        `gray`'s coordinate space (the same arithmetic the per-strip path did).
        """
        width = max(bw.shape[1] for _, _, bw in part)
        gap = config.OCR_STRIP_GAP
        tiles: list[np.ndarray] = []
        bands: list[tuple[float, float, int, int]] = []
        y = 0
        for x0, y0, bw in part:
            tile = cv2.copyMakeBorder(
                bw, gap, gap, 0, width - bw.shape[1], cv2.BORDER_CONSTANT, value=255
            )
            bands.append((y + gap, y + gap + bw.shape[0], x0, y0))
            tiles.append(tile)
            y += tile.shape[0]
        composite = np.vstack(tiles) if len(tiles) > 1 else tiles[0]
        # _cluster_lines divides by the strip's 2x scale, so a word's y here is
        # half of its composite pixel position; halve the bands to match.
        out: list[TextLine] = []
        for a in self._tesseract_words(composite, 2.0):
            if a.conf < gate:
                continue
            centre = a.y + a.h / 2.0
            for top, bottom, x0, y0 in bands:
                if top / 2.0 <= centre <= bottom / 2.0:
                    a.x = int((a.x + x0) / scale)
                    a.y = int((a.y - top / 2.0 + y0) / scale)
                    out.append(a)
                    break
        return out

    @staticmethod
    def _tesseract_words(gray: np.ndarray, scale: float) -> list[TextLine]:
        c_words = native_mod.ocr_words(gray, psm=11)
        if c_words is not None:
            return _cluster_lines(c_words, scale)
        ok, buf = cv2.imencode(".png", gray)
        if not ok:
            return []
        try:
            env = dict(os.environ, OMP_THREAD_LIMIT="1")
            proc = subprocess.run(
                ["tesseract", "-", "-", "--oem", "1", "--psm", "11", "--dpi", "96",
                 "-l", "eng", "tsv"],
                input=buf.tobytes(),
                capture_output=True,
                timeout=20,
                env=env,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        if proc.returncode != 0:
            return []
        return _parse_tsv(proc.stdout.decode("utf-8", "replace"), scale)


def _rapid_items(result):
    """Normalize RapidOCR 1.x/2.x tuples and 3.x output objects."""
    if result is None:
        return []
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if boxes is not None and txts is not None:
        return list(zip(boxes, txts, scores if scores is not None else [1.0] * len(txts)))
    if isinstance(result, tuple) and len(result) == 2:
        return result[0] or []
    return result or []


def _tesseract_ok() -> bool:
    from shutil import which

    return which("tesseract") is not None


def _parse_tsv(raw: str, scale: float) -> list[TextLine]:
    """Turn tesseract words into lines.

    psm 11 reports sparse text word by word and its own line numbers are
    unreliable on UI screens, so words are clustered geometrically: same row
    (60% vertical overlap) and no more than 1.5 glyph-heights apart. Without
    this the element list is a pile of 7px fragments the model cannot use.
    """
    rows = list(csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE))
    words = []
    for row in rows:
        if row.get("level") != "5":
            continue
        text = (row.get("text") or "").strip()
        if not text:
            continue
        try:
            left, top = int(row["left"]), int(row["top"])
            width, height = int(row["width"]), int(row["height"])
            conf = float(row["conf"])
        except (TypeError, ValueError):
            continue
        if conf < 0:
            continue
        words.append((left, top, width, height, conf, text))
    return _cluster_lines(words, scale)


def _cluster_lines(words, scale: float) -> list[TextLine]:
    """Group words into visual rows, then split each row at wide gaps.

    Row membership is decided by vertical position alone. The earlier version
    matched a word to the first line whose bbox it overlapped *and* was close
    to horizontally, so on a real window "test 42" was pulled onto the stray
    garbage row above it instead of the text row it belongs to, and the readback
    came back as fragments. Vertical grouping cannot make that mistake; wide
    horizontal gaps then keep separate columns (label / value, menu / status)
    from being glued into one line.
    """
    if not words:
        return []
    heights = sorted(w[3] for w in words if w[3] > 0)
    med_h = heights[len(heights) // 2] if heights else 10

    rows: list[list[tuple]] = []
    for word in sorted(words, key=lambda w: (w[1] + w[3] / 2.0, w[0])):
        centre = word[1] + word[3] / 2.0
        best, best_gap = None, None
        for row in rows:
            r_centre = (min(w[1] for w in row) + max(w[1] + w[3] for w in row)) / 2.0
            gap = abs(centre - r_centre)
            if gap <= 0.5 * max(med_h, word[3]) and (best_gap is None or gap < best_gap):
                best, best_gap = row, gap
        if best is None:
            rows.append([word])
        else:
            best.append(word)

    split_gap = max(3.0 * med_h, 30.0)
    lines: list[list[tuple]] = []
    for row in rows:
        row.sort(key=lambda w: w[0])
        current = [row[0]]
        for word in row[1:]:
            prev_right = max(w[0] + w[2] for w in current)
            if word[0] - prev_right > split_gap:
                lines.append(current)
                current = [word]
            else:
                current.append(word)
        lines.append(current)

    out: list[TextLine] = []
    for line in lines:
        line.sort(key=lambda w: w[0])
        left = min(w[0] for w in line)
        top = min(w[1] for w in line)
        right = max(w[0] + w[2] for w in line)
        bottom = max(w[1] + w[3] for w in line)
        confs = [w[4] for w in line]
        text = " ".join(w[5] for w in line)
        # One stray glyph is an icon, not a word; it pollutes the element list.
        if len(text) <= 1 and max(confs) < 80:
            continue
        out.append(
            TextLine(
                x=int(left / scale),
                y=int(top / scale),
                w=int((right - left) / scale),
                h=int((bottom - top) / scale),
                text=text,
                # Median, not mean: tesseract psm 11 sometimes scores the
                # first words of a perfectly readable row conf 0.0 (observed
                # on mousepad's dark theme: "1 replaced" 0.0, "by held
                # modifier" ~96.7). A mean let two broken words drop a real
                # line below the confidence gate; the median of the row's
                # word confidences is what a human would score it.
                conf=float(statistics.median(confs)),
            )
        )
    return out
