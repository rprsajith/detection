"""
Lightweight trained model placeholder for Recipient Detection.
Uses simple weighted keyword features to score lines and produce
TO/FROM candidates with a logistic confidence.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, Optional, Tuple

WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), "model_weights.json")


class RecipientModel:
    def __init__(self, weights: Dict[str, float]):
        self.weights = weights or {}

    @staticmethod
    def load(path: Optional[str] = None) -> "RecipientModel":
        path = path or WEIGHTS_FILE
        try:
            with open(path, "r", encoding="utf-8") as f:
                weights = json.load(f)
        except Exception:
            weights = {}
        return RecipientModel(weights)

    def _score(self, text: str) -> float:
        """Base weighted keyword score with simple penalties for address-like lines."""
        t = text.upper()
        score = 0.0
        for feature, weight in self.weights.items():
            if feature.startswith("re:"):
                pattern = feature[3:]
                if re.search(pattern, t):
                    score += weight
            else:
                if feature in t:
                    score += weight

        # Penalties for address/noisy lines
        address_tokens = (
            " ST ", " STREET", " AVE", " AVENUE", " RD ", " ROAD", " LN ", " LANE",
            " DR ", " DRIVE", " BLVD", " BOULEVARD", " CT ", " COURT", " PL ", " PLACE",
            " WAY ", " CIR ", " CIRCLE", " SUITE", " APT ", " PO BOX"
        )
        if any(tok in f" {t} " for tok in address_tokens):
            score -= 1.0

        # Heavy digits likely tracking/zip lines
        digits = sum(ch.isdigit() for ch in t)
        if len(t) > 0 and digits / len(t) > 0.35:
            score -= 0.8

        # ZIP or tracking-like penalties
        if re.search(r"\b\d{5}(?:-\d{4})?\b", t):
            score -= 0.5
        if re.fullmatch(r"[A-Z0-9]{10,}", t):
            score -= 0.7
        return score

    def predict(self, ocr_text: str) -> Tuple[Optional[str], Optional[str], float]:
        if not ocr_text:
            return None, None, 0.0
        lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
        if not lines:
            return None, None, 0.0
        scored = [(ln, self._score(ln)) for ln in lines]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:4]

        to_cues = (" TO ", "SHIP TO", "DELIVER TO", "RECIPIENT")
        from_cues = (" FROM ", "SHIP FROM", "SENDER", "RETURN", "BILL SENDER")

        def has_any(t: str, cues):
            u = f" {t.upper()} "
            return any(cue in u for cue in cues)

        to_candidate = None
        from_candidate = None
        # First pass: respect explicit cues
        for ln, sc in top:
            if not to_candidate and has_any(ln, to_cues):
                to_candidate = ln
            if not from_candidate and has_any(ln, from_cues):
                from_candidate = ln

        # Second pass: choose best remaining candidates with additional heuristics
        def is_better_person(line: str) -> float:
            u = line.upper()
            penalty = 0.0
            if re.search(r"\b\d{2,}\b", u):
                penalty += 0.6
            if any(tok in f" {u} " for tok in ("TRACK", "TRK", "REF", "ID")):
                penalty += 0.5
            if re.search(r"\b(ST|AVE|RD|BLVD|CT|LN|DR|PL|WAY|CIR)\b", u):
                penalty += 0.6
            # reward likely person lines (two+ words, not all caps company words)
            words = [w for w in re.findall(r"[A-Z]+", u) if len(w) > 1]
            reward = 0.4 if len(words) >= 2 else 0.0
            return self._score(line) + reward - penalty

        def is_better_company(line: str) -> float:
            u = line.upper()
            bonus = 0.0
            if re.search(r"\b(UNIVERSITY|COLLEGE|INC|LLC|LTD|CORP|COMPANY|CO|GROUP|SERVICES|ENTERPRISES)\b", u):
                bonus += 1.0
            return self._score(line) + bonus

        if not to_candidate and top:
            to_candidate = max((ln for ln, _ in top), key=is_better_person)
        if not from_candidate and top:
            # Avoid picking identical line for both when possible
            choices = [ln for ln, _ in top if ln != to_candidate] or [ln for ln, _ in top]
            from_candidate = max(choices, key=is_better_company)

        max_score = top[0][1] if top else 0.0
        confidence = 1.0 / (1.0 + math.exp(-max_score))
        return to_candidate, from_candidate, float(confidence)


def load_default_model() -> RecipientModel:
    return RecipientModel.load()

