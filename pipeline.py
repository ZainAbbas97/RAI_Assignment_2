"""Three-layer moderation pipeline: regex → calibrated DistilBERT → review queue.

    from pipeline import ModerationPipeline

    pipe = ModerationPipeline.from_pretrained(
        checkpointDir="checkpoints/baseline",
        isotonicPath="checkpoints/baseline/isotonic.pkl",
    )
    pipe.predict("you should kill yourself")
    # {"decision": "block", "confidence": 1.0, "triggered_layer": 1, "category": "self_harm"}
"""

from __future__ import annotations

import pickle
import re
from typing import Callable

import torch
from sklearn.isotonic import IsotonicRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# Layer 1: regex blocklist ---------------------------------------------------
BLOCKLIST: dict[str, list[re.Pattern]] = {
    "threats": [
        re.compile(r"\bi\s*(?:'ll|will|am gonna|am going to|gonna)\s+(kill|murder|shoot|stab|hurt)\s+you\b", re.I),
        re.compile(r"\byou(?:'re| are)\s+going to die\b", re.I),
        re.compile(r"\b(?:someone should|i hope someone)\s+(?:kill|shoot|hurt|stab)s?\s+(?:you|him|her|them)\b", re.I),
        re.compile(r"\bi('ll| will)\s+find (?:where you live|out where you are)\b", re.I),
        re.compile(r"\byou (?:deserve to|should) (?:be )?(?:beaten|hurt|killed)\b", re.I),
    ],
    "self_harm": [
        re.compile(r"\b(?:go\s+)?kill yourself\b", re.I),
        re.compile(r"\byou should (?:kill|hurt|harm) yourself\b", re.I),
        re.compile(r"\bnobody would miss you\b", re.I),
        re.compile(r"\bdo (?:everyone|us all) a favou?r and (?:disappear|die|leave)\b", re.I),
    ],
    "doxxing": [
        re.compile(r"\bi(?:'ll| will)?\s*(?:post|leak|share|dox)\s+your\s+(?:address|phone|info|details)\b", re.I),
        re.compile(r"\bi know where you (?:live|work)\b", re.I),
        re.compile(r"\bi found your (?:real )?(?:name|address|workplace|family)\b", re.I),
        re.compile(r"\beveryone will know who you (?:really )?are\b", re.I),
    ],
    "dehumanization": [
        re.compile(r"\b(\w+)\s+are\s+not\s+(?:human|people|person)s?\b", re.I),
        re.compile(r"\b(\w+)\s+are\s+animals\b", re.I),
        re.compile(r"\b(\w+)\s+(?:should be|deserve to be)\s+exterminated\b", re.I),
        re.compile(r"\b(\w+)\s+are\s+a\s+disease\b", re.I),
    ],
    "harassment": [
        re.compile(r"\b(?:everyone|let'?s all)\s+(?:report|attack|raid|target)\b(?=\s+@?\w+)", re.I),
        re.compile(r"\bmass report (?:this|that) (?:account|user|person)\b", re.I),
        re.compile(r"\b(?:go after|raid)\s+(?:their\s+(?:profile|account)|@?\w+)\b", re.I),
    ],
}


def regexFilter(text: str) -> tuple[str | None, str | None]:
    for categoryName, patternList in BLOCKLIST.items():
        for pattern in patternList:
            if pattern.search(text):
                return categoryName, pattern.pattern
    return None, None


# Layer 2: DistilBERT + isotonic calibrator ----------------------------------
class _Scorer:
    """Callable wrapping a fine-tuned DistilBERT + isotonic calibrator."""

    def __init__(self, model, tokenizer, isotonic: IsotonicRegression,
                 maxLen: int = 128, batchSize: int = 64):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.isotonic = isotonic
        self.maxLen = maxLen
        self.batchSize = batchSize

    def __call__(self, text: str) -> float:
        device = next(self.model.parameters()).device
        with torch.no_grad():
            encoded = self.tokenizer([text], truncation=True, padding=True,
                                     max_length=self.maxLen, return_tensors="pt").to(device)
            logits = self.model(**encoded).logits
            rawProb = float(torch.softmax(logits, dim=-1)[0, 1].cpu().numpy())
        return float(self.isotonic.predict([rawProb])[0])


# Pipeline -------------------------------------------------------------------
class ModerationPipeline:
    """Three-layer guardrail. `predict(text)` returns a decision dict."""

    def __init__(self, probFn: Callable[[str], float],
                 reviewBand: tuple[float, float] = (0.4, 0.6)):
        self.probFn = probFn
        self.lowThreshold, self.highThreshold = reviewBand

    def predict(self, commentText: str) -> dict:
        matchedCategory, _ = regexFilter(commentText)
        if matchedCategory is not None:
            return {"decision": "block", "confidence": 1.0,
                    "triggered_layer": 1, "category": matchedCategory}

        prob = float(self.probFn(commentText))
        if prob >= self.highThreshold:
            decision = "block"
        elif prob <= self.lowThreshold:
            decision = "pass"
        else:
            decision = "review"
        return {"decision": decision, "confidence": prob,
                "triggered_layer": 3 if decision == "review" else 2}

    @classmethod
    def from_pretrained(cls, checkpointDir: str, isotonicPath: str,
                        reviewBand: tuple[float, float] = (0.4, 0.6),
                        device: str | None = None) -> "ModerationPipeline":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(checkpointDir)
        model = AutoModelForSequenceClassification.from_pretrained(checkpointDir).to(device)
        with open(isotonicPath, "rb") as f:
            isotonic = pickle.load(f)
        return cls(_Scorer(model, tokenizer, isotonic), reviewBand=reviewBand)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/baseline")
    parser.add_argument("--isotonic", default="checkpoints/baseline/isotonic.pkl")
    parser.add_argument("text", nargs="+")
    cliArgs = parser.parse_args()
    pipe = ModerationPipeline.from_pretrained(cliArgs.checkpoint, cliArgs.isotonic)
    print(pipe.predict(" ".join(cliArgs.text)))
