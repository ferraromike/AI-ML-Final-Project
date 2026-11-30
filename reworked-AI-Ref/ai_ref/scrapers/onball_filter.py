"""Strict two-gate rulebook & NLP filter isolating TRUE ON-BALL fouls and 3-class labels."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ai_ref.constants import ID_TO_CLASS


@dataclass(frozen=True)
class OnBallClassification:
    """Result of evaluating whether an NBA officiating play is strictly an on-ball foul play."""

    is_onball: bool
    class_id: Optional[int]
    class_name: Optional[str]
    reason: str


_DECISION_ALIASES = {
    "CC": "CC",
    "CORRECT CALL": "CC",
    "INC": "INC",
    "INCORRECT NON-CALL": "INC",
    "INCORRECT NON CALL": "INC",
    "CNC": "CNC",
    "CORRECT NON-CALL": "CNC",
    "CORRECT NON CALL": "CNC",
    "IC": "IC",
    "INCORRECT CALL": "IC",
}

# Gate 1: Strict exclusion of ANY off-ball, screen, post-up, inbound, loose-ball, or rebound play
_OFFBALL_OR_LOOSE_EXCLUSION_PATTERNS = (
    re.compile(r"\bloose[\s\-]ball\b", re.I),
    re.compile(r"\baway[\s\-]from[\s\-](?:the[\s\-])?play\b|\baway\s+from\s+the\s+ball\b", re.I),
    re.compile(r"\boff[\s\-](?:the[\s\-])?ball\b|\bwithout\s+the\s+ball\b", re.I),
    re.compile(
        r"\b(?:illegal|moving|offensive)?\s*screen(?:er|ing)?\b|\bsets?\s+(?:a|the)\s+(?:screen|pick)\b|\bon\s+the\s+pick\b",
        re.I,
    ),
    re.compile(
        r"\bduring\s+the\s+rebound\b|\brebound(?:ing)?\b|\bbox(?:es|ed|ing)?\s+out\b|\bover[\s\-]the[\s\-]back\b",
        re.I,
    ),
    re.compile(
        r"\bprior\s+to\s+the\s+(?:inbound|pass|throw[\s\-]in)\b|\bon\s+the\s+inbound\b|\bentry\s+pass\b",
        re.I,
    ),
    re.compile(
        r"\bfreedom\s+of\s+movement\b|\bcutter\b|\bcutting\s+(?:to|across|through)\b|\bpost(?:ing)?[\s\-]up\b|\bpost\s+position\b|\bdenying\s+the\s+pass\b",
        re.I,
    ),
    re.compile(r"\btake\s+foul\b|\bintentional\s+foul\b|\bclear[\s\-]path\b", re.I),
    re.compile(r"\btechnical\s+foul\b(?!.*(?:shooting|personal|offensive)\s+foul)", re.I),
    re.compile(r"\bdefensive\s+three\s+seconds\b|\bdelay\s+of\s+game\b|\bjump\s+ball\b|\btie[\s\-]up\b", re.I),
)

# Gate 2: Positive on-ball action cues required for non-shooting personal/offensive fouls
_POSITIVE_ONBALL_ACTION_PATTERN = re.compile(
    r"\b(?:driv(?:e|es|ing|er)|dribbl(?:e|es|ing|er)|ball[\s\-]?handler|with\s+the\s+ball|has\s+the\s+ball|"
    r"possess(?:es|ing)\s+the\s+ball|on\s+the\s+ball|ball|shoot(?:s|er|ing)|shot|gather(?:s|ing)?|layup|dunk|"
    r"jumper|attempt|upward\s+shooting|follow[\s\-]through|release|reach(?:es|ing)?[\s\-]in|strip(?:s|ped|ping)?|"
    r"swipe(?:s|d)?|clean(?:ly)?\s+block|blocks?\s+the|charg(?:e|es|ing)|restricted\s+area|guarding\s+position|"
    r"driving\s+lane|path)\b",
    re.I,
)

_REPLAY_NON_FOUL_TRIGGER_PATTERNS = (
    re.compile(r"\bgoaltending\b|\bbasket\s+interference\b|trigger18_", re.I),
    re.compile(r"\bflagrant\b|\bclear[\s\-]path\b|trigger3_|trigger8_", re.I),
)

_OVERTURNED_NO_FOUL_PATTERNS = (
    re.compile(r"overturned\s+to\s+(?:a\s+)?no[\s\-]?(?:foul|call)\b", re.I),
    re.compile(r"\bno\s+foul\s+(?:occurred|was\s+committed|on\s+the\s+play)\b", re.I),
    re.compile(r"\b(?:ruled|determined)\s+(?:there\s+was\s+)?no\s+foul\b", re.I),
    re.compile(r"overturned\s+to\s+(?:an?\s+)?inadvertent\s+whistle\b", re.I),
    re.compile(
        r"overturned[^.]{0,80}\b(?:legal\s+guarding|incidental\s+contact|marginal\s+contact|clean\s+block|no\s+illegal\s+contact)\b",
        re.I,
    ),
    re.compile(r"\bfoul\b[^.]{0,60}\b(?:was\s+)?rescinded\b", re.I),
)

_OVERTURNED_TO_OFFENSIVE_PATTERNS = (
    re.compile(
        r"(?:overturned|changed|modified|reclassified)[^.]{0,90}\b(?:offensive\s+foul|player[\s\-]control\s+foul|charging\s+foul|charge)\b",
        re.I,
    ),
    re.compile(r"\bassessed\s+an\s+offensive\s+foul\b", re.I),
)

_OVERTURNED_TO_DEFENSIVE_PATTERNS = (
    re.compile(
        r"(?:overturned|changed|modified|reclassified)[^.]{0,90}\b(?:defensive|shooting|blocking|personal)\s+foul\b",
        re.I,
    ),
    re.compile(r"\bproximate\s+(?:defensive|shooting|personal)\s+foul\b", re.I),
)

_CALL_STANDS_PATTERNS = (
    re.compile(r"would\s*stand\b|\b(?:call|ruling)\s*(?:on\s*the\s*(?:floor|court)\s*)?stands\b", re.I),
    re.compile(r"\b(?:was|is)\s*(?:upheld|confirmed)\b", re.I),
    re.compile(r"\bchallenge\s*(?:was|is)\s*unsuccessful\b", re.I),
    re.compile(r"\bremains\s+a\s+(?:[\w\-]+\s+)?foul\b", re.I),
)

_OFFENSIVE_STANDS_CUES = re.compile(
    r"\boffensive\s+foul\b|\bcharging\s+foul\b|\bplayer[\s\-]control\s+foul\b|"
    r"\bestablished\s+a\s+legal\s+guarding\s+position\s+prior\s+to\b|"
    r"\boutside\s+the\s+restricted\s+area\s+and\s+in\s+a\s+legal\s+guarding\b|"
    r"\bextended\s+(?:his|the)\s+off[\s\-]arm\b|\bward(?:ed|s)?\s+off\b",
    re.I,
)


def _has_offball_exclusion(text: str) -> Optional[str]:
    for pat in _OFFBALL_OR_LOOSE_EXCLUSION_PATTERNS:
        m = pat.search(text)
        if m:
            return f"excluded_offball_or_loose:{m.group(0).lower()}"
    return None


def classify_l2m_onball_play(
    call_type: str,
    review_decision: str,
    comment: str = "",
) -> OnBallClassification:
    """
    Two-gate filter ensuring ONLY true on-ball fouls enter the L2M dataset:
      1. Rejects all non-fouls and any off-ball, screen, post-up, inbound, rebound, or loose-ball plays.
      2. Requires positive on-ball drive/dribble/shot/gather cues when comment text is present.
    """
    ct = (call_type or "").strip()
    ct_up = ct.upper()
    dec_raw = re.sub(r"\s+", " ", (review_decision or "").strip().upper())
    dec = _DECISION_ALIASES.get(dec_raw, dec_raw)
    comment_clean = (comment or "").strip()
    combined_text = f"{ct} {comment_clean}".strip()

    if "FOUL" not in ct_up:
        return OnBallClassification(False, None, None, "non_foul_call_type")

    if dec not in ("CC", "INC", "CNC", "IC"):
        return OnBallClassification(False, None, None, "unrecognized_l2m_decision")

    if any(tok in ct_up for tok in ("LOOSE", "AWAY FROM PLAY", "TECHNICAL", "DEFENSIVE 3", "INBOUND", "TAKE")):
        return OnBallClassification(False, None, None, f"excluded_l2m_category:{ct}")

    exclusion = _has_offball_exclusion(combined_text)
    if exclusion is not None:
        return OnBallClassification(False, None, None, exclusion)

    is_shooting = "SHOOTING" in ct_up
    is_offensive = ("OFFENSIVE" in ct_up) or ("CHARGE" in ct_up) or ("PLAYER CONTROL" in ct_up)
    is_personal = "PERSONAL" in ct_up

    if not (is_shooting or is_offensive or is_personal):
        return OnBallClassification(False, None, None, f"unsupported_foul_subtype:{ct}")

    # Non-shooting Personal and Offensive fouls MUST exhibit positive on-ball action cues in the L2M comment
    if not is_shooting and comment_clean:
        if not _POSITIVE_ONBALL_ACTION_PATTERN.search(comment_clean):
            return OnBallClassification(False, None, None, "rejected_lacks_onball_action_cue")

    # Also detect when L2M lists 'Foul: Personal' on an offensive ball-handler push-off/charge
    if is_personal and re.search(r"\boffensive\s+foul\b|\bcharges?\s+into\b|\bpushes\s+off\b", comment_clean, re.I):
        is_offensive = True

    if dec in ("CNC", "IC"):
        return OnBallClassification(True, 0, ID_TO_CLASS[0], f"l2m_{dec.lower()}_legal_onball_contact")

    if is_offensive:
        return OnBallClassification(True, 2, ID_TO_CLASS[2], f"l2m_{dec.lower()}_onball_offensive_foul")

    return OnBallClassification(True, 1, ID_TO_CLASS[1], f"l2m_{dec.lower()}_onball_defensive_foul")


def classify_replay_onball_play(
    title: str,
    trigger: str,
    ruling_text: str,
    mp4_url: str = "",
) -> OnBallClassification:
    """
    Filter an official NBA Replay Archive entry strictly to ON-BALL foul challenges
    and assign its 3-class ground-truth label (`0: no_foul`, `1: defensive_foul`, `2: offensive_foul`).
    """
    title_clean = (title or "").strip()
    trig_clean = (trigger or "").strip()
    ruling_clean = re.sub(r"\s+", " ", (ruling_text or "").strip())
    if not ruling_clean:
        return OnBallClassification(False, None, None, "missing_ruling_text")

    meta_blob = f"{title_clean} {trig_clean} {mp4_url}"
    full_blob = f"{title_clean} {ruling_clean}"

    for pat in _REPLAY_NON_FOUL_TRIGGER_PATTERNS:
        if pat.search(meta_blob) or pat.search(title_clean):
            return OnBallClassification(False, None, None, "non_foul_replay_trigger")

    exclusion = _has_offball_exclusion(full_blob)
    if exclusion is not None:
        return OnBallClassification(False, None, None, exclusion)

    is_oob_challenge = bool(
        re.search(r"\bout[\s\-]of[\s\-]bounds\b|\bchallenge\s+oob\b|trigger17_", meta_blob, re.I)
    )
    if is_oob_challenge:
        if any(p.search(ruling_clean) for p in _OVERTURNED_TO_OFFENSIVE_PATTERNS):
            return OnBallClassification(True, 2, ID_TO_CLASS[2], "replay_oob_proximate_offensive_foul")
        if any(p.search(ruling_clean) for p in _OVERTURNED_TO_DEFENSIVE_PATTERNS):
            return OnBallClassification(True, 1, ID_TO_CLASS[1], "replay_oob_proximate_defensive_foul")
        return OnBallClassification(False, None, None, "excluded_oob_possession_only")

    if not re.search(r"foul|trigger16_", f"{meta_blob} {ruling_clean}", re.I):
        return OnBallClassification(False, None, None, "not_a_foul_challenge")

    # 1. Overturned to Offensive Foul (Charge / Push-off / Player Control)
    if any(p.search(ruling_clean) for p in _OVERTURNED_TO_OFFENSIVE_PATTERNS):
        return OnBallClassification(True, 2, ID_TO_CLASS[2], "replay_overturned_to_offensive_foul")

    # 2. Overturned to Defensive Foul (Blocking / Shooting / Personal on ball-handler)
    if any(p.search(ruling_clean) for p in _OVERTURNED_TO_DEFENSIVE_PATTERNS):
        return OnBallClassification(True, 1, ID_TO_CLASS[1], "replay_overturned_to_defensive_foul")

    # 3. Overturned to No Foul (Legal Guarding / Marginal Contact / Clean Block)
    if any(p.search(ruling_clean) for p in _OVERTURNED_NO_FOUL_PATTERNS):
        return OnBallClassification(True, 0, ID_TO_CLASS[0], "replay_overturned_to_no_foul")

    if re.search(r"\boverturned\b|\brescinded\b", ruling_clean, re.I) and not re.search(
        r"overturned[^.]{0,65}\bfoul\s+on\b", ruling_clean, re.I
    ):
        return OnBallClassification(True, 0, ID_TO_CLASS[0], "replay_overturned_clean")

    # 4. Call on the floor STANDS / UPHELD
    if any(p.search(ruling_clean) for p in _CALL_STANDS_PATTERNS):
        if _OFFENSIVE_STANDS_CUES.search(ruling_clean):
            return OnBallClassification(True, 2, ID_TO_CLASS[2], "replay_offensive_foul_stands")
        return OnBallClassification(True, 1, ID_TO_CLASS[1], "replay_defensive_foul_stands")

    return OnBallClassification(False, None, None, "ambiguous_replay_ruling")
