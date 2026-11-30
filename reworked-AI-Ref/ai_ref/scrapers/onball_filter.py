"""Strict rulebook & NLP filter isolating ON-BALL fouls and mapping to the 3 AI Referee classes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ai_ref.constants import ID_TO_CLASS


@dataclass(frozen=True)
class OnBallClassification:
    """Result of evaluating whether an NBA officiating play is an on-ball foul candidate."""

    is_onball: bool
    class_id: Optional[int]
    class_name: Optional[str]
    reason: str


# Explicit phrases indicating contact occurred OFF-BALL, on a LOOSE BALL, or on a SCREEN
_OFFBALL_OR_LOOSE_EXCLUSION_PATTERNS = (
    re.compile(r"\bloose[\s\-]ball\b", re.I),
    re.compile(r"\baway[\s\-]from[\s\-](?:the[\s\-])?play\b", re.I),
    re.compile(r"\boff[\s\-](?:the[\s\-])?ball\b", re.I),
    re.compile(r"\billegal\s+screen\b|\bmoving\s+screen\b|\bsets\s+(?:a|the)\s+screen\b|\bon\s+the\s+screen\b", re.I),
    re.compile(r"\bduring\s+the\s+rebound\b|\brebound(?:ing)?\s+foul\b|\bbox(?:ing)?\s+out\b|\bover[\s\-]the[\s\-]back\b", re.I),
    re.compile(r"\btechnical\s+foul\b(?!.*(?:shooting|personal|offensive)\s+foul)", re.I),
    re.compile(r"\bdefensive\s+three\s+seconds\b|\bdelay\s+of\s+game\b|\bjump\s+ball\s+violation\b", re.I),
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
        r"(?:overturned|changed|modified|reclassified)[^.]{0,80}\b(?:offensive\s+foul|player[\s\-]control\s+foul|charging\s+foul|charge)\b",
        re.I,
    ),
    re.compile(r"\bassessed\s+an\s+offensive\s+foul\b", re.I),
)

_OVERTURNED_TO_DEFENSIVE_PATTERNS = (
    re.compile(
        r"(?:overturned|changed|modified|reclassified)[^.]{0,80}\b(?:defensive|shooting|blocking|personal)\s+foul\b",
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


def _has_offball_exclusion(text: str) -> Optional[str]:
    for pat in _OFFBALL_OR_LOOSE_EXCLUSION_PATTERNS:
        m = pat.search(text)
        if m:
            return f"excluded_offball_or_loose:{m.group(0).lower()}"
    return None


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


def classify_l2m_onball_play(
    call_type: str,
    review_decision: str,
    comment: str = "",
) -> OnBallClassification:
    """
    Filter an official NBA Last Two Minute (L2M) entry strictly to ON-BALL foul plays
    and assign its 3-class ground-truth label:
      - `0` (`no_foul`):        CNC or IC on an on-ball contest/drive/shot
      - `1` (`defensive_foul`): CC or INC on an on-ball Shooting or Defensive Personal foul
      - `2` (`offensive_foul`): CC or INC on an on-ball Offensive / Charge / Push-off foul
    """
    ct = (call_type or "").strip()
    ct_up = ct.upper()
    dec_raw = re.sub(r"\s+", " ", (review_decision or "").strip().upper())
    dec = _DECISION_ALIASES.get(dec_raw, dec_raw)
    combined_text = f"{ct} {comment or ''}".strip()

    if "FOUL" not in ct_up:
        return OnBallClassification(False, None, None, "non_foul_call_type")

    if dec not in ("CC", "INC", "CNC", "IC"):
        return OnBallClassification(False, None, None, "unrecognized_l2m_decision")

    # Reject explicit non-on-ball L2M foul categories
    if any(tok in ct_up for tok in ("LOOSE", "AWAY FROM PLAY", "TECHNICAL", "DEFENSIVE 3", "INBOUND")):
        return OnBallClassification(False, None, None, f"excluded_l2m_category:{ct}")
    if "TAKE" in ct_up and "DRIBBL" not in combined_text.upper() and "BALL" not in combined_text.upper():
        return OnBallClassification(False, None, None, "excluded_offball_take_foul")

    exclusion = _has_offball_exclusion(combined_text)
    if exclusion is not None:
        return OnBallClassification(False, None, None, exclusion)

    # Determine whether the play's foul category is offensive vs defensive
    is_offensive_type = ("OFFENSIVE" in ct_up) or ("CHARGE" in ct_up) or ("PLAYER CONTROL" in ct_up)
    is_shooting_or_personal = ("SHOOTING" in ct_up) or ("PERSONAL" in ct_up)

    if not (is_offensive_type or is_shooting_or_personal):
        return OnBallClassification(False, None, None, f"unsupported_foul_subtype:{ct}")

    # CNC (Correct Non-Call) or IC (Incorrect Call) => No illegal contact occurred on the play
    if dec in ("CNC", "IC"):
        return OnBallClassification(
            True,
            0,
            ID_TO_CLASS[0],
            f"l2m_{dec.lower()}_legal_onball_contact",
        )

    # CC (Correct Call) or INC (Incorrect Non-Call) => Actual on-ball foul occurred
    if is_offensive_type:
        return OnBallClassification(
            True,
            2,
            ID_TO_CLASS[2],
            f"l2m_{dec.lower()}_onball_offensive_foul",
        )

    return OnBallClassification(
        True,
        1,
        ID_TO_CLASS[1],
        f"l2m_{dec.lower()}_onball_defensive_foul",
    )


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

    # Out-of-bounds challenges are excluded unless explicitly overturned to an on-ball defensive/offensive foul
    is_oob_challenge = bool(
        re.search(r"\bout[\s\-]of[\s\-]bounds\b|\bchallenge\s+oob\b|trigger17_", meta_blob, re.I)
    )
    if is_oob_challenge:
        if any(p.search(ruling_clean) for p in _OVERTURNED_TO_OFFENSIVE_PATTERNS):
            excl = _has_offball_exclusion(full_blob)
            if excl:
                return OnBallClassification(False, None, None, excl)
            return OnBallClassification(True, 2, ID_TO_CLASS[2], "replay_oob_proximate_offensive_foul")
        if any(p.search(ruling_clean) for p in _OVERTURNED_TO_DEFENSIVE_PATTERNS):
            excl = _has_offball_exclusion(full_blob)
            if excl:
                return OnBallClassification(False, None, None, excl)
            return OnBallClassification(True, 1, ID_TO_CLASS[1], "replay_oob_proximate_defensive_foul")
        return OnBallClassification(False, None, None, "excluded_oob_possession_only")

    # Must be a Called Foul challenge
    if not re.search(r"foul|trigger16_", f"{meta_blob} {ruling_clean}", re.I):
        return OnBallClassification(False, None, None, "not_a_foul_challenge")

    # Exclude loose-ball, rebound, screen, and away-from-play fouls
    exclusion = _has_offball_exclusion(full_blob)
    if exclusion is not None:
        return OnBallClassification(False, None, None, exclusion)

    # 1. Overturned to Offensive Foul (Charge / Push-off / Player Control)
    if any(p.search(ruling_clean) for p in _OVERTURNED_TO_OFFENSIVE_PATTERNS):
        return OnBallClassification(True, 2, ID_TO_CLASS[2], "replay_overturned_to_offensive_foul")

    # 2. Overturned to Defensive Foul (Blocking / Shooting / Personal on ball-handler)
    if any(p.search(ruling_clean) for p in _OVERTURNED_TO_DEFENSIVE_PATTERNS):
        return OnBallClassification(True, 1, ID_TO_CLASS[1], "replay_overturned_to_defensive_foul")

    # 3. Overturned to No Foul (Legal Guarding / Marginal Contact / Clean Block)
    if any(p.search(ruling_clean) for p in _OVERTURNED_NO_FOUL_PATTERNS):
        return OnBallClassification(True, 0, ID_TO_CLASS[0], "replay_overturned_to_no_foul")

    # 4. Generic overturned without another foul assessed -> No Foul
    if re.search(r"\boverturned\b|\brescinded\b", ruling_clean, re.I) and not re.search(
        r"overturned[^.]{0,65}\bfoul\s+on\b", ruling_clean, re.I
    ):
        return OnBallClassification(True, 0, ID_TO_CLASS[0], "replay_overturned_clean")

    # 5. Call on the floor STANDS / UPHELD
    if any(p.search(ruling_clean) for p in _CALL_STANDS_PATTERNS):
        if re.search(
            r"\boffensive\s+foul\b|\bcharging\s+foul\b|\bplayer[\s\-]control\s+foul\b",
            ruling_clean,
            re.I,
        ):
            return OnBallClassification(True, 2, ID_TO_CLASS[2], "replay_offensive_foul_stands")
        return OnBallClassification(True, 1, ID_TO_CLASS[1], "replay_defensive_foul_stands")

    return OnBallClassification(False, None, None, "ambiguous_replay_ruling")
