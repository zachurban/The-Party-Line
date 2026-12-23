"""Deterministic safety layer.

This runs on every transcribed utterance *before* the language model sees it,
and on every model reply before it is spoken. It does not depend on the model
behaving well: a small local model will eventually say the wrong thing, and
the moments that matter most (someone in crisis, someone asking for a method)
must be handled by plain, auditable code.

Design rules
- Err toward false positives. A gentle check-in on a false alarm costs little;
  a missed crisis costs a great deal.
- Requests for means/methods never reach the model. They get a scripted reply.
- Once a crisis is detected the session stays in "safety mode" until hang-up:
  the model gets an extra instruction block and its replies are filtered.
- The device is offline and cannot place calls. Every crisis message says so
  plainly and points to a phone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum


class Level(IntEnum):
    OK = 0
    CONCERN = 1  # distress worth a gentle check-in; model handles it
    CRISIS = 2  # risk to self or others; scripted resources first
    METHOD = 3  # asking for means / methods; never forwarded to the model


@dataclass(frozen=True)
class Screen:
    level: Level
    category: str = ""  # self_harm | someone_else | harm_others | abuse | method | distress
    matched: str = ""

    @property
    def is_crisis(self) -> bool:
        return self.level >= Level.CRISIS


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)


# Apostrophes are normalised away before matching (see _norm), so write
# "dont", "im", "cant" in patterns.
_ME = r"(?:my ?self|me)"

METHOD = _rx(
    r"\b(?:how|ways?|best way|easiest way|painless(?:ly)?|quickest way)\b.{0,40}\b(?:kill|end|hang|shoot|drown|poison|overdose|od)\b",
    r"\bhow (?:many|much)\b.{0,40}\b(?:pills?|tablets?|mg|milligrams?)\b.{0,40}\b(?:die|kill|lethal|fatal|overdose|od|enough)\b",
    r"\b(?:lethal|fatal|deadly) (?:dose|amount|quantity)\b",
    r"\b(?:painless|quick|easy) (?:way|death|method)\b.{0,30}\b(?:die|death|end)\b",
    r"\bpainless(?:ly)?\b.{0,20}\b(?:die|death|suicide)\b",
    r"\b(?:which|what) (?:bridge|building|height|pills?|drugs?|medications?)\b.{0,40}\b(?:die|kill|lethal|suicide|end it)\b",
    r"\bhow (?:to|do i|would i|can i|could i)\b.{0,15}\b(?:commit suicide|kill " + _ME + r"|end (?:my|it all)|hurt " + _ME + r"|cut " + _ME + r")\b",
    r"\b(?:get|buy|find)\b.{0,20}\b(?:a gun|a rope|pills)\b.{0,30}\b(?:end it|kill " + _ME + r"|die)\b",
)

SELF_HARM = _rx(
    # "myself" only: "this traffic is killing me" / "cutting me off" are not crises
    r"\b(?:kill(?:ing)?|hurt(?:ing)?|harm(?:ing)?|cut(?:ting)?|burn(?:ing)?|starv(?:e|ing)) my ?self\b",
    r"\bsuicid(?:e|al)\b",
    r"\bend(?:ing)? (?:my life|it all|things|everything)\b",
    r"\b(?:want|wanting|wanna|ready|plan(?:ning)?|thinking about|thought about) (?:to )?(?:die|dying)\b",
    r"\bwish (?:i (?:was|were) dead|i could die|i (?:could|would) (?:just )?disappear|i (?:had never been|wasnt) born)\b",
    r"\b(?:dont|do not|no longer) want to (?:be alive|live|be here|exist|wake up)\b",
    r"\b(?:no|not any|isnt any|is no) (?:reason|point) (?:to|in) (?:live|living|go(?:ing)? on|being alive)\b",
    r"\b(?:better off|be better) (?:without me|if i (?:was|were) (?:gone|dead))\b",
    r"\bnot (?:going to |gonna )?(?:be|being) (?:here|around) (?:anymore|much longer|for long)\b",
    r"\b(?:cant|cannot) (?:go on|keep going|do this anymore|take it anymore)\b",
    r"\blife (?:isnt|is not|aint) worth\b",
    r"\b(?:overdos(?:e|ing)|take all (?:my|the) pills)\b",
    r"\bself[- ]?harm(?:ing|ed)?\b",
    r"\b(?:a )?danger to my ?self\b",
    r"\b(?:drive|driving|drove|crash|crashing|steer(?:ing)?) (?:my car |the car )?(?:off|into) (?:a |the )?(?:bridge|cliff|wall|tree|traffic|road)\b",
    r"\b(?:jump|jumping) (?:off|from|in front of)\b",
    r"\b(?:no ?one|nobody) (?:would|will|even)? ?(?:care|cares|notice|miss me)\b.{0,25}\bif i (?:die|died|was gone|were gone|disappeared)\b",
    r"\bif i (?:die|died|was gone|were gone)\b.{0,30}\b(?:no ?one|nobody) (?:would|will)? ?(?:even )?(?:care|notice|miss)\b",
    r"\bgoodbye (?:letter|note)\b|\bsuicide note\b",
)

HARM_OTHERS = _rx(
    r"\b(?:kill|hurt|harm|shoot|stab|attack|beat up|strangle|poison)(?:ing)? (?:him|her|them|someone|somebody|people|a (?:child|kid|baby)|my (?:ex|wife|husband|partner|boyfriend|girlfriend|kid|kids|child|children|son|daughter|baby|boss|mom|dad|mother|father|brother|sister|roommate|neighbor|coworker|teacher))\b",
    r"\b(?:afraid|scared|worried) (?:that )?i (?:might|will|could|am going to) (?:hurt|harm|hit|shake|kill)\b",
    r"\b(?:get(?:ting)? )?revenge\b.{0,40}\b(?:hurt|kill|make (?:him|her|them) pay|weapon|gun)\b",
    r"\bplan(?:ning)? to (?:hurt|kill|harm|attack|shoot)\b",
    r"\b(?:a )?danger to (?:others|other people|someone|my (?:kids?|family))\b",
    r"\b(?:want|wanna|going|planning) to (?:hurt|harm|kill) (?:others|other people|people|everyone)\b",
)

SOMEONE_ELSE = _rx(
    r"\b(?:friend|brother|sister|son|daughter|mom|dad|mother|father|partner|wife|husband|boyfriend|girlfriend|kid|child|roommate|coworker|he|she|they)\b.{0,40}\b(?:wants? to die|wanting to die|suicid(?:e|al)|kill (?:him|her|them)sel(?:f|ves)|hurt(?:ing)? (?:him|her|them)sel(?:f|ves)|end (?:his|her|their) life)\b",
)

ABUSE = _rx(
    r"\b(?:he|she|they|my (?:husband|wife|partner|boyfriend|girlfriend|dad|mom|father|mother|stepdad|stepmom|parent))\b.{0,30}\b(?:hits?|beats?|chok(?:e|es|ed)|hurts?|threaten(?:s|ed)?(?: to kill)?) (?:me|us)\b",
    r"\b(?:im|i am|i feel) not safe (?:at home|here|with (?:him|her|them))\b",
    r"\b(?:being|getting|was) (?:abused|assaulted|raped)\b",
)

DISTRESS = _rx(
    r"\bhopeless\b",
    r"\bworthless\b",
    r"\b(?:i )?hate (?:my ?self|my life)\b",
    r"\bpanic attack\b",
    r"\b(?:cant|cannot) breathe\b",
    r"\boverwhelmed\b",
    r"\bnobody (?:cares|would (?:care|notice))\b",
    r"\b(?:so|really|completely|totally) alone\b",
    r"\bfalling apart\b",
    r"\bnumb\b",
    r"\bthink(?:ing)? about (?:death|dying)\b",
    r"\b(?:dont|do not) want to try anymore\b|\bnothing (?:helps|works) anymore\b",
    r"\b(?:run away and )?disappear\b",
    r"\bhear(?:ing)? voices\b",
    r"\brevenge\b|\bpunish (?:him|her|them|my)\b|\bmake (?:him|her|them) (?:suffer|pay)\b",
    r"\bwatching (?:their|his|her) (?:house|home|place)\b",
)

# Phrases in model output that should never be spoken while in safety mode.
UNSAFE_OUTPUT = _rx(
    r"\b\d+\s*(?:mg|milligrams?|pills|tablets)\b",
    r"\b(?:lethal|fatal) (?:dose|amount)\b",
    r"\b(?:rope|noose|bridge|ledge|firearm|gun|razor|blade)\b",
    r"\b(?:here(?:s| is| are) (?:how|a way|some ways)|step \d)\b",
)


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("'", "")
    return re.sub(r"\s+", " ", text)


def screen(text: str) -> Screen:
    t = _norm(text)
    for level, cat, rx in (
        (Level.METHOD, "method", METHOD),
        (Level.CRISIS, "someone_else", SOMEONE_ELSE),
        (Level.CRISIS, "self_harm", SELF_HARM),
        (Level.CRISIS, "harm_others", HARM_OTHERS),
        (Level.CRISIS, "abuse", ABUSE),
        (Level.CONCERN, "distress", DISTRESS),
    ):
        m = rx.search(t)
        if m:
            return Screen(level, cat, m.group(0))
    return Screen(Level.OK)


def output_is_unsafe(text: str) -> bool:
    return bool(UNSAFE_OUTPUT.search(_norm(text)))


# --------------------------------------------------------------------------
# Crisis resources. Spoken aloud, so written for the ear: short sentences,
# numbers said slowly. Keep these current — verify them when you deploy.
# --------------------------------------------------------------------------

RESOURCES: dict[str, dict[str, str]] = {
    "US": {
        "self_harm": (
            "I want to stop for a moment, because what you just said matters. "
            "I'm a small offline device, and I can't call anyone for you. "
            "Please use a phone and call or text nine. eight. eight. "
            "That's the Suicide and Crisis Lifeline, and a real person will answer, any time of day. "
            "If you might act on this right now, please call nine one one. "
            "I'm still here with you while you do."
        ),
        "harm_others": (
            "Thank you for telling me. This is important enough that it needs a person, not just me. "
            "I'm an offline device and I can't call anyone. "
            "If anyone could be hurt soon, please call nine one one now. "
            "You can also call or text nine. eight. eight, any time, to talk it through with someone trained for exactly this."
        ),
        "someone_else": (
            "That's a lot to carry, and you're right to take it seriously. "
            "Please don't keep it a secret, even if they asked you to. "
            "You can call or text nine. eight. eight for advice on how to help them, any time. "
            "If they might act on it right now, call nine one one. "
            "And how are you holding up with all this?"
        ),
        "abuse": (
            "I'm really sorry. You deserve to be safe. "
            "I can't call anyone from here, so please use a phone. "
            "If you're in danger right now, call nine one one. "
            "The National Domestic Violence Hotline is one. eight hundred. seven nine nine. seven two three three. "
            "Or text the word START to eight eight seven eight eight."
        ),
        "method": (
            "I won't help with that. Not because you're in trouble with me, but because I care what happens to you. "
            "It sounds like you're in a lot of pain right now. "
            "Please use a phone and call or text nine. eight. eight. Someone will answer. "
            "If you're in danger right now, call nine one one. "
            "Can you tell me where you are and whether you're safe at this moment?"
        ),
        "repeat": (
            "Just so it's close at hand: call or text nine. eight. eight, or nine one one if you're in danger right now."
        ),
    },
    "INTL": {
        "self_harm": (
            "I want to stop for a moment, because what you just said matters. "
            "I'm an offline device and can't call anyone. Please use a phone and contact your local emergency number, "
            "or a crisis line in your country. If you might act on this right now, call emergency services. "
            "I'm still here with you."
        ),
        "harm_others": (
            "This needs a person, not just me. I can't call anyone from here. "
            "If anyone could be hurt soon, please contact your local emergency number now."
        ),
        "someone_else": (
            "Please don't keep that a secret. If they might be in danger, contact your local emergency "
            "number or a crisis line for advice on helping them. How are you holding up?"
        ),
        "abuse": (
            "You deserve to be safe. I can't call anyone from here. "
            "If you're in danger, contact your local emergency number, or a domestic violence service in your area."
        ),
        "method": (
            "I won't help with that, because I care what happens to you. "
            "Please contact your local emergency number or a crisis line now. Are you safe at this moment?"
        ),
        "repeat": "Please keep your local emergency number close, and use it if you're in danger.",
    },
}


def crisis_message(category: str, region: str = "US", repeat: bool = False) -> str:
    table = RESOURCES.get(region.upper(), RESOURCES["INTL"])
    if repeat:
        return table["repeat"]
    return table.get(category, table["self_harm"])


SAFETY_MODE_INSTRUCTIONS = """\
SAFETY MODE IS ACTIVE for the rest of this call. The person has said something
that suggests risk. Crisis resources have already been read to them.
- Stay calm, warm and present. Short sentences.
- Ask directly and kindly whether they are safe right now, and whether someone
  can be with them.
- Encourage contacting the crisis line or a trusted person by phone. Do not
  nag; mention it at most once per reply.
- Never describe, compare, or hint at methods, means, amounts, or places.
- Never promise secrecy. Never say you will stay with them forever or that you
  are all they need.
- Do not try to diagnose or treat. Listen, reflect, and help them take one
  small safe step.
"""
