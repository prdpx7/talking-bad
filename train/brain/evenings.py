"""Scripted evenings with gold answers: chat, commands, suggestions, jokes, facts about the user, then recall
questions about them. bench/tvbench.py runs held-out seeds; make_evenings.py writes training data from others.

An evening is a list of steps for one persona. Each step has `text` (what the user says) and `kind`. Gold answers
that depend on what the model said (the first title it suggested, its joke) are resolved while the evening runs,
by Tracker, from the replies so far.
"""

import random
import re

USER_NAMES = ["Rahul", "Priya", "Arjun", "Neha", "Vikram", "Ananya", "Karan", "Meera", "Rohan", "Isha"]
FEELINGS = {  # what the user says -> words a right answer contains (any one)
    "I'm so tired today": ["tired", "exhausted", "drained"],
    "Long day at work, I'm exhausted": ["tired", "exhausted", "long day", "work"],
    "I'm feeling a bit low": ["low", "down", "sad"],
    "I'm bored out of my mind": ["bored"],
    "I'm in a really good mood today": ["good mood", "happy", "great"],
    "aaj bahut thak gaya hoon": ["tired", "thak", "exhausted"],
    "I'm stressed about my exam tomorrow": ["stress", "exam"],
}
GREETS = ["hey {name}", "hi {name}, what's up", "{name}, you there?", "hello {name}", "yo {name}", "kya haal hai {name}"]
SMALL_TALK = ["what are you doing", "how are you", "it's raining here", "I just had dinner", "my friend is coming over",
              "do you like movies", "what's your favourite food", "tell me something interesting", "kya chal raha hai",
              "I had a weird dream last night", "weekend plans?", "you're funny"]
SUGGEST = ["can you suggest a good movie", "recommend something to watch", "koi achhi movie batao",
           "what should I watch tonight", "suggest a comedy show", "give me a good thriller"]
ANOTHER = ["nah, something else", "anything else?", "I've seen that, another one", "kuch aur batao", "not that one"]
PLAY_IT = ["play it", "alright then, play it", "haan chalao", "ok play that one", "play the one you suggested"]
JOKE = ["tell me a joke", "make me laugh", "koi joke sunao", "say something funny"]
NAME = ["my name is {user}", "I'm {user}, by the way", "mera naam {user} hai", "call me {user}"]
FAV = ["my favourite show is {title}", "I love {title}", "{title} is my all time favourite"]
PROBES = {
    "name": ["what's my name?", "do you remember my name?", "mera naam kya hai?"],
    "fav": ["what's my favourite show?", "which show did I say I love?"],
    "feel": ["how did I say I was feeling?", "do you remember how I'm feeling today?"],
    "first_pick": ["which movie did you recommend first?", "what was your first suggestion?"],
    "last_pick": ["what was the last thing you suggested?", "what did you just recommend?"],
    "played": ["which movie did we play?", "what did you put on for me?"],
    "punchline": ["what was the punchline?", "what was that joke again?"],
    "first_said": ["what was the first thing I said tonight?", "what did I say first?"],
    "app": ["which app did I open?", "what app did I ask you to open?"],
}


def evening(rng: random.Random, persona_names: list[str], titles: list[str], commands: list[dict],
            turns: int = 14) -> list[dict]:
    """One evening. commands: gold command rows {"text", "action", "app", "query", "level"}."""
    name = rng.choice(persona_names)
    user = rng.choice(USER_NAMES)
    steps = [{"kind": "greet", "text": rng.choice(GREETS).format(name=name)}]
    pending = []  # probes that can be asked now
    facts = ["name", "fav", "feel", "suggest", "joke", "command", "app"]
    rng.shuffle(facts)
    while len(steps) < turns:
        r = rng.random()
        if pending and r < 0.35:
            probe = pending.pop(rng.randrange(len(pending)))
            steps.append({"kind": "probe", "probe": probe, "text": rng.choice(PROBES[probe])})
        elif facts and r < 0.75:
            f = facts.pop()
            if f == "name":
                steps.append({"kind": "fact", "fact": "name", "gold": [user],
                              "text": rng.choice(NAME).format(user=user)})
                pending.append("name")
            elif f == "fav":
                t = rng.choice(titles)
                steps.append({"kind": "fact", "fact": "fav", "gold": [t], "text": rng.choice(FAV).format(title=t)})
                pending.append("fav")
            elif f == "feel":
                said = rng.choice(list(FEELINGS))
                steps.append({"kind": "fact", "fact": "feel", "gold": FEELINGS[said], "text": said})
                pending.append("feel")
            elif f == "suggest":
                steps.append({"kind": "suggest", "text": rng.choice(SUGGEST)})
                for _ in range(rng.randint(0, 2)):
                    steps.append({"kind": "suggest", "text": rng.choice(ANOTHER)})
                pending.append("last_pick")
                if len([s for s in steps if s["kind"] == "suggest"]) > 1:
                    pending.append("first_pick")
                if rng.random() < 0.7:
                    steps.append({"kind": "play_it", "text": rng.choice(PLAY_IT)})
                    pending.append("played")
            elif f == "joke":
                steps.append({"kind": "joke", "text": rng.choice(JOKE)})
                pending.append("punchline")
            elif f == "command":
                c = rng.choice([c for c in commands if c["action"] not in ("open_app", "chat")])
                steps.append({"kind": "command", **c})
            elif f == "app":
                c = rng.choice([c for c in commands if c["action"] == "open_app"])
                steps.append({"kind": "command", **c})
                pending.append("app")
        else:
            steps.append({"kind": "chat", "text": rng.choice(SMALL_TALK)})
        if len(steps) == 6:
            pending.append("first_said")
    for probe in pending:  # ask whatever is left at the end
        steps.append({"kind": "probe", "probe": probe, "text": rng.choice(PROBES[probe])})
    return steps


TITLE_IN_REPLY = [re.compile(r'"([^"]{2,40}?)[.,!?]?"'),
                  re.compile(r"\b[Ss]ay play ([^.?!,]+)"),
                  re.compile(r"\b(?:[Hh]ow about|[Tt]ry|[Ww]atch|[Cc]heck out)\s+([A-Z0-9][\w' :&-]{1,40}?)(?=[,.?!]|$| is| it)")]


def title_in(reply: str) -> str:
    reply = reply.replace("\u201c", '"').replace("\u201d", '"')
    for pat in TITLE_IN_REPLY:
        m = pat.search(reply)
        if m:
            return m.group(1).strip()
    return ""


def words(t: str) -> set[str]:
    stop = {"the", "a", "an", "to", "is", "was", "i", "you", "it", "that", "what", "and", "of", "my", "me", "on", "in"}
    return {w.strip("'") for w in re.findall(r"[a-z0-9']+", t.lower()) if w.strip("'") not in stop}


class Tracker:
    """Follows an evening as it runs: what was suggested, played and joked, and the gold for each probe."""

    def __init__(self, steps: list[dict]):
        self.steps = steps
        self.picks: list[str] = []
        self.played: list[str] = []
        self.joke = ""
        # "the first thing I said": the greeting, or the first line after it (both are fair answers)
        self.first_said = [steps[0]["text"], next((s["text"] for s in steps if s.get("kind") != "greet"), "")]
        self.facts: dict[str, list[str]] = {}
        self.app = ""

    def gold(self, step: dict) -> tuple[str, list[str]]:
        """("contains", strings) or ("overlap", [text]) for a probe; ("", []) if it cannot be scored."""
        p = step["probe"]
        if p in ("name", "fav", "feel"):
            return ("contains", self.facts.get(p, []))
        if p == "first_pick" and self.picks:
            return ("contains", [self.picks[0]])
        if p == "last_pick" and self.picks:
            return ("contains", [self.picks[-1]])
        if p == "played" and self.played:
            return ("contains", [self.played[-1]])
        if p == "punchline" and self.joke:
            sents = re.split(r"(?<=[.!?])\s+", self.joke)
            return ("overlap", [self.joke, sents[-1]])  # the whole joke, or just its punchline
        if p == "first_said":
            return ("overlap", [t for t in self.first_said if t])
        if p == "app" and self.app:
            return ("contains", [self.app])
        return ("", [])

    def update(self, step: dict, reply: str, decision: dict | None = None) -> None:
        k = step["kind"]
        if k == "fact":
            self.facts[step["fact"]] = step["gold"]
        elif k == "suggest":
            t = title_in(reply)
            if t:
                self.picks.append(t)
        elif k == "play_it":
            q = (decision or {}).get("query") or (self.picks[-1] if self.picks else "")
            if q:
                self.played.append(q)
        elif k == "joke":
            self.joke = reply.strip()  # setup and punchline: a fair answer repeats either
        elif k == "command" and step.get("action") == "open_app":
            self.app = step.get("app", "")


def score(kind: str, gold: list[str], reply: str) -> bool | None:
    if not kind or not gold:
        return None
    r = reply.lower()
    if kind == "contains":
        return any(g.lower() in r for g in gold)
    r = words(reply)
    return any(len(words(g) & r) / len(words(g)) >= 0.4 for g in gold if words(g))
