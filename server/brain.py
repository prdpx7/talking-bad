"""Brain of the voice assistant, without speech models: tools, prompt, LLM call, rule shortcuts,
text clean-up, slot checks, web search and TV actions over adb. Shared by the GPU server
(voice/teacher/live_server.py) and the CPU server for the Pi.
"""

import json
import os
import logging
import random
import re
import time
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

import commands
import tv

REPO = Path(__file__).resolve().parents[1]
log = logging.getLogger("brain")

# Friendly names for launchable TV apps. Apps not listed here are left out of the prompt.
APP_NAMES = {
    "com.netflix.ninja": "Netflix",
    "com.google.android.youtube.tv": "YouTube",
    "com.google.android.youtube.tvmusic": "YouTube Music",
    "com.amazon.amazonvideo.livingroom": "Prime Video",
    "in.startv.hotstar": "JioHotstar",
    "org.jellyfin.androidtv": "Jellyfin",
    "com.sonyliv": "Sony LIV",
    "com.crunchyroll.crunchyroid": "Crunchyroll",
    "com.apple.atve.sony.appletv": "Apple TV",
    "com.mxtech.videoplayer.television": "MX Player",
    "fit.cure.android.livetv": "cult.fit",
    "com.sony.dtv.tvx": "Live TV",
    "com.limelight": "Moonlight",
    "com.android.vending": "Play Store",
    "com.google.android.play.games": "Play Games",
    "com.sonypicturescore": "Sony Pictures Core",
    "com.sony.dtv.smartmediaapp": "Media Player",
    "com.github.damontecres.wholphin": "Wholphin",
}
# Tool groups: actions and the one prompt line that describes them. The prompt lists only the groups
# that are on (config `tools`), so new home devices are added here plus in config, not by retraining:
# the brain is trained on random tool lists and learns to read them.
TOOLS = {
    "apps": (["open_app"], "- open_app: open an app (set app)"),
    "search": (["search"], "- search: the user names a movie, show, song or video to play (set query to the title, "
                           "and app if named)"),
    "volume": (["volume_up", "volume_down", "volume_set", "mute", "unmute"],
               "- volume_up, volume_down, volume_set (set level 0-100), mute, unmute"),
    "nav": (["select", "up", "down", "left", "right"],
            "- select (press OK on the focused item: click, choose, isko chala), up, down, left, right (move focus; "
            "set level to how many times, default 1). neeche = down, upar = up, next/agla/aage = right, "
            "previous/pichla/peeche = left"),
    "playback": (["pause", "play", "stop", "next", "previous", "skip_intro", "seek", "seek_to", "home", "back",
                  "power_off"],
                 "- pause, play, stop, next (next episode or track), previous, skip_intro (press Skip Intro or Skip "
                 "Recap), home, back, power_off (the TV)\n"
                 "- seek: jump within what is playing (set level to seconds, negative to go back; query \"play\" "
                 "to resume playing after), seek_to: go to a time from the start (set level to seconds)"),
    "web": (["web_search"], "- web_search: a question about facts you may not know or that change: scores, news, "
                            "weather, release dates, ratings, cast, \"is X good\" (set query to a short web search). "
                            "Not for playing things."),
    # Home devices: not wired to hardware yet; used in training so the brain can learn new tools from the list.
    "lights": (["lights_on", "lights_off", "lights_set"],
               "- lights_on, lights_off, lights_set (set level 0-100 brightness; set app to the room if named)"),
    "ac": (["ac_on", "ac_off", "ac_set"], "- ac_on, ac_off, ac_set (set level to the temperature in Celsius, 16-30)"),
    "fan": (["fan_on", "fan_off", "fan_set"], "- fan_on, fan_off, fan_set (set level to speed 1-5)"),
    "timer": (["timer_set"], "- timer_set: a timer or reminder (set level to minutes from now, query to what it is for)"),
    "media": (["request_movie"],
              "- request_movie: download or request a movie or show for the home library (home media server / Seerr; "
              "set query to the title)"),
    "computer": (["pi_status", "herdr_open", "claude_start"],
                 "- pi_status (disk space, memory, health of the home server Pi), herdr_open (open the herdr "
                 "terminal session on the Pi), claude_start (start Claude in that herdr session)"),
    "tv_picture": (["brightness_up", "brightness_down", "brightness_set", "picture_mode"],
                   "- brightness_up, brightness_down, brightness_set (TV screen brightness, set level 0-100; "
                   "\"light/roshni kam/band kar\" or \"TV bahut chamak raha\" = brightness_down, \"roshni badhao\" = brightness_up), picture_mode (set query: "
                   "cinema, vivid, standard, game)"),
}
TV_TOOLS = ["apps", "search", "volume", "nav", "playback", "web"]
# The tool lines the 350M brain (lfm350c5b) was trained on: it keeps seeing exactly these. The one-model brain
# (onebrain.py) reads TOOLS.
# The live 350M brain (lfm350c5b) was trained before next/previous/seek/stop/skip_intro existed: its prompt keeps
# the old playback line. Brains trained on the full line (lfm350c6 on) run with BRAIN_LEGACY=0.
LEGACY_LINES = {"playback": "- pause, play, home, back, power_off (the TV)"}
LEGACY = os.environ.get("BRAIN_LEGACY", "1") != "0"
# WEB_ANSWER=snippet (the one-model stack): a web search is answered with the top result's first sentence, read as
# is. The fine-tuned models cannot summarise results: asked to, they echo snippets or leak their action format.
WEB_ANSWER = os.environ.get("WEB_ANSWER", "llm")
SEARCH_ENGINES = os.environ.get("SEARCH_ENGINES", "brave,yahoo,duckduckgo")


def tool_line(group: str, legacy: bool | None = None) -> str:
    return LEGACY_LINES.get(group, TOOLS[group][1]) if (LEGACY if legacy is None else legacy) else TOOLS[group][1]
ACTIONS = [a for g in TOOLS.values() for a in g[0]] + ["chat"]
VOLUME = "cmd media_session volume --stream 3"
# Hindi words that must not appear in a spoken reply (replies are English only).
HINDI = re.compile(r"\b(bhai|yaar|kya|hai|haan|nahi|karo|kar|chalo|accha|achha|theek|lagao|chala|kholo|dekho|bolo|aur|toh|ji|bas|abhi)\b")
HISTORY = 6  # this persona's own past turns given to the LLM as chat turns
SHARED_TURNS = 12  # recent turns of any persona, given as context in the system prompt
FORGET_AFTER_S = 600  # a quiet gap this long starts a fresh conversation


def load_personas() -> dict:
    """Personas, voices, tools and local URLs. TV_CONFIG overrides the path (default data/personas.toml)."""
    import os
    path = Path(os.environ.get("TV_CONFIG", REPO / "data" / "personas.toml"))
    return tomllib.loads(path.read_text())



def title_case(q: str) -> str:
    """str.title() without breaking Roman numerals ("part ii" -> "Part II", not "Part Ii")."""
    return " ".join(w.upper() if re.fullmatch(r"(?i)(?:ii|iii|iv|vi|vii|viii|ix)", w) else w.title() for w in q.split())

class TvState:
    """What is installed and on screen, read over adb."""

    def __init__(self):
        self.apps: dict[str, str] = {}  # name -> package
        self.apps_host = None

    def installed(self, host: str) -> dict[str, str]:
        if self.apps_host != host:
            try:
                out = tv.shell(host, "cmd package query-activities --brief -a android.intent.action.MAIN "
                                     "-c android.intent.category.LEANBACK_LAUNCHER")
            except Exception as e:  # not a TV (a local test): offer every known app
                log.warning("app list: %s", e)
                return {name: pkg for pkg, name in APP_NAMES.items()}
            pkgs = {line.strip().split("/")[0] for line in out.splitlines() if "/" in line}
            self.apps = {APP_NAMES[p]: p for p in sorted(pkgs) if p in APP_NAMES}
            self.apps_host = host
        return self.apps

    @staticmethod
    def now(host: str) -> dict:
        state = {"screen": "unknown", "volume": None}
        try:
            out = tv.shell(host, "dumpsys activity activities | grep -m1 mResumedActivity")
            m = re.search(r" ([\w.]+)/", out)
            if m:
                pkg = m.group(1)
                state["screen"] = APP_NAMES.get(pkg, "home screen" if "launcher" in pkg else pkg)
            state["volume"] = tv.current_volume(host)
        except Exception as e:
            log.warning("tv state: %s", e)
        return state


# ---- Text clean-up and slot checks around the LLM ----
# Known Whisper mishears of Hinglish commands, fixed before the LLM sees the text.
MISHEARS = [(r"\b(?:come|calm|cum)(?= (?:kar|karo|car|core|caro|girl|career)\b)", "kam"),
            (r"\bkam (?:car|core|caro|girl|career)\b", "kam kar"),
            (r"\bhot ?(?:star|sir|stuff)\b", "hotstar"),
            (r"\b(?:cool|coal|cool oh|colo|khulio|kholiyo)\b(?=[ .!?]*$)", "khol"),
            (r"\b(?:harder|herder|hardware) session\b", "herdr session"),
            (r"\b(?:bapa ?se ?ja[ou]|bapas ?ja[ou]?|vapas ?ja[ou]?|bapa ?ja[ou])\b", "wapas jao"),
            (r"\bbaat (?=chamak|awaaz|tez|loud)", "bahut "), (r"\bchamak raya\b", "chamak raha"),
            (r"\b(?:net ?fix(?:ed)?|netflex|net flix)\b", "netflix"), (r"(?<=hotstar) ko do\b", " khol do"),
            (r"\bclicker\b", "click kar"), (r"\bbadao\b", "badhao"), (r"\bnichey?\b", "neeche")]


def clean_text(text: str, extra: list | None = None) -> str:
    """Known mishears fixed before the LLM; `extra` adds config pairs (persona names, local words)."""
    t = text.strip()
    for pat, rep in MISHEARS + [tuple(x) for x in (extra or [])]:
        t = re.sub(pat, rep, t, flags=re.I)
    return t


NUMBER_WORDS = {"ek": 1, "one": 1, "do": 2, "two": 2, "teen": 3, "three": 3, "char": 4, "chaar": 4, "four": 4,
                "paanch": 5, "panch": 5, "five": 5, "chhe": 6, "che": 6, "six": 6, "saat": 7, "seven": 7, "aath": 8,
                "eight": 8, "nau": 9, "nine": 9, "das": 10, "dus": 10, "ten": 10, "gyarah": 11, "barah": 12,
                "pandrah": 15, "fifteen": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnees": 19, "bees": 20,
                "twenty": 20, "ikkees": 21, "baees": 22, "bais": 22, "teyees": 23, "chaubees": 24, "pachees": 25,
                "chhabbees": 26, "sattaees": 27, "athaees": 28, "tees": 30, "thirty": 30, "paintees": 35,
                "chalees": 40, "chalis": 40, "forty": 40, "paintalees": 45, "pachas": 50, "fifty": 50, "saath": 60,
                "sixty": 60, "pachattar": 75, "sattar": 70, "seventy": 70, "assi": 80, "eighty": 80, "nabbe": 90,
                "ninety": 90, "sau": 100, "hundred": 100, "twice": 2, "thrice": 3}
# Words that make a number word a quantity ("do baar") and not a verb ("kar do").
NUMBER_CONTEXT = r"(?:baar|bar|times?|dafa|minutes?|min|mins|degrees?|degree|percent|%|pe|par|speed|level|kar|karo|rakho|rakh)"


def spoken_numbers(text: str) -> list[int]:
    t = re.sub(r"[^a-z0-9% ]", " ", text.lower())
    found = [int(x) for x in re.findall(r"\b\d{1,3}\b", t)]
    words = t.split()
    for i, w in enumerate(words):
        if w in NUMBER_WORDS:
            nxt = words[i + 1] if i + 1 < len(words) else ""
            prev = words[i - 1] if i else ""
            if w in ("twice", "thrice") or re.fullmatch(NUMBER_CONTEXT, nxt) or prev in ("volume", "to", "speed", "level", "timer", "ac", "brightness", "awaaz"):
                found.append(NUMBER_WORDS[w])
    return found


LEVEL_ACTIONS = {"volume_set", "ac_set", "fan_set", "timer_set", "brightness_set", "lights_set",
                 "up", "down", "left", "right"}
ROOMS = ["bedroom", "living room", "kitchen", "hall", "balcony", "bathroom", "study"]
OFF_WORDS = r"\b(band|bandh|off|so ja|so jao|sleep|shut|power|switch off)\b"


# Words that are not a title: Hinglish verbs and fillers around a search ("YouTube pe X search kar").
FILLER = set("kar karo karna kardo do de dena search dhundo dhoondo dhundho play chala chalao chalado laga lagao "
             "lagado pe par on in me mein the a an it that this find open khol kholo please yaar bhai se ko ka ki "
             "ke wala wali show movie video song gaana gaane".split()) - {"gaane", "gaana", "song"}
# A chat reply must not claim an action: chat means nothing happened on the TV.
CLAIMS = re.compile(r"\b(search(?:ing|ed)?|open(?:ing|ed)?|playing|pulling up|launch(?:ing|ed)?|turn(?:ing|ed)|"
                    r"cranking|switch(?:ing|ed)|coming right up|here you go|done|"
                    r"adjust(?:ing|ed)|increas(?:ing|ed)|decreas(?:ing|ed)|brighten(?:ing|ed)|dimm(?:ing|ed)|"
                    r"lower(?:ing|ed)|rais(?:ing|ed)|pump(?:ing|ed) up)\b", re.I)


def heard_ratio(query: str, text: str) -> float:
    """How well the query matches some stretch of what was heard (0-1, letters only, mishears allowed)."""
    import difflib
    q = re.sub(r"[^a-z0-9]", "", query.lower())
    t = re.sub(r"[^a-z0-9]", "", text.lower())
    if not q:
        return 0.0
    if q in t:
        return 1.0
    best = 0.0
    for i in range(0, max(1, len(t) - len(q) // 2), 2):
        best = max(best, difflib.SequenceMatcher(None, q, t[i:i + len(q) + 3]).ratio())
    return best


def check_slots(out: dict, text: str, apps: list[str]) -> dict:
    """Code checks on the LLM's choice: numbers, app and room names, and no accidental power off."""
    t = text.lower()
    a = out.get("action")
    nums = spoken_numbers(t)
    if a == "volume_set" and not nums:  # "volume kam kar" misread as set
        out["action"] = a = "volume_up" if re.search(r"\b(badhao|badha|up|loud|tez|increase|zyada)\b", t) else "volume_down"
    if a in LEVEL_ACTIONS:
        if len(set(nums)) == 1:
            out["level"] = nums[0]
        elif a in ("up", "down", "left", "right") and not nums:
            out["level"] = 1
    if a in ("open_app", "search"):
        named = [n for n in apps if any(re.search(rf"\b{re.escape(x)}\b", t) for x in Brain.spoken_names(n))]
        named = [n for n in named if not any(n != m and n.lower() in m.lower() for m in named)]  # "YouTube" in "YouTube Music"
        if len(named) == 1:
            out["app"] = named[0]
    if a and a.startswith("lights"):
        room = next((r for r in ROOMS if r in t), "")
        out["app"] = room
    if a == "power_off" and not re.search(OFF_WORDS, t):
        if re.search(r"\b(ruko|ruk|roko|rok|stop|pause|wait|ek minute|thehro)\b", t):
            out.update(action="pause", app="", level=0, query="")
        else:
            out.update(action="chat", app="", level=0, query="", say="Turn the TV off? Say TV band karo.")
    return out


def not_meant(action: str, text: str, last_action: str = "") -> bool:
    """True when a key press or a jump does not fit the words ("are you up?" -> up, 18 Dec; misheard "say my name"
    -> seek and "full" -> select, 19 Dec; "Ql right now" -> right, 20 Dec). Then the turn should talk instead."""
    words = set(re.findall(r"[a-z']+", text.lower())) - FILLER
    same = bool(last_action) and last_action.split("_")[0] == action.split("_")[0]
    return ((action in MOVES and not words <= NAV_WORDS) or
            (action == "select" and not words & SELECT_WORDS) or
            (action in LEVEL_WORDS and not (words & LEVEL_WORDS[action] or re.search(r"\d", text) or same)) or
            (action == "seek" and not (words & SEEK_DIR or ((re.search(r"\d", text) or words & SEEK_WORDS)
                                                             and last_action == "seek"))))


GREETING = r"(?:hey|hi|hello|yo|ok|okay|oye|arre|acha|achha|bhai|dude)"


def strip_vocative(text: str, name: str) -> str:
    """The name taken off only where it addresses the character: at the start (after a greeting) or at the end.
    No surname guessing: "NAME mute, please" must keep "mute" (review, 20 Dec). "Hey NAME, open Netflix" -> "Hey open Netflix"; "Is NAME SURNAME
    available?" stays whole, so the model hears who was asked about (20 Dec)."""
    n = re.escape(name)
    m = re.match(rf"^(\W*(?:{GREETING}\W+)?){n}\b\W*", text, re.I)
    if m:
        return (m.group(1) + text[m.end():]).strip(" ,.!?")
    m = re.search(rf"[\s,]+{n}\W*$", text, re.I)
    if m:
        return text[:m.start()].strip(" ,.!?")
    return text.strip(" ,.!?")


class Brain:
    """Persona choice in code; action and reply from the LLM."""

    def __init__(self, cfg: dict, llm: str):
        self.personas = cfg["persona"]
        self.default = cfg.get("default", next(iter(self.personas)))
        self.llm = llm.rstrip("/")
        self.tools: list[str] = cfg.get("tools", TV_TOOLS)
        self.no_rules = False  # fine-tuned brains do better without the rule shortcuts
        self.mishears = cfg.get("mishears", [])  # [[regex, replacement]], e.g. a persona name's sound-alikes
        # Fixed commands parsed in code first (commands.py, ~0 ms); the LLM only when the parser is not sure.
        self.fast = True
        self.titles = {commands.key(t): t for t in cfg.get("titles", []) + cfg.get("picks", [])}
        self.compact = False   # fine-tuned small brains: compact prompt and answer (see prompt_compact)
        self.legacy = LEGACY   # old playback line in the prompt (see LEGACY_LINES)
        # Compact mode on llama-server with --slot-save-path: keep the fixed prompt prefix as a saved slot and
        # restore it before each turn. Hybrid models (LFM2, Qwen3.5) cannot roll their cache back to a shared
        # prefix, so without this every turn re-reads the whole prompt (~2 s on a Pi 5).
        self.prefix_cache = False
        # A separate chat model (chat.py) writes chat replies: the brain stops as soon as it has chosen "chat".
        self.chat_model = False
        self.name_words = {w for p in self.personas.values() for n in p.get("names", []) for w in n.lower().split()}
        self.recap_turns = SHARED_TURNS  # each recap turn adds ~30 prompt tokens (~0.1 s on a Pi 5)
        self._saved_prefixes: set[str] = set()
        self.last: str | None = None  # last persona called by name
        # User, 2026-12-18: a character called by name stays until another is called ("I'll talk to NAME now").
        # Only a restart goes back to the default persona.
        self.sticky = True
        self.history: dict[str, list[dict]] = {}
        self.timeline: list[tuple[float, str, str, dict]] = []  # (time, persona, user text, decision)  # per persona, so one character never copies another
        self.recent: list[str] = []  # last spoken chat replies, any persona
        # Longest names first, so "NAME SURNAME" wins over "NAME".
        self.names = sorted(((n, pid) for pid, p in self.personas.items() for n in p["names"]),
                            key=lambda x: -len(x[0]))

    def pick_persona(self, text: str) -> tuple[str, str]:
        """Returns (persona, text without the name). The earliest persona name anywhere in the sentence
        wins ("dude, I am talking to NAME"). A name plus "default" sets the default. Without a name,
        the default persona answers (or, with sticky on, the last persona called by name)."""
        t = text.lower()
        best = None  # (position, -length, name, pid)
        for name, pid in self.names:
            m = re.search(rf"\b{re.escape(name)}\b", t)
            if m and (best is None or (m.start(), -len(name)) < best[:2]):
                best = (m.start(), -len(name), name, pid)
        for name, pid in self.names:  # "I need to talk to NAME": NAME answers, wherever it is in the sentence
            m = re.search(rf"\b(?:talk|speak|chat) (?:to|with) {re.escape(name)}\b|\b(?:get|give|call|switch to|pass (?:me )?to)"
                          rf" (?:me )?{re.escape(name)}\b|\b{re.escape(name)} se baat", t)
            if m:
                self.last = pid
                return pid, text  # the whole sentence: the called character hears what was asked
        if not best:
            return (self.last if self.sticky and self.last else self.default), text
        name, pid = best[2], best[3]
        if re.search(r"\bdefault\b", t):
            self.default = pid
            log.info("default persona -> %s", pid)
        self.last = pid
        return pid, strip_vocative(text, name) or text

    def prompt(self, pid: str, apps: list[str], state: dict, tools: list[str] | None = None) -> str:
        p = self.personas[pid]
        lines = "\n".join(tool_line(t, self.legacy) for t in (tools or self.tools))
        return (
            f"You are the voice of a TV at home. You speak as {p['prompt']}\n"
            "The user talks in English, Hindi or Hinglish. Always answer in English.\n"
            "Choose one action from this list only:\n"
            f"{lines}\n"
            "- chat: talk only, no action. Also for requests no action above can do: say you can't do that yet.\n"
            f"Installed apps: {', '.join(apps)}.\n"
            f"On screen now: {state['screen']}. Volume: {state['volume']}.\n"
            f"{self.recap(pid)}"
            "`say`: one short sentence in character, in English only (never Hindi words), at most 12 words, precise, "
            "no emoji. Never repeat the user's words back. "
            "If the user is frustrated, be short and helpful. If friendly, banter and be funny in character. If excited, hype. Small talk and jokes deserve wit, never a generic reply."
        )

    def prompt_compact(self, pid: str, apps: list[str], state: dict, tools: list[str] | None = None) -> str:
        """Prompt for fine-tuned small brains: the fixed part first (rules, tools in TOOLS order, apps), the
        changing part last (persona, screen, volume, recap), so llama-server reuses the cached prefix and
        reads only the tail on each turn."""
        enabled = set(tools or self.tools)
        lines = "\n".join(tool_line(t, self.legacy) for t in TOOLS if t in enabled)
        p = self.personas[pid]
        return (
            "You are the voice of a TV at home. The user talks in English, Hindi or Hinglish.\n"
            "Choose one action from this list only:\n"
            f"{lines}\n"
            "- chat: talk only, no action. Also for requests no action above can do.\n"
            f"Installed apps: {', '.join(sorted(apps))}.\n"
            "Answer JSON with only the keys that matter: action, then app, level, query if needed. Add say (one short "
            "sentence in character, English only, at most 12 words) only for chat and web_search.\n"
            f"Persona: {p['prompt']}\n"
            f"On screen now: {state['screen']}. Volume: {state['volume']}.\n"
            f"{self.recap(pid)}"
        )

    @staticmethod
    def compact_answer(d: dict) -> dict:
        """The decision with only the keys that matter (the training target for compact brains)."""
        out = {"action": d["action"]}
        for k in ("app", "level", "query"):
            if d.get(k):
                out[k] = d[k]
        if d["action"] in ("chat", "web_search") and d.get("say"):
            out["say"] = d["say"]
        return out

    def actions(self, tools: list[str] | None = None) -> list[str]:
        return [a for t in (tools or self.tools) for a in TOOLS[t][0]] + ["chat"]

    def examples(self, pid: str) -> list[dict]:
        """Few-shot turns built from the persona's own lines, so a small model learns format and tone."""
        lines = self.personas[pid].get("lines", {})

        def line(kind, **kw):
            return lines.get(kind, ["Done."])[0].format(**kw)

        shots = [
            ("netflix kholo yaar", {"action": "open_app", "app": "Netflix", "say": line("open_app", app="Netflix")}),
            ("awaaz badhao", {"action": "volume_up", "say": line("volume_up")}),
            ("volume 20 kar do", {"action": "volume_set", "level": 20, "say": line("volume_set", level=20)}),
            ("click kar isko", {"action": "select", "level": 1, "say": "Done."}),
            ("do baar right jao", {"action": "right", "level": 2, "say": "Done."}),
            ("ruko ek minute", {"action": "pause", "say": line("pause")}),
            ("play the office on netflix", {"action": "search", "app": "Netflix", "query": "The Office",
                                            "say": line("open_app", app="The Office")}),
            ("mujhe night train dekhni hai", {"action": "search", "query": "Night Train",
                                               "say": line("open_app", app="Night Train")}),
            ("kya haal hai", {"action": "chat", "say": line("hello")}),
            ("make me a sandwich", {"action": "chat", "say": line("unknown")}),
        ]
        # Extra chat turns in this character's own words, so the small model learns the voice.
        chats = self.personas[pid].get("chat", [])
        shots += [(u, {"action": "chat", "say": a}) for u, a in chats]
        out = []
        for user, d in shots:
            full = {"action": d["action"], "app": d.get("app", ""), "level": d.get("level", 0),
                    "query": d.get("query", ""), "say": d["say"]}
            out += [{"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(full)}]
        return out

    NUMBERS = {"ek": 1, "one": 1, "do": 2, "two": 2, "teen": 3, "three": 3, "char": 4, "chaar": 4, "four": 4,
               "paanch": 5, "panch": 5, "five": 5}
    NAV = [("select", r"\b(click|select|ok|okay|enter|choose|isko chala|ise chala|open this|press)\b"),
           ("down", r"\b(neeche|niche|down)\b"), ("up", r"\b(upar|up)\b"),
           ("right", r"\b(next|agla|agle|aage|right)\b"), ("left", r"\b(previous|pichla|pichhe|peeche|piche|left)\b")]

    def quick_nav(self, text: str) -> dict | None:
        """Short focus moves and clicks, matched by rules: the small LLM mixes them up."""
        t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
        if len(t.split()) > 6 or re.search(r"\b(volume|awaaz|sound)\b", t):
            return None
        for action, pattern in self.NAV:
            if re.search(pattern, t):
                m = re.search(r"\b(\w+) (baar|bar|times)\b", t)  # "do baar right", "3 times down"
                word = m.group(1) if m else ""
                n = int(word) if word.isdigit() else self.NUMBERS.get(word, 1)
                if action == "select":
                    n = 1
                return {"action": action, "app": "", "level": n, "query": "", "say": "Done."}
        return None

    OPEN_WORDS = r"\b(open|launch|start|cool|khol|kholo|kholna|khool|laga|lagao|lagado|chala|chalao|chalado|on karo|kar do)\b"

    def quick_app(self, text: str, apps: list[str]) -> dict | None:
        """"youtube khol", "open netflix": an app name plus an open word, with nothing else to search for."""
        t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
        if not re.search(self.OPEN_WORDS, t) and len(t.split()) > 2:
            return None
        for name in sorted(apps, key=len, reverse=True):
            spoken = [name.lower(), name.lower().replace("jio", "").strip(), name.lower().replace(" ", "")]
            if any(re.search(rf"\b{re.escape(x)}\b", t) for x in spoken if x):
                rest = t
                for x in spoken + ["bhai", "yaar", "please", "jaldi", "do", "de", "ko", "karo", "na", "the", "app", "pe"]:
                    rest = re.sub(rf"\b{re.escape(x)}\b", " ", rest)
                rest = re.sub(self.OPEN_WORDS, " ", rest)
                if len(rest.split()) <= 1:  # nothing left that looks like a title
                    return {"action": "open_app", "app": name, "level": 0, "query": ""}
        return None

    @staticmethod
    def spoken_names(app: str) -> list[str]:
        """How an app name is said: "jiohotstar" -> also "hotstar", "prime video" -> also "primevideo"."""
        n = app.lower()
        out = {n, n.replace(" ", ""), n.replace("jio", "").strip()}
        if n == "prime video":
            out |= {"prime", "amazon prime", "amazon"}
        return sorted((x for x in out if x), key=len, reverse=True)

    def quick_search(self, text: str, apps: list[str], screen: str = "") -> dict | None:
        """"youtube pe lofi chala", "search doomsday in hotstar", "lofi search karo". The app is the one
        named, else the app on screen, else YouTube."""
        t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
        t = re.sub(r"\s+", " ", t).strip()
        app = ""
        for name in sorted(apps, key=len, reverse=True):
            for spoken in self.spoken_names(name):
                pat = rf"(?:\b(?:in|on|pe|par|mein|me) {re.escape(spoken)}(?: (?:pe|par|mein|me|app))?$|^{re.escape(spoken)} (?:pe|par|mein|me|on) )"
                if re.search(pat, t):
                    app, t = name, re.sub(pat, " ", t).strip()
                    break
            if app:
                break
        for pattern in (r"^(?:search|play|find|dhundo|search for|look for) (.+)$",
                        r"^(.+?) (?:search karo|dhundo|search kar|search)$",
                        r"^(.+?) (?:chala|chalao|lagao|laga|play|dikhao)$" if app else r"(?!)"):  # never matches
            m = re.match(pattern, t)
            q = m.group(1).strip() if m else ""
            if q and q not in ("it", "this", "isko", "kuch", "something"):
                if not app:
                    app = screen if screen in apps else "YouTube"
                return {"action": "search", "app": app, "level": 0, "query": q}
        return None

    def answer(self, pid: str, question: str, results: list[dict]) -> str:
        """One short in-character spoken answer written from web search results."""
        if WEB_ANSWER == "snippet":
            return snippet(results)
        p = self.personas[pid]
        facts = "\n".join(f"- {r.get('title', '')}: {r.get('content', '')[:300]}" for r in results[:5])
        messages = [{"role": "system", "content": f"You speak as {p['prompt']} Answer the user's question in English, "
                     "in character, in at most 25 words, from the search results below. Plain spoken words: no "
                     "lists, links, emoji or symbols. If the results do not answer it, say so briefly.\n"
                     f"Today is {time.strftime('%d %B %Y')}.\nSearch results:\n{facts}"},
                    {"role": "user", "content": question}]
        body = {"model": "brain", "messages": messages, "temperature": 0.5, "max_tokens": 80,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"{self.llm}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"]
            text = re.sub(r"[^\w\s.,!?'%-]", "", text).strip()
        except Exception as e:  # noqa: BLE001
            log.warning("answer: %s", e)
            text = ""
        weak = not text or re.search(r"\b(don't know|do not know|not sure|can't find|cannot find|do not answer|"
                                     r"don't answer|no information)\b", text, re.I)
        if weak and results:  # the top result's own words beat a vague answer
            snippet = re.split(r"(?<=[.!?])\s", (results[0].get("content") or "").strip())[0]
            snippet = re.sub(r"[^\w\s.,!?'%-]", "", " ".join(snippet.split()[:25])).strip()
            return snippet or text
        return text

    def recap(self, pid: str | None = None) -> str:
        """Recent turns of every persona, so follow-ups like "now play the second one" have context."""
        if not self.timeline:
            return ""
        rows = []
        for _, who_id, text, d in self.timeline[-self.recap_turns:]:
            who = self.personas[who_id]["prompt"].split(":")[0]
            did = d["action"] + (f" {d['app']}" if d.get("app") else "") + (f" '{d['query']}'" if d.get("query") else "")
            said = f", said: {d['say']}" if pid is None or who_id == pid else ""
            rows.append(f"- user: {text} | {who} did {did}{said}")
        return ("Conversation so far (use it for follow-ups; speak only as yourself, never copy others' lines):\n"
                + "\n".join(rows) + "\n")

    def sanity(self, pid: str, out: dict, text: str, apps: list[str] | None = None) -> dict:
        """Code checks that keep replies honest: no search for junk or invented titles, no chat line that
        claims an action nothing did. When unsure, ask again rather than act."""
        lines = self.personas[pid].get("lines", {})
        again = (lines.get("none") or ["Didn't catch that. Say it again?"])[0]
        if out["action"] == "search":
            q = out.get("query") or ""
            words = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in FILLER and w not in self.name_words]
            if sum(len(w) for w in words) < 3:      # "kar", "it": the brain lost the title; try the user's words
                skip = FILLER | self.name_words | {w for a in (apps or []) for n in self.spoken_names(a) for w in n.lower().split()}
                rest = [w for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in skip]
                if sum(len(w) for w in rest) < 3:
                    return {**out, "action": "chat", "app": "", "query": "", "say": again}
                out = {**out, "query": " ".join(rest)}
                q = out["query"]
            if heard_ratio(q, text) < 0.5:          # the brain picked a title the user never said
                if len(re.findall(r"[A-Za-z0-9']+", text)) < 3:  # a mishear such as "Obi": ask again
                    return {**out, "action": "chat", "app": "", "query": "", "say": again}
                q = re.split(r"[.?!]", q)[0].strip() or q
                return {**out, "action": "chat", "app": "", "query": "",
                        "say": f"How about {q}? Say play {q}."[:120]}
        if out["action"] == "chat" and CLAIMS.search(out.get("say") or ""):
            return {**out, "say": again}
        return out

    def decide(self, pid: str, text: str, apps: list[str], state: dict) -> dict:
        now = time.time()
        if self.timeline and now - self.timeline[-1][0] > FORGET_AFTER_S:
            self.timeline.clear()
            self.history.clear()
        text = clean_text(text, self.mishears)
        out = check_slots(self._decide(pid, text, apps, state), text, apps)
        out = self.sanity(pid, out, text, apps)
        # Spoken reply: a prepared in-character line for TV actions (never the user's words);
        # the LLM's own sentence only for chat, and only if it is plain English.
        lines = self.personas[pid].get("lines", {})
        import random
        key = {"volume_set": "volume_set", "open_app": "open_app", "search": "search"}.get(out["action"], out["action"])
        if out["action"] in ("select", "up", "down", "left", "right"):
            key = "nav"
        if out["action"] != "chat" and key not in lines and "nav" in lines:
            key = "nav"  # actions with no prepared lines of their own (seek, next, brightness): a short "done" line
        if out["action"] != "chat" and key in lines:
            out["say"] = random.choice(lines[key]).format(app=out.get("app") or "it", level=out.get("level", 0),
                                                          query=out.get("query") or "that")
        elif out["action"] == "chat" and not out.get("chat_model") and (
                HINDI.search(out["say"].lower()) or not out["say"].strip()):
            out["say"] = random.choice(lines.get("unknown", ["Sorry, I can't do that yet."]))
        phrase = self.personas[pid].get("catchphrase")
        if phrase and phrase.lower() in out["say"].lower() and any(
                phrase.lower() in d["say"].lower() for _, _, _, d in self.timeline[-6:]):
            cut = re.sub(re.escape(phrase), "", out["say"], flags=re.I).strip(" ,")
            out["say"] = cut if len(cut) > 3 else out["say"]
        self.timeline = (self.timeline + [(now, pid, text, dict(out))])[-50:]
        return out

    def decide_fast(self, pid: str, text: str, apps: list[str]) -> dict | None:
        """Only the fast command parser, with the persona's prepared line as `say`; None if it does not match."""
        text = clean_text(text, self.mishears)
        got = commands.parse(text, {a: [n.lower() for n in self.spoken_names(a)] for a in apps}, self.titles)
        if not got:
            return None
        if got["query"]:
            got["query"] = self.titles.get(commands.key(got["query"])) or title_case(got["query"])
        out = check_slots({**got, "say": "", "parsed": True}, text, apps)
        lines = self.personas[pid].get("lines", {})
        key = "nav" if out["action"] in ("select", "up", "down", "left", "right") else out["action"]
        import random
        # actions with no prepared lines of their own (seek, previous, brightness): the short "done" line, as decide()
        out["say"] = random.choice(lines.get(key) or lines.get("nav") or ["Done."]).format(
            app=out.get("app") or "it", level=out.get("level", 0), query=out.get("query") or "that")
        return out

    def _decide(self, pid: str, text: str, apps: list[str], state: dict) -> dict:
        if self.fast:
            got = commands.parse(text, {a: [n.lower() for n in self.spoken_names(a)] for a in apps}, self.titles)
            if got:
                if got["query"]:  # the parser lowercases: the catalogue spelling, else Title Case
                    got["query"] = self.titles.get(commands.key(got["query"])) or title_case(got["query"])
                return {**got, "say": "", "parsed": True}
        found = None if self.no_rules else self.quick_search(text, apps, state.get('screen', ''))
        if found:
            return found
        quick = None if self.no_rules else self.quick_app(text, apps)
        if quick:
            lines = self.personas[pid].get("lines", {}).get("open_app", ["Opening {app}."])
            import random
            quick["say"] = random.choice(lines).format(app=quick["app"])
            return quick
        nav = None if self.no_rules else self.quick_nav(text)
        if nav:
            import random
            nav["say"] = random.choice(self.personas[pid].get("lines", {}).get("nav", ["Done."]))
            return nav
        schema = {
            "type": "object",
            "properties": {
                "action": {"enum": self.actions()},
                "app": {"enum": apps + [""]},
                "level": {"type": "integer", "minimum": 0, "maximum": 100},
                "query": {"type": "string", "maxLength": 60},
                "say": {"type": "string", "maxLength": 140},
            },
            "required": ["action"] if self.compact else ["action", "app", "level", "query", "say"],
        }
        history = self.history.setdefault(pid, [])
        name = self.personas[pid]["prompt"].split(":")[0]
        if self.compact:  # cached fixed prefix, no few-shot turns, no chat history (the recap carries context)
            messages = [{"role": "system", "content": self.prompt_compact(pid, apps, state)},
                        {"role": "user", "content": text}]
        else:
            messages = [{"role": "system", "content": self.prompt(pid, apps, state)}, *self.examples(pid),
                        *history[-2 * HISTORY:], {"role": "user", "content": text}]
        out = self._ask(messages, schema, 0.2 if self.compact else 0.5)
        last = self.timeline[-1][3].get("action", "") if self.timeline else ""
        if not_meant(out["action"], text, last):
            # A key or a jump for a sentence that is not one ("are you up?" -> up, 18 Dec; misheard "say my name"
            # -> seek and "full" -> select, 19 Dec): talk instead.
            log.info("%s for %r: chat instead", out["action"], text)
            if self.chat_model and self.compact:
                return {"action": "chat", "app": "", "level": 0, "query": "", "say": "", "chat_model": True}
            out = {**out, "action": "chat", "say": (self.personas[pid].get("lines", {}).get("none") or ["Say again?"])[0]}
        if out.get("chat_model"):
            return out
        said = out["say"].lower().strip(" .!?")
        if out["action"] == "chat" and any(said == r for r in self.recent):
            # Repeated line: ask again, hotter, with the stale lines banned.
            ban = "; ".join(self.recent[-6:])
            messages[0] = {"role": "system", "content": messages[0]["content"] +
                           f"\nReply as {name}, in a fresh way. Do not say any of these: {ban}."}
            out = self._ask(messages, schema, 0.9)
        if out["action"] == "chat":
            self.recent = (self.recent + [out["say"].lower().strip(" .!?")])[-8:]
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": json.dumps(out)}]
        return out

    def _post(self, path: str, body: dict, timeout: float = 20) -> dict:
        base = self.llm[:-3] if self.llm.endswith("/v1") else self.llm
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def _restore_prefix(self, messages: list[dict]) -> None:
        """Loads the saved cache of the prompt's fixed part (everything before "Persona:") into slot 0,
        saving it first if this prefix is new. Any failure just means a slower turn."""
        try:
            prompt = self._post("/apply-template", {"messages": messages})["prompt"]
            cut = prompt.find("Persona: ")
            if cut < 0:
                return
            prefix = prompt[:cut]
            import hashlib
            name = "prefix-" + hashlib.sha1(prefix.encode()).hexdigest()[:16] + ".bin"
            if name not in self._saved_prefixes:
                self._post("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True}, timeout=60)
                self._post("/slots/0?action=save", {"filename": name})
                self._saved_prefixes.add(name)
            self._post("/slots/0?action=restore", {"filename": name})
        except Exception as e:  # noqa: BLE001
            log.warning("prefix cache: %s", e)

    def _ask(self, messages: list[dict], schema: dict, temperature: float) -> dict:
        if self.prefix_cache and self.compact:
            self._restore_prefix(messages)
        if self.chat_model and self.compact:
            return self._ask_until_chat(messages, schema, temperature)
        body = {
            "model": "brain", "messages": messages, "temperature": temperature, "max_tokens": 120,
            "response_format": {"type": "json_schema", "json_schema": {"name": "turn", "schema": schema}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(f"{self.llm}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            out = json.loads(json.loads(r.read())["choices"][0]["message"]["content"])
        out = {"app": "", "level": 0, "query": "", "say": "", **out}  # compact answers leave keys out
        # The voice model cannot speak emoji or other symbols.
        out["say"] = re.sub(r"[^\w\s.,!?'-]", "", out["say"] or "").strip() or "Done."
        return out

    def _ask_until_chat(self, messages: list[dict], schema: dict, temperature: float) -> dict:
        """Streams the brain's answer and hangs up once it reads {"action": "chat": the chat model writes the
        reply, so the brain's own line (~20 tokens, ~0.5 s on a Pi 5) is never generated. Other actions are read
        to the end of the same stream (a second request would re-read the whole prompt on a hybrid model)."""
        body = {
            "model": "brain", "messages": messages, "temperature": temperature, "max_tokens": 120, "stream": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "turn", "schema": schema}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(f"{self.llm}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        text = ""
        with urllib.request.urlopen(req, timeout=20) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    text += json.loads(line[5:])["choices"][0]["delta"].get("content") or ""
                except (ValueError, KeyError, IndexError):
                    continue
                if re.match(r'\s*\{\s*"action"\s*:\s*"chat"', text):
                    return {"action": "chat", "app": "", "level": 0, "query": "", "say": "", "chat_model": True}
        out = {"app": "", "level": 0, "query": "", "say": "", **json.loads(text)}
        out["say"] = re.sub(r"[^\w\s.,!?'-]", "", out["say"] or "").strip() or "Done."
        return out


# D-pad moves, and the only words a sentence may have for the brain's move to count ("go up", "neeche do baar").
MOVES = {"up", "down", "left", "right"}
NAV_WORDS = MOVES | {"go", "move", "press", "scroll", "the", "one", "two", "three", "once", "twice", "times", "more",
                     "again", "please", "and", "then", "a", "bit", "little", "side", "focus", "upar", "neeche",
                     "niche", "baaye", "daaye", "aur", "ek", "do", "teen", "baar", "thoda", "karo", "kar", "jao", "ok",
                     "okay", "now", "wala", "wali", "waala", "button", "click", "pe", "par", "aage", "peeche", "piche",
                     "upper", "neecha", "daayein", "baayein", "daye", "baye", "menu", "list", "row", "bhar", "times",
                     "chaar", "char", "paanch", "panch", "chhe", "saat", "aath", "nau", "das", "four", "five", "six",
                     "seven", "eight", "nine", "ten"}
# Words that carry no meaning for these checks ("bhai jaldi 5 baar upar jao", "oye thoda sa neeche kar do").
FILLER = {"oye", "bhai", "yaar", "jaldi", "please", "plz", "pls", "kar", "karo", "kardo", "karde", "do", "de", "dena",
          "jao", "ja", "chalo", "thoda", "thodi", "sa", "si", "zara", "na", "bas", "ek", "baar", "bar", "aur", "and",
          "now", "abhi", "just", "hey", "ok", "okay", "arre", "acha", "achha", "the", "a", "to", "ko", "se", "pe"}
# Apps that take a title by name through an intent (SearchManager.QUERY = the title). Starfish plays the library
# match; Jellyfin opens its search with the results.
# select needs a word that means press or choose; seek needs a direction word, or a number or time word
# right after a seek ("for 10 minutes"). "One second" alone (misheard "good seeing you", 19 Dec) is not a seek.
# Volume and brightness changes need a word about sound or picture, a direction, or a number, or must follow a
# change of the same kind ("more"): "it's raining here" once turned the volume down (19 Dec).
_DIRECTION = {"increase", "decrease", "raise", "lower", "up", "down", "more", "less", "high", "higher", "low", "lower",
              "kam", "badha", "badhao", "badhai", "zyada", "jyada", "thoda", "aur", "max", "maximum", "min", "minimum",
              "full", "half", "crank", "turn", "bit", "little", "percent", "badao", "bada", "badhayein", "badhaiye",
              "choti", "chhoti", "chota", "chhota", "kum", "ghatao", "ghata"}
_SOUND = {"volume", "sound", "awaaz", "aawaz", "awaz", "loud", "louder", "quiet", "quieter", "hear", "soft", "softer",
          "noise", "deafening", "audio", "speaker", "ears", "bass", "tez", "sunai", "sunayi", "sun", "dheere", "dhire",
          "dheema", "shor", "zor", "kaan", "avaz", "aawaaz", "awaaj", "awaj", "dheemi", "dheema", "halki", "halka",
          "shant", "noisy", "suna", "sunai", "bajao", "music", "gaana", "gana"}
_PICTURE = {"brightness", "bright", "brighter", "dim", "dimmer", "dark", "darker", "light", "screen", "picture", "roshni",
            "chamak", "see", "blinding", "glare", "tightness", "display", "eyes", "andhera", "dikh", "dikhai", "ujala"}
LEVEL_WORDS = {"volume_up": _SOUND | _DIRECTION, "volume_down": _SOUND | _DIRECTION,
               "brightness_up": _PICTURE | _DIRECTION, "brightness_down": _PICTURE | _DIRECTION}
SEEK_DIR = {"forward", "forwards", "back", "backward", "backwards", "rewind", "skip", "ahead", "aage", "peeche",
            "piche", "jump", "fast", "wapas", "vapas", "reverse"}
SELECT_WORDS = {"select", "ok", "okay", "click", "choose", "enter", "press", "open", "chala", "chalao", "isko", "ye",
                "yeh", "wala", "wali", "this", "that", "dabao", "daba", "play", "kholo", "khol", "ise", "use", "screen",
                "clicker", "button", "confirm", "confirmation", "selection", "haan", "yahi", "yehi"}
SEEK_WORDS = {"minute", "minutes", "min", "mins", "second", "seconds", "sec", "secs", "hour", "forward", "back",
              "backward", "rewind", "skip", "ahead", "aage", "peeche", "piche", "jump", "fast", "half", "one", "two",
              "three", "four", "five", "ten", "fifteen", "twenty", "thirty", "ek", "do", "teen", "char", "paanch", "das"}
TITLE_INTENTS = {"Starfish": "dev.starfish.tv.action.PLAY", "Jellyfin": "android.intent.action.SEARCH"}
# Apps whose search page opens from a link; the rest are searched by finding their Search button.
# Search pages that open straight from a link (checked on a Google TV, 2026-12-12). Apps drawing their own UI
# (Netflix, Prime) expose no Search button to accessibility, so a link is the only way in.
SEARCH_LINKS = {"JioHotstar": "https://www.hotstar.com/in/explore?search_query={q}",
                "Netflix": "nflx://www.netflix.com/search?q={q}",
                "Prime Video": "https://app.primevideo.com/search?phrase={q}",
                "Sony LIV": "https://www.sonyliv.com/search?q={q}"}
TYPE_AFTER_LINK = {"JioHotstar"}  # its link opens the search page without filling the box


def snippet(results: list[dict]) -> str:
    """The first clean sentence of the top results (4 to 30 words), without a leading date ("Oct 19, 2026 ...",
    "5 hours ago ...") or symbols the voice cannot read. "" if none has one."""
    for r in results[:3]:
        t = re.sub(r"\s+", " ", r.get("content") or "").strip()
        t = re.sub(r"^(?:\w{3,9}\.? \d{1,2}, \d{4}|\d+ (?:seconds?|minutes?|hours?|days?|weeks?) ago)\s*(?:\.\.\.|…|·|-)?\s*",
                   "", t)
        t = re.split(r"(?<=[a-z0-9)][.!?])\s", t)[0]
        t = re.sub(r"[^\w\s.,!?'%-]", "", t).strip(" .,-")
        words = t.split()
        if len(words) >= 4 and "..." not in t:
            return " ".join(words[:30]).rstrip(".,") + "."
    return ""


def web_search(base: str, query: str) -> list[dict]:
    """Top results from the SearXNG instance (JSON API): title, content, url. Named engines: SearXNG's default set
    returned nothing on 20 Dec (DuckDuckGo asked for a CAPTCHA, Google CSE was rate-limited); Brave and Yahoo answered."""
    url = f"{base.rstrip('/')}/search?" + urllib.parse.urlencode({"q": query, "format": "json", "language": "en",
                                                                   "engines": SEARCH_ENGINES})
    with urllib.request.urlopen(url, timeout=6) as r:
        return json.loads(r.read()).get("results", [])[:5]


def screen_nodes(host: str) -> list[dict]:
    """Visible UI elements of the TV screen: text, description, class and centre point."""
    import xml.etree.ElementTree as ET
    xml = tv.shell(host, "uiautomator dump /sdcard/tvvoice-ui.xml >/dev/null 2>&1; cat /sdcard/tvvoice-ui.xml")
    start = xml.find("<?xml")
    if start < 0:
        return []
    nodes = []
    for n in ET.fromstring(xml[start:]).iter("node"):
        m = re.findall(r"\d+", n.get("bounds", ""))
        if len(m) == 4:
            x1, y1, x2, y2 = map(int, m)
            nodes.append({"text": n.get("text", ""), "desc": n.get("content-desc", ""), "cls": n.get("class", ""),
                          "x": (x1 + x2) // 2, "y": (y1 + y2) // 2})
    return nodes


def wait_for(host: str, match, tries: int = 4) -> dict | None:
    for _ in range(tries):
        for n in screen_nodes(host):
            if match(n):
                return n
        time.sleep(0.7)
    return None


def search_in_app(host: str, app: str, pkg: str, query: str) -> None:
    """Opens the app's search page, types the query into its search box and closes the keyboard."""
    if app in SEARCH_LINKS:
        link = SEARCH_LINKS[app].format(q=urllib.parse.quote(query))
        tv.shell(host, f"am start -a android.intent.action.VIEW -d '{link}' {pkg}")
    else:
        tv.shell(host, f"monkey -p {pkg} -c android.intent.category.LEANBACK_LAUNCHER 1")
        time.sleep(2)
        button = wait_for(host, lambda n: "EditText" not in n["cls"] and
                          re.fullmatch(r"search", (n["text"] or n["desc"]).strip(), re.I) is not None, tries=6)
        if not button:
            log.warning("no Search button found in %s", app)
            return
        tv.shell(host, f"input tap {button['x']} {button['y']}")
    box = wait_for(host, lambda n: "EditText" in n["cls"])
    if not box:
        log.warning("no search box found in %s", app)
        return
    typed = re.sub(r"[^A-Za-z0-9 ]", "", query).strip().replace(" ", "%s")
    tv.shell(host, f"input tap {box['x']} {box['y']}; sleep 0.5; input text '{typed}'; sleep 1; input keyevent KEYCODE_BACK")


def act(host: str, decision: dict, apps: dict[str, str], state: dict) -> None:
    a = decision["action"]
    try:
        if a == "search" and decision.get("query") and decision.get("app") in ("YouTube", "", None):
            q = urllib.parse.quote(decision["query"])
            tv.shell(host, f"am start -a android.intent.action.VIEW -d 'https://www.youtube.com/results?search_query={q}' "
                           "com.google.android.youtube.tv")
        elif a == "search" and decision.get("query") and decision.get("app") in apps:
            search_in_app(host, decision["app"], apps[decision["app"]], decision["query"])
        elif a in ("open_app", "search") and decision.get("app") in apps:
            tv.shell(host, f"monkey -p {apps[decision['app']]} -c android.intent.category.LEANBACK_LAUNCHER 1")
        elif a in ("volume_up", "volume_down"):
            now = state["volume"] if state["volume"] is not None else tv.current_volume(host)
            tv.shell(host, f"{VOLUME} --set {max(0, min(100, now + (5 if a == 'volume_up' else -5)))}")
        elif a == "volume_set":
            tv.shell(host, f"{VOLUME} --set {int(decision['level'])}")
        elif a in ("mute", "unmute"):
            tv.shell(host, f"{VOLUME} --adj {a}")
        elif a in ("pause", "play"):
            tv.shell(host, f"input keyevent KEYCODE_MEDIA_{a.upper()}")
        elif a == "select":
            tv.shell(host, "input keyevent KEYCODE_DPAD_CENTER")
        elif a in ("up", "down", "left", "right"):
            n = max(1, min(10, int(decision.get("level") or 1)))
            tv.shell(host, " ; ".join([f"input keyevent KEYCODE_DPAD_{a.upper()}"] * n))
        elif a in ("home", "back"):
            tv.shell(host, f"input keyevent KEYCODE_{a.upper()}")
        elif a == "power_off":
            tv.shell(host, "input keyevent KEYCODE_SLEEP")
    except Exception:
        log.exception("action %s failed", a)


# Whisper's usual guesses on silence or noise, compared lowercased without punctuation.
NOISE_TEXT = {"thank you", "thanks for watching", "you", "bye", "okay", "thank you so much",
              "ill see you next time", "see you next time", "thanks for watching see you next time",
              "please subscribe", "subscribe", "bye bye", "thank you for watching"}


def is_noise(text: str) -> bool:
    # Sound tags such as "(keyboard clicking)" or "[MUSIC]" are what Whisper writes for non-speech.
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]|\*[^*]*\*|♪", " ", text)
    return re.sub(r"[^a-z ]", "", text.lower()).strip() in NOISE_TEXT or not text.strip(" .!?")




# ---- Actions for the TV app to execute (no adb from the server; see docs/specs/app-actions.md) ----

def apps_from_state(tv_state: dict) -> dict[str, str]:
    """Label -> package for the apps the TV app reported, named like the prompt names them."""
    out = {}
    for a in tv_state.get("apps", []):
        pkg = a.get("package", "")
        label = APP_NAMES.get(pkg) or a.get("label") or pkg
        if pkg:
            out[label] = pkg
    return out


def plan_actions(d: dict, apps: dict[str, str]) -> list[dict]:
    """The brain's decision as a list of actions the TV app understands."""
    a, app, q = d.get("action"), d.get("app") or "", (d.get("query") or "").strip()
    level = int(d.get("level") or 0)
    pkg = apps.get(app, "")
    if a == "open_app" and pkg:
        return [{"type": "open_app", "package": pkg}]
    if a == "search" and q:
        if app in ("", "YouTube"):
            return [{"type": "open_url", "package": "com.google.android.youtube.tv",
                     "url": "https://www.youtube.com/results?search_query=" + urllib.parse.quote(q)}]
        if app in TITLE_INTENTS and pkg:
            return [{"type": "play_title", "package": pkg, "action": TITLE_INTENTS[app], "query": q}]
        if app in SEARCH_LINKS and pkg:
            link = [{"type": "open_url", "package": pkg, "url": SEARCH_LINKS[app].format(q=urllib.parse.quote(q))}]
            return link + ([{"type": "type_text", "text": q, "package": pkg}] if app in TYPE_AFTER_LINK else [])
        if pkg:
            return [{"type": "open_app", "package": pkg}, {"type": "click_text", "text": "Search", "package": pkg},
                    {"type": "type_text", "text": q, "package": pkg}]
        return []
    if a in ("volume_up", "volume_down"):
        return [{"type": "volume", "delta": 5 if a == "volume_up" else -5}]
    if a == "volume_set":
        return [{"type": "volume", "set": max(0, min(100, level))}]
    if a in ("mute", "unmute"):
        return [{"type": "mute", "on": a == "mute"}]
    if a in ("pause", "play", "stop", "next", "previous"):
        return [{"type": "media", "key": a}]
    if a == "skip_intro":
        return [{"type": "click_text", "text": "Skip", "package": ""}]
    if a == "seek" and level:
        return [{"type": "seek", "by_s": max(-36000, min(36000, level)), "play": q.lower() == "play"}]
    if a == "seek_to":
        return [{"type": "seek", "to_s": max(0, min(36000, level)), "play": q.lower() == "play"}]
    if a in ("select", "up", "down", "left", "right"):
        return [{"type": "key", "key": a, "repeat": 1 if a == "select" else max(1, min(10, level or 1))}]
    if a in ("home", "back"):
        return [{"type": "key", "key": a, "repeat": 1}]
    if a == "power_off":
        return [{"type": "power", "off": True}]
    if a in ("brightness_up", "brightness_down"):
        # 20% a step: 10 of 50 on the Sony backlight. 10% (5 of 50) went 0 -> 5 on Netflix, 18 Dec, too small to see.
        return [{"type": "picture", "brightness": {"delta": 20 if a == "brightness_up" else -20}}]
    if a == "brightness_set":
        return [{"type": "picture", "brightness": {"set": max(0, min(100, level))}}]
    if a == "picture_mode" and q:
        return [{"type": "picture", "mode": q}]
    return []  # chat, web_search and home tools run on the server or need no TV action
