"""Fixed TV commands parsed in code, in microseconds, before the LLM.

Strict on purpose: the whole sentence must be a known command form ("volume kam karo", "3 baar neeche",
"Netflix kholo", "play Dune on Prime"). Anything else, even one unknown word, returns None and goes to the
LLM. Precision matters more than coverage: a miss costs ~1 s of LLM time, a wrong action costs the user.
Scored by tools/eval_commands.py on the gold set (data/brain/gold.tsv): every accepted row must be right.
"""
import re

UP = r"(?:up|upar|oopar|upper)"
DOWN = r"(?:down|neeche|niche|nichey)"
LEFT = r"(?:left|peeche|piche|previous|pichla|pichle)"
RIGHT = r"(?:right|aage|next|agla|agle)"
GO = r"(?:\s+(?:jao|ja|karo|kar|chalo|move|go))?"
DO = r"(?:\s+(?:karo|kar|kar do|kardo|do|de|please|na))?"
NUM_WORDS = {"ek": 1, "one": 1, "once": 1, "do": 2, "two": 2, "twice": 2, "teen": 3, "three": 3, "char": 4,
             "chaar": 4, "four": 4, "paanch": 5, "panch": 5, "five": 5, "chhe": 6, "six": 6, "saat": 7,
             "seven": 7, "aath": 8, "eight": 8, "nau": 9, "nine": 9, "das": 10, "dus": 10, "ten": 10,
             "bees": 20, "twenty": 20, "tees": 30, "thirty": 30, "chalis": 40, "chalees": 40, "forty": 40,
             "pachas": 50, "fifty": 50, "saath": 60, "sixty": 60, "sattar": 70, "seventy": 70, "assi": 80,
             "eighty": 80, "nabbe": 90, "ninety": 90, "sau": 100, "hundred": 100, "pandrah": 15, "fifteen": 15,
             "pachees": 25, "twenty five": 25}
FILL = re.compile(r"^(?:please|plz|ok|okay|yaar|bhai|jaldi|zara|bas|abe|arre|arey|oye|hey|yo|tv)\s+|"
                  r"\s+(?:please|plz|yaar|bhai|na|jaldi|zara|now|abhi)$")
PLAY_VERB = r"(?:lagao|laga do|lagado|laga|chala do|chalao|chala|chalado|dikhao|dikha do|play karo|play kar do|play kar|play)"
GENERIC = set("kuch koi accha acchi achha achhi badhiya something good nice movie movies film films show shows song "
              "songs gaana gaane gane music video videos comedy funny romantic horror thriller action new naya nayi "
              "latest trending popular best it this that wo woh vo yeh ye isko usko".split())


def number(w: str | None) -> int | None:
    if w is None:
        return None
    if w.isdigit():
        return int(w)
    return NUM_WORDS.get(w)


def norm(text: str) -> str:
    t = re.sub(r"[^\w\s']", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(3):
        t2 = FILL.sub("", t).strip()
        if t2 == t:
            break
        t = t2
    return t


def key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def parse(text: str, apps: dict[str, list[str]], titles: set[str] = frozenset()) -> dict | None:
    """text: what was heard, persona name already removed. apps: label -> spoken names (lowercase).
    titles: known titles as key(title); "TITLE lagao" is taken only for these ("ac lagao" is not a title).
    Returns a decision {action, app, level, query} or None (not sure: ask the LLM)."""
    t = norm(text)
    if not t:
        return None
    d = lambda a, app="", level=0, query="": {"action": a, "app": app, "level": level, "query": query}  # noqa: E731

    # volume
    v = r"(?:volume|awaaz|aawaz|awaz|sound)"
    if re.fullmatch(rf"(?:{v}\s+(?:up|badha|badhao|badha do|badhado|increase|zyada|tez)|(?:increase|raise)(?: the)? {v}|"
                    rf"turn (?:it|the {v}) up|{v} badhao|louder){DO}", t):
        return d("volume_up")
    if re.fullmatch(rf"(?:{v}\s+(?:down|kam|kam kar|kam karo|kam kardo|kam kar do|ghatao|ghata do|decrease|reduce|dheere)|"
                    rf"(?:decrease|reduce|lower)(?: the)? {v}|turn (?:it|the {v}) down|{v} kam){DO}", t):
        return d("volume_down")
    m = re.fullmatch(rf"(?:set )?{v}(?: to)? (\d{{1,3}}|\w+)(?: (?:pe|par|par|percent))?(?: (?:karo|kar|kar do|kardo|rakho|rakh|set karo))?", t)
    if m and number(m.group(1)) is not None and 0 <= number(m.group(1)) <= 100:
        return d("volume_set", level=number(m.group(1)))
    if re.fullmatch(r"(?:mute|chup)(?: (?:karo|kar|kar do|ho jao|raho))?|mute the tv", t):
        return d("mute")
    if re.fullmatch(r"unmute(?: (?:karo|kar|kar do))?", t):
        return d("unmute")

    # moves
    for action, word in (("up", UP), ("down", DOWN), ("left", LEFT), ("right", RIGHT)):
        m = (re.fullmatch(rf"(?:(\w+) (?:baar|bar|times|time|dafa) )?{word}{GO}", t)
             or re.fullmatch(rf"{word} (\w+) (?:baar|bar|times){GO}", t) or re.fullmatch(rf"(?:go|move) {word}", t))
        if m:
            g = m.group(1) if m.lastindex else None
            n = number(g) if g else 1
            if n is None or not 1 <= n <= 20:
                return None
            return d(action, level=n)
    if re.fullmatch(r"(?:click|select|ok|enter)(?: (?:karo|kar|kar do|isko|it|this))*|(?:ok )?dabao|ok press karo|isko chala(?:o| do)?", t):
        return d("select", level=1)

    # playback
    if re.fullmatch(r"pause(?: (?:karo|kar|kar do|it|the video))?|ruko|ruk jao|ek minute ruko|stop it|hold on", t):
        return d("pause")
    if re.fullmatch(r"resume|play karo|chalu karo|chalu kar|continue(?: playing)?|play(?: it)? again|unpause", t):
        return d("play")
    if re.fullmatch(r"(?:go )?home(?: (?:pe|par) (?:jao|chalo)| jao| screen)?|home screen (?:pe|par) jao", t):
        return d("home")
    if re.fullmatch(r"(?:go )?back(?: jao| karo)?|wapas(?: jao| chalo)?|peeche jao wapas", t):
        return d("back")

    # apps and titles
    names = sorted(((n, a) for a, ns in apps.items() for n in ns), key=lambda x: -len(x[0]))
    open_verb = r"(?:open|launch|start|go to|kholo|khol do|khol|kholdo|chalao|chala do|chala|lagao|laga do|on karo|on kar|open karo|open kar|pe chalo|par chalo)"
    for n, label in names:
        if re.fullmatch(rf"(?:(?:open|launch|start|go to) )?{re.escape(n)}(?: {open_verb})?", t):
            return d("open_app", app=label)
    # play TITLE [on APP] / APP pe TITLE lagao / TITLE [APP pe] lagao
    app, rest = "", t
    for n, label in names:
        m = re.search(rf"\b(?:on|in|pe|par|mein|me) {re.escape(n)}\b|\b{re.escape(n)} (?:pe|par|mein|me)\b", rest)
        if m:
            app, rest = label, (rest[:m.start()] + " " + rest[m.end():]).strip()
            break
    rest = re.sub(r"\s+", " ", rest)
    m = re.fullmatch(rf"(?:play|put on|watch) (.+?)(?: (?:{PLAY_VERB}))?", rest)
    if not m:  # Hindi order: only a known title ("ac lagao", "timer lagao" are not titles)
        m = re.fullmatch(rf"(.+?) {PLAY_VERB}", rest)
        if m and key(re.sub(r"^(?:the )?(?:movie|show|series|film) ", "", m.group(1))) not in titles:
            m = None
    if m:
        title = m.group(1).strip()
        title = re.sub(rf"^(?:{PLAY_VERB}) |^(?:the )?(?:movie|show|series|film) ", "", title).strip()
        words = title.split()
        if words and not all(w in GENERIC for w in words) and len(words) <= 7 and not re.search(
                r"\b(?:trailer|songs?|gaane?|music|highlights|news|live|cartoons?|not|nahi|mat|ac|fan|pankha|lights?|"
                r"timer|mode|subtitles?|brightness|roshni|volume|awaaz)\b", title):
            return d("search", app=app, query=title)
    return None
