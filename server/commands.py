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
# Words said to the character, not part of a title ("play it dude", "play Inception bro").
VOCATIVE = re.compile(r"(?:\s+(?:dude|bro|man|yaar|bhai|buddy|boss|please|now|then))+$")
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


# Negation (English and Hindi): the parser leaves these to the model. Not "na": "chala na" means "do play it".
NEGATION = re.compile(r"\b(?:not|don'?t|do not|dont|never|mat|nahi|nahin|nai|band mat|why (?:are|did) you)\b")
UNIT = {"second": 1, "seconds": 1, "sec": 1, "secs": 1, "s": 1, "minute": 60, "minutes": 60, "min": 60, "mins": 60,
        "minat": 60, "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600, "ghanta": 3600, "ghante": 3600}
DURATION = r"((?:(?:\d{1,3}|\w+) (?:hours?|hrs?|ghant[ae]|minutes?|mins?|minat|seconds?|secs?|s)\s*(?:and\s*)?)+)"
FWD = r"(?:skip ahead|skip forward|seek forward|seek ahead|fast forward|jump ahead|go ahead|move ahead|aage karo|aage badhao|forward|skip|seek|aage|ahead|badhao)"
BACK = r"(?:back|go back|seek back|rewind|peeche|piche|pichhe|jump back|move back|peeche karo|wapas)"
THEN_PLAY = r"(?:\s+(?:and|then|aur|phir)\s+(?:then\s+)?(?:play|resume|chalao|chala do|play karo))"


def duration(text: str) -> int | None:
    """Seconds in "1 hour 5 minutes", "das minute", "30 sec"; None if a number is not understood."""
    total = 0
    for n, u in re.findall(r"(\d{1,3}|\w+) (hours?|hrs?|ghant[ae]|minutes?|mins?|minat|seconds?|secs?|s)\b", text):
        k = number(n)
        if k is None:
            return None
        total += k * UNIT.get(u, UNIT.get(u.rstrip("s"), 60))
    return total or None


def seek(t: str) -> tuple[str, int, bool] | None:
    """("seek", signed seconds, then_play) or ("seek_to", seconds, then_play) for a seek request, else None."""
    play = bool(re.search(THEN_PLAY + r"$", t))
    t = re.sub(THEN_PLAY + r"$", "", t).strip()
    t = re.sub(r"^(?:please |can you |video |movie )|(?: please| karo| kar do| kardo| do)$", "", t).strip()
    if re.fullmatch(r"(?:start|play|chalao|restart)? ?(?:it |this )?(?:from|over from)? ?(?:the )?(?:beginning|start|shuru se)"
                    r"(?: (?:chalao|karo|se))?|shuru se(?: chalao| karo| lagao)?|restart(?: it| the (?:movie|video|episode))?", t):
        return ("seek_to", 0, True)
    m = (re.fullmatch(rf"(?:{FWD}) (?:by )?{DURATION}(?: {FWD})?", t) or re.fullmatch(rf"{DURATION} (?:{FWD})", t))
    if m:
        s = duration(m.group(1))
        return ("seek", s, play) if s else None
    m = (re.fullmatch(rf"(?:{BACK}) (?:by )?{DURATION}(?: {BACK})?", t) or re.fullmatch(rf"{DURATION} (?:{BACK})", t))
    if m:
        s = duration(m.group(1))
        return ("seek", -s, play) if s else None
    m = re.fullmatch(rf"(?:go to|jump to|seek to|skip to|move to|le jao|pe jao|par jao) {DURATION}(?: (?:pe|par|mark))?"
                     rf"|{DURATION} (?:pe|par) (?:le jao|jao|chalo)", t)
    if m:
        s = duration(m.group(1) or m.group(2))
        return ("seek_to", s, play) if s is not None else None
    return None


# "play the one you suggested", "the second one", "what you recommended", "wahi wala": the title is something said
# earlier, which only the model knows (20 Dec: the parser searched for "the one you suggested").
REFERS_BACK = re.compile(r"\b(?:you|u)\b.*\b(?:suggest|recommend|mention|said|told)\w*|\b(?:suggest|recommend)\w*\b|"
                         r"\b(?:first|second|third|last|other|previous|pehl[aie]|dusr[aie]|teesr[aie]|aakhri)\s+"
                         r"(?:one|wala|wali|wale|movie|show|title)\b|\b(?:the|this|that) one\b|\b(?:wahi|woh|vo)\b")


def parse(text: str, apps: dict[str, list[str]], titles: set[str] = frozenset()) -> dict | None:
    """text: what was heard, persona name already removed. apps: label -> spoken names (lowercase).
    titles: known titles as key(title); "TITLE lagao" is taken only for these ("ac lagao" is not a title).
    Returns a decision {action, app, level, query} or None (not sure: ask the LLM)."""
    t = norm(text)
    if not t or NEGATION.search(t):  # "not on YouTube", "netflix mat kholo": never act on a negated command here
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
    # "bahut tez hai", "too loud": the whole sentence only ("bahut tez baarish ho rahi hai" is weather, not volume)
    if re.fullmatch(rf"(?:{v} |it'?s |it is |this is )?(?:bahut|bohot|bahot|boht|bohat|too|way too|so) (?:tez|loud)"
                    rf"(?: (?:hai|he|h|ho gaya|ho gayi|ho gai))?", t):
        return d("volume_down")
    m = re.fullmatch(rf"(?:set )?{v}(?: to)? (\d{{1,3}}|\w+)(?: (?:pe|par|par|percent))?(?: (?:karo|kar|kar do|kardo|rakho|rakh|set karo))?", t)
    if m and number(m.group(1)) is not None and 0 <= number(m.group(1)) <= 100:
        return d("volume_set", level=number(m.group(1)))
    if re.fullmatch(r"(?:mute|chup)(?: (?:karo|kar|kar do|ho jao|raho))?|mute the tv", t):
        return d("mute")
    if re.fullmatch(rf"unmute(?: (?:karo|kar|kar do))?|{v} wapas(?: (?:la|lao|laao|le aao|karo|kar do|do))?|"
                    rf"(?:bring (?:the |back the )?)?(?:sound|volume|audio) back(?: on)?", t):
        return d("unmute")

    # picture
    br = r"(?:brightness|roshni|light|screen brightness)"
    if re.fullmatch(rf"(?:{br}\s+(?:up|badhao|badha do|zyada|increase)|(?:increase|raise)(?: the)? {br}|brighter){DO}", t):
        return d("brightness_up")
    if re.fullmatch(rf"(?:{br}\s+(?:down|kam|kam karo|kam kar do|ghatao|decrease|reduce)|(?:decrease|reduce|lower)(?: the)? {br}|"
                    rf"darker|dim(?: the)?(?: screen)?){DO}", t):
        return d("brightness_down")
    m = re.fullmatch(rf"(?:set )?{br}(?: to)? (\d{{1,3}}|\w+)(?: (?:pe|par|percent))?(?: (?:karo|kar|kar do|rakho|set karo))?", t)
    if m and number(m.group(1)) is not None and 0 <= number(m.group(1)) <= 100:
        return d("brightness_set", level=number(m.group(1)))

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
    if re.fullmatch(r"(?:click|select|ok|enter)(?: (?:karo|kar|kar do|isko|it|this))*|(?:ok )?dabao|ok press karo|isko chala(?:o| do)?|"
                    r"(?:ise|isse|isey|isko|isku|ye|yeh) (?:kholo|khol do|kholdo|khol|open karo|open kar do|open kar)", t):
        return d("select", level=1)

    # playback: seek ("skip 10 minutes", "30 second peeche", "go to 1 hour 5 minutes", "start from the beginning")
    sk = seek(t)
    if sk:
        return d(sk[0], level=sk[1], query="play" if sk[2] else "")
    if re.fullmatch(r"(?:play |put on |put |start |go to |chalao |lagao )?(?:the )?(?:next|agla|agli) (?:episode|ep|part|song|track|video)"
                    r"(?: (?:chalao|lagao|play karo|karo|please))?|skip (?:this )?(?:episode|song|track)|next(?: one)?", t):
        return d("next")
    if re.fullmatch(r"(?:play |go to )?(?:the )?(?:previous|pichla|pichli|pichle|last) (?:episode|ep|part|song|track|video)"
                    r"(?: (?:chalao|lagao|play karo|karo|please|pe jao|par jao|pe chalo|par chalo))?", t):
        return d("previous")
    # bare "forward" / "fast forward": one remote-style skip of 10 s (with a duration it is caught by seek() above)
    if re.fullmatch(r"(?:fast )?forward(?: (?:karo|kar|kar do|it))?", t):
        return d("seek", level=10)
    if re.fullmatch(r"stop(?: (?:playing|the video|the movie|karo|kar do))?|band karo video", t):
        return d("stop")
    if re.fullmatch(r"skip (?:the )?(?:intro|recap|credits|opening)(?: (?:karo|please))?|intro skip karo", t):
        return d("skip_intro")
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
        bare = VOCATIVE.sub("", title).strip()
        if bare != title and (not bare or all(w in GENERIC for w in bare.split()) or key(bare) in titles):
            title = bare  # "it dude" -> "it" (the suggestion: the model's turn); "inception bro" -> "inception"
        words = title.split()
        if words and not all(w in GENERIC for w in words) and len(words) <= 7 and not REFERS_BACK.search(title) \
                and not re.search(
                r"\b(?:trailer|songs?|gaane?|music|highlights|news|live|cartoons?|not|nahi|mat|ac|fan|pankha|lights?|"
                r"timer|mode|subtitles?|brightness|roshni|volume|awaaz)\b", title):
            return d("search", app=app, query=title)
    return None


# The answer to "it's on <service>, which needs a subscription: open it anyway?" (20 Dec). Whole-utterance only:
# "yes but play something else" is a new request, so the offer lapses and the turn goes on as usual.
YES = re.compile(r"(?:(?:yes|yeah|yep|yup|ya|haan|han|ha|haa|ji|ji haan|sure|ok|okay|alright|theek hai|thik hai|fine)"
                 r"(?: (?:please|sure|go ahead|do it|open it|bro|man|dude|yaar|bhai|kar do|karo|chalo))*"
                 r"|go ahead|do it|go for it|why not|open it|open it anyway|play it|play it anyway|chalo|kar do|"
                 r"khol do|kholo|chala do|chalao|haan kar do|haan khol do|haan chalao|yes open it|yes play it)")
NO = re.compile(r"(?:no|nah|nope|nahi|nahin|na|nai|no thanks|no thank you|leave it|rehne do|chhodo|chodo|skip it|"
                r"forget it|never mind|nevermind|don't|dont|mat karo|nahi rehne do|no leave it|nah leave it)"
                r"(?: (?:bro|man|dude|yaar|bhai))?")


def answer(text: str) -> str:
    """"yes", "no", or "" (not an answer) for a reply to an offer."""
    t = norm(text)
    return "yes" if YES.fullmatch(t) else "no" if NO.fullmatch(t) else ""


# A plain greeting, nothing else (20 Dec: "Hey <name>, what's going on" got the model's "Good evening. What do you
# need?" in the Piper voice, rushed and garbled; each character has greetings in its real recorded voice).
_TAG = r"(?: (?:bro|man|dude|yaar|bhai|buddy|there|sir))*"
_HELLO = rf"(?:hi|hello|hey|hey there|yo|oye|namaste|hola|good (?:morning|afternoon|evening)){_TAG}"
_HOW = (r"(?:what'?s up|whats up|wassup|sup|what'?s going on|whats going on|what is going on|what'?s happening|"
        r"how are you(?: doing)?|how are u|how'?s it going|how you doing|how have you been|kya haal hai|kya haal|"
        r"kaise ho|kaisa hai|kya chal raha hai|sab badhiya)" + _TAG)
HELLO_ONLY = re.compile(rf"{_HELLO}(?: {_HELLO})*")
HOW_ARE_YOU = re.compile(rf"(?:{_HELLO} )*{_HOW}")


def greeting(text: str) -> str:
    """"hello" for a bare greeting, "how" for "what's up" / "how are you" (with or without a hello), else ""."""
    t = norm(text)
    return "how" if HOW_ARE_YOU.fullmatch(t) else "hello" if HELLO_ONLY.fullmatch(t) else ""


# Asking for a recommendation (20 Dec: "recommend something" should not get the first title that comes to mind;
# the character asks what the user is in the mood for, and the answer picks the genre).
_PICK_ASK = re.compile(r"\b(?:recommend|suggest|recommendation|suggestion)\b|what (?:should|can|do) (?:i|we) watch|"
                       r"what to watch|anything good|something good|kuch (?:accha|achha|acha|badhiya)|"
                       r"(?:show|give) me something|find (?:me|us) something|i'?m bored|bore ho")
_PICK_MORE = re.compile(r"(?:(?:now|ok|okay|hmm|alright|then|so|and|but|nah|no|nope|naah|uh|um|i|want|wanna|give|"
                        r"show|me|let's|try|watch|to|maybe) )*"
                        r"(?:(?:something|anything|suggest something|recommend something|find something)? ?"
                        r"(?:else|different|other)|another(?: one)?|one more|next|aur koi|kuch aur|dusra|doosra|"
                        r"(?:nah|no|nope)(?: \w+)?)")
_PICK_BACK = re.compile(r"\b(?:suggested|recommended|said|told|did you|was it|what was|again|repeat)\b")
GENRES = {
    "comedy": r"comed\w*|funny|laugh\w*|light|lighthearted|hilarious|fun|hasi|hasna|mazedar|mazedaar|silly",
    "action": r"action|fight\w*|explosions?|adrenaline|mar ?dhaad|maar ?dhaad",
    "thriller": r"thrill\w*|suspense\w*|tense|edge of (?:my|the) seat|twist\w*",
    "crime": r"crime|gangsters?|mafia|mob|heists?|cops?|criminal",
    "scifi": r"sci ?fi|science fiction|space|future|futuristic|aliens?|robots?",
    "horror": r"horror|scary|scare\w*|ghosts?|creepy|darr?|darawni|darawna|bhoot\w*",
    "romance": r"romance|romantic|love|date night|rom ?com",
    "drama": r"drama|emotional|serious|inspir\w*|deep|cry|sad",
    "adventure": r"adventure\w*|epic|quest",
    "animation": r"animat\w*|cartoons?|pixar|disney|kids?|family|children",
    "fantasy": r"fantasy|magic\w*|dragons?|wizards?",
    "mystery": r"myster\w*|whodunn?its?|detective\w*|murder",
    "war": r"war",
}
_GENRE = {g: re.compile(rf"\b(?:{p})\b") for g, p in GENRES.items()}
_FEEL_GOOD = re.compile(r"\bfeel ?good\b|\bhappy\b|\bchill\w*\b|\brelax\w*\b|\bcasual\b")
_ANY = re.compile(r"\b(?:anything|whatever|surprise me|you (?:pick|choose|decide)|your (?:choice|call|pick)|up to you|"
                  r"kuch bhi|koi bhi|doesn'?t matter|don'?t care|no idea|i don'?t know|dunno|any)\b")


def moods(text: str) -> list[str]:
    """The genres a line asks for ("something funny" -> ["comedy"]); ["any"] for "surprise me"; [] for none."""
    t = norm(text)
    got = [g for g, rx in _GENRE.items() if rx.search(t)]
    if _FEEL_GOOD.search(t):
        got += [g for g in ("comedy", "animation", "romance") if g not in got]
    if not got and _ANY.search(t):
        return ["any"]
    return got


def pick_ask(text: str) -> str:
    """"new": a fresh ask for a recommendation; "more": another one ("something else", "nah, next");
    "" otherwise (including questions about the last pick: "what did you suggest?")."""
    t = norm(text)
    if _PICK_BACK.search(t) or re.search(r"\b(?:play|open|put on|chalao|lagao|thanks|thank you|stop|enough|"
                                         r"leave it|rehne do|never mind|forget it)\b", t):
        return ""
    if _PICK_MORE.fullmatch(t) or (re.search(r"\b(?:else|another|different|aur|dusra)\b", t) and _PICK_ASK.search(t)):
        return "more"
    return "new" if _PICK_ASK.search(t) else ""


# "Tell me a joke": the character's recorded jokes, dealt from a shuffled deck (20 Dec). A joke about a topic
# ("a joke about cricket") is left to the model, which can write one.
_JOKE = re.compile(r"\b(?:jokes?|chutkul\w*|make me laugh|make us laugh|something funny|kuch funny|crack me up|"
                   r"funny (?:baat|bolo|sunao)|hasa do|hasao)\b")
_JOKE_NOT = re.compile(r"\b(?:about|on|movie|movies|film|films|show|shows|watch|play|recommend|suggest|series|video|"
                       r"videos|youtube|search|open)\b")
_JOKE_MORE = re.compile(r"(?:(?:ha|haha|hahaha|lol|nice|good one|ok|okay|that's funny|that was funny|lmao) )*"
                        r"(?:another(?: one)?|one more|again|aur ek|ek aur|more|tell me another(?: one)?|next)")


def joke(text: str, after_joke: bool = False) -> bool:
    """True for a plain ask for a joke; with `after_joke`, also "another one" / "one more"."""
    t = norm(text)
    if _JOKE.search(t) and not _JOKE_NOT.search(t):
        return True
    return after_joke and bool(_JOKE_MORE.fullmatch(t))
