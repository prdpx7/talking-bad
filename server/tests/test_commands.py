"""Run from the repo root: python3 server/tests/test_commands.py
Fast parser: a "play" whose title refers back to something said earlier goes to the model (20 Dec).
Short stateless commands the one-model brain missed on the bench (20 Dec), and their negations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from commands import answer, greeting, joke, moods, key, parse, pick_ask  # noqa: E402

APPS = {"Netflix": ["netflix"], "YouTube": ["youtube"]}
TO_MODEL = ["play the one you suggested", "play what you recommended", "play the second one", "teesri wali chala do",
            "play the movie you just recommended", "not on youtube", "netflix mat kholo",
            # short commands: negated, or longer sentences that only share words
            "ise mat kholo", "ise nahi kholo", "bahut tez nahi hai", "bahut tez baarish ho rahi hai",
            "bahut tez hai yeh gaana", "wo bahut tez bhaagta hai", "forward mat karo", "don't forward",
            "forward this to my friend", "forward 10", "awaaz wapas mat la", "pichle episode mein kya hua tha",
            "awaaz tez hai", "tez", "kholo",
            # "play it" with a word to the character after it (20 Dec: "play it dude" searched "It Dude")
            "play it dude", "play that bro", "play it man please", "play this one yaar"]
ACTION = {"ise kholo": ("select", 1), "isko kholo": ("select", 1), "ise khol do": ("select", 1),
          "isko open karo": ("select", 1), "pichle episode pe jao": ("previous", 0),
          "pichla episode lagao": ("previous", 0), "awaaz wapas la": ("unmute", 0), "awaaz wapas lao": ("unmute", 0),
          "sound back on": ("unmute", 0), "bahut tez hai": ("volume_down", 0), "awaaz bahut tez hai": ("volume_down", 0),
          "bahut tez hai yaar": ("volume_down", 0), "too loud": ("volume_down", 0), "it's too loud": ("volume_down", 0),
          "Forward": ("seek", 10), "fast forward": ("seek", 10), "forward karo": ("seek", 10),
          "forward 10 minutes": ("seek", 600), "awaaz tez karo": ("volume_up", 0),
          # "seek" as a seek verb (19 Dec replay: "Seek 10 minute forward" went to the model and became +10 s)
          "Seek 10 minute forward": ("seek", 600),
          "seek 30 seconds": ("seek", 30), "seek back 2 minutes": ("seek", -120), "seek forward 5 minutes": ("seek", 300)}
SEARCH = {"play Superbad": ("", "superbad"), "play Superbad on Netflix": ("Netflix", "superbad"),
          "play the office": ("", "the office"), "play stranger things season 2": ("", "stranger things season 2"),
          "play one piece": ("", "one piece"), "play your name": ("", "your name"), "play the last of us": ("", "the last of us")}

# with known titles: a word to the character after a known title is dropped; a title ending in such a word is kept
TITLES = {"inception", "iron man", "the dark knight"}
TITLED = {"play Inception bro": "inception", "play Iron Man": "iron man", "play the dark knight dude": "the dark knight",
          "play Pac Man": "pac man", "play Dude": "dude"}


# replies to "it's on Sony LIV, which needs a subscription: open it anyway?" (20 Dec)
ANSWER = {"yes": "yes", "Yeah, go ahead.": "yes", "haan kar do": "yes", "ok": "yes", "sure": "yes",
          "Okay, open it.": "yes", "play it": "yes", "haan bhai": "yes", "go for it": "yes",
          "no": "no", "nah": "no", "nahi rehne do": "no", "No thanks.": "no", "leave it": "no", "never mind": "no",
          "yes but play something else": "", "no play inception": "", "play inception": "", "what": "",
          "suggest something else": ""}

# bare greetings get a recorded line (20 Dec); anything more goes to the model
GREETING = {"Hey what's going on": "how", "hello": "hello", "hi there": "hello", "Hey!": "hello",
            "how are you": "how", "hey how are you doing": "how", "kaise ho": "how", "what's up bro": "how",
            "good evening": "hello", "yo": "hello", "hey suggest a movie": "", "hello play netflix": "",
            "what's going on in this movie": "", "how are you so bad at this": "", "I want to talk to the other one now": "",
            "what's up with the volume": "", "hey": "hello"}

PICK = {"Can you recommend something": "new", "what should I watch": "new", "kuch accha dikhao": "new",
        "suggest a comedy": "new", "Nah, dude, recommend something else": "more", "Now, something else": "more",
        "another one": "more", "nah I want something else": "more", "what did you just suggest": "",
        "Alright then, play it": "", "no thanks": "", "open netflix": "", "how are you": ""}
MOODS = {"comedy": ["comedy"], "something funny": ["comedy"], "I'm in the mood for something scary": ["horror"],
         "sci-fi": ["scifi"], "romantic": ["romance"], "surprise me": ["any"], "you pick": ["any"],
         "kuch funny": ["comedy"], "open netflix": [], "action": ["action"]}
JOKE = {("tell me a joke", False): True, ("joke sunao", False): True, ("make me laugh", False): True,
        ("tell me a joke about cricket", False): False, ("play a funny movie", False): False,
        ("another one", True): True, ("another one", False): False, ("haha nice, one more", True): True,
        ("the joker", False): False}


def main() -> int:
    failed = [(t, parse(t, APPS), "None") for t in TO_MODEL if parse(t, APPS) is not None]
    for t, (app, q) in SEARCH.items():
        d = parse(t, APPS)
        if not d or (d["action"], d["app"], d["query"]) != ("search", app, q):
            failed.append((t, d, f"search {app} {q}"))
    for t, q in TITLED.items():
        d = parse(t, APPS, {key(x) for x in TITLES})
        if not d or (d["action"], d["query"]) != ("search", q):
            failed.append((t, d, f"search {q}"))
    for t, (a, level) in ACTION.items():
        d = parse(t, APPS)
        if not d or (d["action"], d["level"]) != (a, level):
            failed.append((t, d, f"{a} {level}"))
    for t, want in ANSWER.items():
        if answer(t) != want:
            failed.append((t, answer(t), want))
    for t, want in GREETING.items():
        if greeting(t) != want:
            failed.append((t, greeting(t), want))
    failed += [(t, pick_ask(t), want) for t, want in PICK.items() if pick_ask(t) != want]
    failed += [(t, moods(t), want) for t, want in MOODS.items() if moods(t) != want]
    failed += [(t, joke(t, a), want) for (t, a), want in JOKE.items() if joke(t, a) != want]
    for t, got, want in failed:
        print(f"FAIL {t!r}: got {got}, want {want}")
    total = len(TO_MODEL) + len(SEARCH) + len(ACTION) + len(ANSWER) + len(GREETING) + len(PICK) + len(MOODS) + len(JOKE)
    print(f"{total - len(failed)}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
