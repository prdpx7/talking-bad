"""Voice server for CPU devices (Pi 5, phone-class boards): the GPU server's behavior with small models.

  POST /v2/voice  body: 16 kHz mono 16-bit PCM; header X-TV-State: URL-encoded JSON from the TV app
                  (installed apps, foreground package, volume). reply: JSON {heard, persona, voice, actions};
                  the TV app executes the actions (docs/specs/app-actions.md). No adb from the server.
  POST /voice     old API: WAV reply with X-Transcript / X-Reply headers, actions run over adb.
  GET  /health
  GET  /collect   recording page for a labelled test set (tools/make_prompts.py): the page arms one prompt, the
                  next remote-mic turn is saved with that label to COLLECT_DIR and nothing runs on the TV.

Steps: whisper.cpp server (speech-to-text, with a vocabulary prompt) -> brain.py (clean-up, persona,
fine-tuned LLM on llama-server, slot checks) -> web search or an adb action on the TV -> Piper voice.
The TV's address is the address the request came from.

Environment:
  MOONSHINE    folder of a Moonshine ONNX export (voice/speech/export_moonshine.py): the speech-to-text,
               about 0.3 s per command on a Pi 5. Unset: use the whisper.cpp server below.
  WHISPER_URL  whisper.cpp server, default http://127.0.0.1:8181
  LLM_URL      llama-server with the fine-tuned brain, default http://127.0.0.1:8282/v1
  CHAT_URL     llama-server with the chat model (chat.py), one slot per persona. Unset: the brain's own lines.
               A request with header X-Stream: 1 gets NDJSON: the usual reply first, then {"voice": ...} lines,
               one per further sentence, each sent as soon as it is spoken.
  WHERE_CACHE  where.py title lookups (default where-cache.json)
  VOICE_CACHE  pre-rendered character lines (voice/teacher/render_lines.py); a persona sets `piper = "path.onnx"`
               for its own trained voice (voice/piper/train_voice.sh). There is no generic voice.
  TURN_LOG     folder that keeps every turn (audio + decision), default ./turns
  TV_CONFIG    personas.toml (personas, tools, search_url)
  COLLECT_DIR  prompts.jsonl in, collect.jsonl + clips/ out, default TURN_LOG/../collect
  PORT         default 8765
  TEST_HOOKS   1: benchmark hooks (tools/tvbench.py): header X-Text replaces speech-to-text, POST /test/reset
               forgets the conversation. Never set on the live server.
"""

import io
import json
import re
import logging
import os
import time
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import brain
import chat
import commands
import onebrain
import piper_speak
import where

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("edge")

WHISPER_URL = os.environ.get("WHISPER_URL", "http://127.0.0.1:8181")
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8282/v1")
CHAT_URL = os.environ.get("CHAT_URL", "")
TEST_HOOKS = os.environ.get("TEST_HOOKS") == "1"
# Words that really ask to switch the TV off; anything else ("f*** off", "shut up") never powers it down.
POWER_OFF = re.compile(r"\b(?:tv|television|screen)\b.*\b(?:off|band|bandh|bund)\b|\b(?:turn|switch|power|shut) "
                       r"(?:it |the tv |everything )?(?:off|down)\b|\bso ja(?:o)?\b|\bsleep\b|\bband kar(?:o|do| do)? tv\b")
# STATEFUL_RULES=0 (test stacks): no follow-up rule, lore redirect or title swaps, so a model is judged on its own.
STATEFUL_RULES = os.environ.get("STATEFUL_RULES", "1") == "1"
ONEBRAIN_URL = os.environ.get("ONEBRAIN_URL", "")  # one fine-tuned model: action + reply (onebrain.py)
QUOTED = re.compile(r"[\"“]([A-Z0-9][^\"”]{1,40})[\"”]")


# Actions the brain knows but no executor runs yet (the computer and media tools need their server-side scripts).
# brightness and picture mode run in the TV app through Sony IP control (tested 18 Dec); power off is not tested yet.
NOT_READY = {"power_off", "request_movie",
             "pi_status", "herdr_open", "claude_start", "timer_set"}


# Searches that stay on YouTube: clips, music, news, not a movie or show to watch in a streaming app.
CLIPS = re.compile(r"\b(?:trailers?|songs?|gaane?|music|videos?|clips?|highlights|news|live|cartoons?|podcasts?|lofi|"
                   r"stand ?up|comedy|scenes?|reviews?|interviews?|tutorials?|recipes?|trending)\b", re.I)
# A query that is a request, not a title ("play a movie", "pitch and play a movie": a misheard command). Google TV's
# search is Google's assistant: given a sentence it answers aloud, so these never reach it.
NOT_A_TITLE = re.compile(r"^(?:.*\b(?:play|watch|search|open|put on|chalao|lagao|dekhna)\b)?\s*(?:(?:a|an|the|some|any|me|"
                         r"good|new|nice|something|anything|movie|movies|film|films|show|shows|series|episode|for|to|"
                         r"please|and|now|kuch|koi|bhi|one|of|them|it|that|this|scene|hollywood|bollywood|hindi|english|amazing|"
                         r"great|best|cool|nice|be|accha|achha|badhiya)\b\s*)*$", re.I)
# The user asked for Indian content: then Indian titles may be suggested.
ASKED_INDIAN = re.compile(r"\b(?:hindi|bollywood|desi|indian|tamil|telugu|malayalam|kannada|punjabi|marathi|bengali|"
                          r"south|srk|shah ?rukh|salman|aamir|akshay|ranbir|ranveer|alia|deepika|hrithik|amitabh|"
                          r"ajay|kartik|ayushmann|rajkummar|prabhas|rajinikanth|allu|vijay|kareena|katrina|priyanka)\b",
                          re.I)
# Titles to recommend (config `recommend` replaces it). The model kept naming the same two films every evening
# (20 Dec: "The Social Network", "Parasite"), so a plain "recommend something" gets a random title from here that
# one of the user's services carries and that was not suggested lately; asks with a genre or language keep the
# model's own pick.
RECOMMEND = {  # title: (one line about it, genres); the line follows the character's lead-in
    "Fight Club": ("An insomniac, a soap salesman, and rules nobody keeps.", "drama thriller"),
    "The Matrix": ("Red pill or blue pill. Pick carefully.", "scifi action"),
    "The Godfather": ("Family, loyalty, and an offer nobody refuses.", "crime drama"),
    "The Godfather Part II": ("The rise of a father and the fall of a son.", "crime drama"),
    "Raiders of the Lost Ark": ("A whip, a hat, and the Ark of the Covenant.", "adventure action"),
    "Indiana Jones and the Last Crusade": ("Indy and his father, chasing the Holy Grail.", "adventure action"),
    "Indiana Jones and the Temple of Doom": ("Mine carts, a cursed temple, and a stolen stone.", "adventure action"),
    "Star Wars": ("A farm boy, a smuggler, and a princess against an Empire.", "scifi adventure"),
    "The Empire Strikes Back": ("The best of the saga. And that twist.", "scifi adventure"),
    "Return of the Jedi": ("The Empire's last stand, and a son facing his father.", "scifi adventure"),
    "Pulp Fiction": ("Hitmen, a boxer, and a briefcase. Out of order, on purpose.", "crime comedy"),
    "The Dark Knight": ("The Joker wants to watch Gotham burn.", "action crime"),
    "Interstellar": ("A dying Earth, a wormhole, and time slipping away.", "scifi drama"),
    "Gladiator": ("A general turned slave turned gladiator, out for revenge.", "action drama"),
    "The Shawshank Redemption": ("Two prisoners, twenty years, and a lot of patience.", "drama"),
    "Goodfellas": ("As far back as he can remember, he wanted to be a gangster.", "crime"),
    "Se7en": ("Two detectives, seven deadly sins, and one box.", "thriller crime mystery"),
    "The Departed": ("A cop in the mob, a mobster in the cops.", "crime thriller"),
    "Heat": ("A master thief and the detective who matches him.", "crime action"),
    "Jurassic Park": ("Dinosaurs are back. Nobody planned for what comes next.", "adventure scifi"),
    "Back to the Future": ("A DeLorean, 88 miles per hour, and 1955.", "scifi comedy adventure"),
    "Terminator 2: Judgment Day": ("The machine is back, and this time it protects.", "action scifi"),
    "Alien": ("In space, no one can hear you scream.", "horror scifi"),
    "Aliens": ("This time there are a lot more of them.", "action scifi horror"),
    "Die Hard": ("One cop, one building, and a very bad Christmas party.", "action"),
    "Mad Max: Fury Road": ("Two hours of chase, and every minute counts.", "action"),
    "The Prestige": ("Two magicians, one obsession. Are you watching closely?", "mystery thriller drama"),
    "Memento": ("A man with no short-term memory hunts a killer, backwards.", "thriller mystery"),
    "No Country for Old Men": ("A bag of money and a killer with a coin.", "crime thriller"),
    "The Silence of the Lambs": ("An FBI trainee needs help from Hannibal Lecter.", "thriller horror crime"),
    "Casino": ("Vegas, the mob, and everything going wrong.", "crime drama"),
    "Scarface": ("Say hello to my little friend.", "crime"),
    "Taxi Driver": ("A lonely cabbie in a city that is falling apart.", "drama crime"),
    "Kill Bill: Vol. 1": ("The Bride wakes up and makes a list.", "action"),
    "Inglourious Basterds": ("A plan to end the war in one cinema.", "war action"),
    "Django Unchained": ("A freed slave and a bounty hunter, out to get his wife back.", "action"),
    "The Lord of the Rings: The Fellowship of the Ring": ("Nine walkers, one ring, and a long road.", "fantasy adventure"),
    "The Lord of the Rings: The Return of the King": ("The last battle for Middle-earth.", "fantasy adventure"),
    "Forrest Gump": ("Life is like a box of chocolates.", "drama romance comedy"),
    "Saving Private Ryan": ("Eight men sent to bring one man home.", "war drama"),
    "The Green Mile": ("A death row guard and a prisoner with a gift.", "drama"),
    "Catch Me If You Can": ("A teenage con man and the FBI agent chasing him.", "crime comedy"),
    "The Wolf of Wall Street": ("Greed, excess, and a broker who never stops.", "comedy crime"),
    "Oppenheimer": ("The man who built the bomb, and what it cost him.", "drama"),
    "Dune": ("A desert planet, a spice, and a boy who becomes a prophet.", "scifi adventure"),
    "Blade Runner 2049": ("A replicant hunter finds a secret that could change everything.", "scifi"),
    "Top Gun: Maverick": ("Maverick is back, and the flying is real.", "action"),
    "John Wick": ("They killed his dog. Big mistake.", "action"),
    "The Bourne Identity": ("A man with no memory and a lot of skills.", "action thriller"),
    "Casino Royale": ("Bond's first mission, and the poker game of his life.", "action thriller"),
    "Mission: Impossible - Fallout": ("Ethan Hunt, stolen plutonium, and a helicopter chase.", "action"),
    "Avengers: Endgame": ("Half the universe is gone. Time to get it back.", "action scifi"),
    "Iron Man": ("A billionaire builds a suit in a cave.", "action scifi"),
    "Guardians of the Galaxy": ("Five misfits, one orb, and a great mixtape.", "action comedy scifi"),
    "The Truman Show": ("His whole life is a TV show, and he has no idea.", "comedy drama"),
    "Groundhog Day": ("The same day, again and again, until he gets it right.", "comedy romance"),
    "The Big Lebowski": ("The Dude, a stolen rug, and a lot of bowling.", "comedy crime"),
    "Fargo": ("A car salesman's plan goes wrong in the snow.", "crime comedy"),
    "Zodiac": ("The hunt for a killer who taunted San Francisco.", "mystery thriller crime"),
    "Prisoners": ("Two girls go missing, and a father takes matters into his own hands.", "thriller mystery"),
    "Gone Girl": ("His wife disappears, and everyone thinks he did it.", "thriller mystery"),
    "Shutter Island": ("A marshal, an island asylum, and a missing patient.", "thriller mystery"),
    "Whiplash": ("A drummer and a teacher who pushes too far.", "drama"),
    "Inception": ("A heist inside a dream, inside a dream.", "scifi action thriller"),
    "The Grand Budapest Hotel": ("A concierge, a stolen painting, and a lot of style.", "comedy"),
    "Knives Out": ("A rich man dies, and the whole family is a suspect.", "mystery comedy"),
    "Ocean's Eleven": ("Eleven thieves, three casinos, one night.", "crime comedy"),
    "The Usual Suspects": ("Five criminals and the legend of Keyser Soze.", "crime mystery"),
    "Reservoir Dogs": ("A heist gone wrong, and one of them is a cop.", "crime"),
    "The Sixth Sense": ("A boy who sees dead people.", "horror mystery"),
    "Jaws": ("You're gonna need a bigger boat.", "thriller horror adventure"),
    "E.T. the Extra-Terrestrial": ("A boy, an alien, and a bike ride across the moon.", "scifi adventure"),
    "The Terminator": ("A machine from the future, sent to kill one woman.", "action scifi"),
    "Predator": ("Commandos in the jungle, and something hunting them.", "action scifi"),
    "Edge of Tomorrow": ("Live, die, repeat, until he wins the war.", "scifi action"),
    "Superbad": ("Two friends, one party, and a very bad fake ID.", "comedy"),
    "The Hangover": ("A bachelor party in Vegas. Nobody remembers anything.", "comedy"),
    "Step Brothers": ("Two grown men forced to share a bunk bed.", "comedy"),
    "Anchorman: The Legend of Ron Burgundy": ("San Diego's top newsman. Stay classy.", "comedy"),
    "21 Jump Street": ("Two cops go undercover in high school. Badly.", "comedy action"),
    "The Nice Guys": ("Two hopeless detectives in 1970s Los Angeles.", "comedy crime mystery"),
    "Hot Fuzz": ("A super cop sent to the quietest village in England.", "comedy action"),
    "Shaun of the Dead": ("The zombie apocalypse, from the local pub.", "comedy horror"),
    "Zombieland": ("Survive the zombies by following the rules.", "comedy horror"),
    "Tropic Thunder": ("Actors making a war movie end up in a real one.", "comedy action"),
    "Dumb and Dumber": ("Two idiots drive across the country to return a briefcase.", "comedy"),
    "Game Night": ("Game night turns into a real kidnapping.", "comedy"),
    "Deadpool": ("A superhero who never shuts up.", "comedy action"),
    "Bridesmaids": ("A maid of honor whose life is falling apart.", "comedy"),
    "Mean Girls": ("On Wednesdays, they wear pink.", "comedy"),
    "The Conjuring": ("Real paranormal investigators, one very haunted farmhouse.", "horror"),
    "Get Out": ("Meeting the girlfriend's parents goes very wrong.", "horror thriller"),
    "A Quiet Place": ("If they hear you, they hunt you.", "horror scifi"),
    "Hereditary": ("A family's grief turns into something much worse.", "horror"),
    "It": ("A clown in the sewers, and seven kids who won't run.", "horror"),
    "The Shining": ("A snowed-in hotel, and here's Johnny.", "horror"),
    "Insidious": ("Their son is in a coma, and something came back with him.", "horror"),
    "The Exorcist": ("The scariest film ever made, they say.", "horror"),
    "La La Land": ("An actress and a jazz pianist, chasing dreams in Los Angeles.", "romance drama"),
    "Before Sunrise": ("Two strangers, one night in Vienna.", "romance"),
    "The Notebook": ("A summer love that lasts a lifetime.", "romance drama"),
    "Pride and Prejudice": ("Pride on one side, prejudice on the other.", "romance drama"),
    "Crazy Rich Asians": ("Meeting his family. They're crazy rich.", "romance comedy"),
    "About Time": ("He can travel back in time, and uses it for love.", "romance comedy"),
    "Notting Hill": ("A bookshop owner and the most famous actress in the world.", "romance comedy"),
    "Titanic": ("A ship, a love story, and an iceberg.", "romance drama"),
    "Eternal Sunshine of the Spotless Mind": ("Erasing an ex from your memory. What could go wrong?", "romance scifi drama"),
    "Toy Story": ("The toys come alive when you leave the room.", "animation comedy"),
    "Up": ("An old man ties balloons to his house and flies away.", "animation adventure"),
    "Spider-Man: Into the Spider-Verse": ("Anyone can wear the mask.", "animation action"),
    "Inside Out": ("The voices in a girl's head, and they're feelings.", "animation comedy"),
    "Coco": ("A boy, a guitar, and the land of the dead.", "animation fantasy"),
    "Shrek": ("An ogre, a donkey, and a princess with a secret.", "animation comedy"),
    "Ratatouille": ("A rat who wants to be a chef in Paris.", "animation comedy"),
    "WALL-E": ("A lonely robot cleaning up an empty Earth.", "animation scifi romance"),
    "How to Train Your Dragon": ("A Viking boy befriends the dragon he was meant to kill.", "animation fantasy adventure"),
    "Kung Fu Panda": ("A clumsy panda becomes the Dragon Warrior.", "animation comedy action"),
    "Good Will Hunting": ("A janitor who's a genius, and the therapist who gets through.", "drama"),
    "The Pursuit of Happyness": ("A father and son, homeless, chasing a better life.", "drama"),
    "Dead Poets Society": ("O Captain, my Captain.", "drama"),
    "Harry Potter and the Sorcerer's Stone": ("A boy finds out he's a wizard.", "fantasy adventure"),
    "Pirates of the Caribbean: The Curse of the Black Pearl": ("Captain Jack Sparrow and a cursed pirate crew.", "adventure fantasy comedy"),
    "1917": ("Two soldiers, one message, one continuous shot.", "war drama"),
    "Dunkirk": ("Four hundred thousand men stuck on a beach.", "war action"),
    "Hacksaw Ridge": ("A medic who goes to war without a gun.", "war drama"),
    "Glass Onion": ("A billionaire's island, a murder game, and a real murder.", "mystery comedy"),
    "Murder on the Orient Express": ("A train, a murder, and twelve suspects.", "mystery crime"),
    "Sherlock Holmes": ("The great detective, with fists.", "mystery action"),
    "Arrival": ("Aliens land, and a linguist has to talk to them.", "scifi drama"),
    "The Martian": ("Stranded on Mars, he has to science his way home.", "scifi comedy adventure"),
    "Gravity": ("Two astronauts, adrift in space.", "scifi thriller"),
}
ASKS_PICK = re.compile(r"\b(?:recommend|suggest|something|anything|else|another|other|watch|kuch|koi)\b", re.I)
PICK_KIND = re.compile(  # a kind of title asked for: the model's pick fits it, a random one would not
    r"\b(?:comed\w*|funny|horror|scary|thriller|romanti\w*|romance|rom ?com|action|animat\w*|anime|cartoon|kids?|"
    r"family|documentar\w*|hindi|bollywood|indian|tamil|telugu|malayalam|korean|japanese|series|shows?|sitcom|"
    r"sci ?fi|war|crime|drama|mystery|western|musical|(?:something|movies?|films?|shows?|one) like|similar|starring|directed|light|short|new|latest|recent)\b",
    re.I)
PICK_BACK = re.compile(r"\b(?:suggested|recommended|said|told|did you|was it|what was|which one was|again|repeat)\b", re.I)
# Asks the server answers from RECOMMEND only when no language or "like X" is in them (the model knows those).
PICK_LANG = re.compile(r"\b(?:hindi|bollywood|indian|tamil|telugu|malayalam|kannada|marathi|bengali|punjabi|korean|"
                       r"japanese|spanish|anime|series|shows?|sitcom|web series|documentar\w*|similar|starring|"
                       r"directed|latest|recent|(?:something|movies?|films?|shows?|one) like)\b", re.I)
ASK_MOOD = ["What are you in the mood for? Action, comedy, a thriller?"]  # persona lines `ask_mood` replace these
PICK_LEAD = ['Try "{query}".']  # persona lines `pick`: the lead-in before a recommended title
PLAY_IT_S = 60     # a weak one-word "play X" this soon after a suggestion plays the suggestion
JOKE_MORE_S = 90   # "another one" within this of a joke gets the next joke
MOOD_WAIT_S = 60   # the answer to "what are you in the mood for?" must come within this
PICK_MORE_S = 180  # "something else" within this of a pick stays in the same genres
SUGGESTED = re.compile(r"[\"“]([A-Z0-9][^\"”]{1,60})[\"”]")  # "Try", "I suggest", "Consider": the title is quoted

PREFER_APPS = ["Netflix", "Prime Video", "JioHotstar"]  # services to open a title in, best first (config prefer_apps)
_AFFIRM = r"(?:ok(?:ay)?|yes|yeah|haan|sure|chalo)"  # alone, right after a suggestion, these mean "play it"
_FILL = r"(?:(?:so|then|alright|all right|fine|cool|great|nice|accha|theek hai|oye|arre|dude|bro|bhai|yo|" + _AFFIRM[3:-1] + r")\W+)*"
_VERB = r"(?:play|chalao|lagao|laga do|chala do|start|put on)"
_OBJ = (r"(?:it|that|this|that one|this one|wahi|woh|vo|"
        r"(?:the |your |that )?(?:movie |show |film |one )?(?:(?:which |that )?(?:you |u ))?(?:just )?"
        r"(?:recommend\w*|suggest\w*|mention\w*))")
# "alright then, play it", "play your recommendation", "haan chalao", "yes". A filler alone ("so") is not one.
_VOC = r"(?:\W+(?:dude|bro|man|yaar|bhai|buddy|boss))*"  # "play it dude", "yes bro"
PLAY_IT = re.compile(rf"^{_FILL}(?:{_AFFIRM}|(?:{_VERB}\W*)+(?:{_OBJ})?|{_OBJ}){_VOC}\W*(?:then|now|please|karo|kar do|do)?"
                     rf"{_VOC}\W*$", re.I)
# A short lead-in before "play it" ("I'm saying alright then, play it"; "alright then" misheard as "Ollie ithun",
# 19 Dec). Only with a play word and an object, so a lone "yes" after other words stays a normal turn.
PLAY_IT_TAIL = re.compile(rf"^(?:[\w']+\W+){{1,4}}?({_FILL}(?:{_VERB}\W*)+(?:{_OBJ}))\W*(?:then|now|please)?\W*$", re.I)
# "the movie which you recommended" misheard as "The Movie Vichyra Commanded" (19 Dec): a play word and a
# garbled "recommended" in a short sentence.
PLAY_RECOMMENDED = re.compile(r"^(?:\W*[\w']+){0,3}?\W*\b(?:play|chalao|lagao)\b.*\b\w*(?:c[oa]mm?[ae]nd(?:ed|ation)|"
                              r"sugg?est(?:ed|ion)|recomm?end\w*)\W*$", re.I)
NOT_PLAY = re.compile(r"\b(?:no|not|don'?t|do not|never|stop|nahi|nahin|mat|why|how|who|can'?t|cannot|didn'?t|"
                      r"won'?t|except|else|instead|than|trailer|friend|off|pause)\b|n't\b", re.I)  # "I can't play it"


ORDINAL = re.compile(r"\b(?:first|second|third|last|other|another|pehl[aie]|dusr[aie]|teesr[aie]|aakhri)\b", re.I)


def follow_up_rule(t: str) -> str:
    """Which "play the suggestion" rule the sentence matches: play_it, lead_in, recommended, or ""."""
    t = t.strip(" .!?")[:120]  # the loose patterns backtrack badly on one very long token (review, 20 Dec)
    loose = len(t.split()) <= 10 and not NOT_PLAY.search(t) and not ORDINAL.search(t)  # "the second one": the model
    return "play_it" if PLAY_IT.fullmatch(t) else "lead_in" if loose and PLAY_IT_TAIL.fullmatch(t) \
        else "recommended" if loose and PLAY_RECOMMENDED.fullmatch(t) else ""


DROPPED_G = re.compile(r"\b([A-Za-z]{2,})in'(?![A-Za-z])")  # "vibin'", "talkin'" -> "vibing", "talking"
ROMAN = {"II": "2", "III": "3", "IV": "4", "VI": "6", "VII": "7", "VIII": "8", "IX": "9"}


def spoken_titles(text: str) -> str:
    """Titles as people say them (20 Dec: espeak read "The Godfather Part II" as "Part Roman 2"):
    "Part II" -> "2", "Episode IV" -> "Episode 4", "Vol. 1" -> "Volume 1", "Se7en" -> "Seven".
    Only the spoken text changes; the TV still searches the real title."""
    text = re.sub(r"(?<=[A-Za-z] )Part (II|III|IV|VI|VII|VIII|IX|[2-9])\b", lambda m: ROMAN.get(m.group(1), m.group(1)), text)
    text = re.sub(r"(?<=[A-Za-z0-9] )(II|III|IV|VI|VII|VIII|IX)\b", lambda m: ROMAN[m.group(1)], text)
    text = re.sub(r"\bVol\. ?(\d)", r"Volume \1", text)
    return text.replace("Se7en", "Seven")


OFFER_TTL_S = 60  # "yes" to "it's on Sony LIV, which you don't pay for: open it anyway?" counts for this long
# Fallback lines when a persona has none of its own (personas.toml: need_sub, not_here, sub_declined)
NEED_SUB = ["It's on {app}, but you don't have that subscription. Open it anyway?"]
NOT_HERE = ["{query} is only on {app}, and that app isn't on this TV."]
SUB_DECLINED = ["Okay, leaving it."]
PICK_TTL_S = 600  # "play it" after a suggestion means the suggested title for this long


GREETING = re.compile(r"\b(hi|hello|hey|yo|what'?s up|whats up|sup|kya haal|kaise ho|kaisa hai|namaste|what'?s going on)\b", re.I)


def read_chunked(rfile, on_chunk=None) -> bytes:
    """Chunked request body (the TV streams while the user speaks); a hang-up returns what arrived.
    `on_chunk(body)` runs after each chunk, with everything received so far."""
    body = bytearray()
    while True:
        line = rfile.readline()
        if not line:
            return bytes(body)
        size = int(line.split(b";")[0].strip(), 16)
        if size == 0:
            rfile.readline()
            return bytes(body)
        body += rfile.read(size)
        rfile.readline()
        if on_chunk is not None:
            on_chunk(body)


LOG_DIR = Path(os.environ.get("TURN_LOG", "turns"))
COLLECT_DIR = Path(os.environ.get("COLLECT_DIR") or LOG_DIR.parent / "collect")
COLLECT_ARM_S = 300  # an armed prompt waits this long for its recording, then normal use resumes
COLLECT_PAGE = (Path(__file__).parent / "collect.html")


def collect_prompts() -> list[dict]:
    f = COLLECT_DIR / "prompts.jsonl"
    return [json.loads(x) for x in open(f) if x.strip()] if f.exists() else []


def collect_done() -> list[dict]:
    f = COLLECT_DIR / "collect.jsonl"
    return [json.loads(x) for x in open(f) if x.strip()] if f.exists() else []


def save_turn(turn: dict, pcm: bytes) -> None:
    """Every turn's TV-mic audio and decision, all kept: data to improve speech-to-text and the brain
    (label with tools/review_server.py). One folder per day, ~100 KB a turn."""
    try:
        day = LOG_DIR / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%H%M%S-") + uuid.uuid4().hex[:6] + ".wav"
        (day / name).write_bytes(pcm_to_wav(pcm))
        with open(LOG_DIR / "turns.jsonl", "a") as f:
            f.write(json.dumps({**turn, "clip": f"{day.name}/{name}"}, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("turn log: %s", e)


def pcm_to_wav(pcm: bytes, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


class Whisper:
    """whisper.cpp's server: multipart POST /inference."""

    def __init__(self, url: str, prompt: str):
        self.url, self.prompt = url.rstrip("/"), prompt

    def __call__(self, pcm: bytes) -> str:
        boundary = uuid.uuid4().hex
        fields = {"response_format": "json", "temperature": "0", "language": "en", "prompt": self.prompt}
        body = b""
        for k, v in fields.items():
            body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                 "Content-Type: audio/wav\r\n\r\n").encode() + pcm_to_wav(pcm) + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.url}/inference", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = json.loads(r.read()).get("text", "").strip()
        return text[len(self.prompt):].strip() if text.startswith(self.prompt) else text


class MoonshineSTT:
    """Fine-tuned Moonshine in-process (onnxruntime): PCM bytes in, text out."""

    def __init__(self, folder: str):
        from moonshine_onnx import Moonshine
        self.m = Moonshine(folder, int8=False)

    def __call__(self, pcm: bytes) -> str:
        import numpy as np
        return self.m(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768)


class SpeechCheck:
    """Silero VAD (MIT, onnxruntime): does a clip hold any speech? Speech-to-text writes words for silence
    ("So", "Nah", Whisper's "Thank you."), so the check runs on the audio. Measured on 109 clips from real use:
    the 8 silent clips had at most 1 speech frame (32 ms), the shortest real word ("What?") had 4."""

    MIN_FRAMES = 3

    def __init__(self, path: str):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.s = ort.InferenceSession(path, opts)

    def frames(self, pcm: bytes) -> int:
        """Number of 32 ms frames that are speech (probability > 0.5)."""
        import numpy as np
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        state, ctx, n = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32), 0
        sr = np.array(16000, np.int64)
        for i in range(0, len(x) - 511, 512):
            p, state = self.s.run(None, {"input": np.concatenate([ctx, x[i:i + 512]])[None], "state": state, "sr": sr})
            ctx = x[i + 448:i + 512]
            n += p[0][0] > 0.5
        return int(n)

    def silent(self, pcm: bytes) -> bool:
        return self.frames(pcm) < self.MIN_FRAMES

    def stream(self) -> "SpeechStream":
        return SpeechStream(self.s)


class SpeechStream:
    """The speech check run on the upload as it arrives: the same 512-sample frames from the start of the clip
    as SpeechCheck.frames, so the speech frame count is identical."""

    def __init__(self, session):
        import numpy as np
        self.s, self.np = session, np
        self.state, self.ctx = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32)
        self.sr = np.array(16000, np.int64)
        self.done = 0          # samples already checked
        self.speech = 0        # speech frames so far
        self.last = -1         # index of the last speech frame

    def feed(self, body: bytes) -> int:
        """Check every whole frame in `body` not checked yet; returns the number of frames checked so far."""
        np = self.np
        n = len(body) // 2
        while self.done + 512 <= n:
            x = np.frombuffer(body, dtype=np.int16, count=512, offset=self.done * 2).astype(np.float32) / 32768
            p, self.state = self.s.run(None, {"input": np.concatenate([self.ctx, x])[None], "state": self.state,
                                              "sr": self.sr})
            self.ctx = x[448:]
            if p[0][0] > 0.5:
                self.speech += 1
                self.last = self.done // 512
            self.done += 512
        return self.done // 512


class Voices:
    """Each persona's cloned voice: prepared lines come pre-rendered from the GPU (voice/teacher/render_lines.py,
    folder VOICE_CACHE); other text uses the persona's own Piper voice (trained on its cloned voice). Never a
    generic voice: without one, free text is shown on the TV but not spoken."""

    def __init__(self, personas: dict):
        from piper_tts import PiperVoice
        self._load = PiperVoice.load
        self.cache = {}
        self.paths = {pid: p.get("piper", "") for pid, p in personas.items()}  # the persona's own trained voice
        self.dir = Path(os.environ.get("VOICE_CACHE", "voice-cache"))
        index = self.dir / "index.json"
        self.lines = json.loads(index.read_text()) if index.exists() else {}
        log.info("voice cache: %s", {pid: len(v) for pid, v in self.lines.items()})
        for path in set(filter(None, self.paths.values())):  # load now: the first reply should not wait ~1 s
            self.cache[path] = self._load(path)


    def cached(self, pid: str, text: str) -> bool:
        return text in self.lines.get(pid, {})

    def __call__(self, pid: str, text: str) -> bytes:
        name = self.lines.get(pid, {}).get(text)
        if name:
            return (self.dir / pid / name).read_bytes()
        if not self.paths.get(pid):
            return b""  # no character voice for free text yet: show the text, never a generic voice
        path = self.paths[pid]
        if path not in self.cache:
            self.cache[path] = self._load(path)
        text = DROPPED_G.sub(r"\1ing", text)  # espeak reads "vibin'" as "weebin"; "vibing" it says right
        text = spoken_titles(text)
        return piper_speak.speak(self.cache[path], text)


class ModelIds:
    """Which model serves each step, for the turn log. A llama-server can be restarted with another model while
    this server runs, so its model file is asked for again after a minute."""

    def __init__(self):
        self.cache: dict[str, tuple[float, str]] = {}

    def served(self, url: str) -> str:
        if not url:
            return ""
        base = url.rstrip("/").removesuffix("/v1")
        hit = self.cache.get(base)
        if hit and time.time() - hit[0] < 60:
            return hit[1]
        try:
            with urllib.request.urlopen(base + "/props", timeout=2) as r:
                name = Path(json.loads(r.read()).get("model_path", "")).name or "?"
        except Exception:  # noqa: BLE001
            name = "?"
        self.cache[base] = (time.time(), name)
        return name

    @staticmethod
    def file_id(path: str) -> str:
        """name@sha1 prefix: two voice files with the same name are told apart."""
        import hashlib
        try:
            real = os.path.realpath(path)
            h = hashlib.sha1()
            with open(real, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            return f"{Path(real).name}@{h.hexdigest()[:10]}"
        except OSError:
            return "?"


def persona_line(persona: dict, key: str, default: list[str]) -> str:
    import random
    return random.choice(persona.get("lines", {}).get(key) or default)


def random_line(persona: dict, key: str) -> str:
    import random
    return random.choice(persona.get("lines", {}).get(key) or ["Sorry, I can't do that yet."])


def main():
    cfg = brain.load_personas()
    names = sorted({n for p in cfg["persona"].values() for n in p["names"][:2]})
    hint = (", ".join(names) + ". " + ", ".join(brain.APP_NAMES.values()) + ". volume kam kar, awaaz badhao, "
            "khol, kholo, laga, chala, click kar, neeche, upar, aage, peeche, ruko, band kar, dhundo, search kar.")
    stt = MoonshineSTT(os.environ["MOONSHINE"]) if os.environ.get("MOONSHINE") else Whisper(WHISPER_URL, hint)
    vad = SpeechCheck(os.environ["VAD"]) if os.environ.get("VAD") else None
    log.info("speech check: %s", os.environ.get("VAD") or "off")

    # people from the characters' lives (personas.toml lore_people): a question naming one goes to chat
    lore_words = {n for p in cfg["persona"].values() for n in p.get("lore_people", [])}
    LORE_NAMES = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, lore_words))) + r")\b", re.I) if lore_words \
        else re.compile(r"(?!x)x")

    def hear(pcm: bytes) -> str | None:
        """The words in the clip; None when it holds no speech (then speech-to-text does not run)."""
        if vad is not None and vad.silent(pcm):
            return None
        return stt(pcm)

    # Early speech-to-text (EARLY_STT=<seconds>, 0 or unset = off): the speech check runs on the upload as it
    # arrives, and once speech is followed by that much quiet, speech-to-text starts in the background while
    # the TV still waits for its own end of speech (700 ms of quiet). Speech after that point drops the early
    # result and speech-to-text runs again on the whole clip, so a pause mid-sentence never cuts the user off.
    # The early clip ends sooner after the last word than a full one, and the live model then misreads more
    # (100 real turns, 21 Dec: word errors 30.1% -> 32.9%); EARLY_STT_PAD seconds of silence after it bring it
    # back to the full clip's level (30.6%; 72 held-out live clips 22.0% -> 21.4%).
    early_stt_s = float(os.environ.get("EARLY_STT") or 0) if vad is not None else 0.0
    early_pad_s = float(os.environ.get("EARLY_STT_PAD") or 0.8)
    early_pool = ThreadPoolExecutor(max_workers=2)
    log.info("early speech-to-text: %s", f"after {early_stt_s} s of quiet" if early_stt_s else "off")

    class EarlyHear:
        """Fed each chunk of the upload (read_chunked's on_chunk); result() gives the words at the end."""

        def __init__(self, quiet_s: float, pad_s: float):
            self.vad, self.fut, self.key, self.quiet_s = vad.stream(), None, None, quiet_s
            self.pad = b"\0" * (int(pad_s * 16000) * 2)

        def __call__(self, body: bytes) -> None:
            frames = self.vad.feed(body)
            v = self.vad
            if v.speech < SpeechCheck.MIN_FRAMES or v.last == self.key:
                return
            if (frames - 1 - v.last) * 0.032 < self.quiet_s or (self.fut is not None and not self.fut.done()):
                return
            self.key = v.last
            self.fut = early_pool.submit(stt, bytes(body[:frames * 1024]) + self.pad)

        def result(self, pcm: bytes) -> tuple[str | None, str]:
            """(words or None for silence, how: early = the background result, redo = speech came after it,
            late = never started)."""
            self.vad.feed(pcm)
            if self.vad.speech < SpeechCheck.MIN_FRAMES:
                return None, "silent"
            if self.fut is not None and self.key == self.vad.last:
                return self.fut.result(), "early"
            return stt(pcm), "redo" if self.fut is not None else "late"

    def nothing_heard(persona: dict) -> dict:
        return {"action": "none", "app": "", "level": 0, "query": "", "say": random_line(persona, "none")}
    mind = brain.Brain(cfg, LLM_URL)
    last_pick: list = []  # [time, title] of the last suggested title
    recent_picks: list = []  # titles suggested lately, newest last: a random pick skips them
    picks_pool = {**RECOMMEND, **cfg.get("recommend", {})} if isinstance(cfg.get("recommend"), dict) else RECOMMEND
    where.warm(list(picks_pool))
    joke_deck: dict = {}   # persona -> jokes not told yet, shuffled
    last_joke: dict = {}   # persona -> time of the last joke, for "another one"
    last_told: dict = {}   # persona -> the last joke told
    last_lead: dict = {}   # persona -> the last lead-in before a picked title
    mood_wait: list = []   # [time] while "what are you in the mood for?" waits for an answer
    pick_genres: list = []  # [time, genres] of the last title the server picked

    def random_pick(apps: dict, avoid: str, genres: list | None = None) -> str:
        """A random title from the pool, of one of `genres` (None or ["any"]: all), that one of the user's
        services carries and that was not suggested lately."""
        import random
        mine = cfg.get("subscriptions") or cfg.get("prefer_apps", PREFER_APPS)
        seen = {t.lower() for t in recent_picks} | {avoid.lower()}
        want = set(genres or []) - {"any"}
        pool = [t for t, (_, g) in picks_pool.items() if t.lower() not in seen and where.cached(t)
                and (not want or want & set(g.split()))]
        random.shuffle(pool)
        for t in pool:
            o = where.offer(t, list(apps), mine)
            if o and o["have"] and o["app"] in mine:
                return t
        return ""

    def title_action(title: str, prefer: list, pkg: str, url: str, search: str = "") -> dict:
        """Open a title the way a person would: Google TV's search, its title page, then the first service in
        `prefer` that has it. The catalogue's link is only the fallback: Netflix opens its home page for a
        title link (20 Dec, "Inception"), so it never goes first."""
        return {"type": "find_title", "query": title, "search": search or title, "prefer": prefer,
                "fallback": [{"type": "open_url", "package": pkg, "url": url}]}

    sub_offer: list = []  # [time, where.offer()] while "open it anyway?" waits for a yes or no
    last_greet: dict = {}  # persona -> its last recorded greeting, not said twice in a row
    collect: dict = {"id": None, "until": 0.0, "last": None}  # armed test-set prompt

    def follow_up(text: str) -> tuple[str, str]:
        """"play it" (or "yes", "haan chalao") soon after a suggestion means the suggested title.
        Returns the text for the brain and which rule matched ("" when none)."""
        t = text.strip(" .!?")
        if not (STATEFUL_RULES and last_pick and t and time.time() - last_pick[0] < PICK_TTL_S):
            return text, ""
        rule = follow_up_rule(t)
        if not rule:
            return text, ""
        log.info("follow-up (%s) %r -> play %s", rule, text, last_pick[1])
        return "play " + last_pick[1], rule

    def context(pid: str) -> dict:
        """What the brain knew before this turn: the last suggestion and the recap in its prompt."""
        if one:  # the one-model brain sees its own history, not the brain's recap
            h = one.history.get(pid, [])[-6:]
            c: dict = {"recap": [f"{m['role']} | {m['content'][:120]}".replace("\n", " / ") for m in h]}
        else:
            tl = mind.timeline if mind.timeline and time.time() - mind.timeline[-1][0] <= brain.FORGET_AFTER_S else []
            c = {"recap": [f"{who} | {said} | {d.get('action', '')}" + (f" '{d['query']}'" if d.get("query") else "")
                           for _, who, said, d in tl[-mind.recap_turns:]]}
        if last_pick:
            c["last_pick"], c["pick_age_s"] = last_pick[1], round(time.time() - last_pick[0])
        return c

    mind.no_rules = True                 # the fine-tuned brain does better without the rule shortcuts
    mind.compact = os.environ.get("COMPACT", "1") == "1"   # compact fine-tunes (lfm350c): short prompt and answer
    mind.prefix_cache = mind.compact     # needs llama-server --slot-save-path
    mind.recap_turns = 3                 # short recap: follow-ups still work, the prompt stays short
    mind.examples = lambda pid: []       # fine-tuned: no few-shot turns, short prompt
    talk = chat.Chat(CHAT_URL, cfg["persona"]) if CHAT_URL else None
    mind.chat_model = talk is not None
    if talk:
        import threading
        threading.Thread(target=talk.warm, daemon=True).start()

    indian_path = Path(os.environ.get("INDIAN_TITLES", "indian-titles.json"))
    indian = {t.lower() for t in json.loads(indian_path.read_text())} if indian_path.exists() else set()
    log.info("indian titles: %d (%s)", len(indian), indian_path)

    def english_titles(s: str, text: str) -> str:
        """Hindi titles sound bad in the English voices (user, 19 Dec): an Indian title the user did not ask
        for becomes one of the config's picks (English titles)."""
        if not STATEFUL_RULES or not indian or ASKED_INDIAN.search(text):
            return s
        for t in chat.TITLE.findall(s):
            if t.lower() in indian and cfg.get("picks"):
                import random
                new = random.choice([p for p in cfg["picks"] if p.lower() not in s.lower()] or cfg["picks"])
                log.info("indian title %r -> %r", t, new)
                s = s.replace(t, new)
        return s

    def chat_lines(pid: str, text: str, note: str = ""):
        """The chat model's sentences, minus any it cannot say (Hindi, claims of an action); Indian titles the
        user did not ask for are swapped for English ones."""
        try:
            for s in talk.stream(pid, text + note):
                if brain.HINDI.search(s.lower()) or brain.CLAIMS.search(s):
                    log.info("chat line dropped: %r", s)
                    continue
                yield english_titles(s, text)
        except Exception:  # noqa: BLE001
            log.exception("chat model failed")
    one = onebrain.OneBrain(ONEBRAIN_URL, cfg["persona"], cfg.get("apps") or list(brain.APP_NAMES.values())) \
        if ONEBRAIN_URL else None
    if one:
        import threading
        threading.Thread(target=one.warm, daemon=True).start()

    def recent_action(pid: str) -> str:
        """The persona's last action if it was within brain.FORGET_AFTER_S ("30 more" after a volume step)."""
        a, t = one.last_action.get(pid, ("", 0.0))
        return a if time.time() - t <= brain.FORGET_AFTER_S else ""

    def weak_title(fast: dict) -> bool:
        """A parsed "play X" whose X is one word that is neither a known title nor exactly a catalogue title,
        soon after a suggestion: most likely "play it" misheard ("play it dude" heard as "Play Dud" searched
        Netflix's "Dude", 20 Dec). Real one-word titles ("play Dune", "play Coco") still go to the parser."""
        q = fast.get("query") or ""
        if fast["action"] != "search" or fast.get("app") or len(q.split()) != 1:
            return False
        if not (last_pick and time.time() - last_pick[0] < PICK_TTL_S):
            return False
        return commands.key(q) not in mind.titles and not where.exact(q)

    def one_decide(pid: str, text: str, apps: list[str], state: dict) -> dict:
        """Fast parser first, else the one model. Further sentences go in `_more`."""
        fast = mind.decide_fast(pid, text, apps)
        if fast and weak_title(fast) and time.time() - last_pick[0] < PLAY_IT_S:
            # within a minute of a suggestion: "play it" misheard; play the suggestion (the model answered
            # "Which one?" to "Play Dud" on the bench)
            title = last_pick[1].strip('"')
            log.info("parser search %r right after suggesting %r: play the suggestion", fast["query"], title)
            fast = {**fast, "query": title, "rule": "play_it_misheard",
                    "say": random_line(mind.personas[pid], "search").format(app="", level=0, query=title)}
        elif fast and weak_title(fast):  # the model has the suggestion in its history: it decides
            log.info("parser search %r right after a suggestion: the model decides", fast["query"])
            fast = None
        if fast:
            one.note(pid, text, state, fast, fast["say"])
            one.last_action[pid] = (fast["action"], time.time())
            return fast
        gen = one.turn(pid, text, state)
        d = next(gen, {"action": "chat"})
        d = brain.check_slots({"app": "", "level": 0, "query": "", **d}, text, apps)
        gated = d["action"] == "power_off" and not POWER_OFF.search(text.lower())
        if gated:
            log.info("power_off without an off word in %r: chat instead", text)  # never switch the TV off by mistake
            d = {"action": "chat", "app": "", "level": 0, "query": "", "gated": "power_off", "raw": d.get("raw", "")}
        elif brain.not_meant(d["action"], text, recent_action(pid)):
            log.info("%s for %r: ask again instead", d["action"], text)  # same check as the brain path
            gated = True
            d = {"action": "chat", "app": "", "level": 0, "query": "", "gated": d["action"], "raw": d.get("raw", "")}
        d["chat_model"] = d["action"] == "chat"  # chat: track suggestions
        d["say"] = next(gen, "") or random_line(mind.personas[pid], "unknown")
        if gated:  # the model's line was about the blocked action: stop reading it, say something safe, and record
            gen.close()  # what really happened, so the model does not think it pressed the key (review, 20 Dec)
            d["say"], gen = random_line(mind.personas[pid], "hello" if d["gated"] == "power_off" else "none"), iter(())
            one.note(pid, text, state, {"action": "chat"}, d["say"])
        one.last_action[pid] = (d["action"], time.time())
        d["_more"] = gen
        return d

    def reset():
        """Benchmark hook: a new evening. Forgets chat, the brain's recap and the last suggestion."""
        last_pick.clear()
        recent_picks.clear()
        mood_wait.clear()
        pick_genres.clear()
        last_joke.clear()
        mind.timeline.clear()
        mind.last = None  # back to the default persona
        if one:
            one.reset()
        if talk:
            for pid in talk.history:
                talk.history[pid].clear()
                talk.fresh[pid] = True
                talk.suggested[pid].clear()
            talk.played.clear()

    voices = Voices(cfg["persona"])
    ids = ModelIds()
    stt_id = Path(os.path.realpath(os.environ["MOONSHINE"])).name if os.environ.get("MOONSHINE") else f"whisper@{WHISPER_URL}"
    voice_ids = {pid: ids.file_id(path) for pid, path in voices.paths.items() if path}
    log.info("models: stt %s, brain %s, chat %s, one %s, voices %s", stt_id, ids.served(LLM_URL), ids.served(CHAT_URL),
             ids.served(ONEBRAIN_URL), voice_ids)

    def models_used(d: dict, typed, pid: str, cached: bool) -> dict:
        """The model behind each step of this turn."""
        m = {"stt": "typed" if typed is not None else stt_id}
        m["brain"] = "parser" if d.get("parsed") else ids.served(ONEBRAIN_URL) if one else ids.served(LLM_URL)
        if d.get("chat_model") and talk:
            m["chat"] = ids.served(CHAT_URL)
        if d.get("action") == "web_search" and search_url:
            m["answer"] = ids.served(LLM_URL)
        m["tts"] = "cached-line" if cached else voice_ids.get(pid, "none")
        return m
    tvstate = brain.TvState()
    pool = ThreadPoolExecutor(4)
    search_url = cfg.get("search_url", "")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, b"ok", "text/plain")
            if self.path == "/models":  # what this server runs, for benchmark records
                body = {"stt": stt_id, "vad": Path(os.environ["VAD"]).name if vad else "",
                        "brain": ids.served(LLM_URL), "chat": ids.served(CHAT_URL), "one": ids.served(ONEBRAIN_URL),
                        "tts": voice_ids}
                return self._send(200, json.dumps(body).encode(), "application/json")
            if self.path == "/collect":
                return self._send(200, COLLECT_PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/collect/state":
                body = {"prompts": collect_prompts(), "done": sorted({r["id"] for r in collect_done()}),
                        "armed": collect["id"] if time.time() < collect["until"] else None, "last": collect["last"]}
                return self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/v2/voice":
                return self.voice_v2()
            if self.path == "/test/reset" and TEST_HOOKS:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))  # unread body: close() sends a TCP reset
                reset()
                return self._send(200, b"{}", "application/json")
            if self.path in ("/collect/arm", "/collect/off"):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                pid_ = body.get("id") if self.path == "/collect/arm" else None
                if pid_ and not any(p["id"] == pid_ for p in collect_prompts()):
                    return self._send(400, b"unknown prompt", "text/plain")
                collect["id"], collect["until"] = pid_, (time.time() + COLLECT_ARM_S if pid_ else 0.0)
                return self._send(200, b"{}", "application/json")
            if self.path != "/voice":
                return self._send(404, b"not found", "text/plain")
            t0 = time.time()
            if "chunked" in self.headers.get("Transfer-Encoding", ""):
                pcm = read_chunked(self.rfile)
            else:
                pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not pcm:
                return self._send(400, b"no audio", "text/plain")
            host = self.client_address[0]
            t1 = time.time()
            state_f, apps_f = pool.submit(brain.TvState.now, host), pool.submit(tvstate.installed, host)
            heard = hear(pcm)
            t2 = time.time()
            state, apps = state_f.result(), apps_f.result()
            silence, heard = heard is None, heard or ""
            pid, text = mind.pick_persona(heard)
            persona = mind.personas[pid]
            if silence or brain.is_noise(heard):
                d = nothing_heard(persona)
            else:
                try:
                    d = mind.decide(pid, text or heard, list(apps), state)
                except Exception:  # noqa: BLE001
                    log.exception("brain failed")
                    d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["unknown"][0]}
            if d["action"] == "web_search" and talk and STATEFUL_RULES and LORE_NAMES.search(text or heard):
                # a question about someone in the characters' world ("who is your wife?"): the chat model knows them
                d.update(action="chat", app="", query="", say="", chat_model=True)
            if d["action"] == "web_search" and search_url:
                try:
                    d["say"] = mind.answer(pid, text, brain.web_search(search_url, d.get("query") or text)) or d["say"]
                except Exception:  # noqa: BLE001
                    log.exception("web search failed")
            t3 = time.time()
            pool.submit(brain.act, host, d, apps, state)
            wav = voices(pid, d["say"])
            t4 = time.time()
            log.info(json.dumps({"upload_s": round(t1 - t0, 2), "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                 "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid, **d, "tv": host},
                                ensure_ascii=False))
            self._send(200, wav, "audio/wav", {"X-Transcript": urllib.parse.quote(heard),
                                               "X-Reply": urllib.parse.quote(d["say"])})

        def voice_v2(self):
            """Always answers with JSON and a spoken line, whatever fails inside."""
            try:
                return self._voice_v2()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:  # noqa: BLE001
                log.exception("voice turn failed")
            import base64
            say = "Something broke on my side. Try again."
            try:
                audio = base64.b64encode(voices(mind.default, say)).decode()
            except Exception:  # noqa: BLE001
                audio = ""
            body = json.dumps({"heard": "", "persona": mind.default, "actions": [], "error": True,
                               "voice": {"text": say, "format": "wav", "audio": audio}}).encode()
            try:
                self._send(200, body, "application/json")
            except OSError:
                pass

        def _voice_v2(self):
            t0 = time.time()
            quiet_s, pad_s = early_stt_s, early_pad_s
            if TEST_HOOKS and self.headers.get("X-Early-STT") is not None:  # A/B timing: per request, 0 = off
                quiet_s = float(self.headers["X-Early-STT"])
                pad_s = float(self.headers.get("X-Early-Pad", pad_s))
            early = EarlyHear(quiet_s, pad_s) if quiet_s and vad is not None and not (
                TEST_HOOKS and self.headers.get("X-Text") is not None) else None
            if "chunked" in self.headers.get("Transfer-Encoding", ""):
                pcm = read_chunked(self.rfile, early)
            else:
                pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not pcm:
                return self._send(400, b"no audio", "text/plain")
            try:
                tv_state = json.loads(urllib.parse.unquote(self.headers.get("X-TV-State", "")) or "{}")
            except ValueError:
                tv_state = {}
            if collect["id"] and time.time() < collect["until"]:
                return self._collect_turn(pcm, t0)
            apps = brain.apps_from_state(tv_state) or {n: p for p, n in brain.APP_NAMES.items()}
            fg = tv_state.get("foreground", "")
            state = {"screen": brain.APP_NAMES.get(fg) or (fg or "home screen"), "volume": tv_state.get("volume"),
                     "media": tv_state.get("media") or {}}
            t1 = time.time()
            typed = self.headers.get("X-Text") if TEST_HOOKS else None
            early_how = ""
            if typed is not None:
                heard = urllib.parse.unquote(typed)
            elif early is not None:
                heard, early_how = early.result(pcm)
            else:
                heard = hear(pcm)
            t2 = time.time()
            if TEST_HOOKS and self.headers.get("X-STT-Only"):  # timing tests: words only, no brain, no voice
                return self._send(200, json.dumps({"heard": heard, "early_stt": early_how, "stt_s": round(t2 - t1, 3),
                                                   "upload_s": round(t1 - t0, 3)}).encode(), "application/json")
            silence, heard = heard is None, heard or ""
            pid, text = mind.pick_persona(heard)
            persona = mind.personas[pid]
            ctx = context(pid)
            asked = text or heard
            text, rule = follow_up(asked)
            if rule:
                ctx.update(follow_up=rule, brain_in=text)
            elif text and text != heard:
                ctx["brain_in"] = text  # the persona's name taken off
            offered = None  # the answer to "open it anyway?": (decision, actions), decided here, not by the model
            if sub_offer and not silence:
                o, fresh = sub_offer[1], time.time() - sub_offer[0] < OFFER_TTL_S
                said = commands.answer(text or heard) if fresh else ""
                if said == "yes" and apps.get(o["app"]):
                    offered = ({"action": "search", "app": o["app"], "query": o["title"], "level": 0,
                                "say": random_line(persona, "open_app").format(app=o["app"], level=0, query="")},
                               [title_action(o["title"], [o["app"]], apps[o["app"]], o["url"], o.get("search", ""))])
                elif said == "no":
                    offered = ({"action": "chat", "app": "", "query": "", "level": 0,
                                "say": persona_line(persona, "sub_declined", SUB_DECLINED)}, [])
                sub_offer.clear()
                if offered:
                    ctx["offer"] = f'{o["title"]} on {o["app"]}: {said}'
                    if one:
                        one.note(pid, text or heard, state, offered[0], offered[0]["say"])
            kind = commands.greeting(text or heard) if not (offered or silence) else ""
            if kind:  # a bare greeting: one of the character's recorded greetings, in its real voice (the
                import random  # Piper voice rushed and garbled the model's short "What do you need?", 20 Dec)
                pool = [ln for ln in persona.get("lines", {}).get("hello" if kind == "hello" else "how_are_you", [])
                        if voices.cached(pid, ln)]
                pool = [ln for ln in pool if ln != last_greet.get(pid)] or pool
                if pool:
                    last_greet[pid] = random.choice(pool)
                    offered = ({"action": "chat", "app": "", "query": "", "level": 0, "say": last_greet[pid]}, [])
                    ctx["greeting"] = kind
                    if one:
                        one.note(pid, text or heard, state, offered[0], offered[0]["say"])
            waiting = bool(mood_wait) and time.time() - mood_wait[0] < MOOD_WAIT_S
            mood_wait.clear()
            jokes = persona.get("lines", {}).get("jokes") or []
            after = time.time() - last_joke.get(pid, 0) < JOKE_MORE_S and \
                last_joke.get(pid, 0) > (pick_genres[0] if pick_genres else 0)
            if jokes and not (offered or silence) and not (waiting and commands.moods(text or heard)) \
                    and commands.joke(text or heard, after):
                import random  # a recorded joke in the character's real voice; the deck runs out before one repeats
                if not joke_deck.get(pid):
                    deck = [j for j in jokes if voices.cached(pid, j)] or jokes
                    random.shuffle(deck)
                    if len(deck) > 1 and deck[-1] == last_told.get(pid):  # not the same joke twice in a row
                        deck.insert(0, deck.pop())
                    joke_deck[pid] = deck
                said = last_told[pid] = joke_deck[pid].pop()
                last_joke[pid] = time.time()
                offered = ({"action": "chat", "app": "", "query": "", "level": 0, "say": said}, [])
                ctx["joke"] = True
                if one:
                    one.note(pid, text or heard, state, offered[0], said)
            if not (offered or silence) and persona.get("lines", {}).get("ask_mood") and not PICK_LANG.search(text or heard):
                # a recommendation: ask the mood first, then a random title of that genre (never the model's
                # first idea, 20 Dec); "something else" stays in the genre; "surprise me" picks from all
                ask, genres = commands.pick_ask(text or heard), commands.moods(text or heard)
                again = bool(pick_genres) and time.time() - pick_genres[0] < PICK_MORE_S
                want = genres if (waiting or ask) and genres else \
                    (pick_genres[1] if again else ["any"]) if ask == "more" else None
                import random
                if want:
                    title = random_pick(apps, "", want)
                    if title:
                        leads = persona.get("lines", {}).get("pick") or PICK_LEAD
                        lead = last_lead[pid] = random.choice([x for x in leads if x != last_lead.get(pid)] or leads)
                        offered = ({"action": "chat", "app": "", "query": "", "level": 0,
                                    "say": lead.format(query=title, app="", level=0) + " " + picks_pool[title][0]}, [])
                        pick_genres[:] = [time.time(), want]
                        last_pick[:] = [time.time(), title]
                        recent_picks.append(title)
                        del recent_picks[:-30]
                        ctx["pick"] = f'{" ".join(want)} -> {title}'
                elif ask == "new":
                    lines = persona.get("lines", {}).get("ask_mood") or ASK_MOOD
                    lines = [ln for ln in lines if voices.cached(pid, ln)] or lines
                    offered = ({"action": "chat", "app": "", "query": "", "level": 0, "say": random.choice(lines)}, [])
                    mood_wait[:] = [time.time()]
                    ctx["ask_mood"] = True
                if offered and one:
                    one.note(pid, text or heard, state, offered[0], offered[0]["say"])
            if offered:
                d = dict(offered[0])
            elif silence or brain.is_noise(heard):
                d = nothing_heard(persona)
            else:
                try:
                    d = one_decide(pid, text or heard, list(apps), state) if one else \
                        mind.decide(pid, text or heard, list(apps), state)
                except Exception:  # noqa: BLE001
                    log.exception("brain failed")
                    d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["unknown"][0]}
            if d["action"] == "web_search" and talk and STATEFUL_RULES and LORE_NAMES.search(text or heard):
                # a question about someone in the characters' world ("who is your wife?"): the chat model knows them
                d.update(action="chat", app="", query="", say="", chat_model=True)
            if d["action"] == "web_search" and search_url:
                try:
                    d["say"] = mind.answer(pid, text, brain.web_search(search_url, d.get("query") or text)) or d["say"]
                except Exception:  # noqa: BLE001
                    log.exception("web search failed")
            spoken = (text or heard).lower()
            named = d.get("app", "") if any(n in spoken for n in mind.spoken_names(d.get("app") or "-")) else ""
            if d["action"] == "search" and not named:  # no app said: the server picks it (the title's page, else
                guessed, d["app"] = d.get("app") or "", ""  # YouTube), never a guess by the brain
                if guessed and guessed.lower() in (d.get("say") or "").lower():  # the line named the guessed app
                    d["say"] = random_line(persona, "search").format(app="YouTube", level=0, query=d.get("query") or "")
            actions = brain.plan_actions(d, apps)
            if offered:
                d, actions = dict(offered[0]), offered[1]
            elif d["action"] == "search" and d.get("query") and re.search(r"\btrailers?\b", spoken) \
                    and "YouTube" in apps:  # trailers live on YouTube, not in the streaming apps
                q = re.sub(r"\s*\btrailers?\b", "", d["query"], flags=re.I).strip()
                d["app"], d["query"] = "YouTube", f"{q or d['query']} trailer"
                actions = brain.plan_actions(d, apps)
            elif d["action"] == "search" and NOT_A_TITLE.fullmatch(d.get("query") or ""):
                # no title ("an amazing movie", "any one of them"): the character suggests one instead
                d.update(action="chat", app="", query="", say=random_line(persona, "none"))
                if talk and len(spoken.split()) >= 2:
                    d.update(chat_model=True, say="")
                actions = []
            elif d["action"] == "search" and d.get("query") and not named and not CLIPS.search(spoken) \
                    and not CLIPS.search(d["query"]):  # a title: Google TV's own search finds who has it (TV app)
                prefer = [a for a in cfg.get("prefer_apps", PREFER_APPS) if a in apps]
                mine = cfg.get("subscriptions") or cfg.get("prefer_apps", PREFER_APPS)  # services the user pays for
                got = where.offer(d["query"], list(apps), mine, state["screen"])
                if got and got["have"]:  # Google TV's search and title page, the user's order of services; the
                    d["app"], d["query"] = got["app"], got["title"]  # catalogue's link only if that page fails
                    actions = [title_action(got["title"], prefer, apps[got["app"]], got["url"], got.get("search", ""))]
                elif got:  # only on a service the user does not pay for: say so and ask, never open YouTube instead
                    key, lines = ("need_sub", NEED_SUB) if got["installed"] else ("not_here", NOT_HERE)
                    say = persona_line(persona, key, lines).format(app=got["app"], query=got["title"], level=0)
                    sub_offer[:] = [time.time(), got] if got["installed"] else []
                    d.update(action="chat", app=got["app"], query=got["title"], say=say, chat_model=False)
                    gen = d.pop("_more", None)
                    actions = []
                    if one and hasattr(gen, "close"):  # the model's turn: stop its "Playing it now" and record
                        gen.close()                    # that it asked instead (closed, it writes no history)
                        one.note(pid, text or heard, state, {"action": "chat"}, say)
                    elif one:  # the fast parser's turn, already recorded as a search
                        one.amend(pid, {"action": "chat"}, say)
                else:  # the catalogue does not know it: Google TV's own search finds who has it (TV app)
                    actions = [{"type": "find_title", "query": d["query"], "prefer": prefer,
                                "fallback": brain.plan_actions({**d, "app": "YouTube"}, apps)}]
            elif d["action"] == "search" and d.get("query") and (
                    d.get("app") not in ("YouTube", "YouTube Music", *brain.TITLE_INTENTS) or not named):
                hit = where.find(d["query"], list(apps), named, state["screen"])  # the title page, no search hop
                if hit and apps.get(hit["app"]):
                    d["app"], d["query"] = hit["app"], hit["title"]
                    actions = [title_action(hit["title"], [hit["app"]], apps[hit["app"]], hit["url"], hit.get("search", ""))]
                    opening = persona.get("lines", {}).get("open_app")
                    if opening:
                        import random
                        d["say"] = random.choice(opening).format(app=hit["app"], level=0, query="")
            swapped = None  # (old title, new title) when the model's suggestion was replaced by a random one
            said = SUGGESTED.search(d.get("say") or "") if d["action"] == "chat" and one and not offered else None
            if said and ASKS_PICK.search(spoken) and not PICK_KIND.search(spoken) and not PICK_BACK.search(spoken) \
                    and not PICK_BACK.search(d["say"]):
                new = random_pick(apps, said.group(1))
                if new:
                    swapped = (said.group(1), new)  # the model's next sentences describe its own title: dropped
                    end = "?" if d["say"][said.end():].lstrip().startswith("?") else "."
                    d["say"] = (d["say"][:said.start()] + "\"" + new + "\"" + end + " " + picks_pool[new][0]).strip()
                    ctx["random_pick"] = f"{said.group(1)} -> {new}"
                    gen = d.pop("_more", None)
                    if hasattr(gen, "close"):
                        gen.close()  # closed, it writes no history: record what was really said
                    one.note(pid, text or heard, state, {"action": "chat"}, d["say"])
            if said:
                recent_picks.append(swapped[1] if swapped else said.group(1))
                del recent_picks[:-30]
            pick = re.search(r"[Ss]ay play ([^.?!]+)", d.get("say") or "") if d["action"] == "chat" else None
            if pick and STATEFUL_RULES and cfg.get("picks") and pick.group(1).strip().lower() not in ("it", "that", "this") \
                    and not where.find(pick.group(1).strip(), list(apps)):
                import random  # the brain suggested a title no installed app has (or that does not exist)
                d["say"] = d["say"].replace(pick.group(1).strip(), random.choice(cfg["picks"]))
            pick = re.search(r"[Ss]ay play ([^.?!,]+)", d.get("say") or "") if d["action"] == "chat" else None
            if pick and pick.group(1).strip().lower() not in ("it", "that", "this"):
                last_pick[:] = [time.time(), pick.group(1).strip()]
                where.prefetch(last_pick[1].strip('"'))
            elif d["action"] == "chat" and re.search(r"\b(?:[Hh]ow about|[Tt]ry)\s+([A-Z0-9][^,.?!]+)", d.get("say") or ""):
                last_pick[:] = [time.time(), re.search(r"\b(?:[Hh]ow about|[Tt]ry)\s+([A-Z0-9][^,.?!]+)", d["say"]).group(1).strip()]
                where.prefetch(last_pick[1].strip('"'))
            if d["action"] == "search" and not voices.cached(pid, d["say"]) and not voices.paths.get(pid) \
                    and persona.get("search_cached"):
                import random
                d["say"] = random.choice(persona["search_cached"])  # the query cannot be pre-rendered
            if d["action"] == "chat" and not voices.cached(pid, d["say"]) and not voices.paths.get(pid) \
                    and GREETING.search(text or heard) and persona.get("lines", {}).get("hello"):
                import random
                d["say"] = random.choice(persona["lines"]["hello"])  # a greeting, in the character's real voice
            if d["action"] in ("open_app", "search") and not actions:  # no app or title understood
                d["say"] = "Which one?" if d["action"] == "open_app" else "What should I search?"
            if d["action"] in NOT_READY and talk:  # nothing can carry it out yet: the character answers instead
                d.update(action="chat", chat_model=True, say="", note=" (The TV cannot do this yet. Say so in character.)")
                actions = []
            elif d["action"] in NOT_READY:  # understood, but nothing can carry it out yet: say so
                d["say"], actions = "Heard you, but I can't do that one yet.", []
            more = d.pop("_more", None) or iter(())  # further sentences, spoken after the first
            if d.get("chat_model") and talk:
                more = chat_lines(pid, text or heard, d.pop("note", ""))
                d["say"] = next(more, "") or random_line(persona, "unknown")
            elif talk and d["action"] != "none":  # a command turn: chat remembers what was done, title included
                done = d["say"]
                if d.get("query") and actions:
                    done += f' (Put on {d["query"]}' + (f' on {d["app"]}' if d.get("app") else "") + ".)"
                talk.note(pid, text or heard, done, d["query"] if d.get("query") and actions else "")
            streaming = self.headers.get("X-Stream") == "1"
            if not streaming:  # old app: one reply with every sentence
                d["say"] = " ".join([d["say"], *more])
            t3 = time.time()
            wav = voices(pid, d["say"])
            t4 = time.time()
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                import base64
                first = {"heard": heard, "persona": pid, "actions": actions,
                         "voice": {"text": d["say"], "format": "wav", "audio": base64.b64encode(wav).decode()},
                         "timing": {"early_stt": early_how, "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                    "tts_s": round(t4 - t3, 2)}}
                if TEST_HOOKS:
                    first["decision"] = {k: v for k, v in d.items() if k != "say"}
                self.wfile.write(json.dumps(first, ensure_ascii=False).encode() + b"\n")
                self.wfile.flush()
                for s in more:
                    w = voices(pid, s)
                    self.wfile.write(json.dumps({"voice": {"text": s, "format": "wav",
                                                           "audio": base64.b64encode(w).decode()}}).encode() + b"\n")
                    self.wfile.flush()
                    d["say"] += " " + s
            if d.get("chat_model"):
                m = re.search(r"[Ss]ay play ([^.?!,]+)", d["say"]) or QUOTED.search(d["say"])
                if m and m.group(1).strip().lower() not in ("it", "that", "this"):
                    last_pick[:] = [time.time(), m.group(1).strip()]
                if mind.timeline:
                    mind.timeline[-1][3]["say"] = d["say"]
            turn = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "audio_s": round(len(pcm) / 32000, 2),
                    "upload_s": round(t1 - t0, 2), "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                    "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid, "decision": d, "actions": actions,
                    "screen": state["screen"], "cached_voice": voices.cached(pid, d["say"]), "context": ctx}
            if early_how:
                turn["early_stt"] = early_how
            turn["models"] = models_used(d, typed, pid, turn["cached_voice"])
            turn["first_audio_s"] = round(t4 - t1, 2)  # end of upload to the first spoken audio ready
            turn["total_s"] = round(time.time() - t1, 2)
            log.info(json.dumps(turn, ensure_ascii=False))
            save_turn(turn, pcm)
            if streaming:
                return
            import base64
            body = json.dumps({"heard": heard, "persona": pid, "actions": actions,
                               "voice": {"text": d["say"], "format": "wav", "audio": base64.b64encode(wav).decode()},
                               "timing": {"early_stt": early_how, "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                          "tts_s": round(t4 - t3, 2)}}, ensure_ascii=False).encode()
            self._send(200, body, "application/json")

        def _collect_turn(self, pcm: bytes, t0: float):
            """Test-set recording: save the clip with the armed prompt's label, run nothing on the TV."""
            label = next((p for p in collect_prompts() if p["id"] == collect["id"]), None)
            collect["id"], collect["until"] = None, 0.0
            t1 = time.time()
            heard = stt(pcm)
            row = {**(label or {}), "heard": heard, "stt_s": round(time.time() - t1, 2),
                   "audio_s": round(len(pcm) / 32000, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            try:
                (COLLECT_DIR / "clips").mkdir(parents=True, exist_ok=True)
                name = f"{row.get('id', 'x')}-{time.strftime('%H%M%S')}.wav"
                (COLLECT_DIR / "clips" / name).write_bytes(pcm_to_wav(pcm))
                row["clip"] = f"clips/{name}"
                with open(COLLECT_DIR / "collect.jsonl", "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as e:
                log.warning("collect: %s", e)
            collect["last"] = row
            log.info("collect %s heard=%r", row.get("id"), heard)
            body = {"heard": heard, "persona": mind.default, "actions": [],
                    "voice": {"text": "", "format": "wav", "audio": ""}}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")

        def _send(self, code, body, ctype, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    port = int(os.environ.get("PORT", 8765))
    log.info("edge server on :%d (speech %s, llm %s)", port, os.environ.get("MOONSHINE") or WHISPER_URL, LLM_URL)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
