"""Interpret playlist requests as catalog filters and audio-feature targets."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from artist_model import artist_key


MOOD_TERMS = {
    "Focus": r"focus|study|studying|reading|working|coding|concentrat\w*|lo[ -]?fi",
    "Slow down": r"chill\w*|relax\w*|calm|mellow|sleep\w*|unwind\w*|soft|quiet",
    "Feel good": r"happy|cheerful|sunny|upbeat|uplift\w*|feel[ -]good|optimistic",
    "Get moving": r"work\s?out|running|gym|energetic|high[ -]energy|party|dancing|danceable",
    "After dark": r"late[ -]night|moody|dark|sad|melanchol\w*|night[ -]drive",
    "Romantic": r"romantic|romance|love songs?|date[ -]night",
}
CONTEXT_MOODS = (
    (
        r"\b(?:worst\s+(?:exam|day)|(?:failed|bombed|flunked)\s+(?:\w+\s+){0,3}(?:exam|test)"
        r"|heartbreak|break[ -]?up|got dumped|everything went wrong|a brutal rejection"
        r"|missing someone|got ghosted|crying in (?:the shower|my room)"
        r"|homesick|unrequited love|friendship breakup|staring at the ceiling)\b",
        "After dark", {"valence": 0.18, "energy": 0.34},
    ),
    (
        r"\b(?:decompress|after a long day|need to breathe|rainy (?:day|afternoon)"
        r"|feeling overwhelmed|running on empty|mentally exhausted"
        r"|train ride|long flight|plane ride|slow mornings?|morning coffee"
        r"|sunday mornings?|coffee shops?|staring out (?:the|a) window|bedtime"
        r"|burn(?:ed|t) out|need a break|taking a breather|self[ -]care|wind(?:ing)? down)\b",
        "Slow down", {"energy": 0.26},
    ),
    (
        r"\b(?:ace[ds]?\s+(?:\w+\s+){0,3}(?:exam|test)|got the job|good news"
        r"|on top of the world|celebrat\w*|pick[ -]me[ -]up|cheer me up"
        r"|passed my exam|finally free|new beginnings|good hair day)\b",
        "Feel good", {"valence": 0.85},
    ),
    (
        r"\b(?:getting ready to go out|pre[ -]?game|getting hyped|hype me up"
        r"|cleaning (?:my|the) room|doing (?:the )?chores|getting ready for (?:a|the) night out"
        r"|cardio|lifting weights|dance floor|gym motivation)\b",
        "Get moving", {"energy": 0.81, "danceability": 0.79},
    ),
    (
        r"\b(?:main[ -]character(?: energy)?|walk(?:ing)? into (?:a|the) room"
        r"|confidence boost|get ready with me|feeling unstoppable|runway walk)\b",
        "Get moving", {"energy": 0.73, "danceability": 0.73},
    ),
    (
        r"\b(?:walking (?:home|alone) at night|city lights|empty streets|last train home"
        r"|3\s?a\.?m\.? thoughts|can['’]t stop thinking)\b",
        "After dark", {"valence": 0.29, "energy": 0.43},
    ),
    (
        r"\b(?:first date|candlelit dinner|falling in love|crush on someone"
        r"|dinner for two|slow danc(?:e|ing))\b",
        "Romantic", {"energy": 0.38, "valence": 0.58},
    ),
    (
        r"\b(?:deadlines?|deep work|lock(?:ing)?[ -]in|exam prep|writing a paper"
        r"|working on (?:my|a) project|finishing (?:my|an) assignment"
        r"|academic comeback|pulling an all[ -]nighter|cramming for|doing homework)\b",
        "Focus", {"instrumentalness": 0.86, "energy": 0.35},
    ),
    (
        r"\b(?:summer nostalgia|old memories|missing the old days|growing up"
        r"|the credits roll|end credits|the end of summer)\b",
        "After dark", {"valence": 0.4, "energy": 0.43},
    ),
    (
        r"\b(?:travel(?:l?ing)?|road[ -]?trips?|commut(?:e|ing)|vacation|scenic drive"
        r"|golden hour|beach day|windows down|weekend plans|day out with friends)\b",
        "Feel good", {"energy": 0.62, "valence": 0.72},
    ),
)
GENRE_ALIASES = {
    "Hip-Hop": ("hip hop", "hip-hop"),
    "R&B": ("r&b", "rnb", "rhythm and blues"),
    "Electronic": ("electronic", "edm", "electronica"),
    "Classical": ("classical", "classical music"),
    "Soundtrack": ("soundtrack", "film score", "film scores"),
    "K-Pop": ("kpop", "k-pop", "k pop", "korean pop"),
    "Hindi Film": ("hindi", "hindi film"),
    "Bollywood": ("bollywood", "bollywood music", "bollywood film"),
    "Worship": ("worship", "church music", "church songs", "christian music", "christian songs", "hymn"),
    "Lo-Fi": ("lo-fi", "lofi", "lo fi", "chill beats", "study beats"),
    "Alt Pop": ("alt-pop", "alt pop", "alternative pop"),
    "Alt R&B": ("alt-r&b", "alt r&b", "alternative r&b"),
    "Neo-Soul": ("neo-soul", "neo soul", "neosoul"),
    "Pop-Punk": ("pop-punk", "pop punk"),
    "Nu-Metal": ("nu-metal", "nu metal", "numetal"),
    "Afrobeats": ("afrobeats", "afro beats", "afro-beats"),
    "Desi Hip-Hop": ("desi hip-hop", "desi hip hop", "desi rap", "indian hip hop"),
    "Desi Pop": ("desi pop", "indian pop"),
}
ARTIST_MARKER = re.compile(
    r'"[^"]*"|“[^”]*”|\b(?P<relation>similar to|inspired by'
    r'|(?:don[\'’]t include|do not include|not by|exclude|avoid|skip|without|no)'
    r'(?:\s+(?:tracks?|songs?)\s+by)?'
    r'|include(?:\s+(?:tracks?|songs?)\s+by)?'
    r'|(?<!sounds )(?<!sound )(?<!feels )(?<!feel )like|by)\s+',
    re.IGNORECASE,
)
ARTIST_SEPARATOR = re.compile(r"^\s*(?:(?:,\s*)?(?:and|or|&)\s+|,\s*)", re.IGNORECASE)
QUOTED_ARTIST = re.compile(r'^\s*(?:"([^"]+)"|“([^”]+)”)')
NEGATIVE_PREFIX = re.compile(
    r"\b(?:no|not|without|avoid|skip|exclude|less|anything but|everything but)\s+"
    r"(?:(?:too|very|so|any|much|anything)\s+)*$",
)
OPEN_MIX = re.compile(
    r"^(?:(?:something|anything)(?:\s+random)?|(?:some\s+)?random(?:\s+(?:songs|tracks|music))?"
    r"|surprise me|whatever)[.?!\s]*$",
    re.IGNORECASE,
)
REQUEST_BOUNDARY = r"\b(?:play|give me|put on|queue up|(?<!anything )(?<!everything )but|instead)\s+"


@lru_cache(maxsize=1)
def sentiment_analyzer() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def sentiment_mood(text: str) -> tuple[str | None, dict[str, float]]:
    """Use sentiment only when the request has a clear emotional signal."""
    phrase = re.split(REQUEST_BOUNDARY, text, flags=re.IGNORECASE)[-1].strip()
    if not phrase or OPEN_MIX.fullmatch(phrase) or re.match(r"(?i)^(?:anything|everything) but\b", phrase):
        return None, {}
    polarity = sentiment_analyzer().polarity_scores(phrase.replace("’", "'"))["compound"]
    if abs(polarity) < 0.28:
        return None, {}
    valence = round(0.5 + 0.38 * polarity, 2)
    if polarity > 0:
        return "Feel good", {"valence": valence}
    return "After dark", {"valence": valence, "energy": 0.34, "danceability": 0.44}


def positive_match(pattern: str, text: str) -> bool:
    return any(
        not NEGATIVE_PREFIX.search(text[:match.start()])
        for match in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)", text)
    )


def artist_at_start(text: str, artists: dict[str, str]) -> tuple[str | None, str]:
    """Match the longest catalog name and keep the trailing prompt words."""
    text = text.lstrip()
    quoted = QUOTED_ARTIST.match(text)
    if quoted:
        name = quoted[1] or quoted[2]
        return artists.get(artist_key(name)), text[quoted.end():]
    words = list(re.finditer(r"\S+", text))
    for word in reversed(words[:10]):
        name = text[:word.end()].rstrip(",;!?")
        if found := artists.get(artist_key(name)):
            return found, text[len(name):]
    return None, text


def parse_artist_clauses(
    prompt: str, artists: dict[str, str], genre_pattern: str,
) -> tuple[str, list[str], list[str], list[str], list[str], list[str], list[str]]:
    seeds, only, requested, unknown, excluded, missing_only = [], [], [], [], [], []
    clauses = [match for match in ARTIST_MARKER.finditer(prompt) if match["relation"]]
    if not clauses:
        return prompt, seeds, only, requested, unknown, excluded, missing_only
    remaining = []
    cursor = 0
    for index, clause in enumerate(clauses):
        if clause.start() < cursor:
            continue
        remaining.append(prompt[cursor:clause.start()])
        end = clauses[index + 1].start() if index + 1 < len(clauses) else len(prompt)
        cursor = end
        segment = prompt[clause.end():]
        relation = clause["relation"].casefold()
        negative = relation not in {"similar to", "inspired by", "like", "by"} and not relation.startswith("include")
        if negative:
            target = excluded
        elif relation.startswith("include"):
            target = requested
        else:
            target = only if relation == "by" else seeds
        starts_with_genre = genre_pattern and re.match(
            rf"\s*(?:any\s+)?(?:{genre_pattern})(?!\w)", segment, re.IGNORECASE,
        )
        audio_term = re.match(r"\s*(?:any\s+)?(?:vocals|lyrics)\b", segment, re.IGNORECASE)
        if negative and (starts_with_genre or audio_term) and "by" not in relation:
            remaining.append(prompt[clause.start():end])
            continue
        if relation == "include" and starts_with_genre:
            remaining.append(prompt[clause.end():end])
            continue
        transport = re.match(r"\s*(?:train|car|bus|plane|bike|foot)\b", segment, re.IGNORECASE)
        if relation == "by" and transport and re.search(
            r"\b(?:travel\w*|commut\w*|trip|journey|going|rid\w*)\s*$",
            prompt[:clause.start()], re.IGNORECASE,
        ):
            cursor = clause.end() + transport.end()
            continue
        found, tail = artist_at_start(segment, artists)
        if found:
            target.append(found)
            while separator := ARTIST_SEPARATOR.match(tail):
                following, rest = artist_at_start(tail[separator.end():], artists)
                if following is None:
                    break
                target.append(following)
                tail = rest
            cursor = len(prompt) - len(tail)
            continue
        segment = prompt[clause.end():end]
        if negative and "by" not in relation:
            remaining.append(clause[0] + segment)
            continue
        if relation.startswith("include") and starts_with_genre:
            remaining.append(segment)
            continue
        if relation == "by" and transport:
            remaining.append(segment[transport.end():])
            continue
        if relation == "like" and re.match(r"\s*(?:a|an|the)\s+", segment, re.IGNORECASE):
            remaining.append(segment)
            continue
        quoted = QUOTED_ARTIST.match(segment)
        if quoted:
            name = quoted[1] or quoted[2]
            tail = segment[quoted.end():]
        else:
            parts = re.split(
                r"(?=\s+(?:for|without|no|but|with)\s|[,;!?])", segment, maxsplit=1,
                flags=re.IGNORECASE,
            )
            name, tail = parts[0], parts[1] if len(parts) == 2 else ""
        if name.strip():
            (missing_only if relation == "by" else unknown).append(name.strip().strip('"“”'))
        remaining.append(tail)
    remaining.append(prompt[cursor:])
    return " ".join(remaining), seeds, only, requested, unknown, excluded, missing_only


@dataclass(frozen=True)
class Intent:
    mood: str
    genres: tuple[str, ...]
    excluded_genres: tuple[str, ...]
    similar_artists: tuple[str, ...]
    only_artists: tuple[str, ...]
    unknown_artists: tuple[str, ...]
    adjustments: dict[str, float]
    discovery: int
    length: int
    recognized: bool = True
    include_artists: tuple[str, ...] = ()
    tagged_only: bool = False
    excluded_artists: tuple[str, ...] = ()
    missing_only_artists: tuple[str, ...] = ()
    unavailable_genres: tuple[str, ...] = ()


def parse_prompt(
    prompt: str, mood: str, genres: list[str], length: int, discovery: int,
    available_genres: list[str], artists: dict[str, str], *, known_genres: tuple[str, ...] = (),
) -> Intent:
    prompt = unicodedata.normalize("NFKC", prompt).translate(
        str.maketrans(dict.fromkeys("‐‑‒–—−", "-")),
    ).strip()
    excluded, included = [], []
    genre_by_alias = {}
    for genre in dict.fromkeys((*GENRE_ALIASES, *known_genres, *available_genres)):
        if genre in {"Study", "Happy", "Sad", "Sleep", "Romance", "Party", "Chill"}:
            continue
        for alias in GENRE_ALIASES.get(genre, (genre.casefold(), genre.casefold().replace(" ", "-"))):
            genre_by_alias[alias] = genre
    terms = "|".join(map(re.escape, sorted(genre_by_alias, key=len, reverse=True)))
    wording, seeds, only, requested, unknown, excluded_artists, missing_only = parse_artist_clauses(
        prompt, artists, terms,
    )
    text = wording.casefold()
    sentiment_text = wording
    if terms:
        pattern = (
            rf"(?<!\w)(?:(no|without|exclude|avoid|skip|not|don['’]t include|do not include|anything but|everything but)"
            rf"\s+(?:any\s+)?)?({terms})s?(?!\w)"
        )
        sentiment_text = re.sub(pattern, " ", wording, flags=re.IGNORECASE)
        previous_end = 0
        excluding = False
        for match in re.finditer(pattern, text):
            genre = genre_by_alias[match[2]]
            gap = text[previous_end:match.start()]
            in_list = re.fullmatch(r"\s*(?:[,/&]|\band\b|\bor\b|\bnor\b|\s)+", gap)
            excluding = bool(match[1] or (excluding and in_list))
            (excluded if excluding else included).append(genre)
            previous_end = match.end()

    request = re.split(REQUEST_BOUNDARY, text)
    detected_mood = None
    adjustments = {}
    context_matched = False
    for phrase in reversed(request):
        contexts = [
            (pattern, context_mood, targets)
            for pattern, context_mood, targets in CONTEXT_MOODS
            if positive_match(pattern, phrase)
        ]
        # Words inside a situation can carry a different meaning, e.g.
        # "running on empty" or "slow dancing".
        explicit = phrase
        for pattern, _, _ in contexts:
            explicit = re.sub(pattern, " ", explicit)
        detected_mood = next((
            name for name, pattern in MOOD_TERMS.items() if positive_match(pattern, explicit)
        ), None)
        if detected_mood:
            break
        if contexts:
            context_matched = True
            _, context_mood, targets = contexts[0]
            if mood == "Any" or mood == context_mood:
                detected_mood = context_mood
                adjustments.update(targets)
            break
    inferred_sentiment = False
    if mood == "Any" and detected_mood is None:
        sentiment_text = re.sub(
            r"\b(?:no|without)\s+(?:any\s+)?(?:lyrics|vocals)\b", " ", sentiment_text,
            flags=re.IGNORECASE,
        )
        detected_mood, targets = sentiment_mood(sentiment_text)
        inferred_sentiment = detected_mood is not None
        adjustments.update(targets)
    if re.search(r"\b(instrumentals?|no lyrics|without vocals|no vocals|wordless)\b", text):
        adjustments["instrumentalness"] = 0.95
    if positive_match(r"unplugged|acoustic", text):
        adjustments["acousticness"] = 0.88
    if positive_match(r"upbeat|up[ -]tempo|fast[ -]paced", text):
        adjustments.update(energy=0.78, danceability=0.76)
    if positive_match(r"down[ -]tempo|low[ -]energy", text):
        adjustments["energy"] = 0.22
    deep = positive_match(r"deep cuts|deeper cuts|hidden gems|underground|obscure|never heard before", text)
    familiar = positive_match(r"hits|popular|mainstream|familiar", text)
    if deep:
        discovery = 100
    elif familiar:
        discovery = 0
    count = re.search(r"\b(\d{1,3})[ -]+(?:[a-z][\w&-]*\s+){0,5}(?:tracks?|songs?|hits)\b", text)
    if count:
        length = max(5, min(30, int(count[1])))
    open_mix = bool(OPEN_MIX.fullmatch(request[-1].strip()))
    recognized = bool(
        not prompt or detected_mood or context_matched or included or excluded or seeds
        or only or requested or excluded_artists or missing_only or adjustments or deep or familiar or count
        or open_mix
    )
    available = set(available_genres)
    requested_genres = tuple(dict.fromkeys(included or genres))
    return Intent(
        detected_mood or mood, tuple(genre for genre in requested_genres if genre in available),
        tuple(genre for genre in dict.fromkeys(excluded) if genre in available),
        tuple(dict.fromkeys(seeds)), tuple(dict.fromkeys(only)),
        tuple(dict.fromkeys(unknown)), adjustments, discovery, length,
        recognized,
        tuple(dict.fromkeys(requested)),
        (not prompt or not recognized or open_mix or inferred_sentiment or (not detected_mood and not adjustments))
        and not (genres or included or only or seeds or requested),
        tuple(dict.fromkeys(excluded_artists)),
        tuple(dict.fromkeys(missing_only)),
        tuple(genre for genre in requested_genres if genre not in available),
    )
