"""Interpret playlist requests as catalog filters and audio-feature targets."""

from dataclasses import dataclass
import re

from artist_model import artist_key


MOOD_TERMS = {
    "Focus": r"focus|study|studying|reading|working|coding|concentrat\w*|lo[ -]?fi",
    "Slow down": r"chill\w*|relax\w*|calm|mellow|sleep\w*|unwind\w*|soft|quiet",
    "Feel good": r"happy|cheerful|sunny|upbeat|uplift\w*|feel[ -]good|optimistic",
    "Get moving": r"work\s?out|running|gym|energetic|high[ -]energy|party|dancing|danceable",
    "After dark": r"late[ -]night|moody|dark|sad|melanchol\w*|night[ -]drive",
    "Romantic": r"romantic|romance|love songs?|date[ -]night",
}
GENRE_ALIASES = {
    "Hip-Hop": ("hip hop", "hip-hop"),
    "R&B": ("r&b", "rnb", "rhythm and blues"),
    "Electronic": ("electronic", "edm", "electronica"),
    "Classical": ("classical", "classical music"),
    "Soundtrack": ("soundtrack", "film score", "film scores"),
    "K-Pop": ("kpop", "k-pop", "k pop", "korean pop"),
    "Hindi Film": ("hindi", "hindi film", "bollywood"),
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


def parse_prompt(
    prompt: str, mood: str, genres: list[str], length: int, discovery: int,
    available_genres: list[str], artists: dict[str, str],
) -> Intent:
    prompt = prompt.strip()
    seeds, only, unknown = [], [], []
    artist_clause = re.compile(
        r'\b(similar to|inspired by|like|by)\s+(?:"([^"]+)"|“([^”]+)”|([^,;.!?]+))',
        re.IGNORECASE,
    )
    def resolve_artist(match: re.Match) -> str:
        relation, quoted, curly_quoted, free_text = match.groups()
        phrase = quoted or curly_quoted or free_text
        words = phrase.split()
        # Longest matching prefix handles "like Daft Punk for a road trip".
        sizes = (len(words),) if not free_text else range(min(len(words), 10), 0, -1)
        for size in sizes:
            found = artists.get(artist_key(" ".join(words[:size])))
            if found:
                (only if relation.lower() == "by" else seeds).append(found)
                return " " + " ".join(words[size:])
        unknown.append(phrase.strip())
        return " "

    text = artist_clause.sub(resolve_artist, prompt).casefold()
    excluded, included = [], []
    genre_by_alias = {}
    for genre in available_genres:
        if genre in {"Study", "Happy", "Sad", "Sleep", "Romance", "Party", "Chill"}:
            continue
        for alias in GENRE_ALIASES.get(genre, (genre.casefold(), genre.casefold().replace(" ", "-"))):
            genre_by_alias[alias] = genre
    if genre_by_alias:
        terms = "|".join(map(re.escape, sorted(genre_by_alias, key=len, reverse=True)))
        pattern = rf"(?<!\w)(?:(no|without|exclude)\s+(?:any\s+)?)?({terms})s?(?!\w)"
        for match in re.finditer(pattern, text):
            genre = genre_by_alias[match[2]]
            (excluded if match[1] else included).append(genre)
        included = list(dict.fromkeys(genre for genre in included if genre not in excluded))
        excluded = list(dict.fromkeys(excluded))

    detected_mood = next(
        (name for name, pattern in MOOD_TERMS.items() if re.search(rf"\b(?:{pattern})\b", text)),
        None,
    )
    adjustments = {}
    if re.search(r"\b(instrumentals?|no lyrics|without vocals|no vocals|wordless)\b", text):
        adjustments["instrumentalness"] = 0.95
    if re.search(r"\b(unplugged|acoustic)\b", text):
        adjustments["acousticness"] = 0.88
    if re.search(r"\b(upbeat|up[ -]tempo|fast[ -]paced)\b", text):
        adjustments.update(energy=0.78, danceability=0.76)
    if re.search(r"\b(down[ -]tempo|low[ -]energy)\b", text):
        adjustments["energy"] = 0.22
    deep = re.search(r"\b(deep cuts|deeper cuts|hidden gems|underground|obscure)\b", text)
    familiar = re.search(r"\b(hits|popular|mainstream|familiar)\b", text)
    if deep:
        discovery = 100
    elif familiar:
        discovery = 0
    count = re.search(r"\b(\d{1,3})[ -]+(?:[a-z][\w&-]*\s+){0,5}(?:tracks?|songs?)\b", text)
    if count:
        length = max(5, min(30, int(count[1])))
    return Intent(
        detected_mood or mood, tuple(included or genres), tuple(excluded),
        tuple(dict.fromkeys(seeds)), tuple(dict.fromkeys(only)),
        tuple(dict.fromkeys(unknown)), adjustments, discovery, length,
        bool(not prompt or detected_mood or included or excluded or seeds or only
             or adjustments or deep or familiar or count),
    )
