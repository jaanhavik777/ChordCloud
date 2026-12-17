# ChordCloud

ChordCloud builds Spotify playlists from natural-language requests and optional
controls. Try `15 upbeat electronic tracks like "Daft Punk", no vocals` or
`10 jazz tracks for studying, no pop`. Connect Spotify to save a private
playlist, open individual tracks, or download the mix as a CSV.
Choose **Review prompt** to check and change the inferred settings before
generating, or **Build playlist** to generate immediately.
Leave **Mood** on **Any** to infer a mood from supported situations, such as
“how the world feels after your worst exam,” “morning coffee,”
“main character energy,” or “10 indie tracks for golden hour.” When those rules
find no cue, ChordCloud uses [VADER](https://github.com/cjhutto/vaderSentiment)
locally to estimate sentiment in English. Neutral prompts such as “surprise me”
can build without a mood target. Worship and gospel tracks stay out of general
mixes when identified by catalog tags, credited artists, or known hymn titles.
An explicit genre or artist request can include them.
After building, choose a track under **Edit this mix** to keep it, replace it
in place, or remove it. Spotify and CSV export use the edited track order.
Choose **Try another mix** to refresh the other tracks with the same settings.
Tracks you kept and one track per fulfilled artist inclusion stay in place.
Use **Undo last edit** to restore the preceding mix after refreshing, replacing,
or removing tracks, including when you remove the last track.
Use **Quick picks** to browse styles such as Global & Regional, Electronic &
Dance, or Lo-fi & Chill Beats. A genre in your prompt or the genre filter takes
precedence over the quick pick.
Broad requests such as `party` leave out tracks tagged with regional styles.
Request a regional genre or artist explicitly to include it.
If a requested genre is missing from the current catalog, the review asks you
whether to build with the available genres or change the filters. Small genres
can still return fewer tracks than requested.

## Run locally

Use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Configure Spotify

Create a Web API app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
Register an exact redirect URI for each environment. Use
`http://127.0.0.1:8501/` locally and the app’s HTTPS URL in production, with the
same trailing slash in both Spotify and ChordCloud.

Set the following as environment variables, place them in the ignored project
`.env` or `.streamlit/secrets.toml` file, or enter them in the Community Cloud
Secrets panel.

```toml
SPOTIPY_CLIENT_ID = "your-client-id"
SPOTIPY_REDIRECT_URI = "http://127.0.0.1:8501/"
```

Open the builder, create a mix, select **Connect Spotify**, and open the
authorization tab. After approving, return to the original tab and select
**Finish connecting**, then **Save playlist to Spotify**. Disconnecting clears the
connection from the current ChordCloud session. Spotify sign-in uses Authorization
Code with S256 PKCE, so it only needs the client ID and redirect URI. The callback and builder use the
same app process, so deploy as one replica for this in-memory flow.

Spotify Personal access requires a Premium app owner and allows the owner and
up to five additional allowlisted accounts. Business access requires a registered,
verified business and Spotify approval for the integration. [Spotify access tiers](https://developer.spotify.com/personal/documentation/web-api/concepts/access-tiers)

## Publish on Streamlit Community Cloud

1. Push the project to a GitHub repository your Streamlit account can access.
   Include the app code, `SpotifyFeatures.csv`, `data/artist_affinity.npz`,
   `masthead.html`, `requirements.txt`, and `.streamlit/config.toml`.
2. In Community Cloud, create an app with that repository, its branch, and
   `app.py` as the entry point. Select Python 3.12 in Advanced settings.
3. Open the deployed URL in a signed-out browser and on a phone. Build a mix,
   review an unavailable genre, keep a track, try another mix, and download the CSV.
4. If enabling Spotify, register the exact production redirect URL and set the
   production secrets. From a fresh browser session, connect an eligible account
   and save a playlist. Open it in Spotify and verify its visibility and track order.
   The public builder and CSV export work without Spotify credentials.

[Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## How recommendations work

The local prompt interpreter extracts supported moods, genres, genre exclusions,
artist references, track counts, and discovery preferences. Use `like "artist"`
for similar artists, `include "artist"` to add at least one track by that artist,
and `by "artist"` to restrict the mix to that artist. You can combine artists
or ask to exclude artists and genres, such as `indie, include Tame Impala and MGMT, no pop or jazz`.
Artist filters use the catalog’s lead artist credit. Audio preferences
such as “no vocals” influence ranking based on audio features.

The ranker scores catalog tracks against targets for energy, valence,
danceability, acousticness, and instrumentalness. Artist-inspired requests also
use the seed artists’ audio profiles and, when available, co-listening affinity
from a collaborative model fitted on 1,257 Last.fm listener profiles. ChordCloud
uses the content score when it has no collaborative signal for the seed. It
also adjusts for discovery, removes duplicates, and diversifies artists.

The base catalog is a historical audio-feature snapshot matching the
[Ultimate Spotify Tracks DB](https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db).
The app uses Spotify track IDs for links and saving. Track availability varies
by region.

### Expanded catalog

Place these optional sources in `data/` to enable them. Keep the ZIP as-is.
The base catalog continues to work by itself.

| Local filename | Dataset | Coverage |
| --- | --- | --- |
| `spotify-genre-tracks.csv` | [Maharshi Pandya, Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) | Genre tags, audio features, and popularity, including K-pop and Filmi |
| `spotify-million.zip` | [Amitansh Joshi, Spotify 1 Million Tracks](https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks) | Additional genre tags, audio features, and popularity |
| `spotify-expanded.parquet` | [Arpan Paul, Acoustic Features From Spotify](https://huggingface.co/datasets/P-Arpan/Mood_Based_Music_Search) | Broad mood and artist retrieval with audio features. Genre and popularity are unavailable |

```powershell
curl.exe -fL "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/635b034/dataset.csv" -o data/spotify-genre-tracks.csv
curl.exe -fL "https://www.kaggle.com/api/v1/datasets/download/amitanshjoshi/spotify-1million-tracks" -o data/spotify-million.zip
curl.exe -fL "https://huggingface.co/datasets/P-Arpan/Mood_Based_Music_Search/resolve/67fc77d/Spotify_Audio_features.parquet" -o data/spotify-expanded.parquet
```

The loader preserves source genre memberships and deduplicates Spotify IDs in
each mix. Genre-filtered requests use tagged tracks. K-pop and subgenres such as
hyperpop, phonk, and Desi hip-hop also use curated artist credits as a proxy for
track-level genre. Hindi Film includes a subset of Filmi tracks based on artist
credits, a proxy for language. **Bollywood** is a separate genre option that uses
known soundtrack tracks and Filmi tracks with matching artist and soundtrack-title credits.
The optional downloads are ignored by Git. For hosting, provision the datasets
alongside the app and review the source terms, particularly the Parquet dataset's
ODbL and upstream licensing notes.

To prepare a smaller deployment supplement using sources cleared for public
redistribution, pass those files explicitly. The command reports coverage for
each advertised genre and selects up to 300 additional tracks per genre, spreading
them across artists. The running app automatically loads the output when present.

```bash
python build_release_catalog.py path/to/cleared-catalog.csv
```

`data/release-catalog.csv` is ignored by Git. Include it in a deployment only
after confirming rights to the input data and adding any required attribution.
The bundled catalog has sparse Bollywood and Desi hip-hop coverage and lacks
phonk. Spotify’s developer policy also restricts using Spotify Content in AI
models. [Spotify Developer Policy](https://developer.spotify.com/policy)

## Train and evaluate

The deployed app uses the bundled aggregate artist-affinity model. To reproduce
the model and metrics, download the [Last.fm Germany matrix used by the tutorial](https://github.com/jeroenboeye/ml-tutorial/blob/master/source/1/data/lastfm-matrix-germany.csv)
to `data/lastfm-matrix-germany.csv` and run `python -m artist_model`. Use
`--evaluate-only` to run the benchmark without rebuilding the model.

The benchmark hid one artist per eligible listener before fitting collaborative
scores, then recovered those artists from the remaining listening profiles.
It evaluated 1,181 listeners, with audio-feature coverage for 236 artists.

| Method | Hit Rate@10 | Precision@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| Popularity | 11.26% | 1.13% | 11.26% |
| Content | 7.37% | 0.74% | 7.37% |
| Collaborative | 28.54% | 2.85% | 28.54% |
| Hybrid | 28.11% | 2.81% | 28.11% |

The benchmark measures artist recovery using aggregate audio profiles. Prompt
constraints, track ranking, and playlist creation are exercised separately.

## Research notebook

`music_recommender.py` and `music_recommendation_analysis.ipynb` explore
collaborative, content-based, and hybrid recommendation approaches separately
from the public app.

```bash
python -m pip install -r requirements.txt -r requirements-recommender.txt pytest
python -m pytest
jupyter notebook music_recommendation_analysis.ipynb
```

The content-based section uses the bundled `SpotifyFeatures.csv`.
To rerun the collaborative and hybrid sections, supply a Last.fm user–artist
matrix with a `user` column at `data/lastfm-matrix-germany.csv`.
The notebook's existing outputs are historical. Rerun the evaluation with the
matrix to verify the reported metrics.
