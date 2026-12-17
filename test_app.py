"""Exercise the public builder using only the bundled deployment assets."""

from streamlit.testing.v1 import AppTest

import playlist


def test_public_builder_review_refresh_undo_and_reset(monkeypatch):
    monkeypatch.setattr(playlist, "catalog_files", lambda: (playlist.CATALOG_PATH,))
    monkeypatch.setenv("SPOTIPY_CLIENT_ID", "")
    monkeypatch.setenv("SPOTIPY_REDIRECT_URI", "")
    app = AppTest.from_file("app.py", default_timeout=25).run()
    assert not app.exception

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    app.text_area[0].set_value("5 phonk tracks")
    click("Build playlist")
    assert any("Phonk" in warning.value for warning in app.warning)
    next(field for field in app.multiselect if field.label == "Include genres").set_value(["Jazz"])
    click("Build without unavailable genres")
    original = app.session_state["playlist_result"][1]["track_id"].tolist()
    assert len(original) == 5

    click("Keep track")
    click("Try another mix")
    refreshed = app.session_state["playlist_result"][1]["track_id"].tolist()
    assert refreshed[0] == original[0] and set(refreshed[1:]).isdisjoint(original)
    click("Undo last edit")
    assert app.session_state["playlist_result"][1]["track_id"].tolist() == original

    click("Unkeep")
    for _ in original:
        click("Remove")
    assert app.session_state["playlist_result"][1].empty
    click("Undo last edit")
    assert app.session_state["playlist_result"][1]["track_id"].tolist() == [original[-1]]
    assert len(app.get("download_button")) == 1
    click("Reset builder")
    assert not app.text_area[0].value
    assert "playlist_result" not in app.session_state

    app.text_area[0].set_value('pop like "missing-example-artist-1234"')
    click("Build playlist")
    assert any("missing-example-artist-1234" in warning.value.replace("\\", "") for warning in app.warning)
    assert "playlist_result" not in app.session_state
    click("Cancel review")
    app.text_area[0].set_value("5 jazz tracks, include George Benson")
    click("Build playlist")
    original = app.session_state["playlist_result"][1]
    assert original.iloc[0]["catalog_artist_key"] == "georgebenson"
    click("Replace")
    replaced = app.session_state["playlist_result"][1]
    assert replaced.iloc[0]["catalog_artist_key"] == "georgebenson"
    assert replaced.iloc[0]["track_id"] != original.iloc[0]["track_id"]
