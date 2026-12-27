"""Run the real Streamlit script against a prebuilt review document.

``AppTest`` executes ``editions/desktop/review_ui.py`` without a browser, so these
tests catch what the pure helpers cannot: a name bound in one branch and used
in another, which is how edit mode crashed with ``NameError`` (audit [9]).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.delta_generator import DeltaGenerator  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402


from omniocr import composition  # noqa: E402
from omniocr.application.arbitration import VLM_READING  # noqa: E402
from omniocr.application.proofreading import (  # noqa: E402
    PROOFREAD_AGREED,
    PROOFREAD_DISPUTED,
)
from omniocr.domain.models import (  # noqa: E402
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    OCRLine,
    RegionType,
    Script,
    Suggestion,
)
from omniocr.infrastructure.review import build_review_document  # noqa: E402

_UI = Path(__file__).resolve().parent.parent / "editions" / "desktop" / "review_ui.py"
_LINE_ID = "line-1-1"


def _app(
    *,
    edit_mode: bool,
    text: str = "καὶ <τὸν> λόγον",
    accepted: str | None = None,
    edited: str | None = None,
    suggestions: tuple[Suggestion, ...] = (),
    unverified_text: str = "",
) -> AppTest:
    """Run the script once. State must be seeded here: AppTest drops it after a run."""
    page = DocumentPage(
        number=1,
        width=600,
        height=800,
        lines=(
            OCRLine(
                id=_LINE_ID,
                text=text,
                confidence=Confidence(92.0),
                bbox=BBox(10, 20, 300, 30),
                script=Script.POLYTONIC,
                region_type=RegionType.MAIN_TEXT,
                reading_order=1,
            ),
        ),
        suggestions=suggestions,
        unverified_text=unverified_text,
    )
    app = AppTest.from_file(str(_UI), default_timeout=60)
    app.session_state["review_document"] = build_review_document(
        DocumentStructure(pages=(page,)), [b""]
    )
    app.session_state["file_name"] = "book.pdf"
    app.session_state["edit_mode"] = edit_mode
    if accepted is not None:
        app.session_state["ground_truth_lines"] = {_LINE_ID: accepted}
    if edited is not None:
        app.session_state["edited_lines"] = {_LINE_ID: edited}
    return app.run()


def test_view_mode_renders_without_error() -> None:
    assert not _app(edit_mode=False).exception


def test_edit_mode_renders_without_error() -> None:
    """Edit mode used the view-only ``bar`` and ``badge`` names unbound."""
    app = _app(edit_mode=True)

    assert not app.exception
    assert [box.value for box in app.text_input if box.key == f"em_{_LINE_ID}"] == [
        "καὶ <τὸν> λόγον"
    ]


def test_undo_button_reverses_the_last_edit_in_order() -> None:
    app = _app(edit_mode=False)

    for typed in ("one", "two"):
        app.text_area(key=f"ta_{_LINE_ID}").set_value(typed).run()
    assert app.session_state["edited_lines"] == {_LINE_ID: "two"}

    undo = next(b for b in app.sidebar.button if b.label == "↩ Undo last action")
    undo.click().run()
    assert app.session_state["edited_lines"] == {_LINE_ID: "one"}

    undo = next(b for b in app.sidebar.button if b.label == "↩ Undo last action")
    undo.click().run()
    assert app.session_state["edited_lines"] == {}


def test_clear_all_corrections_is_not_written_back_by_the_text_box() -> None:
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()

    clear = next(b for b in app.sidebar.button if b.label == "Clear all corrections")
    clear.click().run()

    assert app.session_state["edited_lines"] == {}


def _shown(app: AppTest) -> str:
    return "\n".join(block.value for block in app.markdown)


def test_editing_an_accepted_line_is_not_shadowed_by_the_accepted_text() -> None:
    """Accepted text outranks edited text, so a later edit was silently dropped."""
    app = _app(edit_mode=False, accepted="accepted text")

    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed after accept").run()

    assert "typed after accept" in _shown(app)
    assert "accepted text" not in _shown(app)
    assert app.text_area(key=f"ta_{_LINE_ID}").value == "typed after accept"


def test_typing_the_ocr_text_back_over_an_accepted_line_restores_the_ocr_text() -> None:
    app = _app(edit_mode=False, text="plain", accepted="accepted text", edited="older edit")

    app.text_area(key=f"ta_{_LINE_ID}").set_value("plain").run()

    assert app.session_state["ground_truth_lines"] == {}
    assert app.session_state["edited_lines"] == {}
    assert "accepted text" not in _shown(app)
    assert "older edit" not in _shown(app)


def test_undo_after_editing_an_accepted_line_restores_the_accepted_text() -> None:
    app = _app(edit_mode=False, accepted="accepted text")
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed after accept").run()

    undo = next(b for b in app.sidebar.button if b.label == "↩ Undo last action")
    undo.click().run()

    assert "accepted text" in _shown(app)


def test_angle_brackets_in_ocr_text_are_escaped_not_parsed_as_html() -> None:
    """``<τὸν>`` read as a tag disappears from the page the scholar is checking."""
    app = _app(edit_mode=False)

    assert any("&lt;τὸν&gt;" in block.value for block in app.markdown)
    assert not any("<τὸν>" in block.value for block in app.markdown)


def _click(app: AppTest, label: str) -> AppTest:
    return next(b for b in app.sidebar.button if b.label == label).click().run()


def _labels(app: AppTest) -> list[str]:
    return [b.label for b in app.sidebar.button]


def test_the_cloud_page_reader_gets_the_address_from_the_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without it, someone who set a local address would still send pages to OpenRouter."""
    built: dict[str, object] = {}

    class _Upload(io.BytesIO):
        file_id = "1"
        name = "book.pdf"

    def fake(**options: object) -> None:
        built.update(options)
        raise ImportError("stop here")

    monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *a, **k: _Upload(b"%PDF"))
    monkeypatch.setattr(composition, "create_ensemble_pipeline", fake)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("OMNIOCR_ENABLE_VLM", "true")
    monkeypatch.setenv("OMNIOCR_VLM_API_KEY", "k")
    monkeypatch.setenv("OMNIOCR_VLM_API_URL", "http://localhost:1/v1")

    AppTest.from_file(str(_UI), default_timeout=60).run()

    assert (built["vlm_api_key"], built["vlm_api_url"]) == ("k", "http://localhost:1/v1")


@pytest.mark.parametrize("reason", [VLM_READING, PROOFREAD_AGREED, PROOFREAD_DISPUTED])
def test_accept_all_leaves_a_vision_models_reading_for_the_reviewer(reason: str) -> None:
    """Accepted in bulk, an unread guess would be saved as ground truth and trained on."""
    reading = Suggestion(_LINE_ID, "καὶ τὸν λόγον", "καὶ τὴν λόγον", reason)
    app = _app(edit_mode=False, text="καὶ τὸν λόγον", suggestions=(reading,))
    _click(app, "Accept all reversible")
    assert not app.exception
    assert app.session_state["ground_truth_lines"] == {}

    app.button(key=f"a_{_LINE_ID}_0").click().run()
    assert app.session_state["ground_truth_lines"] == {_LINE_ID: "καὶ τὴν λόγον"}


@pytest.mark.parametrize("how", ["one", "all", "edit-mode"])
def test_an_accepted_suggestion_stays_accepted(how: str) -> None:
    """The text box remembered the old text and wrote it back over the accepted one."""
    fix = Suggestion(_LINE_ID, "τὸν", "τὴν", "lexicon", start=4, end=7)
    app = _app(edit_mode=how == "edit-mode", text="καὶ τὸν λόγον", suggestions=(fix,))
    if how == "all":
        _click(app, "Accept all reversible")
    else:
        prefix = "a" if how == "one" else "ems"
        app.button(key=f"{prefix}_{_LINE_ID}_0").click().run()
    app.run()
    assert not app.exception
    assert app.session_state["ground_truth_lines"] == {_LINE_ID: "καὶ τὴν λόγον"}


def test_an_unverified_page_reading_is_shown_as_plain_text() -> None:
    app = _app(edit_mode=False, unverified_text="<b>τὸ</b> *τέρμα*")
    assert not app.exception
    assert [element.value for element in app.text] == ["<b>τὸ</b> *τέρμα*"]
    assert not _app(edit_mode=False).text


def test_new_session_with_unsaved_edits_asks_before_discarding() -> None:
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()
    assert app.session_state["dirty"] is True

    app = _click(app, "🔄 New session")

    assert app.session_state["edited_lines"] == {_LINE_ID: "typed"}
    assert {"Discard", "Keep"} <= set(_labels(app))

    app = _click(app, "Keep")
    assert app.session_state["edited_lines"] == {_LINE_ID: "typed"}
    assert app.session_state["confirm_new"] is False


def test_new_session_discard_clears_everything() -> None:
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()

    app = _click(_click(app, "🔄 New session"), "Discard")

    assert app.session_state["review_document"] is None
    assert app.session_state["edited_lines"] == {}


def test_new_session_without_edits_resets_at_once() -> None:
    app = _click(_app(edit_mode=False), "🔄 New session")

    assert app.session_state["review_document"] is None


def test_saving_clears_the_unsaved_marker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _app(edit_mode=False)
    app.session_state["file_bytes"] = b"pdf"
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()

    app = _click(app, "💾 Save session")

    assert app.session_state["dirty"] is False


def test_saving_withdraws_a_pending_new_session_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Once the work is saved, there is nothing for the prompt to warn about."""
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()

    app = _click(_click(app, "🔄 New session"), "💾 Save session").run()

    assert app.session_state["confirm_new"] is False
    assert "Discard" not in _labels(app)
    assert app.session_state["review_document"] is not None


def test_committing_saves_the_session_so_a_reload_cannot_commit_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``committed_lines`` lives in the session file; left unsaved, a reload forgets it."""
    import json

    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".omniocr").mkdir()
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()

    app = _click(app, "📚 Commit corrections for training")

    (saved,) = (tmp_path / ".omniocr" / "sessions").glob("*.json")
    assert json.loads(saved.read_text(encoding="utf-8"))["committed_lines"] == {_LINE_ID: "typed"}
    assert app.session_state["dirty"] is False


def test_committing_twice_appends_the_line_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The store is append-only, so a repeat click must not add a duplicate row."""
    import sqlite3

    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".omniocr").mkdir()
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()
    commit = "📚 Commit corrections for training"

    app = _click(_click(app, commit), commit)

    with sqlite3.connect(tmp_path / ".omniocr" / "corrections.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM corrections").fetchone() == (1,)
    assert app.session_state["committed_lines"] == {_LINE_ID: "typed"}
    assert any("Nothing new to commit" in i.value for i in app.sidebar.info)

    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed again").run()
    _click(app, commit)
    with sqlite3.connect(tmp_path / ".omniocr" / "corrections.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM corrections").fetchone() == (2,)
