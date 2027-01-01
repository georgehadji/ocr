"""Run the real Streamlit script against a prebuilt review document.

``AppTest`` executes ``editions/desktop/review_ui.py`` without a browser, so these
tests catch what the pure helpers cannot: a name bound in one branch and used
in another, which is how edit mode crashed with ``NameError`` (audit [9]).
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from PIL import Image  # noqa: E402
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
    PageWarning,
    RegionType,
    Script,
    Suggestion,
    WarningKind,
    document_id,
)
from omniocr.domain.proofreading import LineText, ProofreadReport  # noqa: E402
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
    proofread: ProofreadReport | None = None,
    image: bytes = b"",
    warnings: tuple[PageWarning, ...] = (),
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
        proofread=proofread,
        warnings=warnings,
    )
    app = AppTest.from_file(str(_UI), default_timeout=60)
    app.session_state["review_document"] = build_review_document(DocumentStructure(pages=(page,)))
    app.session_state["file_bytes"] = image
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
    monkeypatch.setenv("OMNIOCR_PROOFREAD_MODELS", "a,b")

    AppTest.from_file(str(_UI), default_timeout=60).run()

    assert (built["vlm_api_key"], built["vlm_api_url"]) == ("k", "http://localhost:1/v1")
    # Opening a book reads stored answers and never asks for new ones.
    assert built["proofread_models"] == ("a", "b")
    assert built["proofread_from_store"] is True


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


def test_words_outside_every_line_and_a_failed_engine_are_shown() -> None:
    app = _app(
        edit_mode=False,
        warnings=(
            PageWarning(
                WarningKind.UNPLACED_TEXT, "outside", "<b>σχόλιον</b>", BBox(400, 20, 9, 9)
            ),
            PageWarning(WarningKind.ENGINE_FAILED, "kraken: down"),
            PageWarning(WarningKind.UNUSABLE_CHARACTERS, "3 characters have no meaning"),
        ),
    )

    assert not app.exception
    assert [element.value for element in app.text] == ["near line 1: <b>σχόλιον</b>"]
    assert any("kraken: down" in element.value for element in app.warning)
    assert any("3 characters have no meaning" in element.value for element in app.warning)
    assert any("on 1 pages: 1" in element.value for element in app.sidebar.caption)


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

    book = document_id(app.session_state["file_bytes"])
    with sqlite3.connect(tmp_path / ".omniocr" / "corrections.db") as conn:
        assert conn.execute("SELECT document_id FROM corrections").fetchall() == [(book,)]
    assert app.session_state["committed_lines"] == {_LINE_ID: "typed"}
    assert any("Nothing new to commit" in i.value for i in app.sidebar.info)

    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed again").run()
    _click(app, commit)
    with sqlite3.connect(tmp_path / ".omniocr" / "corrections.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM corrections").fetchone() == (2,)


def test_a_corrections_store_that_cannot_be_opened_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".omniocr").mkdir()
    (tmp_path / ".omniocr" / "corrections.db").write_bytes(b"not a database" * 100)
    app = _app(edit_mode=False)
    app.text_area(key=f"ta_{_LINE_ID}").set_value("typed").run()

    app = _click(app, "📚 Commit corrections for training")

    assert not app.exception
    assert any("Could not commit corrections" in e.value for e in app.sidebar.error)
    assert app.session_state["committed_lines"] == {}


_AGREED = Suggestion(_LINE_ID, "καὶ τὸν λόγον", "καὶ τὴν λόγον", PROOFREAD_AGREED)
_PAGE_BUTTON = "Accept this page's agreed changes (1)"


def test_the_page_button_accepts_what_both_readings_agree_on() -> None:
    app = _app(edit_mode=False, text="καὶ τὸν λόγον", suggestions=(_AGREED,))
    assert any("<ins" in block.value and "τὴν" in block.value for block in app.markdown)

    next(b for b in app.button if b.label == _PAGE_BUTTON).click().run()

    assert not app.exception
    assert app.session_state["ground_truth_lines"] == {_LINE_ID: "καὶ τὴν λόγον"}
    assert _PAGE_BUTTON not in [b.label for b in app.button]


@pytest.mark.parametrize("edit_mode", [False, True])
def test_the_page_button_never_overwrites_what_was_just_typed(edit_mode: bool) -> None:
    app = _app(edit_mode=edit_mode, text="καὶ τὸν λόγον", suggestions=(_AGREED,))
    if edit_mode:
        app.text_input(key=f"em_{_LINE_ID}").set_value("δικό μου")
    else:
        app.text_area(key=f"ta_{_LINE_ID}").set_value("δικό μου")
    # The text and the click arrive in the same run.
    next(b for b in app.button if b.label == _PAGE_BUTTON).click().run()

    assert app.session_state["edited_lines"] == {_LINE_ID: "δικό μου"}
    assert app.session_state["ground_truth_lines"] == {}


def test_a_page_shows_what_its_readings_could_not_place() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (300, 400), "white").save(buffer, format="PNG")
    report = ProofreadReport(
        errors=("m, reading 2: no stored answer",),
        unplaced=(LineText("", "<b>ΤΙΤΛΟΣ</b>"), LineText(_LINE_ID, "λεζάντα")),
        order_doubtful=True,
    )
    disputed = Suggestion(_LINE_ID, "καὶ τὸν λόγον", "καὶ τὴν λόγον", PROOFREAD_DISPUTED)
    app = _app(
        edit_mode=False,
        text="καὶ τὸν λόγον",
        suggestions=(disputed,),
        proofread=report,
        image=buffer.getvalue(),
    )

    assert not app.exception
    warnings = " ".join(block.value for block in app.warning)
    assert "no stored answer" in warnings and "wrong order" in warnings
    assert "omniocr run" in app.sidebar.code[0].value
    assert [t.value for t in app.text] == [
        "before line 1: <b>ΤΙΤΛΟΣ</b>",
        "at or after line 1: λεζάντα",
    ]
    # The page, and the disputed line as printed.
    assert len(app.get("image")) == 2
    assert _PAGE_BUTTON not in [b.label for b in app.button]


def test_going_back_past_the_image_cache_does_not_fail() -> None:
    """The cache dropped its lowest page, which can be the one just opened."""
    buffer = io.BytesIO()
    Image.new("RGB", (30, 40), "white").save(buffer, format="PNG")
    app = _app(edit_mode=False)
    app.session_state["review_document"] = build_review_document(
        DocumentStructure(pages=(DocumentPage(number=1, width=30, height=40),))
    )
    app.session_state["file_bytes"] = buffer.getvalue()
    app.session_state["decoded_images"] = {n: Image.new("RGB", (1, 1)) for n in range(5, 25)}
    app.run()
    assert not app.exception
    assert len(app.session_state["decoded_images"]) == 20


def test_the_files_leave_out_a_folio_and_say_so() -> None:
    app = _app(edit_mode=False, text="— 7 —")

    assert not app.exception
    assert any("Left out of the files: 1 running" in c.value for c in app.sidebar.caption)
    assert "page 1: — 7 —" in [t.value for t in app.sidebar.text]


def test_an_accepted_line_is_never_left_out_of_the_files() -> None:
    app = _app(edit_mode=False, text="— 7 —")
    app.session_state["ground_truth_lines"] = {_LINE_ID: "— 7 —"}
    app.run()

    assert not app.exception
    assert not any("Left out of the files" in c.value for c in app.sidebar.caption)


# ---------- Suggestions on a word that stands in the line twice ----------

_TWICE = "κοιμένη καὶ κοιμένη"


def _proposals(start: int, *texts: str) -> tuple[Suggestion, ...]:
    return tuple(
        Suggestion(_LINE_ID, "κοιμένη", text, "confusion_candidate", True, start, start + 7)
        for text in texts
    )


def test_the_bulk_button_leaves_a_choice_between_proposals_to_the_reviewer() -> None:
    """It applied both proposals: the second one went to the other copy of the word."""
    app = _app(edit_mode=False, text=_TWICE, suggestions=_proposals(0, "κειμένη", "κοιμωμένη"))

    app = _click(app, "Accept all reversible")

    assert not app.exception
    assert app.session_state["ground_truth_lines"] == {}
    assert any(c.value.startswith("Changes 0 lines.") for c in app.sidebar.caption)


def test_a_second_click_on_one_word_does_not_change_its_other_copy() -> None:
    app = _app(edit_mode=False, text=_TWICE, suggestions=_proposals(0, "κειμένη", "κοιμωμένη"))

    app.button(key=f"a_{_LINE_ID}_0").click().run()

    # The other proposal was for the same word, which is gone: nothing to offer.
    assert f"a_{_LINE_ID}_1" not in [b.key for b in app.button]
    assert app.session_state["ground_truth_lines"] == {_LINE_ID: "κειμένη καὶ κοιμένη"}


def test_an_accepted_suggestion_that_lengthens_its_word_is_not_offered_again() -> None:
    """A second click gave ``κοιμένηςς``."""
    app = _app(edit_mode=False, text="κοιμένη καὶ", suggestions=_proposals(0, "κοιμένης"))

    app.button(key=f"a_{_LINE_ID}_0").click().run()

    assert app.session_state["ground_truth_lines"] == {_LINE_ID: "κοιμένης καὶ"}
    assert f"a_{_LINE_ID}_0" not in [b.key for b in app.button]


def test_a_suggestion_that_shortens_its_word_is_offered() -> None:
    app = _app(edit_mode=False, text="κοιμένη καὶ", suggestions=_proposals(0, "κοιμέν"))

    app.button(key=f"a_{_LINE_ID}_0").click().run()

    assert app.session_state["ground_truth_lines"] == {_LINE_ID: "κοιμέν καὶ"}


@pytest.mark.parametrize("state", ["edited", "accepted", "just typed"])
def test_the_bulk_button_never_changes_a_line_the_reviewer_changed(state: str) -> None:
    fix = Suggestion(_LINE_ID, "τὸν", "τὴν", "lexicon", start=4, end=7)
    mine = "καὶ τὸν λόγον μου"
    app = _app(
        edit_mode=False,
        text="καὶ τὸν λόγον",
        suggestions=(fix,),
        edited=mine if state == "edited" else None,
        accepted=mine if state == "accepted" else None,
    )
    if state == "just typed":  # the text and the click arrive in the same run
        app.text_area(key=f"ta_{_LINE_ID}").set_value(mine)

    app = _click(app, "Accept all reversible")

    store, other = "edited_lines", "ground_truth_lines"
    if state == "accepted":
        store, other = other, store
    assert app.session_state[store] == {_LINE_ID: mine}
    assert app.session_state[other] == {}


# ---------- Opening a document: what a saved session may and may not restore ----------


class _Upload(io.BytesIO):
    name = "book.pdf"

    def __init__(self, content: bytes, file_id: str) -> None:
        super().__init__(content)
        self.file_id = file_id


class _Books:
    """Uploads that go through the real script, with recognition replaced by given lines.

    Lines are numbered from the top of the page, as the engines number them.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
        self.sessions = home / ".omniocr" / "sessions"
        self._content = b""
        self._uploads = 0
        self._lines: tuple[str, ...] | None = None
        self._app = AppTest.from_file(str(_UI), default_timeout=60)
        monkeypatch.setattr(Path, "home", lambda: home)
        monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *a, **k: self._upload())
        monkeypatch.setattr(composition, "create_ensemble_pipeline", lambda **k: self)

    def open(self, content: bytes, *lines: str, fails: bool = False) -> AppTest:
        """Upload ``content``; recognition finds ``lines``, or raises."""
        self._content, self._lines = content, None if fails else lines
        self._uploads += 1
        return self._app.run()

    def reopen(self, content: bytes, *lines: str, fails: bool = False) -> AppTest:
        """The same in a new browser session."""
        self._app = AppTest.from_file(str(_UI), default_timeout=60)
        return self.open(content, *lines, fails=fails)

    def recognize(self, *lines: str) -> None:
        """What recognition finds from now on."""
        self._lines = lines

    def _upload(self) -> io.BytesIO:
        return _Upload(self._content, str(self._uploads))

    def count_pages(self, document: bytes) -> int:
        return 1

    def run_iteratively(
        self, document: bytes, context: object
    ) -> Iterator[tuple[int, DocumentPage]]:
        if self._lines is None:
            raise RuntimeError("no engine")
        yield (
            1,
            DocumentPage(
                number=1,
                width=600,
                height=800,
                lines=tuple(
                    OCRLine(f"p1-l{i}", text, Confidence(90.0), BBox(10, 50 * i, 300, 30))
                    for i, text in enumerate(self._lines)
                ),
            ),
        )


@pytest.fixture
def books(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Books:
    return _Books(monkeypatch, tmp_path)


def _accept_and_save(app: AppTest, line_id: str, text: str) -> None:
    app.text_area(key=f"ta_{line_id}").set_value(text).run()
    _click(app, "💾 Save session")
    assert app.session_state["dirty"] is False


def test_a_restored_session_follows_its_line_to_a_new_id(books: _Books) -> None:
    _accept_and_save(books.open(b"A", "πρώτη", "δευτέρα"), "p1-l1", "δευτέρα γραμμή")

    app = books.reopen(b"A", "νέα", "πρώτη", "δευτέρα")

    assert not app.exception
    assert app.session_state["edited_lines"] == {"p1-l2": "δευτέρα γραμμή"}
    assert "πρώτη" in _shown(app)


def test_a_failed_book_leaves_nothing_for_the_next_one(books: _Books) -> None:
    """Book B has the same line, so nothing but the reset keeps A's text out of it."""
    _accept_and_save(books.open(b"A", "κείμενο"), "p1-l0", "text of A")

    app = books.reopen(b"A", fails=True)
    assert any("OCR failed" in e.value for e in app.error)
    app = books.open(b"B", "κείμενο")

    assert app.session_state["edited_lines"] == {}
    assert app.session_state["unmatched_lines"] == ()
    assert len(app.session_state["undo_log"]) == 0
    assert "text of A" not in _shown(app)


def test_a_half_written_session_is_set_aside_and_the_book_opens(books: _Books) -> None:
    _accept_and_save(books.open(b"A", "α"), "p1-l0", "ά")
    (path,) = books.sessions.glob("*.json")
    path.write_bytes(path.read_bytes()[:40])

    app = books.reopen(b"A", "α")

    assert not app.exception
    assert app.session_state["review_document"] is not None
    (kept,) = books.sessions.iterdir()
    assert any(kept.name in w.value for w in app.sidebar.warning)


def test_a_retry_still_says_that_the_session_was_set_aside(books: _Books) -> None:
    """The retry finds no session file any more, so it must not clear the warning."""
    _accept_and_save(books.open(b"A", "α"), "p1-l0", "ά")
    (path,) = books.sessions.glob("*.json")
    path.write_bytes(path.read_bytes()[:40])

    app = books.reopen(b"A", fails=True)
    (kept,) = books.sessions.iterdir()
    assert any(kept.name in w.value for w in app.sidebar.warning)

    books.recognize("α")
    next(b for b in app.button if b.label == "🔁 Retry OCR").click().run()
    assert app.session_state["review_document"] is not None
    assert any(kept.name in w.value for w in app.sidebar.warning)


def test_the_warning_about_one_book_is_not_shown_for_the_next(books: _Books) -> None:
    _accept_and_save(books.open(b"A", "α"), "p1-l0", "ά")
    (path,) = books.sessions.glob("*.json")
    path.write_bytes(b"{")
    books.reopen(b"A", fails=True)

    app = books.open(b"B", "β")

    assert app.session_state["review_document"] is not None
    assert app.session_state["session_warning"] == ""


def test_a_session_that_cannot_be_set_aside_stops_before_a_save_can_replace_it(
    books: _Books, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(self: Path, target: Path) -> Path:
        raise PermissionError("locked")

    _accept_and_save(books.open(b"A", "α"), "p1-l0", "ά")
    (path,) = books.sessions.glob("*.json")
    path.write_bytes(b"{")
    monkeypatch.setattr(Path, "rename", locked)

    app = books.reopen(b"A", "α")

    assert app.session_state["review_document"] is None
    assert any("locked" in e.value for e in app.error)


def _old_session(books: _Books, content: bytes, **keys: object) -> None:
    """A session file as written before it recorded the lines."""
    books.sessions.mkdir(parents=True)
    (books.sessions / f"{document_id(content)}.json").write_text(json.dumps(keys), encoding="utf-8")


def _unmatched(app: AppTest) -> list[str | None]:
    return [entry.text for entry in app.session_state["unmatched_lines"]]


def test_an_old_session_is_listed_not_applied_and_kept_by_every_save(books: _Books) -> None:
    _old_session(books, b"A", ground_truth_lines={"p1-l0": "ά"})

    app = books.open(b"A", "α")
    for _ in range(2):
        assert app.session_state["ground_truth_lines"] == {}
        assert _unmatched(app) == ["ά"]
        assert any("without a place: 1 (pages 1)" in w.value for w in app.sidebar.warning)
        assert any("Your text: ά" in t.value for t in app.text)
        _click(app, "💾 Save session")
        app = books.reopen(b"A", "α")


def test_the_reviewer_places_a_saved_text_and_can_undo_it(books: _Books) -> None:
    _old_session(books, b"A", ground_truth_lines={"p1-l0": "ά"}, committed_lines={"p1-l0": "ά"})
    app = books.open(b"A", "α", "β")

    app.selectbox(key="un_line_1_0").set_value("2: β").run()
    app.button(key="un_place_1_0").click().run()
    assert app.session_state["ground_truth_lines"] == {"p1-l1": "ά"}
    # Already in the training store: placing it must not commit it again.
    assert app.session_state["committed_lines"] == {"p1-l1": "ά"}
    assert _unmatched(app) == []

    _click(app, "↩ Undo last action")
    assert app.session_state["ground_truth_lines"] == {}
    assert _unmatched(app) == ["ά"]


def test_a_discarded_entry_is_gone_after_a_save(books: _Books) -> None:
    _old_session(books, b"A", edited_lines={"p1-l0": "ά"})
    app = books.open(b"A", "α")

    app.button(key="un_drop_1_0").click().run()
    assert app.session_state["dirty"] is True
    _click(app, "💾 Save session")

    assert _unmatched(books.reopen(b"A", "α")) == []


def test_a_failed_save_is_shown_and_the_work_stays_unsaved(
    books: _Books, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(source: object, target: object) -> None:
        raise OSError("disk full")

    app = books.open(b"A", "α")
    app.text_area(key="ta_p1-l0").set_value("ά").run()
    monkeypatch.setattr("os.replace", full)

    app = _click(app, "💾 Save session")

    assert any("disk full" in e.value for e in app.sidebar.error)
    assert app.session_state["dirty"] is True
