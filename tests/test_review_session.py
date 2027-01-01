"""Saved review sessions: matching by content, and files that cannot be read."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omniocr.domain.models import BBox, DocumentPage, document_id
from omniocr.domain.result import Err, Ok
from omniocr.infrastructure.review import (
    ReviewDocument,
    ReviewLine,
    ReviewPage,
    SessionData,
    line_anchors,
    match_session,
    read_session,
    session_record,
)
from omniocr.infrastructure.session_store import SessionStore


def _document(
    *lines: tuple[str, str, int], page: int = 1, size: tuple[int, int] = (600, 800)
) -> ReviewDocument:
    """One page of ``(line id, OCR text, y)`` lines, each 30 pixels high."""
    return ReviewDocument(
        pages=(
            ReviewPage(
                number=page,
                width=size[0],
                height=size[1],
                source=DocumentPage(page, *size),
                lines=tuple(
                    ReviewLine(line_id, text, 90.0, BBox(10, y, 300, 30), "polytonic", "main", i)
                    for i, (line_id, text, y) in enumerate(lines)
                ),
            ),
        )
    )


def _saved(document: ReviewDocument, **accepted: str) -> SessionData:
    """A session with these accepted lines, after a trip through its file form."""
    session = SessionData(ground_truth_lines=accepted, anchors=line_anchors(document, accepted))
    return read_session(json.loads(json.dumps(session_record(session))))


def test_accepted_text_follows_its_line_when_a_line_is_found_above_it() -> None:
    saved = _saved(_document(("l0", "πρώτη", 0), ("l1", "δευτέρα", 50)), l1="δευτέρα!")

    restored = match_session(
        saved, _document(("l0", "νέα", 0), ("l1", "πρώτη", 50), ("l2", "δευτέρα", 100))
    )

    assert restored.ground_truth_lines == {"l2": "δευτέρα!"}
    assert restored.unmatched == ()


def test_every_kind_of_saved_work_moves_with_the_line() -> None:
    before = _document(("l0", "α", 0))
    saved = SessionData({"l0": "a"}, {"l0": "b"}, {"l0": "c"}, 7, line_anchors(before, {"l0"}))

    restored = match_session(saved, _document(("l0", "β", 0), ("l1", "α", 50)))

    assert restored.ground_truth_lines == {"l1": "a"}
    assert restored.edited_lines == {"l1": "b"}
    assert restored.committed_lines == {"l1": "c"}
    assert restored.current_page == 0  # page 8 of a one-page document


def test_lines_with_the_same_text_are_told_apart_by_their_place() -> None:
    before = _document(("l0", "Κύριε", 0), ("l1", "Κύριε", 200))
    saved = _saved(before, l1="Κύριε ἐλέησον")

    # A new first line gives the accepted line's old id to the other "Κύριε".
    after = _document(("l0", "νέα", 50), ("l1", "Κύριε", 0), ("l2", "Κύριε", 205))

    assert match_session(saved, after).ground_truth_lines == {"l2": "Κύριε ἐλέησον"}


def test_the_only_copy_left_of_a_repeated_line_is_not_taken_for_the_accepted_one() -> None:
    before = _document(("l0", "Κύριε", 0), ("l1", "Κύριε", 200))
    saved = _saved(before, l1="Κύριε ἐλέησον")

    restored = match_session(saved, _document(("l0", "Κύριε", 0), ("l1", "ἄλλο", 200)))

    assert restored.ground_truth_lines == {}
    assert [line.text for line in restored.unmatched] == ["Κύριε ἐλέησον"]


def test_an_unmatched_entry_survives_saves_and_returns_with_its_line() -> None:
    before = _document(("l0", "α", 0))
    saved = _saved(before, l0="ά")
    other = _document(("l0", "β", 0))

    for _ in range(2):  # opened and saved twice while the line is not there
        restored = match_session(saved, other)
        assert restored.ground_truth_lines == {}
        saved = read_session(json.loads(json.dumps(session_record(restored))))

    (entry,) = saved.unmatched
    assert (entry.page, entry.text) == (1, "ά")
    assert entry.anchor is not None and entry.anchor.text == "α"
    assert match_session(saved, before).ground_truth_lines == {"l0": "ά"}


def test_an_unmatched_entry_never_replaces_work_already_on_the_line() -> None:
    document = _document(("l0", "α", 0))
    old = match_session(_saved(document, l0="old"), _document(("l0", "β", 0)))
    saved = SessionData({"l0": "new"}, anchors=line_anchors(document, {"l0"}))
    saved = SessionData(saved.ground_truth_lines, anchors=saved.anchors, unmatched=old.unmatched)

    restored = match_session(saved, document)

    assert restored.ground_truth_lines == {"l0": "new"}
    assert [line.text for line in restored.unmatched] == ["old"]


def test_an_old_file_loads_with_every_entry_left_for_the_reviewer() -> None:
    saved = read_session({"ground_truth_lines": {"p3-line-0": "α"}, "edited_lines": {"x": "β"}})

    restored = match_session(saved, _document(("p3-line-0", "α", 0), page=3))

    assert restored.ground_truth_lines == {}
    assert [(line.page, line.text) for line in restored.unmatched] == [(3, "α"), (None, "β")]


@pytest.mark.parametrize(
    "anchor",
    [
        None,
        {"page": "1", "text": "α", "box": [0, 0, 1, 1]},
        {"page": 1, "text": "α", "box": [0, 0, 1]},
        {"page": 1, "text": "α", "box": [0, 0, 0, 1]},
    ],
)
def test_a_damaged_anchor_leaves_the_entry_unmatched(anchor: object) -> None:
    saved = read_session({"ground_truth_lines": {"l0": "ά"}, "lines": {"l0": anchor}})

    restored = match_session(saved, _document(("l0", "α", 0)))

    assert restored.ground_truth_lines == {}
    assert len(restored.unmatched) == 1


# ---------------------------------------------------------------- the files


def test_the_document_id_still_names_existing_session_files() -> None:
    assert document_id(b"pdf") == "c35b21d6ca39aa7c"


def test_a_session_round_trips_and_a_missing_one_is_none(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = _saved(_document(("l0", "α", 0)), l0="ά")

    assert store.load("abc") == Ok(None)
    assert store.save("abc", "book.pdf", session) == Ok(None)
    assert store.load("abc") == Ok(session)
    record = json.loads((tmp_path / "sessions" / "abc.json").read_text(encoding="utf-8"))
    assert (record["file_hash"], record["file_name"]) == ("abc", "book.pdf")


@pytest.mark.parametrize(
    "damage",
    [
        b'{"ground_truth_lines": {"l0": "\xce',
        b"",
        b"[]",
        b'{"ground_truth_lines": ["text"]}',
        b'{"edited_lines": {"l0": 7}}',
        b'{"unmatched": [{"accepted": "text"}]}',
    ],
)
def test_an_unreadable_file_is_set_aside_whole_and_named(tmp_path: Path, damage: bytes) -> None:
    store = SessionStore(tmp_path)
    (tmp_path / "abc.json").write_bytes(damage)

    loaded = store.load("abc")

    assert isinstance(loaded, Err)
    (kept,) = tmp_path.iterdir()
    assert kept.name.startswith("abc.json.damaged-")
    assert kept.read_bytes() == damage
    assert loaded.error.set_aside == kept.name and kept.name in str(loaded.error)
    assert store.load("abc") == Ok(None)


def test_a_file_that_cannot_be_set_aside_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(self: Path, target: Path) -> Path:
        raise PermissionError("locked")

    (tmp_path / "abc.json").write_bytes(b"{")
    monkeypatch.setattr(Path, "rename", locked)

    loaded = SessionStore(tmp_path).load("abc")

    assert isinstance(loaded, Err)
    assert loaded.error.set_aside is None
    assert (tmp_path / "abc.json").read_bytes() == b"{"


def test_a_failed_save_is_reported_and_keeps_the_earlier_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(source: object, target: object) -> None:
        raise OSError("disk full")

    store = SessionStore(tmp_path)
    session = SessionData({"l0": "first"})
    store.save("abc", "book.pdf", session)
    monkeypatch.setattr("os.replace", full)

    assert isinstance(store.save("abc", "book.pdf", SessionData({"l0": "second"})), Err)
    assert store.load("abc") == Ok(session)
    assert len(list(tmp_path.iterdir())) == 1  # no partial file is left


def test_boxes_of_another_picture_of_the_page_do_not_place_a_repeated_line() -> None:
    """A photo that was read sideways is read upright now, and its boxes are new.

    The old box lies on a line with the same text, but not for certain the same line.
    """
    sideways = _document(("l0", "στίχος", 0), ("l1", "στίχος", 50), ("l2", "μόνη", 100))
    upright = _document(
        ("l0", "στίχος", 0), ("l1", "στίχος", 50), ("l2", "μόνη", 400), size=(800, 600)
    )
    saved = _saved(sideways, l1="Στίχος!", l2="Μόνη!")
    assert match_session(saved, sideways).ground_truth_lines == {"l1": "Στίχος!", "l2": "Μόνη!"}

    restored = match_session(saved, upright)

    assert restored.ground_truth_lines == {"l2": "Μόνη!"}, "its text alone names this line"
    assert [line.text for line in restored.unmatched] == ["Στίχος!"]
    # Nothing is lost when the session is saved and opened again.
    again = read_session(json.loads(json.dumps(session_record(restored))))
    assert match_session(again, sideways).ground_truth_lines == saved.ground_truth_lines


def test_a_session_without_page_sizes_keeps_repeated_lines_for_the_reviewer() -> None:
    document = _document(("l0", "στίχος", 0), ("l1", "στίχος", 50), ("l2", "μόνη", 100))
    record = json.loads(json.dumps(session_record(_saved(document, l1="Στίχος!", l2="Μόνη!"))))
    for anchor in record["lines"].values():
        del anchor["page_size"]

    restored = match_session(read_session(record), document)

    assert restored.ground_truth_lines == {"l2": "Μόνη!"}
    assert [line.text for line in restored.unmatched] == ["Στίχος!"]
