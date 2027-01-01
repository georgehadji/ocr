"""OmniOCR Review UI — Streamlit correction interface.

Run from the repository root:

    pip install -e ".[desktop,pdf,kraken,opencv,docx]"
    streamlit run editions/desktop/review_ui.py

Keyboard shortcuts:
    ← →        prev/next page
    Ctrl+S     save session
"""

from __future__ import annotations

import html
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import streamlit as st
from PIL import Image

from omniocr.application.metrics import character_error_rate
from omniocr.application.proofreading import (
    PROOFREAD_AGREED,
    PROOFREAD_DISPUTED,
    PROOFREAD_DIVERGENT,
    PROOFREAD_NOT_TEXT,
    PROOFREAD_REASONS,
)
from omniocr.application.structure.running_heads import without_running_heads
from omniocr.composition import create_ensemble_pipeline
from omniocr.domain.models import (
    DocumentPage,
    DocumentStructure,
    Script,
    TenantContext,
    WarningKind,
    apply_suggestion,
    document_id,
)
from omniocr.domain.errors import CorrectionStoreError, SessionStoreError, TrainingError
from omniocr.domain.result import Err, Result
from omniocr.infrastructure.config import Settings
from omniocr.infrastructure.corrections_store import SqliteCorrectionStore
from omniocr.infrastructure.exporters import MarkdownExporter, PlainTextExporter
from omniocr.infrastructure.logging import configure_logging
from omniocr.infrastructure.review import (
    VISION_REASONS,
    ReviewLine,
    ReviewPage,
    ReviewPhase,
    SavedLine,
    SessionData,
    UndoLog,
    agreed_changes,
    build_review_document,
    bulk_changes,
    changed_words_html,
    group_suggestions_by_reason,
    line_anchors,
    line_view_html,
    match_session,
    page_image,
    pages_without_answers,
    pending_commit,
    persist_reviewed_lines,
    review_phase,
    reviewed_document,
    scaled_box,
    unplaced_by_line,
)
from omniocr.infrastructure.session_store import SessionStore

# Initialize structured logging for the edition.
configure_logging("omniocr-review")

st.set_page_config(page_title="OmniOCR Review", layout="wide")

# ---------- Polytonic keyboard ----------

POLYTONIC_MAP: dict[str, str] = {
    "a>": "ἀ",
    "a<": "ἁ",
    "a/>": "ἄ",
    "a/<": "ἅ",
    "a=>": "ἂ",
    "a=<": "ἃ",
    "a~>": "ἆ",
    "a~<": "ἇ",
    "A>": "Ἀ",
    "A<": "Ἁ",
    "A/>": "Ἄ",
    "A/<": "Ἅ",
    "e>": "ἐ",
    "e<": "ἑ",
    "e/>": "ἔ",
    "e/<": "ἕ",
    "E>": "Ἐ",
    "E<": "Ἑ",
    "h>": "ἠ",
    "h<": "ἡ",
    "h/>": "ἤ",
    "h/<": "ἥ",
    "h~>": "ἦ",
    "h~<": "ἧ",
    "H>": "Ἠ",
    "H<": "Ἡ",
    "i>": "ἰ",
    "i<": "ἱ",
    "i/>": "ἴ",
    "i/<": "ἵ",
    "i~>": "ἶ",
    "i~<": "ἷ",
    "I>": "Ἰ",
    "I<": "Ἱ",
    "o>": "ὀ",
    "o<": "ὁ",
    "o/>": "ὄ",
    "o/<": "ὅ",
    "O>": "Ὀ",
    "O<": "Ὁ",
    "u>": "ὐ",
    "u<": "ὑ",
    "u/>": "ὔ",
    "u/<": "ὕ",
    "U<": "Ὑ",
    "w>": "ὠ",
    "w<": "ὡ",
    "w/>": "ὤ",
    "w/<": "ὥ",
    "w~>": "ὦ",
    "w~<": "ὧ",
    "W>": "Ὠ",
    "W<": "Ὡ",
    "r>": "ῤ",
    "r<": "ῥ",
    "R<": "Ῥ",
    "'": "᾽",
}

POLYTONIC_GROUPS: list[tuple[str, list[str]]] = [
    ("Alpha", ["a>", "a<", "a/>", "a/<", "a=>", "a=<", "a~>", "a~<"]),
    ("Epsilon", ["e>", "e<", "e/>", "e/<"]),
    ("Eta", ["h>", "h<", "h/>", "h/<", "h~>", "h~<"]),
    ("Iota", ["i>", "i<", "i/>", "i/<", "i~>", "i~<"]),
    ("Omicron", ["o>", "o<", "o/>", "o/<"]),
    ("Upsilon", ["u>", "u<", "u/>", "u/<"]),
    ("Omega", ["w>", "w<", "w/>", "w/<", "w~>", "w~<"]),
    ("Rho", ["r>", "r<"]),
    (
        "Uppercase",
        [
            "A>",
            "A<",
            "A/>",
            "A/<",
            "E>",
            "E<",
            "H>",
            "H<",
            "I>",
            "I<",
            "O>",
            "O<",
            "U<",
            "W>",
            "W<",
            "R<",
        ],
    ),
]


# ---------- Helpers ----------

SESSION_DIR = Path.home() / ".omniocr" / "sessions"


def _reviewer_id() -> str:
    """Identify who made a correction — provenance the audit trail needs.

    Falls back to the OS user; ``OMNIOCR_REVIEWER`` overrides it for shared
    machines where the login name is not the scholar's identity.
    """
    import getpass
    import os

    override = os.environ.get("OMNIOCR_REVIEWER", "").strip()
    if override:
        return override
    try:
        return getpass.getuser()
    except Exception:
        return "unknown"


def _save_session(file_name: str, file_data: bytes) -> Result[None, SessionStoreError]:
    """Persist the review to ~/.omniocr/sessions/{document id}.json."""
    state = st.session_state
    reviewed = {**state.ground_truth_lines, **state.edited_lines, **state.committed_lines}
    session = SessionData(
        ground_truth_lines=dict(state.ground_truth_lines),
        edited_lines=dict(state.edited_lines),
        committed_lines=dict(state.committed_lines),
        current_page=state.current_page,
        anchors=line_anchors(state.review_document, reviewed),
        unmatched=state.unmatched_lines,
    )
    saved = SessionStore(SESSION_DIR).save(document_id(file_data), file_name, session)
    if not isinstance(saved, Err):
        state.dirty = False
    return saved


def _start_review(session: SessionData) -> None:
    """Replace the whole review state, so nothing of an earlier document remains."""
    state = st.session_state
    state.ground_truth_lines = session.ground_truth_lines
    state.edited_lines = session.edited_lines
    state.committed_lines = session.committed_lines
    state.current_page = session.current_page
    state.unmatched_lines = session.unmatched
    state.undo_log = UndoLog()
    state.placements = {}
    state.decoded_images = {}
    state.dirty = False


# ---------- Session state ----------

_DEFAULTS: list[tuple[str, Any]] = [
    ("review_document", None),
    ("current_page", 0),
    ("ground_truth_lines", {}),
    ("edited_lines", {}),
    ("file_bytes", b""),
    ("file_name", ""),
    ("dirty", False),  # reviewed lines changed since the last save
    ("committed_lines", {}),  # line_id → text already appended to the corrections store
    ("ocr_error", None),  # why recognition failed, until the reviewer retries
    ("ocr_failed_upload", None),  # file_id of the upload that raised `ocr_error`
    ("confirm_new", False),  # "New session" is waiting for the reviewer to confirm
    ("decoded_images", {}),  # page_number → PIL.Image or None; only pages looked at
    ("undo_log", UndoLog()),
    ("unmatched_lines", ()),  # saved work that fits no line, until the reviewer places it
    ("placements", {}),  # length of the undo log before a placement → the placed SavedLine
    ("session_warning", ""),  # an unreadable session file was set aside
]

for key, default in _DEFAULTS:
    if key not in st.session_state:
        st.session_state[key] = default


def _stores() -> dict[str, dict[str, str]]:
    return {
        "ground_truth_lines": st.session_state.ground_truth_lines,
        "edited_lines": st.session_state.edited_lines,
    }


def _set_line(store: str, line_id: str, value: str | None) -> None:
    """Write a reviewed line (None removes it) through the undo log.

    ``store`` names the session dict. Every write goes through here, so
    "Undo last action" reverses the true last write.
    """
    log = st.session_state.undo_log
    logged = len(log)
    log.set(_stores(), store, line_id, value)
    if len(log) != logged:  # a write that changed nothing leaves the session clean
        st.session_state.dirty = True


def _forget_widgets(line_id: str) -> None:
    """Drop the typed text a line's text boxes remember (edit mode and view mode)."""
    for prefix in ("em_", "ta_"):
        st.session_state.pop(f"{prefix}{line_id}", None)


def _commit_edit(line: ReviewLine, new_text: str) -> None:
    """Record a typed edit where ``_final_text`` will show it.

    Accepted text outranks edited text, so a line that was accepted takes the
    edit in the accepted store. Written to ``edited_lines`` it would be
    shadowed and silently lost. Text equal to the OCR output is no edit at
    all: every reviewed entry goes, or an older one would reappear.
    """
    stores = st.session_state
    if new_text == line.text:
        for store in ("ground_truth_lines", "edited_lines"):
            if line.line_id in stores[store]:
                _set_line(store, line.line_id, None)
        return
    accepted = line.line_id in stores.ground_truth_lines
    _set_line("ground_truth_lines" if accepted else "edited_lines", line.line_id, new_text)


def _final_text(line: ReviewLine) -> str:
    """The text a reader should see for ``line``: accepted > edited > raw OCR.

    ``_commit_edit`` writes a typed edit to the accepted store when the line
    is already accepted, so this precedence never hides the latest write.

    This precedence was written out inline at six call sites (search, both
    exports, the diff pane, the editor, and the accuracy readout). Any one of
    them drifting would silently show or export text that disagrees with what
    the reviewer approved.
    """
    return str(
        st.session_state.ground_truth_lines.get(
            line.line_id,
            st.session_state.edited_lines.get(line.line_id, line.text),
        )
    )


def _accept(line: ReviewLine, text: str) -> None:
    """Make ``text`` the accepted line.

    The line's text box still remembers the old text; left there, the next run
    would take it for a typed edit and write it back over the accepted text.
    """
    _set_line("ground_truth_lines", line.line_id, text)
    _forget_widgets(line.line_id)


# What a flag of the proofreader asks the reviewer to do.
_FLAG_NOTES = {
    PROOFREAD_DISPUTED: "a reading doubts this line. Check it against the print",
    PROOFREAD_DIVERGENT: "a reading is far from this line. See the text without a place",
    PROOFREAD_NOT_TEXT: "both readings see no text here. Empty the line if they are right",
}


def _page_image(page: ReviewPage) -> Image.Image | None:
    """The page as an image, rendered when first looked at; None when it has none."""
    cached: dict[int, Image.Image | None] = st.session_state.decoded_images
    if page.number not in cached:
        data = page_image(st.session_state.file_bytes, page.number)
        cached[page.number] = Image.open(io.BytesIO(data)).convert("RGB") if data else None
        if len(cached) > 20:
            # The oldest entry: never the page just added.
            del cached[next(iter(cached))]
    return cached[page.number]


def _render_print(page: ReviewPage, line: ReviewLine) -> None:
    """The line as printed, for a line the readings do not settle."""
    image = _page_image(page)
    if image is None:
        return
    left, top, right, bottom = scaled_box(page, line.bbox, image.width, line.bbox.h // 3)
    if left < right and top < bottom:
        st.image(image.crop((left, top, right, bottom)))


def _render_suggestions(
    line: ReviewLine, display: str, prefix: str, reasons: Callable[[str], bool]
) -> None:
    """What each suggestion would change, with an accept button; flags are text."""
    for index, s in enumerate(line.suggestions):
        if not reasons(s.reason):
            continue
        if not s.reversible:
            note = _FLAG_NOTES.get(s.reason, f"flag only ({s.source_text[:30]})")
            st.write(f"⚑ **{s.reason}**: {note}")
            continue
        proposed = apply_suggestion(display, s, read_as=line.text)
        if proposed == display:
            continue  # accepted already, or its words are gone
        st.markdown(
            f"💡 <b>{html.escape(s.reason)}</b>: {changed_words_html(display, proposed)}",
            unsafe_allow_html=True,
        )
        if st.button("Accept", key=f"{prefix}_{line.line_id}_{index}"):
            _accept(line, proposed)
            st.rerun()


def _render_vision_suggestions(
    page: ReviewPage, line: ReviewLine, display: str, prefix: str
) -> None:
    """Readings of the print, with the print itself where they do not agree."""
    if any(s.reason in PROOFREAD_REASONS - {PROOFREAD_AGREED} for s in line.suggestions):
        _render_print(page, line)
    _render_suggestions(line, display, prefix, lambda reason: reason in VISION_REASONS)


def _render_proofread_report(page: ReviewPage) -> None:
    """What the readings say about the page as a whole."""
    report = page.proofread
    if report is None:
        return
    for error in report.errors:
        st.warning(f"Not fully proofread: {error}")
    if report.order_doubtful:
        st.warning("A reading says that the lines of this page are in the wrong order.")
    if report.unplaced:
        number = {line.line_id: index for index, line in enumerate(page.lines, start=1)}
        with st.expander(f"📌 Text without a place ({len(report.unplaced)})", expanded=True):
            st.caption(
                "A reading saw this text in the print, but it is not in the lines below or is "
                "far from its line. Check it against the image. It is never exported."
            )
            for item in report.unplaced:
                position = number.get(item.line_id)
                where = f"at or after line {position}" if position else "before line 1"
                st.text(f"{where}: {item.text}")


def _render_warnings(page: ReviewPage) -> None:
    """What the engines met on the page that its lines do not show."""
    for warning in page.source.warnings:
        if warning.kind is WarningKind.ENGINE_FAILED:
            st.warning(f"An engine failed on this page, the others read it: {warning.message}")
        elif warning.kind is WarningKind.UNUSABLE_CHARACTERS:
            st.warning(f"Compare this page with the image: {warning.message}")
    outside = unplaced_by_line(page)
    if outside:
        count = sum(w.kind is WarningKind.UNPLACED_TEXT for w in page.source.warnings)
        with st.expander(f"📌 Words outside every line ({count})", expanded=True):
            st.caption(
                "An engine read these words where no line was found. Check them against the "
                "image, and add what is missing to a line. They are not exported."
            )
            for number, text in outside:
                st.text(f"near line {number}: {text}")


def _render_line_edit(page: ReviewPage, line: ReviewLine, display: str) -> None:
    """Edit mode: the text box is the line; no read-only block is drawn."""
    new_text = st.text_input(
        f"{line.line_id} ({line.confidence:.0f}%)",
        value=display,
        key=f"em_{line.line_id}",
        label_visibility="collapsed",
    )
    if new_text != display:
        _commit_edit(line, new_text)
        st.rerun()
    _render_vision_suggestions(page, line, display, "ems")
    _render_suggestions(line, display, "ems", lambda reason: reason not in VISION_REASONS)
    st.caption(f"{line.confidence:.0f}% · {line.script} · {line.region_type}")


def _render_line_view(page: ReviewPage, line: ReviewLine, display: str) -> None:
    """View mode: the read-only block, with the editor in an expander.

    Readings of the print stay outside it: the button that accepts a page's
    agreed changes is only honest when the reviewer can see them.
    """
    st.markdown(
        line_view_html(display, line.confidence, display != line.text),
        unsafe_allow_html=True,
    )
    _render_vision_suggestions(page, line, display, "a")
    with st.expander("✏️ Edit / suggestions"):
        new_text = st.text_area(
            "Line", display, key=f"ta_{line.line_id}", label_visibility="collapsed"
        )
        if new_text != display:
            _commit_edit(line, new_text)
            st.rerun()

        _render_suggestions(line, display, "a", lambda reason: reason not in VISION_REASONS)

        with st.popover("⌨ Insert polytonic"):
            selected = st.selectbox(
                "Character",
                [f"{c} → {POLYTONIC_MAP[c]}" for c in POLYTONIC_MAP],
                label_visibility="collapsed",
                key=f"pb_sb_{line.line_id}",
            )
            if selected:
                glyph = POLYTONIC_MAP[selected.split(" → ")[0]]
                st.write(f"**{glyph}** (Ctrl+C)")
                if st.button("Insert at end", key=f"pb_ins_{line.line_id}"):
                    _commit_edit(line, _final_text(line) + glyph)
                    st.rerun()

    st.caption(f"{line.script} · {line.region_type} · #{line.reading_order}")


def _place(index: int, line: ReviewLine) -> None:
    """Give the saved text ``unmatched_lines[index]`` to ``line``, as undoable as any edit."""
    state = st.session_state
    entry: SavedLine = state.unmatched_lines[index]
    logged = len(state.undo_log)
    if entry.accepted is not None:
        _accept(line, entry.accepted)
    elif entry.edited is not None:
        _commit_edit(line, entry.edited)
        _forget_widgets(line.line_id)
    if entry.committed is not None:
        state.committed_lines[line.line_id] = entry.committed
    if len(state.undo_log) != logged:
        state.placements[logged] = entry
    _drop_unmatched(index)


def _drop_unmatched(index: int) -> None:
    lines = st.session_state.unmatched_lines
    st.session_state.unmatched_lines = lines[:index] + lines[index + 1 :]
    st.session_state.dirty = True


def _render_unmatched(page: ReviewPage, page_numbers: set[int]) -> None:
    """Saved work for this page that fits none of its lines, for the reviewer to place.

    Work whose page is unknown is shown on every page.
    """
    saved_lines: tuple[SavedLine, ...] = st.session_state.unmatched_lines
    here = [
        (index, entry)
        for index, entry in enumerate(saved_lines)
        if entry.text is not None and (entry.page == page.number or entry.page not in page_numbers)
    ]
    if not here:
        return
    with st.expander(f"📌 Saved corrections without a place ({len(here)})", expanded=True):
        st.caption(
            "The lines of this page are no longer the ones these corrections were made on, or "
            "the session is from an older version. Nothing here is applied, exported or "
            "committed until you place it. Saving the session keeps it."
        )
        ids = [line.line_id for line in page.lines]
        choices = [f"{n}: {_final_text(line)}" for n, line in enumerate(page.lines, start=1)]
        for index, entry in here:
            # The count is in the keys: an entry's index shifts when another one goes.
            key = f"{len(saved_lines)}_{index}"
            ocr_text = entry.anchor.text if entry.anchor is not None else "not recorded"
            st.text(f"Page {entry.page or 'unknown'}, {entry.line_id}")
            st.text(f"OCR text: {ocr_text}\nYour text: {entry.text}")
            if choices:
                # The id is a hint only where nothing better was saved.
                hint = ids.index(entry.line_id) if entry.line_id in ids else None
                choice = st.selectbox(
                    "Line",
                    choices,
                    index=hint if entry.anchor is None else None,
                    placeholder="Choose the line this belongs to",
                    key=f"un_line_{key}",
                )
                use = st.button("Use on this line", key=f"un_place_{key}", disabled=choice is None)
                if use and choice is not None:
                    _place(index, page.lines[choices.index(choice)])
                    st.rerun()
            if st.button("Discard", key=f"un_drop_{key}"):
                _drop_unmatched(index)
                st.rerun()


# ---------- Sidebar ----------

st.sidebar.title("OmniOCR Review")
st.sidebar.caption("Scholarly correction interface")


def _reset_session() -> None:
    # `state_key`, not `key`: at module scope this would rebind the `key` the
    # defaults loop above uses, the same global-reuse trap as `page`.
    for state_key in list(st.session_state.keys()):
        del st.session_state[state_key]
    st.rerun()


if st.sidebar.button("🔄 New session", help="Clear all state and start fresh"):
    if st.session_state.dirty:
        st.session_state.confirm_new = True
    else:
        _reset_session()

if st.session_state.confirm_new and not st.session_state.dirty:
    # Saved since the prompt was raised: there is nothing left for it to warn about.
    st.session_state.confirm_new = False

if st.session_state.confirm_new:
    st.sidebar.warning("Unsaved changes will be lost.")
    discard_col, keep_col = st.sidebar.columns(2)
    if discard_col.button("Discard", key="new_discard"):
        _reset_session()
    if keep_col.button("Keep", key="new_keep"):
        st.session_state.confirm_new = False
        st.rerun()

if st.session_state.dirty:
    st.sidebar.caption("● Unsaved changes")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF or image",
    type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
    help="Supports up to 2 GB files.",
)

# ---------- Pipeline execution ----------

upload_id = uploaded_file.file_id if uploaded_file is not None else None


def _fail_ocr(reason: str) -> NoReturn:
    """Record why recognition failed, for the upload that failed, and show it."""
    st.session_state.ocr_error = reason
    st.session_state.ocr_failed_upload = upload_id
    st.rerun()


phase = review_phase(
    document_loaded=st.session_state.review_document is not None,
    upload_present=uploaded_file is not None,
    ocr_error=st.session_state.ocr_error,
    failed_upload=st.session_state.ocr_failed_upload,
    upload_id=upload_id,
)

if phase is not ReviewPhase.OCR_FAILED and st.session_state.ocr_error is not None:
    # The upload was removed or replaced: its failure no longer applies.
    st.session_state.ocr_error = None
    st.session_state.ocr_failed_upload = None

if phase is ReviewPhase.OCR_FAILED:
    st.error(f"OCR failed: {st.session_state.ocr_error}")
    if st.button("🔁 Retry OCR"):
        st.session_state.ocr_error = None
        st.session_state.ocr_failed_upload = None
        st.rerun()

if uploaded_file is not None and phase is ReviewPhase.OCR_RUNNING:
    pdf_bytes = uploaded_file.read()
    file_name = uploaded_file.name
    if pdf_bytes != st.session_state.file_bytes:
        # Kept for a retry: by then the file is set aside and `load` finds nothing.
        st.session_state.session_warning = ""
    st.session_state.file_bytes = pdf_bytes
    st.session_state.file_name = file_name

    # Empty until the document is there to match a saved session against. If
    # recognition fails, the next upload starts clean.
    _start_review(SessionData())
    loaded = SessionStore(SESSION_DIR).load(document_id(pdf_bytes))
    session: SessionData | None = None
    if isinstance(loaded, Err):
        if loaded.error.set_aside is None:
            _fail_ocr(str(loaded.error))  # going on would end in a save over that file
        st.session_state.session_warning = str(loaded.error)
    else:
        session = loaded.value
    if session is not None:
        st.sidebar.success(f"Found a session with {len(session.ground_truth_lines)} corrections")

    # Any failure becomes a state the reviewer can see and retry. Left to raise,
    # the next rerun would start the whole run again with no word of why it stopped.
    try:
        with st.spinner("Initializing OCR pipeline…") if not session else st.spinner():
            cfg = Settings.from_env()
            # Built by the shared composition root, never wired here. Hand-wiring
            # this UI previously left it with no recognition engine at all in the
            # default path, and — with VLM enabled — routed to the VLM alone with
            # no box-grounded engine to reconcile against, breaking the
            # faithfulness rule the rest of the system enforces.
            try:
                vlm_key = cfg.vlm_api_key if (cfg.enable_vlm and cfg.vlm_api_key) else None
                pipeline = create_ensemble_pipeline(
                    tesseract_language=cfg.tesseract_language,
                    kraken_model_path=cfg.kraken_model_path,
                    script=Script.POLYTONIC,
                    exporter=MarkdownExporter(),
                    vlm_api_key=vlm_key,
                    vlm_api_url=cfg.vlm_api_url,
                    unlimited_ocr_url=cfg.unlimited_ocr_url if cfg.enable_vlm else None,
                    # Opening a book never sends it to the proofreading models.
                    proofread_models=cfg.proofread_models,
                    proofread_from_store=True,
                )
            except ImportError as exc:
                _fail_ocr(
                    f"Missing dependency: {exc}. Install: pip install -e '.[pdf,kraken,opencv]'"
                )

            # With proofreading models set, the cloud page reader is left out.
            cloud = vlm_key is not None and not cfg.proofread_models
            if cloud or (cfg.enable_vlm and cfg.unlimited_ocr_url):
                # Never any part of the key: a screenshot of the sidebar is shared.
                st.sidebar.info("VLM enabled")
            ctx = TenantContext("desktop", "reviewer", "desktop")
            total = pipeline.count_pages(pdf_bytes)
            progress = st.sidebar.progress(0, f"OCR in progress — 0/{total} pages")
            pages: list[DocumentPage] = []

            # `ocr_page`, not `page`: this is a Streamlit script, so every binding
            # here is a module global. Reusing `page` made the pipeline's
            # `DocumentPage` and the review pane's `ReviewPage` share one name —
            # two types with different line objects (`OCRLine.id` vs
            # `ReviewLine.line_id`) reachable through the same variable.
            for page_num, ocr_page in pipeline.run_iteratively(pdf_bytes, ctx):
                pages.append(ocr_page)
                if ocr_page.failures:
                    st.sidebar.warning(f"Page {page_num}: {ocr_page.failures[0].describe()}")
                progress.progress(page_num / total, f"OCR in progress — {page_num}/{total} pages")

            progress.progress(1.0, "Complete — building review document")

            # Build review document from pipeline output
            doc_struct = DocumentStructure(pages=tuple(pages))
            review_doc = build_review_document(doc_struct)
            if session is not None:
                _start_review(match_session(session, review_doc))
            st.session_state.review_document = review_doc
            progress.empty()
            st.rerun()
    except Exception as exc:
        _fail_ocr(f"{type(exc).__name__}: {exc}")

if st.session_state.session_warning:
    st.sidebar.warning(st.session_state.session_warning)

# ---------- Review UI ----------

if st.session_state.review_document is not None:
    doc = st.session_state.review_document
    total_pages = len(doc.pages)
    file_name = st.session_state.file_name
    file_bytes = st.session_state.file_bytes

    # --- Sidebar controls ---
    st.sidebar.divider()
    st.sidebar.caption(f"📄 {file_name} · 📊 {total_pages} pages")

    failed_pages = sum(1 for p in doc.pages if p.failures)
    if failed_pages:
        st.sidebar.caption(f"⚠️ {failed_pages} failed")
    warned = [str(p.number) for p in doc.pages if p.source.warnings]
    if warned:
        st.sidebar.caption(f"📌 Something to check on {len(warned)} pages: {', '.join(warned)}")

    waiting = [entry for entry in st.session_state.unmatched_lines if entry.text is not None]
    if waiting:
        on_pages = sorted({entry.page for entry in waiting if entry.page is not None})
        st.sidebar.warning(
            f"Saved corrections without a place: {len(waiting)}"
            + (f" (pages {', '.join(map(str, on_pages))})" if on_pages else "")
        )

    unread = pages_without_answers(doc)
    if unread:
        st.sidebar.warning(
            f"Pages without a complete stored proofreading: {len(unread)}. This command gets "
            "it. It sends those pages to the models in OMNIOCR_PROOFREAD_MODELS and says "
            "where before it starts:"
        )
        st.sidebar.code(f'omniocr run "{file_name}" --proofread', language=None)

    col1, col2, col3 = st.sidebar.columns([3, 1, 1])
    with col1:
        page_jump = st.number_input(
            "Page", 1, total_pages, st.session_state.current_page + 1, label_visibility="collapsed"
        )
        if page_jump != st.session_state.current_page + 1:
            st.session_state.current_page = page_jump - 1
            st.rerun()
    with col2:
        if st.button("◀", disabled=st.session_state.current_page == 0):
            st.session_state.current_page -= 1
            st.rerun()
    with col3:
        if st.button("▶", disabled=st.session_state.current_page >= total_pages - 1):
            st.session_state.current_page += 1
            st.rerun()

    st.sidebar.caption(f"Page {st.session_state.current_page + 1} of {total_pages}")

    # --- Edit mode toggle ---
    st.sidebar.divider()
    edit_mode = st.sidebar.checkbox(
        "✏️ Edit mode",
        value=st.session_state.get("edit_mode", False),
        help="Show all lines as editable text inputs",
    )
    st.session_state.edit_mode = edit_mode

    # --- Text search ---
    query = st.sidebar.text_input(
        "🔍 Search", placeholder="Search across all pages…", label_visibility="visible"
    )
    if query:
        results = []
        for p in doc.pages:
            for line_ in p.lines:
                text = _final_text(line_)
                if query.lower() in text.lower():
                    results.append((p.number, line_.line_id, text))
        if results:
            st.sidebar.write(f"Found {len(results)} matches:")
            for pnum, lid, text in results[:15]:
                snippet = text[:60] + "…" if len(text) > 60 else text
                if st.sidebar.button(
                    f"p.{pnum}: {snippet}", key=f"srch_{lid}", use_container_width=True
                ):
                    st.session_state.current_page = pnum - 1
                    st.rerun()
        else:
            st.sidebar.caption("No matches")

    # --- Suggestion summary ---
    st.sidebar.divider()
    summary = group_suggestions_by_reason(doc)
    total_suggestions = sum(summary.values()) if summary else 0
    low_conf = sum(1 for p in doc.pages for line_ in p.lines if line_.is_low_confidence)

    if summary:
        st.sidebar.subheader(f"💡 {total_suggestions} Suggestions")
        for reason, count in sorted(summary.items(), key=lambda x: -x[1]):
            pct = int(count / total_suggestions * 100) if total_suggestions else 0
            st.sidebar.write(f"  {reason}: {count} ({pct}%)")

    # --- Batch actions ---
    st.sidebar.subheader("⚡ Batch actions")
    bulk_slot = st.sidebar.container()  # filled after the lines are drawn

    if st.sidebar.button("Clear all corrections", use_container_width=True):
        st.session_state.ground_truth_lines.clear()
        st.session_state.edited_lines.clear()
        st.session_state.undo_log.clear()
        st.session_state.placements.clear()
        st.session_state.dirty = True
        for p in doc.pages:
            for line_ in p.lines:
                _forget_widgets(line_.line_id)
        st.rerun()

    # --- Save session ---
    st.sidebar.divider()
    if st.sidebar.button("💾 Save session", use_container_width=True):
        saved = _save_session(file_name, file_bytes)
        if isinstance(saved, Err):
            st.sidebar.error(str(saved.error))
        else:
            st.session_state.confirm_new = False
            st.sidebar.success("Session saved")

    # Session state and the JSON session file are UI scratch space; the
    # corrections store is the durable ground-truth record the training
    # pipeline reads. Committing is explicit rather than firing on every
    # accept click, because the store is append-only — persisting each
    # intermediate keystroke would fill it with states the reviewer then
    # undid, and every one of those would become a training row.
    if st.sidebar.button("📚 Commit corrections for training", use_container_width=True):
        reviewed = {**st.session_state.edited_lines, **st.session_state.ground_truth_lines}
        # The store is append-only, so a second click on the same text would add
        # the same rows again. Send only what changed since the last commit.
        fresh = pending_commit(reviewed, st.session_state.committed_lines)
        if not reviewed:
            st.sidebar.warning("No reviewed lines to commit")
        elif not fresh:
            st.sidebar.info("Nothing new to commit")
        else:
            outcome: Result[int, TrainingError]
            try:
                outcome = persist_reviewed_lines(
                    store=SqliteCorrectionStore(),
                    document=doc,
                    reviewed_text=fresh,
                    corrected_by=_reviewer_id(),
                    document_id=document_id(file_bytes),
                )
            except CorrectionStoreError as exc:  # the store could not be opened
                outcome = Err(exc)
            if isinstance(outcome, Err):
                st.sidebar.error(f"Could not commit corrections: {outcome.error}")
            else:
                st.session_state.committed_lines.update(fresh)
                # Saved at once: `committed_lines` survives a reload only in the
                # session file, and a reload that forgot it would commit the same
                # rows again. This also saves the edits, which were just committed.
                saved = _save_session(file_name, file_bytes)
                if isinstance(saved, Err):
                    st.session_state.dirty = True
                    st.sidebar.error(
                        f"Committed {outcome.value} corrections for training, but {saved.error}"
                    )
                else:
                    st.sidebar.success(
                        f"Committed {outcome.value} corrections for training; session saved"
                    )
    if st.sidebar.button("↩ Undo last action", disabled=not len(st.session_state.undo_log)):
        undone = st.session_state.undo_log.undo(_stores())
        if undone is not None:
            # A text box keeps what was typed in it and would write it straight
            # back on the next run, undoing the undo. Drop its state so it is
            # rebuilt from the restored text.
            _forget_widgets(undone.key)
            placed = st.session_state.placements.pop(len(st.session_state.undo_log), None)
            if placed is not None:  # the placement is undone: the saved text needs a place again
                st.session_state.unmatched_lines += (placed,)
            st.session_state.dirty = True
        st.rerun()

    # --- Polytonic keyboard ---
    st.sidebar.divider()
    st.sidebar.subheader("⌨ Polytonic Keyboard")
    for label, combos in POLYTONIC_GROUPS:
        with st.sidebar.expander(label):
            for combo in combos:
                glyph = POLYTONIC_MAP.get(combo, "")
                if glyph:
                    if st.sidebar.button(
                        f"{combo} → {glyph}", key=f"pb_{combo}", use_container_width=True
                    ):
                        st.session_state.pb_last = glyph
                        st.rerun()
    if st.session_state.get("pb_last"):
        st.sidebar.info(f"Last glyph: **{st.session_state.pb_last}** (Ctrl+V to paste)")

    # --- Export ---
    st.sidebar.divider()
    st.sidebar.subheader("📥 Export")

    ctx = TenantContext("desktop", "export", "desktop")

    full_doc = reviewed_document(doc, _final_text)
    checked = {**st.session_state.edited_lines, **st.session_state.ground_truth_lines}
    export_doc, left_out = without_running_heads(
        full_doc,
        keep={
            (p.number, line.line_id)
            for p in doc.pages
            for line in p.lines
            if line.line_id in checked
        },
    )
    if left_out:
        st.sidebar.caption(f"Left out of the files: {len(left_out)} running heads and page numbers")
        with st.sidebar.expander("Lines left out"):
            st.caption("To keep one of these lines in the files, accept it.")
            for entry in left_out:
                st.text(f"page {entry.page}: {entry.line.text}")

    base = Path(file_name).stem
    col_md, col_txt = st.sidebar.columns(2)
    for column, exporter, suffix in (
        (col_md, MarkdownExporter(), "md"),
        (col_txt, PlainTextExporter(), "txt"),
    ):
        exported = exporter.export(export_doc, ctx)
        if isinstance(exported, Err):
            column.error(str(exported.error))
        else:
            column.download_button(
                f"📄 .{suffix}", exported.value, f"{base}.{suffix}", use_container_width=True
            )

    # Searchable PDF export (requires PyMuPDF)
    if st.sidebar.button("📕 Export searchable PDF", use_container_width=True):
        try:
            from omniocr.infrastructure.exporters import SearchablePdfExporter

            # `create` says now that an image upload (or a missing Greek font)
            # cannot become a searchable PDF, instead of raising from `export`.
            created = SearchablePdfExporter.create(source_pdf=file_bytes)
            if isinstance(created, Err):
                st.sidebar.error(str(created.error))
            else:
                result = created.value.export(export_doc, ctx)
                if isinstance(result, Err):
                    st.sidebar.error(str(result.error))
                else:
                    st.sidebar.download_button(
                        "⬇ Download PDF",
                        result.value,
                        f"{base}_searchable.pdf",
                        use_container_width=True,
                    )
        except ImportError as exc:
            st.sidebar.error(f"Install PyMuPDF: pip install -e '.[pdf]' ({exc})")
        except Exception as exc:
            st.sidebar.error(f"PDF export failed: {exc}")

    # Ground truth summary
    if st.session_state.ground_truth_lines:
        st.sidebar.divider()
        with st.sidebar.expander(f"✅ {len(st.session_state.ground_truth_lines)} accepted"):
            for lid, text in st.session_state.ground_truth_lines.items():
                orig = next(
                    (line_.text for p in doc.pages for line_ in p.lines if line_.line_id == lid), ""
                )
                cer = character_error_rate(orig, text)
                st.write(
                    f"**{lid[:20]}**: {text[:40]}… *(CER: {cer:.3f})*"
                    if len(text) > 40
                    else f"**{lid[:20]}**: {text}"
                )

# ---------- Main review pane (tabs: Dashboard + Review) ----------

if st.session_state.review_document is not None:
    doc = st.session_state.review_document
    page_idx = st.session_state.current_page

    tab_dashboard, tab_review = st.tabs(["📊 Dashboard", "📄 Review"])

    with tab_dashboard:
        st.subheader(f"{st.session_state.file_name}")
        total_suggestions = (
            sum(group_suggestions_by_reason(doc).values())
            if group_suggestions_by_reason(doc)
            else 0
        )
        low_conf_count = sum(1 for p in doc.pages for line_ in p.lines if line_.is_low_confidence)
        failed_count = sum(1 for p in doc.pages if p.failures)
        accepted_count = len(st.session_state.ground_truth_lines)

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Pages", len(doc.pages))
        col2.metric("Failed", failed_count, delta_color="inverse")
        col3.metric("Suggestions", total_suggestions)
        col4.metric("Low Conf", low_conf_count, delta_color="inverse")
        col5.metric("Accepted", accepted_count)

        # Pages by confidence
        page_scores = [
            (
                p.number,
                sum(line_.confidence for line_ in p.lines) / max(len(p.lines), 1),
                sum(1 for line_ in p.lines if line_.is_low_confidence),
            )
            for p in doc.pages
        ]

        if page_scores:
            st.subheader("Pages by Average Confidence")
            chart_data = {
                "Page": [s[0] for s in page_scores],
                "Avg Confidence": [round(s[1], 1) for s in page_scores],
            }
            st.bar_chart(chart_data, x="Page", y="Avg Confidence")

        # Suggestion breakdown
        summary = group_suggestions_by_reason(doc)
        if summary:
            st.subheader("Suggestions by Type")
            chart_data = {"Type": list(summary.keys()), "Count": list(summary.values())}
            st.bar_chart(chart_data, x="Type", y="Count")

        # Worst pages
        worst = sorted(page_scores, key=lambda x: x[1])[:10]
        if worst:
            st.caption("🔴 10 worst pages (by average confidence) — jump to review")
            for pnum, avg, lowc in worst:
                label = f"Page {pnum} — avg {avg:.0f}% ({lowc} low-confidence lines)"
                if st.button(label, key=f"jump_{pnum}", use_container_width=True):
                    st.session_state.current_page = pnum - 1
                    st.rerun()

    with tab_review:
        edit_mode = st.session_state.get("edit_mode", False)
        if edit_mode:
            st.info("✏️ Edit mode — all lines are editable")
        else:
            st.caption("View mode — toggle ✏️ Edit mode in sidebar to edit")

        # Stop rather than fall through. `page` was bound only inside this
        # check while everything below used it unconditionally, so an
        # out-of-range index (a restored session pointing past a shorter
        # document) left the whole review pane rendering a stale page from an
        # earlier run — or raising NameError on the first load.
        if not 0 <= page_idx < len(doc.pages):
            st.warning(f"Page {page_idx + 1} is outside this document ({len(doc.pages)} pages).")
            st.session_state.current_page = 0
            st.stop()
        page = doc.pages[page_idx]

        image_col, text_col = st.columns([3, 2])

        with image_col:
            show_bbox = st.checkbox(
                "📐 Show reading order",
                value=st.session_state.get("show_bbox", False),
                key="bbox_toggle",
                label_visibility="collapsed",
            )
            st.session_state.show_bbox = show_bbox

            page_picture = _page_image(page)
            if page_picture is not None:
                img = page_picture.copy()
                if show_bbox:
                    from PIL import ImageDraw

                    draw = ImageDraw.Draw(img)
                    colors = ["#ff4444", "#44aaff", "#44ff44", "#ffaa00", "#ff44ff", "#44ffff"]
                    for idx, line in enumerate(page.lines):
                        box = scaled_box(page, line.bbox, img.width)
                        color = colors[idx % len(colors)]
                        draw.rectangle(box, outline=color, width=3)
                        draw.text((box[0] + 2, box[1] + 2), str(idx + 1), fill=color)
                st.image(img, use_container_width=True)
            else:
                st.info("Page image — install PyMuPDF: pip install -e '.[pdf]'")

        with text_col:
            st.subheader(f"Page {page.number}")
            for f in page.failures:
                st.error(f.describe())
            if page.unverified_text:
                with st.expander("⚠️ Unverified vision-model reading"):
                    st.caption(
                        "The OCR engines read nothing on this page, so nothing confirms this "
                        "text. Check it against the image. It is never exported."
                    )
                    st.text(page.unverified_text)
            _render_proofread_report(page)
            _render_warnings(page)
            _render_unmatched(page, {p.number for p in doc.pages})

            for line in page.lines:
                display = _final_text(line)
                if edit_mode:
                    _render_line_edit(page, line, display)
                else:
                    _render_line_view(page, line, display)

            # Drawn after the lines: a line typed just before the click is
            # recorded by then, and an edited line is skipped.
            reviewed = {**st.session_state.edited_lines, **st.session_state.ground_truth_lines}
            bulk = [change for p in doc.pages for change in bulk_changes(p, reviewed)]
            with bulk_slot:
                if st.button("Accept all reversible", use_container_width=True, type="primary"):
                    for line, text in bulk:
                        _accept(line, text)
                    st.rerun()
                st.caption(
                    f"Changes {len(bulk)} lines. Left for you: lines you accepted or edited, words "
                    "with more than one proposal, whole-line suggestions and vision-model readings."
                )
            agreed = agreed_changes(page, reviewed)
            if agreed:
                with image_col:
                    st.caption("Look through the marked changes first. Edited lines are skipped.")
                    if st.button(f"Accept this page's agreed changes ({len(agreed)})"):
                        for line, text in agreed:
                            _accept(line, text)
                        st.rerun()

            # Engine comparison
            has_blocks = any(len(line_.blocks) > 0 for p in doc.pages for line_ in p.lines)
            if has_blocks:
                with st.expander("⚖️ Engine comparison"):
                    st.caption(
                        "Per-word blocks from each engine. Colors show per-block confidence."
                    )
                    for line in page.lines[:10]:
                        if line.blocks:
                            engines: dict[str, list[str]] = {}
                            for block in line.blocks:
                                eng = block.provenance.engine if block.provenance else "unknown"
                                engines.setdefault(eng, []).append(
                                    f"{block.text} ({block.confidence.value:.0f}%)"
                                )
                            st.write(f"**{line.line_id}**")
                            for eng, tokens in engines.items():
                                conf_color = (
                                    "#28a745"
                                    if all(
                                        float(t.split("(")[-1].rstrip("%)")) > 70 for t in tokens
                                    )
                                    else "#dc3545"
                                )
                                st.markdown(
                                    f"<span style='color:{conf_color};font-weight:bold'>"
                                    f"{html.escape(eng)}</span>: {html.escape(' '.join(tokens))}",
                                    unsafe_allow_html=True,
                                )

            if st.session_state.ground_truth_lines:
                with st.expander(f"✅ {len(st.session_state.ground_truth_lines)} corrections"):
                    for lid, text in st.session_state.ground_truth_lines.items():
                        orig = next(
                            (
                                line_.text
                                for p in doc.pages
                                for line_ in p.lines
                                if line_.line_id == lid
                            ),
                            "",
                        )
                        cer = character_error_rate(orig, text)
                        st.write(f"**{lid[:20]}**: {text} *(CER: {cer:.3f})*")

elif phase is ReviewPhase.EMPTY:
    st.info("Upload a PDF or image to begin review")
