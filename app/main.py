import html

import streamlit as st

import db
import folders
import rag
from config import (
    DEFAULT_MODEL, MAX_HISTORY_MESSAGES, PROVIDERS, api_key, is_available, model_label, context_chars_for,
)
from llm import stream_chat

st.set_page_config(page_title="Research Assistant", page_icon=":material/menu_book:", layout="wide")

CSS = """
<style>
:root {
    --bg: #0b0b0c; --panel: #131315; --panel-2: #19191c; --line: #26262a; --line-2: #34343a;
    --text: #ececee; --muted: #8e8e96; --accent: #ececee; --danger: #ff6b6b;
    color-scheme: dark;
}
.stApp { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
/* no theme switching: hide the main menu (theme picker lives there) and the deploy button */
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stToolbar"] { display: none !important; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -.02em; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #0f0f11; border-right: 1px solid var(--line); }
[data-testid="stSidebar"][aria-expanded="true"] {
    width: 300px !important; min-width: 300px !important; max-width: 300px !important;
}
[data-testid="stSidebarResizeHandle"] { display: none !important; }
.sidebar-title { font-size: 1.2rem; font-weight: 700; letter-spacing: -.02em; margin: .2rem 0 .9rem; color: #fff; }
.sidebar-caption { color: var(--muted); font-size: .7rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: .12em; margin: 1.1rem 0 .35rem; }
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start; text-align: left; width: 100%; border-radius: 10px;
    border: 1px solid transparent; background: transparent; color: #c4c4ca;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; transition: all .15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover { background: var(--panel-2); border-color: var(--line); color: #fff; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] { background: #1d1d21; border-color: var(--line-2); color: #fff; }
.st-key-new_chat button {
    background: #ececee !important; color: #0b0b0c !important; font-weight: 650 !important;
    border: none !important; justify-content: center !important;
}
.st-key-new_chat button:hover { background: #fff !important; transform: translateY(-1px); }
.provider-row { display: flex; align-items: center; gap: .5rem; font-size: .85rem; color: #c4c4ca; }
.provider-row .dot { width: 8px; height: 8px; border-radius: 50%; background: #3ddc97; box-shadow: 0 0 8px #3ddc97; }
.provider-row .dot.off { background: #55555c; box-shadow: none; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] {
    background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
    padding: 1rem 1.2rem; margin-bottom: .6rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: #1a1a1d; border-color: var(--line-2); }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
    background: #26262a !important; color: #ececee !important; border-radius: 10px !important;
}
[data-testid="stChatMessageAvatarAssistant"] { background: #ececee !important; color: #0b0b0c !important; }
[data-testid="stChatInput"] { border-radius: 16px; border: 1px solid var(--line-2); background: var(--panel); }
[data-testid="stChatInput"]:focus-within { border-color: #6a6a72; box-shadow: 0 0 0 3px rgba(255,255,255,.07); }
/* solid bar so chat text never shows through behind the input and folder picker */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--bg) !important; }
[data-testid="stBottom"] { border-top: 1px solid var(--line); }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }
.hero { text-align: center; padding: 5.5vh 0 2rem; }
.hero .orb { width: 60px; height: 60px; margin: 0 auto 1.1rem; border-radius: 18px; background: #ececee; color: #0b0b0c;
    display: flex; align-items: center; justify-content: center; font-size: 1.8rem;
    box-shadow: 0 0 0 6px rgba(255,255,255,.06), 0 10px 40px rgba(0,0,0,.6); }
.hero h1 { font-size: 2.2rem; font-weight: 750; margin: 0 0 .4rem; }
.hero p { color: var(--muted); font-size: 1.02rem; margin: 0; }

/* ---------- documents page ---------- */
.page-head h2 { font-size: 1.9rem; font-weight: 750; margin: 0; }
.page-head p { color: var(--muted); margin: .3rem 0 1.2rem; }
.st-key-new_folder_form [data-testid="stForm"] { padding: 0; }
.st-key-new_folder_form input { border-radius: 12px; background: var(--panel); border-color: var(--line-2); }

[class*="st-key-folder_"] {
    background: var(--panel);
    border: 1px solid var(--line) !important; border-radius: 18px !important;
    padding: 1.1rem 1.1rem .9rem !important; transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
}
[class*="st-key-folder_"]:hover {
    border-color: #4a4a52 !important; transform: translateY(-2px); box-shadow: 0 14px 34px rgba(0,0,0,.55);
}
.folder-head { display: flex; align-items: center; gap: .75rem; margin-bottom: .8rem; }
.folder-icon { width: 40px; height: 40px; flex: none; border-radius: 12px; display: flex; align-items: center;
    justify-content: center; background: #212125; border: 1px solid var(--line-2); color: #d8d8dc; }
.folder-icon svg { width: 20px; height: 20px; }
.folder-name { font-size: 1.05rem; font-weight: 650; line-height: 1.2; overflow: hidden; text-overflow: ellipsis;
    white-space: nowrap; }
.folder-meta { color: var(--muted); font-size: .78rem; }
.pill { margin-left: auto; flex: none; font-size: .72rem; font-weight: 600; color: #c4c4ca; padding: .2rem .6rem;
    border-radius: 999px; background: #212125; border: 1px solid var(--line-2); }
.doc-row { display: flex; align-items: center; gap: .6rem; padding: .45rem .65rem; border-radius: 10px;
    background: rgba(255,255,255,.025); border: 1px solid var(--line); font-size: .86rem; cursor: default; }
.doc-row:hover { background: rgba(255,255,255,.06); border-color: var(--line-2); }
.doc-row .dot { width: 7px; height: 7px; flex: none; border-radius: 50%; }
.doc-row .dot.indexed { background: #3ddc97; box-shadow: 0 0 6px #3ddc97; }
.doc-row .dot.failed { background: var(--danger); box-shadow: 0 0 6px var(--danger); }
.doc-row .dot.stored { background: #ffc857; box-shadow: 0 0 6px #ffc857; }
.doc-row .fname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; min-width: 0; }
/* hover: show the full file name (wrap instead of truncating) */
.doc-row:hover .fname { white-space: normal; overflow: visible; word-break: break-all; }
.empty-folder { color: var(--muted); font-size: .84rem; text-align: center; padding: .9rem 0 .5rem; }
[class*="st-key-folder_"] [data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed var(--line-2); border-radius: 12px; background: rgba(255,255,255,.02); padding: .6rem .8rem;
}
[class*="st-key-folder_"] [data-testid="stFileUploaderDropzone"]:hover { border-color: #6a6a72; background: rgba(255,255,255,.05); }
[class*="st-key-folder_"] [data-testid="stFileUploaderDropzoneInstructions"] small { display: none; }
[class*="st-key-folder_"] .stButton > button { border-radius: 10px; border: 1px solid var(--line-2); background: transparent; }
[class*="st-key-folder_"] .stButton > button:hover { border-color: #6a6a72; color: #fff; }
[class*="st-key-folder_"] .stButton > button[kind="primary"] { background: #ececee; color: #0b0b0c; border: none; font-weight: 650; }
[class*="st-key-folder_"] .stButton > button:disabled { opacity: .4; }
[class*="st-key-del_"] button:hover { border-color: var(--danger) !important; color: var(--danger) !important; }
[class*="st-key-deldoc_"] button, [class*="st-key-retry_"] button { padding: 0; min-height: 2rem; border-color: transparent !important; }
[class*="st-key-deldoc_"] button:hover { color: var(--danger) !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

AVATARS = {"user": ":material/person:", "assistant": ":material/auto_awesome:"}
FOLDER_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>'
)


# ---------- state (chats, folders and document metadata live in SQLite) ----------
@st.cache_resource
def _init() -> bool:
    db.init_db()  # creates data/chats.db on first launch
    return True


_init()


def new_chat() -> None:
    """Switch to an empty draft; the DB row is created on the first message."""
    st.session_state.active_chat = None
    st.session_state.view = "chat"


def delete_chat(cid: int) -> None:
    db.delete_chat(cid)
    if st.session_state.active_chat == cid:
        new_chat()


@st.dialog("Delete chat?")
def confirm_delete(cid: int, title: str) -> None:
    st.write(f"“{title}” will be permanently deleted.")
    yes, no = st.columns(2)
    if yes.button("Delete", type="primary", use_container_width=True):
        delete_chat(cid)
        st.rerun()
    if no.button("Cancel", use_container_width=True):
        st.rerun()


def init_state():
    ss = st.session_state
    ss.setdefault("view", "chat")
    if "active_chat" not in ss:
        chats = db.list_chats()
        ss.active_chat = chats[0]["id"] if chats else None  # reopen the latest chat


init_state()
ss = st.session_state


# ---------- sidebar ----------
with st.sidebar:
    st.markdown('<div class="sidebar-title">Research Assistant</div>', unsafe_allow_html=True)
    if st.button("New chat", key="new_chat", icon=":material/add:", use_container_width=True):
        new_chat()
        st.rerun()

    st.markdown('<div class="sidebar-caption">History</div>', unsafe_allow_html=True)
    with st.container(height=420, border=False):
        for chat in db.list_chats():
            cid = chat["id"]
            active = cid == ss.active_chat and ss.view == "chat"
            open_col, del_col = st.columns([4, 1], gap="small", vertical_alignment="center")
            if open_col.button(
                chat["title"],
                icon=":material/chat_bubble_outline:",
                key=f"chat_{cid}",
                type="primary" if active else "secondary",
                use_container_width=True,
            ):
                ss.active_chat, ss.view = cid, "chat"
                st.rerun()
            if del_col.button("", key=f"delchat_{cid}", icon=":material/delete:", help="Delete chat"):
                confirm_delete(cid, chat["title"])

    st.divider()
    if st.button(
        "Documents",
        icon=":material/folder_open:",
        key="open_docs",
        type="primary" if ss.view == "docs" else "secondary",
        use_container_width=True,
    ):
        ss.view = "docs"
        st.rerun()

    st.markdown('<div class="sidebar-caption">Providers</div>', unsafe_allow_html=True)
    for name, p in PROVIDERS.items():
        if api_key(name):
            st.markdown(f'<div class="provider-row"><span class="dot"></span>{name}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="provider-row"><span class="dot off"></span>{name}</div>', unsafe_allow_html=True)
            st.caption(f"Set `{p['key_env']}` in `.env` ([get key]({p['key_url']}))")


# ---------- views ----------
def show_sources(sources: list[dict] | None) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, h in enumerate(sources, 1):
            where = f"{h['filename']}, p. {h['page']}" if h.get("page") else h["filename"]
            via = " · 🔤 keyword match" if h.get("via") in ("keyword", "both") else ""
            st.markdown(f"**[{i}] {where}** · match {h['score']:.0%}{via}")
            st.caption(h["text"][:400] + ("…" if len(h["text"]) > 400 else ""))


def chat_view():
    cid = ss.active_chat
    chat = db.get_chat(cid) if cid is not None else None
    if chat is None:  # draft, or the chat was removed
        cid = ss.active_chat = None
        chat = {"title": "New chat", "model": DEFAULT_MODEL, "messages": []}

    if chat["messages"]:
        st.subheader(chat["title"])

    for msg in chat["messages"]:
        with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                st.caption(model_label(msg["model"]))
                show_sources(msg.get("sources"))

    if not chat["messages"]:
        st.markdown(
            '<div class="hero"><div class="orb">&#10022;</div><h1>What would you like to find out?</h1>'
            "<p>Ask a question — answers are grounded in your documents, with sources.</p></div>",
            unsafe_allow_html=True,
        )

    # st.bottom pins widgets to the bottom bar, next to the chat input
    with st.bottom:
        scope_col, strict_col = st.columns([4, 1.2], vertical_alignment="center")
        all_folders = {f["id"]: f["name"] for f in folders.list_folders()}
        scope = scope_col.multiselect(
            "Folders",
            list(all_folders),
            format_func=all_folders.get,
            placeholder="Searching all folders",
            label_visibility="collapsed",
            key="scope",
        )
        docs_only = strict_col.toggle(
            "Docs only", value=True, key="docs_only",
            help="On: answer strictly from your documents. Off: the model may add general knowledge, labelled as such.",
        )
        prompt = st.chat_input("Ask something about your documents…")

    model = DEFAULT_MODEL

    if prompt:
        if not is_available(model):
            st.error(f"{model_label(model)} needs an API key. See Providers in the sidebar.")
            return
        history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"]]
        history = history[-MAX_HISTORY_MESSAGES:]
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            try:
                with st.spinner("Searching documents…"):
                    docs = folders.scope_documents(scope or None)
                    hits = rag.retrieve(prompt, scope or None, context_chars_for(model), docs)
                messages = rag.build_messages(history, prompt, hits, docs, docs_only)
                reply = st.write_stream(stream_chat(model, messages))
            except Exception as e:  # retrieval, network, auth or quota errors
                st.error(f"Request failed: {e}")  # nothing is saved, so history stays consistent
                return
            show_sources(hits)
        if cid is None:  # first message of a draft: the chat row is created only now
            title = prompt[:40] + ("…" if len(prompt) > 40 else "")
            cid = ss.active_chat = db.create_chat(model, title)
        db.add_message(cid, "user", prompt)
        db.add_message(cid, "assistant", reply, model, hits)
        st.rerun()


@st.dialog("Delete folder?")
def confirm_delete_folder(folder_id: int, name: str, n_files: int) -> None:
    st.write(f"“{name}” and its {n_files} file(s) will be permanently deleted.")
    yes, no = st.columns(2)
    if yes.button("Delete", type="primary", use_container_width=True):
        folders.delete_folder(folder_id)
        st.rerun()
    if no.button("Cancel", use_container_width=True):
        st.rerun()


STATUS_ICON = {"indexed": "✅", "failed": "⚠️", "stored": "⏳"}


def _fmt_size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def docs_view():
    st.markdown(
        '<div class="page-head"><h2>Documents</h2>'
        "<p>Organise your documents into folders. Folders can be used to scope chat answers.</p></div>",
        unsafe_allow_html=True,
    )

    with st.form("new_folder_form", clear_on_submit=True, border=False):
        c1, c2 = st.columns([4, 1])
        name = c1.text_input("New folder", placeholder="New folder name", label_visibility="collapsed")
        if c2.form_submit_button("Create folder", use_container_width=True):
            try:
                folders.create_folder(name)
                st.rerun()
            except folders.FolderError as e:
                st.warning(str(e))

    for msg in ss.pop("flash", []):
        st.warning(msg)

    all_folders = folders.list_folders()
    if not all_folders:
        st.info("No folders yet. Create one above to start adding documents.")
    cols = st.columns(3)
    for i, folder in enumerate(all_folders):
        fid, docs = folder["id"], folder["documents"]
        with cols[i % 3].container(border=True, key=f"folder_{fid}"):
            st.markdown(
                f'<div class="folder-head"><div class="folder-icon">{FOLDER_SVG}</div>'
                f'<div style="min-width:0"><div class="folder-name">{html.escape(folder["name"])}</div></div>'
                f'<span class="pill">{len(docs)} file{"" if len(docs) == 1 else "s"}</span></div>',
                unsafe_allow_html=True,
            )
            if not docs:
                st.markdown('<div class="empty-folder">No files yet</div>', unsafe_allow_html=True)
            for d in docs:
                name_col, retry_col, del_col = st.columns([6, 1, 1], vertical_alignment="center", gap="small")
                status = d["status"] if d["status"] in STATUS_ICON else "stored"
                name_col.markdown(
                    f'<div class="doc-row"><span class="dot {status}"></span>'
                    f'<span class="fname" title="{html.escape(d["filename"])}">{html.escape(d["filename"])}</span>'
                    f'<span class="folder-meta">{_fmt_size(d["size"])}</span></div>',
                    unsafe_allow_html=True,
                )
                if d["status"] != "indexed" and retry_col.button(
                    "↻", key=f"retry_{d['id']}", help="Retry indexing"
                ):
                    with st.spinner("Indexing…"):
                        err = folders.reindex_document(d["id"])
                    if err:
                        ss.flash = [f"{d['filename']}: {err}"]
                    st.rerun()
                if del_col.button("", key=f"deldoc_{d['id']}", icon=":material/delete:", help="Delete file"):
                    folders.delete_document(d["id"])
                    st.rerun()
            uploads = st.file_uploader(
                "Add documents",
                accept_multiple_files=True,
                type=[e.lstrip(".") for e in sorted(folders.ALLOWED_EXTENSIONS)],
                key=f"up_{fid}_{ss.get('up_gen', 0)}",
                label_visibility="collapsed",
            )
            b1, b2 = st.columns(2)
            if b1.button("Add", key=f"add_{fid}", type="primary", disabled=not uploads, use_container_width=True):
                ss.flash = []
                with st.spinner("Indexing documents (the first run downloads the embedding model)…"):
                    for u in uploads:
                        try:
                            _, err = folders.add_document(fid, u.name, u.getvalue())
                            if err:
                                ss.flash.append(f"{u.name}: stored but not indexed — {err}")
                        except folders.FolderError as e:
                            ss.flash.append(str(e))
                ss.up_gen = ss.get("up_gen", 0) + 1
                st.rerun()
            if b2.button("Delete folder", key=f"del_{fid}", use_container_width=True):
                confirm_delete_folder(fid, folder["name"], len(docs))


(chat_view if ss.view == "chat" else docs_view)()
