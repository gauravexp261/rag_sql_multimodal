import streamlit as st

from ask import ask_medibot, available_collections
from config import *
from retrievers import build_retrievers, collections_to_search

st.set_page_config(page_title="MediBot", page_icon="🏥")

ROLES = ["doctor", "nurse", "billing_executive", "technician", "admin"]


# Build each set of retrievers once and reuse it across reruns.
@st.cache_resource
def get_one(name: str):
    return build_retrievers([name]).get(name)

def get_retrievers(names):
    return {n: r for n in names if (r := get_one(n))}

def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            if "sql_query" in s:
                st.markdown("**SQL database**")
                st.code(s["sql_query"] or "-", language="sql")
            else:
                st.markdown(
                    f"**{s.get('source_document')}** "
                    f"(p. {s.get('page_number', '-')}, {s.get('collection')})"
                )
                st.caption((s.get("preview") or "")[:300])


# ---------- chat history (create before anything uses it) ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- sidebar ----------
ALL = "All"

with st.sidebar:
    st.header("Settings")
    role = st.selectbox("Role", ROLES, index=ROLES.index("admin"))

    # step 1: SQL or Documents (SQL shown only to allowed roles)
    modes = ["Documents"] + (["SQL database"] if role in SQL_ALLOWED_ROLES else [])
    mode = st.radio("Search in", modes, key=f"mode_{role}")

    # step 2: collections, only for Documents
    if mode == "SQL database":
        collection = [SQL]
    else:
        doc_options = [c for c in available_collections(role) if c != SQL]
        picked = st.multiselect(
            "Collections",
            [ALL] + doc_options,
            key=f"collection_{role}",
            placeholder="Choose one or more",
        )
        if ALL in picked:
            collection = doc_options        # All = every collection this role may read
        else:
            collection = picked

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# clear the chat when the role changes
if st.session_state.get("last_role") != role:
    st.session_state.messages = []
    st.session_state.last_role = role

st.title("🏥 MediBot")
label = "SQL database" if mode == "SQL database" else (", ".join(collection) or "none selected")
st.caption(f"Role: {role} | {label}")# ---------- show history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            st.caption(f"Route: {msg.get('route', '-')}")
            show_sources(msg.get("sources"))

# ---------- new question ----------
if question := st.chat_input("Ask MediBot..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # build retrievers only for a document collection; none for sql or no choice
            if not collection or SQL in collection:
                retrievers = {}
            else:
                retrievers = get_retrievers(tuple(collections_to_search(role, collection)))

            response = ask_medibot(question, role, retrievers, collection)

        text = (response["answer"] or "").strip() or "The model returned an empty answer. Please try again."
        st.markdown(text)
        st.caption(f"Route: {response['retrieval_type']}")
        show_sources(response["sources"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": text,
        "route": response["retrieval_type"],
        "sources": response["sources"],
    })