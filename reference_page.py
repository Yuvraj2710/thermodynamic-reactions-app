"""The API reference page: the public names of the package, read from their docstrings.

The content comes from api_reference, which the tests check without Streamlit. An
address with ?name=Name opens the page at that name: the symbol table of the model
equations page links its Python names here.
"""

import streamlit as st

import api_reference as ar

#: The choice of the module picker that searches every module at once.
ALL = "All modules"


@st.cache_data(show_spinner="Reading the docstrings…")
def reference(module: str) -> ar.Reference:
    return ar.reference(module)


def module_of(name: str):
    """The first module the reference covers that has name, or None."""
    return next((module for module in ar.MODULES
                 if any(entry.name == name for entry in reference(module).entries)), None)


def from_url() -> None:
    """Open a visit at the name its address gives, once: in its module, searched for."""
    if st.session_state.get("reference_linked"):
        return
    st.session_state["reference_linked"] = True
    name = st.query_params.get("name")
    module = module_of(name) if name else None
    if module:
        st.session_state["reference_module"] = module
        st.session_state["reference_query"] = name


def show(entry: ar.Entry, query: str) -> None:
    def text(markdown: str) -> str:
        return ar.highlight(markdown, query) if query else markdown

    st.code(entry.signature, language="python")
    if entry.bases:
        st.caption("Derived from " + ", ".join(f"`{base}`" for base in entry.bases))
    if entry.docstring:
        st.markdown(text(entry.docstring))
    for member in entry.members:
        st.markdown(f"##### `{member.name}`")
        st.code(member.signature, language="python")
        if member.docstring:
            st.markdown(text(member.docstring))
    if entry.attributes:
        st.markdown("Attributes: " + ", ".join(f"`{name}`" for name in entry.attributes))
    for base, names in entry.inherited:
        st.markdown(f"From `{base}`: " + ", ".join(f"`{name}`" for name in names))
    if entry.source:
        st.markdown(f"[Source]({entry.source})")


from_url()
choices = [*ar.MODULES, ALL]
module = st.sidebar.radio("Module", choices,
                          captions=[*ar.MODULES.values(), "Search them all at once"],
                          key="reference_module")
query = st.sidebar.text_input("Search", key="reference_query",
                              placeholder="A name, or words from its docstring").strip()
modules = list(ar.MODULES) if module == ALL else [module]
where = "every module" if module == ALL else f"`{module}`"

st.title("API reference")
st.caption(f"The public names of {where}, from their docstrings, as the published API "
           "reference has them.")
if not query and module != ALL:
    st.markdown(reference(module).docstring)

results = [(name, reference(name).search(query)) for name in modules]
count = sum(len(entries) for _, groups in results for _, entries in groups)
exact = any(entry.name == query for _, groups in results for _, entries in groups
            for entry in entries)
if query and not count:
    st.info(f"Nothing in {where} matches “{query}”.")
elif query:
    st.caption(f"{count} {'name matches' if count == 1 else 'names match'} “{query}” in {where}.")

for name, groups in results:
    for heading, entries in groups:
        st.subheader(heading if len(modules) == 1 else f"{heading} · `{name}`")
        for entry in entries:
            # A search for a name opens that name alone; other words open what they match
            expanded = entry.name == query if exact else bool(query)
            with st.expander(f"`{entry.name}` · {entry.kind}", expanded=expanded):
                show(entry, query)
