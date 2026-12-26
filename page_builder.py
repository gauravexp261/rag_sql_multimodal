
from langchain_core.documents import Document

def get_title_height(el):

    points = el.metadata["coordinates"]["points"]

    y_values = [float(point[1]) for point in points]

    return max(y_values) - min(y_values)

# def classify_heading(el):

#     height = get_title_height(el)

#     if height >= 65:
#         return "parent"

#     return "child"

def classify_heading(el, source_document):

    if source_document.lower().endswith(".md"):

        depth = el.metadata.get("category_depth", 0)

        if depth == 0:
            return "parent"

        return "child"

    # PDF heading classification
    height = get_title_height(el)

    if height >= 65:
        return "parent"

    return "child"



def elements_to_section_documents(
    elements,
    source_document,
    collection,
    access_roles
):
    section_docs = []

    parent_title = None
    child_titles = []

    current_content = []
    current_metadata = None

    i = 0

    def save_section():
        """Convert collected elements into one section-level Document."""

        if not current_content:
            return

        hierarchy = []

        if parent_title:
            hierarchy.append(parent_title)

        hierarchy.extend(child_titles)

        section_title = " > ".join(hierarchy)

        metadata = current_metadata.copy()

        metadata.update({
            "source_document": source_document,
            "collection": collection,
            "access_roles": list(access_roles),
            "parent_title": parent_title,
            "child_titles": child_titles.copy(),
            "section_title": section_title,
            "chunk_type": "Section",
        })

        content = "\n\n".join(current_content)

        page_content = f"""
[Parent Title]: {parent_title or ""}
[Section]: {section_title}

{content}
""".strip()

        section_docs.append(
            Document(
                page_content=page_content,
                metadata=metadata
            )
        )

    while i < len(elements):

        el = elements[i]

        category = el.metadata.get("category")
        content = el.page_content.strip()

        # Step 1: Identify consecutive Title elements
        if category == "Title":

    # Save all consecutive title elements
            title_group = []

            while (
                i < len(elements)
                and elements[i].metadata.get("category") == "Title"
            ):
                title_group.append(elements[i])
                i += 1

            for title_el in title_group:

                title = title_el.page_content.strip()

                heading_level = classify_heading( title_el,source_document)

                if heading_level == "parent":

                    # Save previous section
                    save_section()

                    # Start a new parent section
                    parent_title = title
                    child_titles = []

                    current_content = []
                    current_metadata = None

                else:

                    # Save previous subsection
                    save_section()

                    # Start a new child section
                    child_titles = [title]

                    current_content = []
                    current_metadata = None

            continue

        # Step 4: Skip empty elements
        if not content:
            i += 1
            continue

        # Step 5: Add element to current section
        if current_metadata is None:
            current_metadata = dict(el.metadata)

        current_content.append(content)

        i += 1

    # Step 6: Save the final section
    save_section()

    return section_docs
