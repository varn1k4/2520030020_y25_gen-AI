import streamlit as st
import requests

API_URL = "http://127.0.0.1:5000"

st.set_page_config(
    page_title="Hallucination-Aware RAG",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Hallucination-Aware RAG System")

st.write(
    "An evidence-based AI question answering system "
    "that detects unsupported claims."
)

st.divider()

st.header("1. Upload Document")

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)

if uploaded_file:

    if st.button("Process Document"):

        with st.spinner("Processing document..."):

            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=300
                )

                result = response.json()

                if response.ok:
                    st.success(result["message"])
                    st.info(
                        f"Total chunks created: {result['total_chunks']}"
                    )
                else:
                    st.error(result.get("error", "Upload failed"))

            except requests.RequestException as error:
                st.error(f"Backend connection failed: {error}")


st.divider()

st.header("2. Ask Questions")

question = st.text_input(
    "Enter your question about the uploaded document:"
)

if st.button("Generate Answer"):

    if question.strip():

        with st.spinner("Generating and verifying answer..."):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=300
                )

                result = response.json()

                if not response.ok:
                    st.error(result.get("error", "Request failed"))

                else:
                    st.subheader("Generated Answer")

                    st.write(result["answer"])

                    st.divider()

                    st.subheader("3. Evidence Verification")

                    for item in result["verification"]:

                        if item["status"] == "SUPPORTED":
                            st.success("SUPPORTED")

                        elif item["status"] == "CONTRADICTED":
                            st.error("CONTRADICTED")

                        else:
                            st.warning("INSUFFICIENT EVIDENCE")

                        st.write(item["claim"])
                        st.caption(item["reason"])

                    st.divider()

                    st.subheader("4. Retrieved Evidence")

                    for i, source in enumerate(result["sources"]):

                        with st.expander(f"Evidence {i + 1}"):

                            st.write(source["text"])

                            st.write(
                                f"Similarity Score: {source['score']:.3f}"
                            )

            except requests.RequestException as error:
                st.error(f"Backend connection failed: {error}")

    else:
        st.warning("Please enter a question.")
        