import streamlit as st
import requests

API = "http://127.0.0.1:5000"

st.set_page_config(page_title="Evidence-Aware RAG", page_icon="🔎", layout="wide")
st.title("🔎 Hallucination-Aware RAG")
st.caption("Ask questions about your PDFs and inspect claim-level evidence verification.")

with st.sidebar:
    st.header("1. Upload knowledge documents")
    files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Process documents", disabled=not files):
        try:
            response = requests.post(f"{API}/upload", files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in files], timeout=180)
            data = response.json()
            if response.ok:
                st.success(data.get("message", "Processed"))
                st.write(f"Chunks added: {data.get('chunks_added', 0)}")
            else:
                st.error(data.get("error", data))
        except requests.RequestException as e:
            st.error(f"Could not reach Flask backend: {e}")

st.header("2. Ask a question")
question = st.text_area("Enter a question based on your uploaded documents")
if st.button("Generate and verify answer", type="primary", disabled=not question.strip()):
    with st.spinner("Retrieving evidence, generating answer, and verifying claims..."):
        try:
            response = requests.post(f"{API}/ask", json={"question": question}, timeout=180)
            data = response.json()
            if not response.ok:
                st.error(data.get("error", data))
            else:
                st.subheader("Verified response")
                st.write(data["answer"])
                st.subheader("Claim-level verification")
                verification = data.get("verification", {})
                st.metric("Overall status", verification.get("overall", "unknown"))
                for claim in verification.get("claims", []):
                    with st.expander(f"{claim.get('status', 'unknown').upper()}: {claim.get('claim', '')}"):
                        st.write("Evidence:", claim.get("evidence", "Not provided"))
                        st.write("Source:", claim.get("source", "Not identified"))
                st.subheader("Retrieved sources")
                for source in data.get("sources", []):
                    st.write(f"- {source['filename']} (similarity: {source['relevance']})")
        except requests.RequestException as e:
            st.error(f"Could not reach Flask backend: {e}")

st.divider()
st.caption("Prototype note: verification is an LLM-assisted assessment, not a guarantee of truth. Use reliable source documents and human review for high-stakes topics.")
