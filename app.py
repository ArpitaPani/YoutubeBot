import streamlit as st
from pipeline import (
    build_index_from_youtube,
    ask_youtube,
)

st.set_page_config(page_title="🎥 YouTube RAG Assistant", layout="wide")
st.title("🎥 YouTube RAG Assistant")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-k chunks", 2, 8, 4, 1)

# Input from user, the video id or URL
video_input = st.text_input(
    "YouTube video URL or ID",
    placeholder="Enter video ID or URL",
)

colA, colB = st.columns([1, 1])

with colA:
    if st.button("📚 Build / Load Index", disabled=not video_input):
        with st.spinner("Building / loading index..."):
            try:
                info = build_index_from_youtube(video_input)
                st.success(f"Index ready for: {info['index_key']}")
                with st.expander("Show transcript (preview)"):
                    st.text_area("Transcript", info["transcript"][:8000], height=300)
            except Exception as e:
                st.error(str(e))

with colB:
    question = st.text_input("Ask a question about the video:")
    if st.button("🧠 Ask", disabled=not (video_input and question)):
        with st.spinner("Retrieving and answering..."):
            try:
                result = ask_youtube(video_input, question, k=top_k)
                st.subheader("Answer")
                st.write(result["answer"])

                st.subheader("Sources")
                for s in result["sources"]:
                    st.markdown(
                        f"**[{s['rank']}]** `{s['source']}` — {s['preview']}"
                    )
            except Exception as e:
                st.error(str(e))

# footer part showing tips
st.markdown("---")
st.caption("Tip: First click **Build / Load Index**, then ask questions.")
