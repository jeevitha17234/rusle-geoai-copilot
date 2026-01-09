import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/chat_pretty"

st.set_page_config(
    page_title="RUSLE GeoAI Copilot",
    layout="centered"
)

st.title("🌍 RUSLE GeoAI Copilot")
st.caption("Ask questions about soil erosion, hotspots, and drivers (Cauvery Basin, 2022)")

# Example prompts
with st.expander("Example questions"):
    st.markdown("""
- Rank top 5 subbasins by erosion and explain the main driver  
- Which factor contributes most to erosion overall?  
- Give QA issues in erosion factors  
- Explain why subbasin 4121140420 is highly erosive  
""")

question = st.text_area(
    "Ask a question",
    placeholder="e.g. Rank top 5 subbasins by erosion and explain the main driver",
    height=100
)

if st.button("Ask Copilot"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(API_URL, json={"question": question}, timeout=60)
                if resp.status_code != 200:
                    st.error(f"API error: {resp.text}")
                else:
                    data = resp.json()
                    st.success("Answer")
                    for line in data.get("answer", []):
                        st.write("•", line)
            except Exception as e:
                st.error(str(e))

st.markdown("---")
st.caption("Powered by Llama 3.1 + LangChain + Google Earth Engine outputs")
