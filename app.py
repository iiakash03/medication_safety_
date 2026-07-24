import streamlit as st

from rag_chain import answer_query

st.set_page_config(page_title="Medication safety advisor", page_icon=":pill:")

st.title("Medication safety advisor")
st.caption("Ask questions about medication safety and get answers based on the latest medical guidelines.")

st.warning(
    "This tool is for informational purposes only and should not be used as a substitute for professional medical advice. Always consult a qualified healthcare provider for any questions regarding medication safety."
)


if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

with st.sidebar:
    st.subheader("Try asking")
    st.markdown(
        "- can i take ibuprofen with aspirin?\n"
        "- what are the side effects of metformin?\n"
        "- is it safe to take paracetamol while pregnant?\n"

    )

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


question = st.chat_input("Ask a question about medication safety...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    
    history="/n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages if msg["role"] != "assistant"])

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result=answer_query(question, chat_history=history)

            answer=result["answer"]
            st.markdown(answer)

            if result["sources"]:
                with st.expander("Sources"):
                    for source in result["sources"]:
                        st.markdown(
                            f"- Drug: {source.get('drug', 'Unknown')} | "
                            f"Section: {source.get('section', 'Unknown')} | "
                            f"Source: {source.get('source', 'Unknown')} | "
                            f"URL: {source.get('url', 'Unknown')}"
                        )
    
    st.session_state.messages.append({"role": "assistant", "content": answer})