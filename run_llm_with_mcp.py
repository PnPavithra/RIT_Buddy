# run_llm_with_mcp.py

import asyncio
import base64
import streamlit as st
from mcp import ClientSession
from mcp.client.sse import sse_client


# Helper to call MCP tools
async def call_tool_async(tool_name: str, arguments: dict) -> str:
    async with sse_client("http://localhost:8000/sse") as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            if result.content:
                return result.content[0].text
            return ""


def call_tool(tool_name: str, arguments: dict) -> str:
    return asyncio.run(call_tool_async(tool_name, arguments))


# Streamlit UI
st.set_page_config(layout="wide", page_title="College PDF Q&A - Mistral 7B")

st.title("🎓 College PDF Q&A Chatbot (MCP + Mistral 7B)")

st.sidebar.title("How to use:")
st.sidebar.write("1. Upload a PDF file")
st.sidebar.write("2. Ask questions from it")
st.sidebar.write("3. Answers are generated locally using Mistral 7B")
st.sidebar.write("---")


# Upload PDF
# st.subheader("1️⃣ Upload a PDF")

# uploaded_file = st.file_uploader("Drop your PDF here", type=["pdf"])

# if uploaded_file:
#     if st.button("📥 Upload & Index PDF"):
#         pdf_bytes = uploaded_file.read()
#         encoded = base64.b64encode(pdf_bytes).decode()

#         with st.spinner("Indexing PDF..."):
#             msg = call_tool(
#                 "upload_pdf",
#                 {
#                     "file_name": uploaded_file.name,
#                     "file_bytes_base64": encoded,
#                     "reset_store": False,   # 🔥 KEEP OLD PDFs, ADD NEW PDFs
#                 },
#             )
#         st.success(msg)


# st.write("---")

# Chat
st.subheader("Ask a question")

if "history" not in st.session_state:
    st.session_state.history = []

# show history
for role, content in st.session_state.history:
    st.chat_message(role).write(content)

question = st.chat_input("Type your question...")

if question:
    # Display user message
    st.chat_message("user").write(question)
    st.session_state.history.append(("user", question))

    with st.spinner("Thinking..."):
        answer = call_tool("ask_pdf", {"question": question})

    st.chat_message("assistant").write(answer)
    st.session_state.history.append(("assistant", answer))
