# mcp_server.py

from mcp.server.fastmcp import FastMCP
from rag_pipeline import index_pdf_bytes, ask_from_pdf
import base64

mcp = FastMCP(name="mcp-server")


@mcp.tool()
def upload_pdf(file_name: str, file_bytes_base64: str, reset_store: bool = True) -> str:
    """
    Upload and index a PDF using PyMuPDFLoader.
    """
    try:
        pdf_bytes = base64.b64decode(file_bytes_base64)
        index_pdf_bytes(pdf_bytes, file_name=file_name, reset_store=reset_store)
        return f"✅ PDF '{file_name}' indexed successfully!"
    except Exception as e:
        return f"❌ Error while indexing PDF: {e}"


@mcp.tool()
def ask_pdf(question: str) -> str:
    """
    Ask a question based on the indexed PDF(s).
    """
    return ask_from_pdf(question)


@mcp.tool()
def add(a: int, b: int) -> int:
    """Simple test tool."""
    return a + b


if __name__ == "__main__":
    print("📡 MCP server running on http://localhost:8000/sse")
    mcp.run(transport="sse")
