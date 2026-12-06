from email.mime import text
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from markitdown import MarkItDown
from google.genai.errors import APIError

from config import settings
from app.services.rag import IndexNotReadyError, save_document


def chunk_text(text: str) -> list[str]:
    if settings.rag_chunk_overlap >= settings.rag_chunk_size:
        raise SystemExit("RAG_CHUNK_OVERLAP harus lebih kecil dari RAG_CHUNK_SIZE.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    chunks = splitter.split_text(text)
    return [passage for chunk in chunks if (passage := chunk.strip())]

def extract_document_metadata(text: str) -> tuple[dict, str]:
    """
    Membaca YAML front matter pada awal dokumen Markdown.
    Mengembalikan metadata dan isi dokumen tanpa front matter.
    """

    match = re.match(
        r"\A---\s*\n(.*?)\n---\s*\n?",
        text,
        flags=re.DOTALL,
    )

    if not match:
        raise SystemExit(
            "Metadata dokumen tidak ditemukan. "
            "Tambahkan YAML front matter pada awal dokumen."
        )

    metadata_text = match.group(1)

    metadata = {}

    for line in metadata_text.splitlines():
        if not line.strip():
            continue

        key, separator, value = line.partition(":")

        if not separator:
            raise SystemExit(
                f"Format metadata tidak valid: {line}"
            )

        metadata[key.strip()] = value.strip().strip('"').strip("'")

    required_fields = [
        "doc_id",
        "doc_version",
        "effective_date",
        "is_active",
    ]

    for field in required_fields:
        if field not in metadata:
            raise SystemExit(
                f"Metadata wajib tidak ditemukan: {field}"
            )

    if metadata["is_active"].lower() not in ("true", "false"):
        raise SystemExit("is_active harus bernilai true atau false.")

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", metadata["effective_date"]):
        raise SystemExit("effective_date harus menggunakan format YYYY-MM-DD.")

    metadata["is_active"] = metadata["is_active"].lower() == "true"

    return metadata, text[match.end():]

def main() -> None:
    md = settings.rag_md_path
    if md.suffix.lower() != ".md" or not md.is_file():
        raise SystemExit(f"File MD tidak ditemukan atau path tidak valid: {md}")

    extracted = MarkItDown().convert_local(md).text_content

    # Baca metadata dokumen.
    doc_metadata, document_text = extract_document_metadata(extracted)

    # Rapikan teks dokumen.
    text = re.sub(
       r"[^\S\f]+",
       " ",
       document_text
    ).strip().replace("\f", "\n\n")

    if not text:
        raise SystemExit("Tidak ada teks yang terbaca. Gunakan MD berbasis teks.")

    # Pecah dokumen menjadi chunk.
    passages = chunk_text(text)

    # Simpan chunk dan metadata ke ChromaDB.
    save_document(
        md.name,
        passages,
        doc_metadata,
    )
    print(f"Indeks siap: {len(passages)} potongan dari {md.name}")


if __name__ == "__main__":
    try:
        main()
    except IndexNotReadyError as exc:
        raise SystemExit(str(exc)) from None
    except APIError as exc:
        raise SystemExit(
            f"Embedding gagal ({type(exc).__name__}). Periksa URL API, token, dan model embedding."
        ) from None
