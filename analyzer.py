import os
from pathlib import Path
from pygments import lex
from pygments.lexers import get_lexer_for_filename, TextLexer
from pygments.token import Token

SUPPORTED_EXTENSIONS = {".py", ".js", ".java", ".cpp", ".c", ".ts", ".go", ".rs"}
CHUNK_SIZE = 40  # lines per chunk
CHUNK_OVERLAP = 5  # lines overlap between chunks


def is_supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def read_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def extract_structure(source: str, filename: str) -> dict:
    """Extract high-level structure info using Pygments token analysis."""
    try:
        lexer = get_lexer_for_filename(filename)
    except Exception:
        lexer = TextLexer()

    functions = []
    classes = []
    imports = []
    tokens = list(lex(source, lexer))

    prev_token_val = ""
    for ttype, value in tokens:
        stripped = value.strip()
        if not stripped:
            continue
        if ttype in Token.Keyword and stripped in ("def", "function", "func", "void", "public", "private", "protected"):
            prev_token_val = stripped
        elif ttype in Token.Name.Function or (ttype in Token.Name and prev_token_val in ("def", "function", "func")):
            if stripped and stripped not in functions:
                functions.append(stripped)
            prev_token_val = ""
        elif ttype in Token.Name.Class or (ttype in Token.Name and prev_token_val == "class"):
            if stripped and stripped not in classes:
                classes.append(stripped)
            prev_token_val = ""
        elif ttype in Token.Keyword and stripped == "class":
            prev_token_val = "class"
        elif ttype in Token.Keyword.Namespace or ttype in Token.Name.Namespace:
            if stripped and stripped not in imports:
                imports.append(stripped)
        else:
            prev_token_val = ""

    lines = source.splitlines()
    return {
        "filename": filename,
        "lines": len(lines),
        "functions": functions[:20],
        "classes": classes[:10],
        "imports": imports[:15],
        "language": lexer.name,
    }


def chunk_code(source: str, filename: str) -> list[dict]:
    """Split source into overlapping line-based chunks with metadata."""
    lines = source.splitlines()
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    total_lines = len(lines)

    for i in range(0, total_lines, step):
        start = i
        end = min(i + CHUNK_SIZE, total_lines)
        chunk_lines = lines[start:end]
        chunk_text = "\n".join(chunk_lines)

        if chunk_text.strip():
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "filename": filename,
                    "start_line": start + 1,
                    "end_line": end,
                },
            })

        if end >= total_lines:
            break

    return chunks


def process_file(filepath: str) -> tuple[list[dict], dict]:
    """Read, analyze and chunk a single file. Returns (chunks, structure)."""
    filename = os.path.basename(filepath)
    source = read_file(filepath)
    structure = extract_structure(source, filename)
    chunks = chunk_code(source, filename)
    return chunks, structure


def process_files(filepaths: list[str]) -> tuple[list[dict], list[dict]]:
    """Process multiple files. Returns (all_chunks, all_structures)."""
    all_chunks = []
    all_structures = []

    for fp in filepaths:
        if not is_supported(fp):
            continue
        chunks, structure = process_file(fp)
        all_chunks.extend(chunks)
        all_structures.append(structure)

    return all_chunks, all_structures
