import io
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Union, Tuple, List, Dict, Any


def parse_document_pages(file_obj, filename: str) -> List[Dict[str, Any]]:
    """
    Parses an uploaded file or file-like object and extracts text broken down
    by explicit page or slide number (1-indexed).
    Returns a list of dicts:
      [
        {
          "page_number": 1,
          "text": "...",
          "doc_name": filename
        },
        ...
      ]
    """
    ext = os.path.splitext(filename)[1].lower()
    pages: List[Dict[str, Any]] = []

    if ext == ".pdf":
        try:
            import pymupdf
            doc = None
            if isinstance(file_obj, str):
                doc = pymupdf.open(file_obj)
            elif isinstance(file_obj, bytes):
                doc = pymupdf.open(stream=file_obj, filetype="pdf")
            elif hasattr(file_obj, "read"):
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                doc = pymupdf.open(stream=file_obj.read(), filetype="pdf")
            else:
                doc = pymupdf.open(file_obj)

            for i, page in enumerate(doc):
                page_text = (page.get_text("text") or "").strip()
                if page_text:
                    pages.append({
                        "page_number": i + 1,
                        "text": page_text,
                        "doc_name": filename
                    })
            doc.close()
            if not pages:
                pages.append({"page_number": 1, "text": "", "doc_name": filename})
            return pages
        except Exception as e:
            try:
                import pypdf
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                reader = pypdf.PdfReader(file_obj)
                for i, page in enumerate(reader.pages):
                    page_text = (page.extract_text() or "").strip()
                    if page_text:
                        pages.append({
                            "page_number": i + 1,
                            "text": page_text,
                            "doc_name": filename
                        })
                if not pages:
                    pages.append({"page_number": 1, "text": "", "doc_name": filename})
                return pages
            except Exception as e2:
                raise RuntimeError(f"Error reading PDF with PyMuPDF/pypdf: {str(e)} - {str(e2)}")

    elif ext in [".pptx", ".ppt"]:
        try:
            # High-speed pure Python PPTX reader via zipfile
            if isinstance(file_obj, str):
                z = zipfile.ZipFile(file_obj, "r")
            elif hasattr(file_obj, "seek"):
                file_obj.seek(0)
                z = zipfile.ZipFile(file_obj, "r")
            elif isinstance(file_obj, bytes):
                z = zipfile.ZipFile(io.BytesIO(file_obj), "r")
            else:
                z = zipfile.ZipFile(file_obj, "r")

            slide_files = [f for f in z.namelist() if re.match(r"ppt/slides/slide(\d+)\.xml", f)]
            def _get_num(fn):
                m = re.search(r"slide(\d+)\.xml", fn)
                return int(m.group(1)) if m else 999
            slide_files.sort(key=_get_num)

            for s_fn in slide_files:
                slide_num = _get_num(s_fn)
                xml_content = z.read(s_fn)
                root = ET.fromstring(xml_content)
                texts = [elem.text for elem in root.iter() if elem.tag.endswith("}t") and elem.text]
                combined = " ".join(t.strip() for t in texts if t.strip())
                if combined:
                    pages.append({
                        "page_number": slide_num,
                        "text": combined,
                        "doc_name": filename
                    })
            z.close()
            if not pages:
                pages.append({"page_number": 1, "text": "", "doc_name": filename})
            return pages
        except Exception as e:
            raise RuntimeError(f"Error reading PPTX slides: {str(e)}")

    elif ext in [".docx", ".doc"]:
        try:
            import docx
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            doc = docx.Document(file_obj)

            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for t in doc.tables:
                rows_text = []
                for row in t.rows:
                    cols = [cell.text.strip() for cell in row.cells]
                    rows_text.append("| " + " | ".join(cols) + " |")
                if rows_text:
                    paragraphs.append("\n".join(rows_text))

            # Partition into ~300-word logical pages
            curr_page = 1
            curr_words = 0
            curr_p_list = []

            for p in paragraphs:
                w_count = len(p.split())
                if curr_words + w_count > 320 and curr_p_list:
                    pages.append({
                        "page_number": curr_page,
                        "text": "\n\n".join(curr_p_list),
                        "doc_name": filename
                    })
                    curr_page += 1
                    curr_words = 0
                    curr_p_list = []
                curr_p_list.append(p)
                curr_words += w_count

            if curr_p_list:
                pages.append({
                    "page_number": curr_page,
                    "text": "\n\n".join(curr_p_list),
                    "doc_name": filename
                })

            if not pages:
                pages.append({"page_number": 1, "text": "", "doc_name": filename})
            return pages
        except Exception as e:
            raise RuntimeError(f"Error reading DOCX pages: {str(e)}")

    else:
        # Text/Markdown fallback: split by form-feed or chunk ~1500 chars
        raw_text, _ = parse_uploaded_file(file_obj, filename)
        if "\f" in raw_text:
            parts = [p.strip() for p in raw_text.split("\f") if p.strip()]
            for idx, p in enumerate(parts, 1):
                pages.append({"page_number": idx, "text": p, "doc_name": filename})
        else:
            lines = raw_text.split("\n")
            header_count = sum(1 for i, l in enumerate(lines) if re.match(r"^\d+\.\s+[A-Z]", l.strip()) or re.match(r"^#{1,3}\s+", l.strip()) or (i + 1 < len(lines) and re.match(r"^[=\-]{4,}$", lines[i+1].strip())))
            if header_count >= 3 and len(raw_text) < 150000:
                cur_lines = []
                sec_num = 1
                for i, line in enumerate(lines):
                    trimmed = line.strip()
                    is_under = (i + 1 < len(lines) and bool(re.match(r"^[=\-]{4,}$", lines[i+1].strip())))
                    is_h = bool(re.match(r"^\d+\.\s+[A-Z]", trimmed)) or bool(re.match(r"^#{1,3}\s+", trimmed)) or is_under
                    if is_h and len(cur_lines) > 3:
                        pages.append({"page_number": sec_num, "text": "\n".join(cur_lines).strip(), "doc_name": filename})
                        sec_num += 1
                        cur_lines = [line]
                    else:
                        cur_lines.append(line)
                if cur_lines:
                    pages.append({"page_number": sec_num, "text": "\n".join(cur_lines).strip(), "doc_name": filename})
            else:
                char_step = 1500
                if len(raw_text) <= char_step:
                    pages.append({"page_number": 1, "text": raw_text.strip(), "doc_name": filename})
                else:
                    for i in range(0, len(raw_text), char_step):
                        chunk = raw_text[i:i + char_step].strip()
                        if chunk:
                            pages.append({
                                "page_number": (i // char_step) + 1,
                                "text": chunk,
                                "doc_name": filename
                            })
        if not pages:
            pages.append({"page_number": 1, "text": "", "doc_name": filename})
        return pages


def parse_uploaded_file(file_obj, filename: str) -> Tuple[str, str]:
    """
    Parses uploaded file or file-like object and extracts text.
    Returns: (extracted_text, file_type)
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext in [".txt", ".md", ".markdown", ".csv", ".json"]:
        if hasattr(file_obj, "read"):
            content = file_obj.read()
            if isinstance(content, bytes):
                return content.decode("utf-8", errors="replace"), ext
            return str(content), ext
        elif isinstance(file_obj, str):
            with open(file_obj, "r", encoding="utf-8", errors="replace") as f:
                return f.read(), ext
        elif isinstance(file_obj, bytes):
            return file_obj.decode("utf-8", errors="replace"), ext

    elif ext == ".pdf":
        try:
            import pymupdf
            doc = None
            if isinstance(file_obj, str):
                doc = pymupdf.open(file_obj)
            elif isinstance(file_obj, bytes):
                doc = pymupdf.open(stream=file_obj, filetype="pdf")
            elif hasattr(file_obj, "read"):
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                doc = pymupdf.open(stream=file_obj.read(), filetype="pdf")
            else:
                doc = pymupdf.open(file_obj)

            text_pages = []
            for page in doc:
                text_pages.append(page.get_text("text") or "")
            doc.close()
            return "\n\n".join(text_pages), "pdf"
        except Exception as e:
            try:
                import pypdf
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                reader = pypdf.PdfReader(file_obj)
                text_pages = [page.extract_text() or "" for page in reader.pages]
                return "\n\n".join(text_pages), "pdf"
            except Exception as e2:
                raise RuntimeError(f"Error reading PDF file: {str(e)} - {str(e2)}")

    elif ext in [".docx", ".doc"]:
        try:
            import docx
            if hasattr(file_obj, "read"):
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                doc = docx.Document(file_obj)
            else:
                doc = docx.Document(file_obj)

            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            table_texts = []
            for t in doc.tables:
                rows_text = []
                for row in t.rows:
                    cols = [cell.text.strip() for cell in row.cells]
                    rows_text.append("| " + " | ".join(cols) + " |")
                if rows_text:
                    table_texts.append("\n".join(rows_text))

            full_text = "\n\n".join(paragraphs)
            if table_texts:
                full_text += "\n\n" + "\n\n".join(table_texts)
            return full_text, "docx"
        except Exception as e:
            raise RuntimeError(f"Error reading DOCX file: {str(e)}")

    else:
        if hasattr(file_obj, "read"):
            content = file_obj.read()
            if isinstance(content, bytes):
                return content.decode("utf-8", errors="replace"), ext
            return str(content), ext
        return str(file_obj), ext
