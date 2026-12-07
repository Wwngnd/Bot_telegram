#!/usr/bin/env python3
"""
Telegram Bot Kit - AI assistant bot powered by Groq + Google Gemini + SearXNG + Kroki.

Features:
- Conversation memory per chat (PostgreSQL + pgvector): recent history, rolling summary, vector memory.
- Automatic tool-calling: web search, URL reader (public & local IP), image search, AI image gen,
  diagrams (Kroki), documents, image edit, network tools.
- Multimodal: Vision (Gemini Native API) + Voice Note transcription (Groq Whisper) + Gemini Embeddings.
- Clean UX: Markdown-to-HTML formatting + automatic PNG table rendering (Pillow).
"""

import os
import re
import json
import html
import time
import uuid
import base64
import asyncio
import signal
import ipaddress
import subprocess
import logging
import psycopg2
from datetime import datetime
from contextlib import closing
from urllib.parse import quote, urlparse

import httpx
import numpy as np
from dotenv import load_dotenv
from telegram import (
    Update,
    constants,
    BotCommand,
    BotCommandScopeDefault,
    BotCommandScopeChat,
)
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    TypeHandler,
    ContextTypes,
    filters,
)

import doc_extract  # local module: file text extractors + chunker

load_dotenv()

# ----------------------------- Config -----------------------------
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1")
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "openai/gpt-oss-20b")

VISION_MODEL = os.environ.get("VISION_MODEL", "gemini-flash-latest")
VISION_API_KEY = os.environ.get("VISION_API_KEY", "")

SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888").rstrip("/")
KROKI_URL = os.environ.get("KROKI_URL", "http://127.0.0.1:8001").rstrip("/")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_URL = os.environ["DATABASE_URL"]
SYSTEM_PROMPT_PATH = os.environ.get("SYSTEM_PROMPT_PATH", os.path.join(BASE_DIR, "system_prompt.txt"))
STAGING_DIR = os.path.join(BASE_DIR, ".staging")

RECENT_MESSAGES = int(os.environ.get("RECENT_MESSAGES", "12"))
SUMMARIZE_AFTER = int(os.environ.get("SUMMARIZE_AFTER", "24"))
MAX_TOOL_ITERS = int(os.environ.get("MAX_TOOL_ITERS", "6"))
SEARCH_RESULTS = int(os.environ.get("SEARCH_RESULTS", "5"))
HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "120"))

EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
MEMORY_TOPK = int(os.environ.get("MEMORY_TOPK", "3"))
MEMORY_MIN_SIM = float(os.environ.get("MEMORY_MIN_SIM", "0.60"))
MEMORY_MAX_PER_CHAT = int(os.environ.get("MEMORY_MAX_PER_CHAT", "2000"))

SUPPORTED_UPLOAD = (".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".png", ".jpg", ".jpeg")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "20"))
CHATDOC_MAX_INGEST = int(os.environ.get("CHATDOC_MAX_INGEST", "150"))
CHATDOC_MAX_PER_CHAT = int(os.environ.get("CHATDOC_MAX_PER_CHAT", "600"))
CHATDOC_TOPK = int(os.environ.get("CHATDOC_TOPK", "5"))
CHATDOC_MIN_SIM = float(os.environ.get("CHATDOC_MIN_SIM", "0.40"))

DOC_TYPES = ("txt", "docx", "pptx", "pdf", "md", "csv", "json", "html")
DOC_EXTS = tuple(f".{t}" for t in DOC_TYPES)

ADMIN_IDS = {
    int(x) for x in os.environ.get("ADMIN_IDS", "").replace(";", ",").split(",")
    if x.strip().isdigit()
}

MD = constants.ParseMode.MARKDOWN
START_TIME = time.time()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
)
log = logging.getLogger("telegram-bot-kit")
logging.getLogger("httpx").setLevel(logging.WARNING)


def is_admin(uid):
    return uid in ADMIN_IDS


# ----------------------------- Bot Info & Prompt -----------------------------
_DEFAULT_SKILL_TEXT = (
    "Here's what I can do 👇\n\n"
    "• 🔍 Real-time web search & URL reader — current news, prices, and reading web links directly.\n\n"
    "• 💬 Conversation memory — I remember context from this session so you don't have to repeat yourself.\n\n"
    "• 📝 Text tasks — writing, summarizing, translation, brainstorming, editing, drafting messages.\n\n"
    "• 📄 Document Q&A — upload a file (PDF, Word, Excel, PowerPoint, txt, image) and ask about it.\n\n"
    "• 🖼️ Vision & image tools — describe photos, generate AI images, search images, edit images, build diagrams.\n\n"
    "• 🎙️ Voice notes — send a voice message and I'll transcribe and answer it.\n\n"
    "• 🛠️ Network diagnostics — ping, DNS, whois, subnet calculations.\n\n"
    "• ⚡ Available 24/7 on Telegram, fast responses."
)

INFO = {
    "name": os.environ.get("BOT_NAME", "🤖 *Telegram Bot Kit* — a generic AI assistant bot."),
    "owner": os.environ.get("BOT_OWNER", "👤 Owner: (set BOT_OWNER in .env)"),
    "skill": os.environ.get("BOT_SKILL", _DEFAULT_SKILL_TEXT).replace("\\n", "\n"),
}

_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant on Telegram. Answer clearly and honestly, "
    "in the same language the user writes in."
)


def get_system_prompt():
    """Read the external prompt file fresh each call (hot-reload, no restart needed)."""
    try:
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            return text
    except OSError as e:
        log.warning("could not read %s, using default system prompt: %s", SYSTEM_PROMPT_PATH, e)
    return _DEFAULT_SYSTEM_PROMPT


# ----------------------------- Tool Definitions -----------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Cari informasi terkini di web. Gunakan untuk berita, harga, cuaca, "
                "kejadian terbaru, atau fakta yang bisa berubah seiring waktu."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "kata kunci pencarian"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "baca_url",
            "description": (
                "Buka dan baca isi teks dari sebuah link/URL website secara langsung (termasuk web SPA/Vercel "
                "dan IP lokal). Gunakan setiap kali user mengirim link (http/https) dan meminta dibaca, dirangkum, "
                "atau dianalisis isinya."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL lengkap diawali http:// atau https://"}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_image_search",
            "description": (
                "Cari GAMBAR di web (diagram, foto, ilustrasi, arsitektur jaringan, screenshot, dll) "
                "lalu tampilkan ke user. Gunakan saat user meminta gambar/diagram/ilustrasi/visual."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "kata kunci gambar"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buat_diagram",
            "description": (
                "Buat diagram topologi jaringan/arsitektur (Graphviz DOT) atau flowchart/alur proses "
                "(Mermaid) dari deskripsi user, lalu kirim sebagai gambar."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tipe": {
                        "type": "string",
                        "enum": ["graphviz", "mermaid"],
                        "description": (
                            "graphviz untuk topologi/diagram jaringan/arsitektur (node & koneksi), "
                            "mermaid untuk flowchart/alur proses/urutan langkah."
                        ),
                    },
                    "kode": {
                        "type": "string",
                        "description": (
                            "Kode diagram valid. Untuk graphviz: 'digraph G { A -> B }'. "
                            "Untuk mermaid: 'graph TD; A-->B;'"
                        ),
                    },
                },
                "required": ["tipe", "kode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buat_dokumen",
            "description": (
                "Buat file dokumen (txt, docx, pptx, pdf, md, csv, json, atau html) dari konten yang kamu "
                "susun sendiri, lalu kirim ke user sebagai file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tipe": {
                        "type": "string",
                        "enum": ["txt", "docx", "pptx", "pdf", "md", "csv", "json", "html"],
                    },
                    "judul": {"type": "string", "description": "judul dokumen"},
                    "konten": {
                        "type": "string",
                        "description": (
                            "Isi dokumen:\n"
                            "- txt/docx/pptx/pdf/md: '# ' heading utama, '## ' sub-heading, '- ' bullet.\n"
                            "- csv: CSV valid (baris pertama = header).\n"
                            "- json: JSON valid.\n"
                            "- html: HTML valid."
                        ),
                    },
                },
                "required": ["tipe", "judul", "konten"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_gambar",
            "description": (
                "Edit gambar TERAKHIR di chat ini (crop, resize, rotate, atau tempel teks/watermark)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "aksi": {"type": "string", "enum": ["crop", "resize", "rotate", "teks"]},
                    "resize_lebar": {"type": "integer", "description": "lebar baru dalam pixel"},
                    "resize_tinggi": {"type": "integer", "description": "tinggi baru dalam pixel (opsional)"},
                    "rotate_derajat": {"type": "number", "description": "derajat rotasi searah jarum jam"},
                    "crop_kiri": {"type": "number", "description": "persen dipotong dari kiri (0-100)"},
                    "crop_atas": {"type": "number", "description": "persen dipotong dari atas (0-100)"},
                    "crop_kanan": {"type": "number", "description": "persen dipotong dari kanan (0-100)"},
                    "crop_bawah": {"type": "number", "description": "persen dipotong dari bawah (0-100)"},
                    "teks": {"type": "string", "description": "teks watermark/anotasi"},
                    "posisi": {
                        "type": "string",
                        "enum": ["atas-kiri", "atas-kanan", "bawah-kiri", "bawah-kanan", "tengah"],
                        "description": "posisi teks, default bawah-kanan",
                    },
                },
                "required": ["aksi"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "network_tool",
            "description": "Alat diagnostik jaringan: ping, dns, whois, atau subnet (CIDR).",
            "parameters": {
                "type": "object",
                "properties": {
                    "aksi": {"type": "string", "enum": ["ping", "dns", "whois", "subnet"]},
                    "target": {"type": "string", "description": "hostname/IP atau CIDR mis. '10.0.0.0/24'"},
                },
                "required": ["aksi", "target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buat_gambar",
            "description": (
                "Generate gambar baru menggunakan AI (text-to-image) berdasarkan deskripsi user. "
                "Gunakan saat user meminta dibuatkan ilustrasi, foto, poster, atau gambar kreatif."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Deskripsi detail gambar dalam bahasa Inggris agar hasil AI maksimal.",
                    }
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kerjakan_web",
            "description": (
                "Buka website di browser otomatis (Playwright), login jika diminta, "
                "kerjakan soal/form yang ada di halaman tersebut menggunakan AI, lalu kirim screenshot hasilnya."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL lengkap website"},
                    "username": {"type": "string", "description": "Username atau email login (opsional)"},
                    "password": {"type": "string", "description": "Password login (opsional)"},
                },
                "required": ["url"],
            },
        },
    },
]


# ----------------------------- Document Builders -----------------------------
def _parse_doc_blocks(konten):
    blocks = []
    for line in (konten or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("## "):
            blocks.append(("h2", s[3:].strip()))
        elif s.startswith("# "):
            blocks.append(("h1", s[2:].strip()))
        elif s.startswith(("- ", "* ")):
            blocks.append(("bullet", s[2:].strip()))
        else:
            blocks.append(("p", s))
    return blocks


def _build_txt(judul, konten, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{judul}\n{'=' * len(judul)}\n\n{konten.strip()}\n")


def _build_docx(judul, konten, path):
    from docx import Document

    doc = Document()
    doc.add_heading(judul, level=0)
    for kind, text in _parse_doc_blocks(konten):
        if kind == "h1":
            doc.add_heading(text, level=1)
        elif kind == "h2":
            doc.add_heading(text, level=2)
        elif kind == "bullet":
            doc.add_paragraph(text, style="List Bullet")
        else:
            doc.add_paragraph(text)
    doc.save(path)


def _group_slides(judul, konten):
    slides = []
    cur = None
    for kind, text in _parse_doc_blocks(konten):
        if kind in ("h1", "h2"):
            cur = {"title": text, "lines": []}
            slides.append(cur)
        else:
            if cur is None:
                cur = {"title": judul, "lines": []}
                slides.append(cur)
            cur["lines"].append(text)
    return slides or [{"title": judul, "lines": []}]


def _build_pptx(judul, konten, path):
    from pptx import Presentation

    prs = Presentation()
    prs.slides.add_slide(prs.slide_layouts[0]).shapes.title.text = judul
    for sl in _group_slides(judul, konten):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = sl["title"]
        tf = slide.placeholders[1].text_frame
        tf.clear()
        if sl["lines"]:
            tf.text = sl["lines"][0]
            for line in sl["lines"][1:]:
                tf.add_paragraph().text = line
    prs.save(path)


def _build_pdf(judul, konten, path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph(judul, styles["Title"]), Spacer(1, 12)]
    for kind, text in _parse_doc_blocks(konten):
        style = {"h1": "Heading1", "h2": "Heading2"}.get(kind, "Normal")
        text_out = f"&bull; {text}" if kind == "bullet" else text
        story.append(Paragraph(text_out, styles[style]))
        story.append(Spacer(1, 6))
    SimpleDocTemplate(path, pagesize=A4).build(story)


def _build_md(judul, konten, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {judul}\n\n{konten.strip()}\n")


def _build_csv(judul, konten, path):
    import csv
    import io

    rows = list(csv.reader(io.StringIO(konten.strip())))
    if not rows:
        raise ValueError("konten CSV kosong")
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def _build_json(judul, konten, path):
    parsed = json.loads(konten)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False)


def _build_html(judul, konten, path):
    body = konten.strip()
    if "<html" not in body.lower():
        body = (
            f'<!DOCTYPE html><html><head><meta charset="utf-8">'
            f"<title>{judul}</title></head><body><h1>{judul}</h1>\n{body}\n</body></html>"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)


def build_document(tipe, judul, konten, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    safe_name = re.sub(r"[^\w\-]+", "_", judul).strip("_")[:50] or "dokumen"
    path = os.path.join(out_dir, f"{safe_name}_{int(time.time())}_{uuid.uuid4().hex[:6]}.{tipe}")
    builders = {
        "txt": _build_txt, "docx": _build_docx, "pptx": _build_pptx, "pdf": _build_pdf,
        "md": _build_md, "csv": _build_csv, "json": _build_json, "html": _build_html,
    }
    builders[tipe](judul, konten, path)
    return path


# ----------------------------- Image & Network Utilities -----------------------------
LAST_IMAGE = {}


def register_last_image(chat_id, path):
    LAST_IMAGE[chat_id] = path


def edit_image(
    chat_id, aksi, resize_lebar=None, resize_tinggi=None, rotate_derajat=None,
    crop_kiri=None, crop_atas=None, crop_kanan=None, crop_bawah=None,
    teks=None, posisi="bawah-kanan",
):
    from PIL import Image, ImageDraw, ImageFont

    src = LAST_IMAGE.get(chat_id)
    if not src or not os.path.isfile(src):
        raise ValueError("Belum ada gambar di chat ini yang bisa diedit (upload foto atau buat diagram dulu).")

    img = Image.open(src).convert("RGBA")
    if aksi == "resize":
        if not resize_lebar:
            raise ValueError("resize_lebar wajib diisi.")
        w = int(resize_lebar)
        h = int(resize_tinggi) if resize_tinggi else int(img.height * (w / img.width))
        img = img.resize((w, h))
    elif aksi == "rotate":
        img = img.rotate(-(rotate_derajat or 0), expand=True)
    elif aksi == "crop":
        w, h = img.size
        left = int(w * (crop_kiri or 0) / 100)
        top = int(h * (crop_atas or 0) / 100)
        right = int(w * (1 - (crop_kanan or 0) / 100))
        bottom = int(h * (1 - (crop_bawah or 0) / 100))
        if right <= left or bottom <= top:
            raise ValueError("Persen crop terlalu besar, hasil crop-nya jadi kosong.")
        img = img.crop((left, top, right, bottom))
    elif aksi == "teks":
        if not teks:
            raise ValueError("teks wajib diisi.")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, img.width // 30))
        except Exception:  # noqa: BLE001
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), teks, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 8
        pos_map = {
            "atas-kiri": (pad, pad),
            "atas-kanan": (img.width - tw - pad * 3, pad),
            "bawah-kiri": (pad, img.height - th - pad * 3),
            "bawah-kanan": (img.width - tw - pad * 3, img.height - th - pad * 3),
            "tengah": ((img.width - tw) // 2, (img.height - th) // 2),
        }
        x, y = pos_map.get(posisi, pos_map["bawah-kanan"])
        draw.rectangle([x - pad, y - pad, x + tw + pad, y + th + pad], fill=(0, 0, 0, 160))
        draw.text((x, y), teks, fill=(255, 255, 255, 255), font=font)
    else:
        raise ValueError(f"aksi tidak dikenal: {aksi}")

    os.makedirs(STAGING_DIR, exist_ok=True)
    out_path = os.path.join(STAGING_DIR, f"edit_{chat_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}.png")
    img.convert("RGB").save(out_path, "PNG")
    LAST_IMAGE[chat_id] = out_path
    return out_path


NET_TARGET_RE = re.compile(r"^[a-zA-Z0-9.\-:_/]+$")


def network_tool(aksi, target):
    target = (target or "").strip()
    if not target:
        raise ValueError("target kosong.")

    if aksi == "subnet":
        try:
            net = ipaddress.ip_network(target, strict=False)
        except ValueError as e:
            raise ValueError(f"CIDR/IP tidak valid: {e}") from e
        broadcast = str(net.broadcast_address) if net.version == 4 else "-"
        return (
            f"Network   : {net.network_address}\n"
            f"Broadcast : {broadcast}\n"
            f"Netmask   : {net.netmask}\n"
            f"Prefix    : /{net.prefixlen}\n"
            f"Jumlah IP : {net.num_addresses}\n"
            f"Range     : {net[0]} - {net[-1]}"
        )

    if not NET_TARGET_RE.match(target):
        raise ValueError("target mengandung karakter yang tidak diizinkan.")

    if aksi == "ping":
        r = subprocess.run(["ping", "-c", "4", "-W", "2", target], capture_output=True, text=True, timeout=15)
        return (r.stdout or r.stderr or "Tidak ada output.").strip()[:2500]
    if aksi == "dns":
        r = subprocess.run(["dig", "+short", target], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "Tidak ada hasil DNS (kemungkinan domain tidak resolve)."
    if aksi == "whois":
        r = subprocess.run(["whois", target], capture_output=True, text=True, timeout=15)
        return (r.stdout or r.stderr or "Tidak ada hasil whois.").strip()[:3000]

    raise ValueError(f"aksi tidak dikenal: {aksi}")


async def kroki_render(tipe, kode):
    url = f"{KROKI_URL}/{tipe}/png"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                url, content=kode.encode("utf-8"), headers={"Content-Type": "text/plain"}
            )
        if resp.status_code != 200:
            return None, f"Kroki error {resp.status_code}: {resp.text[:200]}"
        return resp.content, None
    except Exception as e:  # noqa: BLE001
        return None, str(e)


async def generate_ai_image(prompt: str):
    """Generate gambar via Gemini API, otomatis fallback ke Pollinations.ai (gratis)."""
    if VISION_API_KEY:
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateContent"
        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": VISION_API_KEY,
        }
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                r = await client.post(url, json=payload, headers=headers)
                if r.status_code == 200:
                    parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    for p in parts:
                        inline = p.get("inlineData") or p.get("inline_data")
                        if inline and inline.get("data"):
                            return base64.b64decode(inline["data"]), None
                else:
                    log.warning("Gemini image error %s, beralih ke Pollinations.ai...", r.status_code)
        except Exception as e:  # noqa: BLE001
            log.warning("Gemini image exception (%s), beralih ke Pollinations.ai...", e)

    try:
        poll_url = f"https://image.pollinations.ai/prompt/{quote(prompt)}?width=1024&height=1024&nologo=true"
        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
            r = await client.get(poll_url)
            if r.status_code == 200 and r.content:
                return r.content, None
            return None, f"Pollinations error {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return None, str(e)


# ----------------------------- Storage (PostgreSQL + pgvector) -----------------------------
def _get_conn():
    return psycopg2.connect(DATABASE_URL)


def _to_pgvec(emb) -> str:
    """Konversi numpy array atau bytes float32 menjadi format string vector pgvector."""
    if isinstance(emb, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(emb, dtype=np.float32)
    else:
        arr = np.asarray(emb, dtype=np.float32)
    return "[" + ",".join(f"{float(x):.6f}" for x in arr) + "]"


def db_init():
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(
            """CREATE TABLE IF NOT EXISTS messages(
                   id      SERIAL PRIMARY KEY,
                   chat_id BIGINT NOT NULL,
                   role    TEXT   NOT NULL,
                   content TEXT   NOT NULL,
                   ts      DOUBLE PRECISION NOT NULL)"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS summaries(
                   chat_id BIGINT PRIMARY KEY,
                   summary TEXT NOT NULL,
                   updated DOUBLE PRECISION NOT NULL)"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS memories(
                   id        SERIAL PRIMARY KEY,
                   chat_id   BIGINT NOT NULL,
                   text      TEXT   NOT NULL,
                   embedding vector NOT NULL,
                   ts        DOUBLE PRECISION NOT NULL)"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS chat_docs(
                   id        SERIAL PRIMARY KEY,
                   chat_id   BIGINT NOT NULL,
                   name      TEXT   NOT NULL,
                   chunk_idx INTEGER,
                   text      TEXT   NOT NULL,
                   embedding vector NOT NULL,
                   ts        DOUBLE PRECISION NOT NULL)"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS seen_users(
                   telegram_id BIGINT PRIMARY KEY,
                   name        TEXT,
                   username    TEXT,
                   first_seen  DOUBLE PRECISION,
                   last_seen   DOUBLE PRECISION,
                   msg_count   INTEGER DEFAULT 0)"""
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_msg_chat ON messages(chat_id, id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chatdoc ON chat_docs(chat_id, id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_mem_chat ON memories(chat_id)")
        con.commit()


def db_add_message(chat_id, role, content):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            "INSERT INTO messages(chat_id, role, content, ts) VALUES (%s, %s, %s, %s)",
            (chat_id, role, content, time.time()),
        )
        con.commit()


def db_recent(chat_id, limit):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            "SELECT role, content FROM messages WHERE chat_id=%s ORDER BY id DESC LIMIT %s",
            (chat_id, limit),
        )
        rows = cur.fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def db_count(chat_id):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM messages WHERE chat_id=%s", (chat_id,))
        return cur.fetchone()[0]


def db_get_summary(chat_id):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute("SELECT summary FROM summaries WHERE chat_id=%s", (chat_id,))
        row = cur.fetchone()
    return row[0] if row else ""


def db_set_summary(chat_id, summary):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            """INSERT INTO summaries(chat_id, summary, updated) VALUES(%s, %s, %s)
               ON CONFLICT(chat_id) DO UPDATE SET
                   summary=EXCLUDED.summary, updated=EXCLUDED.updated""",
            (chat_id, summary, time.time()),
        )
        con.commit()


def db_prune_older(chat_id, keep):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            """DELETE FROM messages
               WHERE chat_id=%s AND id NOT IN (
                   SELECT id FROM messages WHERE chat_id=%s ORDER BY id DESC LIMIT %s)""",
            (chat_id, chat_id, keep),
        )
        con.commit()


def db_reset(chat_id):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute("DELETE FROM messages WHERE chat_id=%s", (chat_id,))
        cur.execute("DELETE FROM summaries WHERE chat_id=%s", (chat_id,))
        cur.execute("DELETE FROM memories WHERE chat_id=%s", (chat_id,))
        cur.execute("DELETE FROM chat_docs WHERE chat_id=%s", (chat_id,))
        con.commit()


def db_touch_user(uid, name, username):
    now = time.time()
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            """INSERT INTO seen_users(telegram_id, name, username, first_seen, last_seen, msg_count)
               VALUES(%s, %s, %s, %s, %s, 1)
               ON CONFLICT(telegram_id) DO UPDATE SET
                   name=COALESCE(EXCLUDED.name, seen_users.name),
                   username=COALESCE(EXCLUDED.username, seen_users.username),
                   last_seen=EXCLUDED.last_seen,
                   msg_count=seen_users.msg_count + 1""",
            (uid, name, username, now, now),
        )
        con.commit()


def db_list_users(limit=100):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            "SELECT telegram_id, name, username, last_seen, msg_count FROM seen_users "
            "ORDER BY last_seen DESC LIMIT %s",
            (limit,),
        )
        return cur.fetchall()


def db_add_memory(chat_id, text, emb):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            "INSERT INTO memories(chat_id, text, embedding, ts) VALUES (%s, %s, %s::vector, %s)",
            (chat_id, text, _to_pgvec(emb), time.time()),
        )
        if MEMORY_MAX_PER_CHAT > 0:
            cur.execute(
                """DELETE FROM memories WHERE chat_id=%s AND id NOT IN (
                       SELECT id FROM memories WHERE chat_id=%s ORDER BY id DESC LIMIT %s)""",
                (chat_id, chat_id, MEMORY_MAX_PER_CHAT),
            )
        con.commit()


def db_search_memory(chat_id, query_emb, k=MEMORY_TOPK, min_sim=MEMORY_MIN_SIM, exclude_texts=()):
    qvec = _to_pgvec(query_emb)
    exclude = set(exclude_texts)
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            """SELECT text, 1 - (embedding <=> %s::vector) AS sim
               FROM memories
               WHERE chat_id=%s AND 1 - (embedding <=> %s::vector) >= %s
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (qvec, chat_id, qvec, min_sim, qvec, k + len(exclude)),
        )
        rows = cur.fetchall()
    return [t for t, _ in rows if t not in exclude][:k]


def db_add_chat_doc(chat_id, name, rows):
    if not rows:
        return
    now = time.time()
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.executemany(
            "INSERT INTO chat_docs(chat_id, name, chunk_idx, text, embedding, ts) "
            "VALUES (%s, %s, %s, %s, %s::vector, %s)",
            [(chat_id, name, idx, txt, _to_pgvec(blob), now) for idx, txt, blob in rows],
        )
        if CHATDOC_MAX_PER_CHAT > 0:
            cur.execute(
                """DELETE FROM chat_docs WHERE chat_id=%s AND id NOT IN (
                       SELECT id FROM chat_docs WHERE chat_id=%s ORDER BY id DESC LIMIT %s)""",
                (chat_id, chat_id, CHATDOC_MAX_PER_CHAT),
            )
        con.commit()


def db_latest_chat_doc_name(chat_id):
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            "SELECT name FROM chat_docs WHERE chat_id=%s ORDER BY id DESC LIMIT 1", (chat_id,)
        )
        row = cur.fetchone()
    return row[0] if row else None


def db_chat_doc_head(chat_id, name=None, limit=15):
    with closing(_get_conn()) as con, con.cursor() as cur:
        if name is None:
            cur.execute(
                "SELECT name FROM chat_docs WHERE chat_id=%s ORDER BY id DESC LIMIT 1", (chat_id,)
            )
            row = cur.fetchone()
            if not row:
                return []
            name = row[0]
        cur.execute(
            "SELECT text, name FROM chat_docs WHERE chat_id=%s AND name=%s ORDER BY chunk_idx LIMIT %s",
            (chat_id, name, limit),
        )
        return cur.fetchall()


def db_search_chat_docs(chat_id, query_emb, k=CHATDOC_TOPK, min_sim=CHATDOC_MIN_SIM):
    qvec = _to_pgvec(query_emb)
    with closing(_get_conn()) as con, con.cursor() as cur:
        cur.execute(
            """SELECT text, name
               FROM chat_docs
               WHERE chat_id=%s AND 1 - (embedding <=> %s::vector) >= %s
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (chat_id, qvec, min_sim, qvec, k),
        )
        return cur.fetchall()


# ----------------------------- External AI, Search & URL Reader -----------------------------
async def searxng_search(query, n=SEARCH_RESULTS):
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(f"{SEARXNG_URL}/search", params={"q": query, "format": "json"})
            r.raise_for_status()
            data = r.json()
    except Exception as e:  # noqa: BLE001
        log.warning("searxng error: %s", e)
        return f"(pencarian gagal: {e})"

    results = data.get("results", [])[:n]
    if not results:
        return "Tidak ada hasil yang ditemukan."
    lines = []
    for i, res in enumerate(results, 1):
        title = res.get("title", "").strip()
        url = res.get("url", "").strip()
        content = (res.get("content") or "").strip()
        lines.append(f"{i}. {title}\n   {url}\n   {content}")
    return "\n".join(lines)


def _is_local_host(hostname: str) -> bool:
    """Cek apakah hostname adalah IP lokal (192.168.x.x, 10.x.x.x, 172.16-31.x.x) atau localhost."""
    if not hostname:
        return False
    h = hostname.lower()
    if h in ("localhost", "host.docker.internal") or h.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def _strip_html(raw_html: str) -> str:
    """Bersihkan tag HTML, script, dan style agar menjadi teks biasa."""
    text = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw_html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def fetch_url_text(url: str, max_chars: int = 12000) -> str:
    """Ambil isi teks web: httpx langsung untuk IP lokal, Jina Reader untuk URL publik."""
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "URL tidak valid, harus diawali http:// atau https://."

    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    is_local = _is_local_host(hostname)

    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True, verify=not is_local) as client:
            if is_local:
                target = url
                if hostname in ("localhost", "127.0.0.1"):
                    target = url.replace(f"://{hostname}", "://host.docker.internal", 1)
                r = await client.get(target)
                r.raise_for_status()
                content_type = r.headers.get("content-type", "").lower()
                text = _strip_html(r.text) if "html" in content_type else r.text.strip()
            else:
                r = await client.get(
                    f"https://r.jina.ai/{url}",
                    headers={"Accept": "text/plain"},
                )
                r.raise_for_status()
                text = r.text.strip()

        if not text:
            return "Halaman berhasil dibuka tetapi tidak ada teks yang terbaca."
        return text[:max_chars]
    except Exception as e:  # noqa: BLE001
        log.warning("fetch_url_text error (%s): %s", url, e)
        return f"Gagal membuka URL: {e}"

async def run_web_automation(chat_id: int, url: str, username: str = "", password: str = ""):
    """Buka web dengan Playwright, login (jika ada), jawab soal via AI, dan ambil screenshot hasil."""
    from playwright.async_api import async_playwright

    os.makedirs(STAGING_DIR, exist_ok=True)
    shot_path = os.path.join(STAGING_DIR, f"web_{chat_id}_{int(time.time())}.png")

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        try:
            await page.goto(url, wait_until="networkidle", timeout=45000)

            # 1. Isi form login otomatis jika username & password diberikan
            if username and password:
                user_input = page.locator("input[type='text'], input[type='email'], input[name*='user'], input[name*='email']").first
                pass_input = page.locator("input[type='password']").first
                if await user_input.count() > 0 and await pass_input.count() > 0:
                    await user_input.fill(username)
                    await pass_input.fill(password)
                    submit_btn = page.locator("button[type='submit'], input[type='submit'], button:has-text('Login'), button:has-text('Masuk')").first
                    if await submit_btn.count() > 0:
                        await submit_btn.click()
                        await page.wait_for_load_state("networkidle", timeout=30000)

            # 2. Loop pengerjaan soal (maksimal 20 soal)
            for _ in range(20):
                body_text = (await page.inner_text("body")).strip()
                prompt = (
                    "Kamu adalah agen automasi web. Berikut teks halaman saat ini:\n\n"
                    f"{body_text[:4000]}\n\n"
                    "Jika ada soal pilihan ganda, balas HANYA dengan teks persis dari opsi jawaban yang benar "
                    "(atau huruf opsinya). Jika ujian sudah selesai / menampilkan skor, balas persis: SELESAI."
                )
                resp = await llm_chat([{"role": "user", "content": prompt}])
                ans = ((resp.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()

                if "SELESAI" in ans.upper() or not ans:
                    break

                opt = page.get_by_text(ans, exact=False).first
                if await opt.count() > 0:
                    await opt.click()
                    await asyncio.sleep(0.5)

                next_btn = page.locator(
                    "button:has-text('Selanjutnya'), button:has-text('Next'), "
                    "button:has-text('Lanjut'), button:has-text('Selesai'), button:has-text('Submit')"
                ).first
                if await next_btn.count() > 0:
                    await next_btn.click()
                    await asyncio.sleep(1)
                else:
                    break

            await page.screenshot(path=shot_path, full_page=True)
            return shot_path, "Proses automasi selesai. Screenshot hasil sudah diambil."
        except Exception as e:  # noqa: BLE001
            try:
                await page.screenshot(path=shot_path, full_page=True)
                return shot_path, f"Terhenti karena error: {e}"
            except Exception:  # noqa: BLE001
                return None, f"Gagal menjalankan browser: {e}"
        finally:
            await browser.close()


async def searxng_image_search(query, n=5):
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                f"{SEARXNG_URL}/search",
                params={"q": query, "format": "json", "categories": "images"},
            )
            r.raise_for_status()
            data = r.json()
    except Exception as e:  # noqa: BLE001
        log.warning("image search error: %s", e)
        return []
    bad = ("jsdelivr.net", "lucide", "devicon", "/icons/", "icon-")
    out = []
    for res in data.get("results", []):
        src = res.get("img_src") or res.get("thumbnail_src") or ""
        if not src.startswith(("http://", "https://")):
            continue
        low = src.lower()
        if low.endswith(".svg") or any(b in low for b in bad):
            continue
        out.append((src, (res.get("title") or "").strip()[:80]))
        if len(out) >= n:
            break
    return out


def _has_image(messages):
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


GEMINI_THOUGHT_SIGS = {}


async def _call_gemini_native(messages, tools=None):
    """Panggil endpoint native Gemini dengan dukungan Vision + Function Calling (TOOLS)."""
    system_texts = []
    contents = []
    tool_id_to_name = {}
    native_tool_ids = set()

    def _append_turn(role_name, parts_list):
        if not parts_list:
            return
        if contents and contents[-1]["role"] == role_name:
            contents[-1]["parts"].extend(parts_list)
        else:
            contents.append({"role": role_name, "parts": parts_list})

    for m in messages:
        role = m.get("role")
        content = m.get("content")

        if role == "system":
            if isinstance(content, str) and content.strip():
                system_texts.append(content.strip())
            continue

        if role == "assistant":
            parts = []
            if isinstance(content, str) and content.strip():
                parts.append({"text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {}) or {}
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args_dict = json.loads(raw_args)
                    except Exception:  # noqa: BLE001
                        args_dict = {}
                else:
                    args_dict = raw_args or {}
                tc_id = tc.get("id")
                if tc_id:
                    tool_id_to_name[tc_id] = fn_name

                sig = GEMINI_THOUGHT_SIGS.get(tc_id)
                if sig:
                    native_tool_ids.add(tc_id)
                    parts.append({
                        "functionCall": {"name": fn_name, "args": args_dict},
                        "thoughtSignature": sig,
                    })
                else:
                    parts.append({
                        "text": f"[Memanggil tool {fn_name}: {json.dumps(args_dict, ensure_ascii=False)}]"
                    })
            _append_turn("model", parts)
            continue

        if role == "tool":
            tc_id = m.get("tool_call_id")
            fn_name = tool_id_to_name.get(tc_id, "tool")
            if tc_id in native_tool_ids:
                parts = [{
                    "functionResponse": {
                        "name": fn_name,
                        "response": {"result": str(content or "")},
                    }
                }]
            else:
                parts = [{"text": f"[Hasil tool {fn_name}]: {content or ''}"}]
            _append_turn("user", parts)
            continue

        parts = []
        if isinstance(content, str):
            if content.strip():
                parts.append({"text": content})
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append({"text": part["text"]})
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    b64_data = url.split(",", 1)[1] if "," in url else url
                    parts.append({
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_data,
                        }
                    })
        _append_turn("user", parts)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{VISION_MODEL}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": VISION_API_KEY,
    }
    payload = {"contents": contents}
    if system_texts:
        payload["system_instruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
    if tools:
        payload["tools"] = [{
            "function_declarations": [
                t["function"] for t in tools if t.get("type") == "function"
            ]
        }]

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.post(url, json=payload, headers=headers)
        if r.status_code >= 400:
            log.error("Gemini API error %s: %s", r.status_code, r.text[:500])
        r.raise_for_status()
        data = r.json()

    resp_parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text_chunks = []
    tool_calls = []

    if len(GEMINI_THOUGHT_SIGS) > 200:
        GEMINI_THOUGHT_SIGS.clear()

    for p in resp_parts:
        if "text" in p:
            text_chunks.append(p["text"])
        elif "functionCall" in p:
            fc = p["functionCall"]
            call_id = f"call_{uuid.uuid4().hex[:8]}"
            if p.get("thoughtSignature"):
                GEMINI_THOUGHT_SIGS[call_id] = p["thoughtSignature"]
            tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": fc.get("name", ""),
                    "arguments": json.dumps(fc.get("args") or {}),
                },
            })

    msg_out = {"role": "assistant", "content": "\n".join(text_chunks).strip()}
    if tool_calls:
        msg_out["tool_calls"] = tool_calls
    return {"choices": [{"message": msg_out}]}


async def llm_chat(messages, tools=None, tool_choice=None):
    """Foto -> Gemini. Teks -> 1. Groq utama -> 2. Groq cadangan -> 3. Gemini (fallback terakhir)."""
    if _has_image(messages):
        for attempt in range(2):
            try:
                return await _call_gemini_native(
                    messages, tools=None if tool_choice == "none" else tools
                )
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (429, 500, 502, 503):
                    log.warning("Gemini Vision error %s (percobaan %d/2)...", e.response.status_code, attempt + 1)
                    if attempt == 0:
                        await asyncio.sleep(2)
                        continue
                else:
                    raise

        log.warning("Gemini Vision masih gagal, beralih ke Groq Vision...")
        headers = {"Authorization": f"Bearer {LLM_API_KEY}"}
        payload = {
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": messages,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            r = await client.post(f"{LLM_BASE_URL}/chat/completions", json=payload, headers=headers)
            r.raise_for_status()
            return r.json()

    headers = {"Authorization": f"Bearer {LLM_API_KEY}"}
    groq_models = [LLM_MODEL]
    if FALLBACK_MODEL and FALLBACK_MODEL != LLM_MODEL:
        groq_models.append(FALLBACK_MODEL)

    last_err = None
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        for model_name in groq_models:
            payload = {"model": model_name, "messages": messages, "stream": False}
            if tools:
                payload["tools"] = tools
                if tool_choice:
                    payload["tool_choice"] = tool_choice
            try:
                r = await client.post(f"{LLM_BASE_URL}/chat/completions", json=payload, headers=headers)
                if r.status_code >= 400 and r.status_code not in (429, 500, 502, 503):
                    log.error("Groq API error %s (%s): %s", r.status_code, model_name, r.text[:500])
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status in (429, 500, 502, 503):
                    log.warning("Groq model %s error %s, mencoba fallback...", model_name, status)
                    last_err = e
                    continue
                raise
            except httpx.RequestError as e:
                log.warning("Groq model %s network error (%s), mencoba fallback...", model_name, e)
                last_err = e
                continue

    if VISION_API_KEY:
        log.warning("Semua model Groq gagal (%s), beralih ke Gemini (%s)...", last_err, VISION_MODEL)
        return await _call_gemini_native(messages, tools=None if tool_choice == "none" else tools)

    raise last_err


async def transcribe_audio(file_path: str) -> str:
    """Transkrip pesan suara (.ogg/.mp3) menggunakan Groq whisper-large-v3-turbo."""
    headers = {"Authorization": f"Bearer {LLM_API_KEY}"}
    with open(file_path, "rb") as f:
        files = {"file": (os.path.basename(file_path), f, "audio/ogg")}
        data = {"model": "whisper-large-v3-turbo"}
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{LLM_BASE_URL}/audio/transcriptions",
                headers=headers,
                files=files,
                data=data,
            )
            r.raise_for_status()
            return (r.json().get("text") or "").strip()


async def embed(text, task=None):
    """Generate embedding vektor menggunakan Google Gemini API (hemat RAM lokal)."""
    if not VISION_API_KEY:
        return None
    model = EMBED_MODEL
    if model == "nomic-embed-text":
        model = "gemini-embedding-001"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": VISION_API_KEY,
    }
    task_type = "RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT"
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(url, json=payload, headers=headers)
            r.raise_for_status()
            vec = (r.json().get("embedding") or {}).get("values")
        if not vec:
            return None
        return np.asarray(vec, dtype=np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("embed failed: %s", e)
        return None


# ----------------------------- Core Reply Logic -----------------------------
async def generate_reply(chat_id, user_text, images=None):
    summary = db_get_summary(chat_id)
    history = db_recent(chat_id, RECENT_MESSAGES)

    query_emb = await embed(user_text, task="query")
    recalled = []
    chatdoc_hits = []
    if query_emb is not None:
        recent_texts = {m["content"] for m in history}
        recalled = db_search_memory(chat_id, query_emb, exclude_texts=recent_texts)

        if db_latest_chat_doc_name(chat_id):
            ql2 = user_text.lower()
            if re.search(
                r"(rangkum|ringkas|ringkasan|summary|\bisi\b|isinya|jelas(kan|in)|poin penting|apa isi)",
                ql2,
            ):
                chatdoc_hits = db_chat_doc_head(chat_id, limit=15)
            else:
                chatdoc_hits = db_search_chat_docs(chat_id, query_emb)

    media = []
    today_str = datetime.now().strftime("%A, %d %B %Y")
    messages = [{"role": "system", "content": f"{get_system_prompt()}\n\nTanggal hari ini: {today_str}."}]

    if summary:
        messages.append({"role": "system", "content": f"Ringkasan percakapan sebelumnya:\n{summary}"})
    if recalled:
        block = "\n".join(f"- {t}" for t in recalled)
        messages.append({
            "role": "system",
            "content": (
                "Ingatan relevan dari percakapan lampau (pakai kalau membantu, "
                "abaikan kalau tidak relevan):\n" + block
            ),
        })

    messages.extend(history)

    if chatdoc_hits:
        doc_block = "\n\n".join(f"[Dokumen: {name}]\n{txt}" for txt, name in chatdoc_hits)
        messages.append({
            "role": "system",
            "content": (
                "PENTING: user mengunggah file di chat ini dan ISINYA TERSEDIA di bawah — kamu "
                "BISA membacanya. Jawab/rangkum berdasarkan isi ini dan sebut nama filenya:\n\n"
                + doc_block
            ),
        })

    if images:
        content = [{"type": "text", "text": user_text}]
        for b64 in images:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        user_msg = {"role": "user", "content": content}
    else:
        user_msg = {"role": "user", "content": user_text}
    messages.append(user_msg)

    db_add_message(chat_id, "user", user_text)
    doc_emb = await embed(user_text, task="document")
    if doc_emb is not None:
        db_add_memory(chat_id, user_text, doc_emb)

    for _ in range(MAX_TOOL_ITERS):
        data = await llm_chat(messages, tools=TOOLS)
        msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
        tool_calls = msg.get("tool_calls")

        if tool_calls:
            messages.append({
                "role": "assistant",
                "content": msg.get("content", "") or "",
                "tool_calls": tool_calls,
            })
            for tc in tool_calls:
                fn = tc.get("function", {}) or {}
                name = fn.get("name")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:  # noqa: BLE001
                        args = {}

                if name == "web_search":
                    query = args.get("query", "")
                    log.info("chat %s web_search: %s", chat_id, query)
                    result = await searxng_search(query)
                elif name == "baca_url":
                    target_url = args.get("url", "")
                    log.info("chat %s baca_url: %s", chat_id, target_url)
                    result = await fetch_url_text(target_url)
                elif name == "kerjakan_web":
                    target_url = args.get("url", "")
                    uname = args.get("username", "")
                    pwd = args.get("password", "")
                    log.info("chat %s kerjakan_web: %s", chat_id, target_url)
                    shot_path, info = await run_web_automation(chat_id, target_url, uname, pwd)
                    if shot_path:
                        media.append((shot_path, "📸 Hasil automasi web"))
                        register_last_image(chat_id, shot_path)
                    result = info
                elif name == "web_image_search":
                    query = args.get("query", "")
                    log.info("chat %s web_image_search: %s", chat_id, query)
                    imgs = await searxng_image_search(query)
                    for url, title in imgs:
                        media.append((url, f"🌐 {title}" if title else "🌐 gambar"))
                    result = (
                        f"{len(imgs)} gambar untuk '{query}' SUDAH dikirim ke user. "
                        "Beri keterangan singkat saja; JANGAN menempelkan URL gambar di teks jawaban."
                        if imgs else "Tidak ada gambar yang ditemukan."
                    )
                elif name == "buat_diagram":
                    tipe = args.get("tipe", "")
                    kode = args.get("kode", "")
                    log.info("chat %s buat_diagram: %s", chat_id, tipe)
                    if tipe not in ("graphviz", "mermaid"):
                        result = "Tipe diagram tidak valid, harus 'graphviz' atau 'mermaid'."
                    else:
                        png, err = await kroki_render(tipe, kode)
                        if err:
                            result = f"Gagal membuat diagram: {err}. Coba perbaiki kodenya."
                        else:
                            os.makedirs(STAGING_DIR, exist_ok=True)
                            path = os.path.join(
                                STAGING_DIR, f"diagram_{chat_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                            )
                            with open(path, "wb") as f:
                                f.write(png)
                            media.append((path, "📊 diagram"))
                            register_last_image(chat_id, path)
                            result = (
                                "Diagram SUDAH dibuat dan dikirim ke user sebagai gambar. "
                                "Beri keterangan singkat saja; JANGAN menempelkan kode diagram di teks jawaban."
                            )
                elif name == "buat_dokumen":
                    tipe = args.get("tipe", "")
                    judul = args.get("judul", "Dokumen")
                    konten = args.get("konten", "")
                    log.info("chat %s buat_dokumen: %s / %s", chat_id, tipe, judul)
                    if tipe not in DOC_TYPES:
                        result = "Tipe dokumen tidak valid."
                    else:
                        try:
                            path = await asyncio.to_thread(build_document, tipe, judul, konten, STAGING_DIR)
                            media.append((path, f"📄 {judul}.{tipe}"))
                            result = (
                                f"Dokumen '{judul}.{tipe}' SUDAH dibuat dan dikirim ke user sebagai file. "
                                "Beri keterangan singkat saja."
                            )
                        except Exception as e:  # noqa: BLE001
                            log.exception("buat_dokumen failed")
                            result = f"Gagal membuat dokumen: {e}"
                elif name == "edit_gambar":
                    aksi = args.get("aksi", "")
                    log.info("chat %s edit_gambar: %s", chat_id, aksi)
                    try:
                        path = await asyncio.to_thread(
                            edit_image, chat_id, aksi,
                            resize_lebar=args.get("resize_lebar"),
                            resize_tinggi=args.get("resize_tinggi"),
                            rotate_derajat=args.get("rotate_derajat"),
                            crop_kiri=args.get("crop_kiri"), crop_atas=args.get("crop_atas"),
                            crop_kanan=args.get("crop_kanan"), crop_bawah=args.get("crop_bawah"),
                            teks=args.get("teks"), posisi=args.get("posisi", "bawah-kanan"),
                        )
                        media.append((path, "🖼️ gambar diedit"))
                        result = "Gambar SUDAH diedit dan dikirim ke user sebagai foto baru. Beri keterangan singkat."
                    except Exception as e:  # noqa: BLE001
                        result = f"Gagal mengedit gambar: {e}"
                elif name == "network_tool":
                    aksi = args.get("aksi", "")
                    target = args.get("target", "")
                    log.info("chat %s network_tool: %s %s", chat_id, aksi, target)
                    try:
                        result = await asyncio.to_thread(network_tool, aksi, target)
                    except Exception as e:  # noqa: BLE001
                        result = f"Gagal menjalankan {aksi}: {e}"
                elif name == "buat_gambar":
                    prompt = args.get("prompt", "")
                    log.info("chat %s buat_gambar: %s", chat_id, prompt)
                    img_bytes, err = await generate_ai_image(prompt)
                    if err:
                        result = f"Gagal membuat gambar AI: {err}"
                    else:
                        os.makedirs(STAGING_DIR, exist_ok=True)
                        path = os.path.join(
                            STAGING_DIR, f"gen_{chat_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                        )
                        with open(path, "wb") as f:
                            f.write(img_bytes)
                        media.append((path, "🎨 gambar AI"))
                        register_last_image(chat_id, path)
                        result = (
                            "Gambar AI SUDAH dibuat dan dikirim ke user. "
                            "Beri keterangan singkat saja; JANGAN menempelkan URL atau kode gambar."
                        )
                else:
                    result = f"(tool tidak dikenal: {name})"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": result,
                })
            continue

        content = (msg.get("content") or "").strip()
        if content:
            db_add_message(chat_id, "assistant", content)
            await maybe_summarize(chat_id)
        return (content or "(maaf, jawaban kosong)", media[:6])

    data = await llm_chat(messages, tools=TOOLS, tool_choice="none")
    msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
    final = (msg.get("content") or "").strip() or "Maaf, pencarian belum menemukan hasil yang pas."
    db_add_message(chat_id, "assistant", final)
    return (final, media[:6])


async def maybe_summarize(chat_id):
    if db_count(chat_id) < SUMMARIZE_AFTER:
        return
    history = db_recent(chat_id, 10_000)
    older = history[:-RECENT_MESSAGES] if len(history) > RECENT_MESSAGES else []
    if not older:
        return
    prev = db_get_summary(chat_id)
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in older)
    prompt = (
        "Ringkas percakapan berikut jadi poin-poin penting yang perlu diingat untuk "
        "kelanjutan obrolan (fakta tentang user, preferensi, konteks, keputusan). "
        "Gabungkan dengan ringkasan lama bila ada. Tulis padat dalam Bahasa Indonesia.\n\n"
        f"Ringkasan lama:\n{prev or '(belum ada)'}\n\n"
        f"Percakapan yang perlu diringkas:\n{convo}"
    )
    try:
        data = await llm_chat([{"role": "user", "content": prompt}])
        msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
        new_summary = (msg.get("content") or "").strip()
    except Exception as e:  # noqa: BLE001
        log.warning("summarize failed: %s", e)
        return
    if new_summary:
        db_set_summary(chat_id, new_summary)
        db_prune_older(chat_id, RECENT_MESSAGES)
        log.info("chat %s summarized; pruned to last %d messages", chat_id, RECENT_MESSAGES)


# ----------------------------- Formatting & Media Delivery -----------------------------
def _render_table_png(table_lines: list[str]) -> str:
    """Render tabel Markdown menjadi gambar PNG rapi menggunakan Pillow."""
    import textwrap
    from PIL import Image, ImageDraw, ImageFont

    rows = []
    for line in table_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        clean = [re.sub(r"\*\*|`", "", c) for c in cells]
        rows.append(clean)

    if len(rows) >= 2 and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in rows[1] if c):
        rows.pop(1)

    num_cols = max(len(r) for r in rows)
    for r in rows:
        r.extend([""] * (num_cols - len(r)))

    try:
        font_reg = ImageFont.truetype("DejaVuSans.ttf", 18)
        font_bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except Exception:  # noqa: BLE001
        font_reg = ImageFont.load_default()
        font_bold = font_reg

    max_chars_per_col = max(18, min(38, 95 // num_cols))
    pad_x, pad_y, line_gap = 16, 12, 6
    dummy_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def _measure(txt, fnt):
        bb = dummy_draw.textbbox((0, 0), txt or " ", font=fnt)
        return bb[2] - bb[0], bb[3] - bb[1]

    wrapped_rows = []
    col_widths = [80] * num_cols
    row_heights = []

    for r_idx, r in enumerate(rows):
        fnt = font_bold if r_idx == 0 else font_reg
        w_cells = []
        max_h = 0
        for c_idx, cell in enumerate(r):
            lines_c = textwrap.wrap(cell, width=max_chars_per_col) or [""]
            w_cells.append(lines_c)
            cell_h = 0
            for ln in lines_c:
                lw, lh = _measure(ln, fnt)
                col_widths[c_idx] = max(col_widths[c_idx], lw + pad_x * 2)
                cell_h += lh + line_gap
            max_h = max(max_h, cell_h - line_gap + pad_y * 2)
        wrapped_rows.append(w_cells)
        row_heights.append(max_h)

    margin = 16
    img_w = sum(col_widths) + margin * 2
    img_h = sum(row_heights) + margin * 2

    img = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    y = margin
    for r_idx, w_cells in enumerate(wrapped_rows):
        rh = row_heights[r_idx]
        x = margin
        fnt = font_bold if r_idx == 0 else font_reg

        if r_idx == 0:
            bg, fg = (30, 58, 138), (255, 255, 255)
        elif r_idx % 2 == 1:
            bg, fg = (255, 255, 255), (30, 41, 59)
        else:
            bg, fg = (241, 245, 249), (30, 41, 59)

        for c_idx, lines_c in enumerate(w_cells):
            cw = col_widths[c_idx]
            draw.rectangle([x, y, x + cw, y + rh], fill=bg, outline=(203, 213, 225), width=1)
            ty = y + pad_y
            for ln in lines_c:
                draw.text((x + pad_x, ty), ln, fill=fg, font=fnt)
                _, lh = _measure(ln, fnt)
                ty += lh + line_gap
            x += cw
        y += rh

    os.makedirs(STAGING_DIR, exist_ok=True)
    out_path = os.path.join(STAGING_DIR, f"table_{int(time.time())}_{uuid.uuid4().hex[:6]}.png")
    img.save(out_path, "PNG")
    return out_path


def extract_table_images(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines()
    new_lines = []
    table_paths = []
    i = 0
    while i < len(lines):
        if (
            "|" in lines[i]
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", lines[i + 1])
        ):
            tbl = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                tbl.append(lines[i])
                i += 1
            try:
                path = _render_table_png(tbl)
                table_paths.append(path)
                new_lines.append("_(Lihat tabel pada gambar di bawah)_")
            except Exception as e:  # noqa: BLE001
                log.warning("table PNG render failed: %s", e)
                new_lines.extend(tbl)
        else:
            new_lines.append(lines[i])
            i += 1
    return "\n".join(new_lines), table_paths


def md_to_telegram_html(text: str) -> str:
    """Konversi Markdown dasar menjadi HTML yang didukung Telegram."""
    code_blocks = []

    def _save_block(m):
        code = html.escape(m.group(2).strip("\n"))
        code_blocks.append(f"<pre><code>{code}</code></pre>")
        return f"@@CODEBLOCK{len(code_blocks) - 1}@@"

    text = re.sub(r"```(\w*)\n?(.*?)```", _save_block, text, flags=re.DOTALL)

    inline_codes = []

    def _save_inline(m):
        code = html.escape(m.group(1))
        inline_codes.append(f"<code>{code}</code>")
        return f"@@INLINECODE{len(inline_codes) - 1}@@"

    text = re.sub(r"`([^`\n]+)`", _save_inline, text)
    text = html.escape(text)

    text = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(?<!_)_(?!_)(.+?)(?<!_)_(?!_)", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r'<a href="\2">\1</a>', text)

    for idx, block in enumerate(code_blocks):
        text = text.replace(f"@@CODEBLOCK{idx}@@", block)
    for idx, code in enumerate(inline_codes):
        text = text.replace(f"@@INLINECODE{idx}@@", code)

    return text


async def send_formatted(message, text: str):
    """Kirim pesan dalam format HTML dan render tabel Markdown sebagai foto PNG."""
    clean_text, table_paths = await asyncio.to_thread(extract_table_images, text)

    for i in range(0, len(clean_text), 4000):
        chunk = clean_text[i : i + 4000]
        try:
            await message.reply_text(md_to_telegram_html(chunk), parse_mode=constants.ParseMode.HTML)
        except Exception as e:  # noqa: BLE001
            log.warning("HTML parse failed, fallback to plain text: %s", e)
            await message.reply_text(chunk)

    for path in table_paths:
        try:
            with open(path, "rb") as f:
                await message.reply_photo(photo=f)
        except Exception as e:  # noqa: BLE001
            log.warning("failed to send table image: %s", e)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


async def send_image(bot, chat_id, ref, caption=None):
    is_url = isinstance(ref, str) and ref.startswith(("http://", "https://"))
    try:
        if is_url:
            await bot.send_photo(chat_id, photo=ref, caption=caption)
        else:
            with open(ref, "rb") as f:
                await bot.send_photo(chat_id, photo=f, caption=caption)
        return
    except Exception as e:  # noqa: BLE001
        if is_url:
            log.warning("failed web image %s: %s", ref, e)
            return
    try:
        with open(ref, "rb") as f:
            await bot.send_document(chat_id, document=f, caption=caption)
    except Exception as e:  # noqa: BLE001
        log.warning("failed to send image %s: %s", ref, e)


async def send_media_list(bot, chat_id, media):
    for ref, caption in media:
        ext = os.path.splitext(ref)[1].lower() if isinstance(ref, str) else ""
        if ext in DOC_EXTS:
            try:
                with open(ref, "rb") as f:
                    await bot.send_document(chat_id, document=f, caption=caption)
            except Exception as e:  # noqa: BLE001
                log.warning("failed to send document %s: %s", ref, e)
        else:
            await send_image(bot, chat_id, ref, caption)


# ----------------------------- Telegram Handlers -----------------------------
async def keep_typing(bot, chat_id, stop: asyncio.Event):
    while not stop.is_set():
        try:
            await bot.send_chat_action(chat_id, constants.ChatAction.TYPING)
        except Exception:  # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    chat_id = chat.id
    msg = update.message
    raw = msg.text or ""
    bot_un = getattr(context.bot, "username", None)

    is_group = chat.type in ("group", "supergroup")
    mentioned = bool(bot_un and re.search(rf"@{re.escape(bot_un)}\b", raw, re.IGNORECASE))
    replied_to_bot = bool(
        msg.reply_to_message
        and msg.reply_to_message.from_user
        and msg.reply_to_message.from_user.id == context.bot.id
    )
    if is_group and not (mentioned or replied_to_bot):
        return

    text = re.sub(rf"@{re.escape(bot_un)}\b", "", raw, flags=re.IGNORECASE) if bot_un else raw
    text = text.strip()
    if not text:
        if raw.strip():
            await msg.reply_text("Ya? Ada yang bisa aku bantu? 🙂")
        return

    stop = asyncio.Event()
    typing = asyncio.create_task(keep_typing(context.bot, chat_id, stop))
    media = []
    try:
        reply, media = await generate_reply(chat_id, text)
    except Exception as e:  # noqa: BLE001
        log.exception("error while generating reply")
        reply = f"Maaf, ada error: {e}"
    finally:
        stop.set()
        await typing

    await send_formatted(update.message, reply)
    await send_media_list(context.bot, chat_id, media)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    chat_id = chat.id
    msg = update.message
    bot_un = getattr(context.bot, "username", None)

    is_group = chat.type in ("group", "supergroup")
    caption = msg.caption or ""
    mentioned = bool(bot_un and re.search(rf"@{re.escape(bot_un)}\b", caption, re.IGNORECASE))
    replied_to_bot = bool(
        msg.reply_to_message
        and msg.reply_to_message.from_user
        and msg.reply_to_message.from_user.id == context.bot.id
    )
    if is_group and not (mentioned or replied_to_bot):
        return

    text = re.sub(rf"@{re.escape(bot_un)}\b", "", caption, flags=re.IGNORECASE) if bot_un else caption
    text = text.strip() or "Jelasin/deskripsikan gambar ini."

    try:
        photo_file = await msg.photo[-1].get_file()
        raw = await photo_file.download_as_bytearray()
    except Exception as e:  # noqa: BLE001
        await msg.reply_text(f"⚠️ Gagal mengunduh gambar: {e}")
        return
    b64 = base64.b64encode(bytes(raw)).decode()

    try:
        os.makedirs(STAGING_DIR, exist_ok=True)
        photo_path = os.path.join(STAGING_DIR, f"upload_{chat_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg")
        with open(photo_path, "wb") as f:
            f.write(bytes(raw))
        register_last_image(chat_id, photo_path)
    except Exception as e:  # noqa: BLE001
        log.warning("failed to stage uploaded photo: %s", e)

    stop = asyncio.Event()
    typing = asyncio.create_task(keep_typing(context.bot, chat_id, stop))
    media = []
    try:
        reply, media = await generate_reply(chat_id, text, images=[b64])
    except Exception as e:  # noqa: BLE001
        log.exception("error while generating vision reply")
        reply = f"Maaf, ada error: {e}"
    finally:
        stop.set()
        await typing

    await send_formatted(update.message, reply)
    await send_media_list(context.bot, chat_id, media)


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    chat_id = chat.id
    msg = update.message
    voice = msg.voice or msg.audio
    if not voice:
        return

    os.makedirs(STAGING_DIR, exist_ok=True)
    audio_path = os.path.join(STAGING_DIR, f"voice_{chat_id}_{int(time.time())}.ogg")

    stop = asyncio.Event()
    typing = asyncio.create_task(keep_typing(context.bot, chat_id, stop))
    media = []
    try:
        tg_file = await voice.get_file()
        await tg_file.download_to_drive(audio_path)

        transcript = await transcribe_audio(audio_path)
        if not transcript:
            reply = "⚠️ Maaf, suara tidak terdengar jelas untuk ditranskrip."
        else:
            log.info("chat %s voice transcript: %s", chat_id, transcript)
            reply, media = await generate_reply(chat_id, transcript)
            reply = f"🎙️ _{transcript}_\n\n{reply}"
    except Exception as e:  # noqa: BLE001
        log.exception("error while handling voice note")
        reply = f"Maaf, gagal memproses pesan suara: {e}"
    finally:
        stop.set()
        await typing
        try:
            os.remove(audio_path)
        except OSError:
            pass

    await send_formatted(update.message, reply)
    await send_media_list(context.bot, chat_id, media)


async def ingest_chat_doc(chat_id, path, name, max_chunks=CHATDOC_MAX_INGEST):
    text = await asyncio.to_thread(doc_extract.extract, path)
    text = text or ""
    chunks = doc_extract.chunk_text(text)[:max_chunks]
    rows = []
    for idx, ch in enumerate(chunks):
        emb = await embed(ch, task="document")
        if emb is not None:
            rows.append((idx, ch, emb.tobytes()))
    db_add_chat_doc(chat_id, name, rows)
    return len(rows), len(text.strip())


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    doc = msg.document if msg else None
    if doc is None:
        return
    chat_id = update.effective_chat.id
    fname = doc.file_name or "dokumen"
    ext = os.path.splitext(fname)[1].lower()
    if ext not in SUPPORTED_UPLOAD:
        await msg.reply_text(
            f"⚠️ Tipe file {ext or '?'} belum didukung.\n"
            "Didukung: PDF, Word, PowerPoint, Excel, txt, md, gambar (png/jpg)."
        )
        return
    if doc.file_size and doc.file_size > MAX_UPLOAD_MB * 1024 * 1024:
        await msg.reply_text(
            f"⚠️ File terlalu besar (~{doc.file_size // (1024 * 1024)} MB). "
            f"Batas upload via bot ~{MAX_UPLOAD_MB} MB."
        )
        return

    os.makedirs(STAGING_DIR, exist_ok=True)
    uid = update.effective_user.id if update.effective_user else 0
    staged = os.path.join(STAGING_DIR, f"{uid}_{int(time.time())}_{fname}")
    try:
        tg_file = await doc.get_file()
        await tg_file.download_to_drive(staged)
    except Exception as e:  # noqa: BLE001
        await msg.reply_text(f"⚠️ Gagal mengunduh file: {e}")
        return

    note = await msg.reply_text(f"📄 Lagi baca *{fname}*...", parse_mode=MD)
    try:
        n_chunks, _ = await ingest_chat_doc(chat_id, staged, fname)
    except Exception as e:  # noqa: BLE001
        log.exception("chat-doc ingest failed")
        await note.edit_text(f"⚠️ Gagal membaca file: {e}")
        try:
            os.remove(staged)
        except OSError:
            pass
        return

    try:
        os.remove(staged)
    except OSError:
        pass

    if n_chunks == 0:
        await note.edit_text(
            f"⚠️ Aku belum bisa menarik teks dari *{fname}* "
            "(mungkin gambar tanpa teks atau filenya kosong).",
            parse_mode=MD,
        )
        return

    await note.edit_text(
        f"📄 *{fname}* udah kebaca ({n_chunks} potongan).\n"
        "Mau dirangkum atau ada yang ditanya? Tinggal tanya aja di chat ini. 🙂",
        parse_mode=MD,
    )


# ----------------------------- Commands -----------------------------
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Halo! Aku asisten AI kamu di Telegram 🤖\n\n"
        "Tanya apa aja — aku otomatis nyari info terkini di web kalau perlu, "
        "dan aku inget konteks obrolan kita.\n\n"
        "/reset — hapus ingatan obrolan ini",
        parse_mode=MD,
    )


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    uid = update.effective_user.id if update.effective_user else 0
    if chat.type in ("group", "supergroup") and not is_admin(uid):
        await update.message.reply_text("🔒 Di grup, /reset hanya bisa dilakukan admin.")
        return
    db_reset(chat.id)
    await update.message.reply_text("Oke, ingatan obrolan kita udah aku hapus. 🧹")


async def cmd_ping(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("pong 🏓")


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    secs = int(time.time() - START_TIME)
    d, rem = divmod(secs, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    uptime = f"{d}h {h}j {m}m" if d else (f"{h}j {m}m" if h else f"{m}m")
    await update.message.reply_text(
        f"🟢 *Status:* online\n"
        f"🔎 *Web search:* on\n"
        f"⏱️ *Uptime:* {uptime}",
        parse_mode=MD,
    )


async def cmd_name(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(INFO["name"], parse_mode=MD)


async def cmd_owner(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(INFO["owner"], parse_mode=MD)


async def cmd_skill(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(INFO["skill"])


async def cmd_myid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    u = update.effective_user
    uid = u.id if u else 0
    role = "👑 admin" if is_admin(uid) else "👤 user"
    await update.message.reply_text(
        f"🆔 User ID kamu: `{uid}`\n"
        f"💬 Chat ID: `{update.effective_chat.id}`\n"
        f"🎚️ Peran: {role}",
        parse_mode=MD,
    )


async def cmd_whois(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id if update.effective_user else 0
    if not is_admin(uid):
        await update.message.reply_text("🔒 Perintah ini khusus admin.")
        return
    target = update.message.reply_to_message
    if not target or not target.from_user:
        await update.message.reply_text("ℹ️ Reply ke pesan orang yang mau dicek, lalu ketik /whois.")
        return
    u = target.from_user
    uname = f"@{u.username}" if u.username else "(tidak ada)"
    role = "👑 admin" if is_admin(u.id) else "👤 user"
    await update.message.reply_text(
        f"🆔 ID: `{u.id}`\n"
        f"👤 Nama: {u.full_name}\n"
        f"🔗 Username: {uname}\n"
        f"🎚️ Peran: {role}",
        parse_mode=MD,
    )


async def cmd_restart_bot(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id if update.effective_user else 0
    if not is_admin(uid):
        await update.message.reply_text("🔒 Perintah ini khusus *admin*.", parse_mode=MD)
        return
    await update.message.reply_text("🔄 Restarting bot... balik online dalam beberapa detik.")
    log.info("restart requested by admin %s via /restart_bot", uid)

    async def _delayed_restart():
        await asyncio.sleep(1)
        os.kill(os.getpid(), signal.SIGTERM)

    asyncio.create_task(_delayed_restart())


def _ago(ts):
    s = int(time.time() - ts)
    if s < 60:
        return "baru aja"
    if s < 3600:
        return f"{s // 60} mnt lalu"
    if s < 86400:
        return f"{s // 3600} jam lalu"
    return f"{s // 86400} hari lalu"


async def cmd_users(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id if update.effective_user else 0
    if not is_admin(uid):
        await update.message.reply_text("🔒 Cuma admin.")
        return
    rows = db_list_users()
    if not rows:
        await update.message.reply_text("Belum ada user yang tercatat.")
        return
    lines = [f"👥 User yang pernah chat bot ({len(rows)}):"]
    for tid, name, uname, last, cnt in rows:
        who = ("@" + uname) if uname else (name or str(tid))
        lines.append(f"• {who} — {_ago(last)} ({cnt} pesan)")
    text = "\n".join(lines)
    for i in range(0, len(text), 4000):
        await update.message.reply_text(text[i : i + 4000])


# ----------------------------- Startup & Main -----------------------------
USER_COMMANDS = [
    BotCommand("start", "Mulai & info bot"),
    BotCommand("ping", "Cek bot aktif"),
    BotCommand("status", "Status bot"),
    BotCommand("myid", "Lihat ID & role kamu"),
    BotCommand("reset", "Hapus ingatan obrolan"),
    BotCommand("name", "Tentang bot"),
    BotCommand("owner", "Owner"),
    BotCommand("skill", "Kapabilitas bot"),
]
ADMIN_COMMANDS = USER_COMMANDS + [
    BotCommand("restart_bot", "[admin] Restart bot (tanpa SSH)"),
    BotCommand("whois", "[admin] Cek user ID (reply ke pesan)"),
    BotCommand("users", "[admin] User yang pernah chat bot"),
]


async def _set_command_menus(app):
    try:
        await app.bot.set_my_commands(USER_COMMANDS, scope=BotCommandScopeDefault())
        for aid in ADMIN_IDS:
            try:
                await app.bot.set_my_commands(ADMIN_COMMANDS, scope=BotCommandScopeChat(chat_id=aid))
            except Exception as e:  # noqa: BLE001
                log.warning("set admin menu for %s failed: %s", aid, e)
        log.info("command menus set (default + %d admin scope)", len(ADMIN_IDS))
    except Exception as e:  # noqa: BLE001
        log.warning("set_my_commands failed: %s", e)


async def _on_startup(app):
    try:
        cutoff = time.time() - 86400
        if os.path.isdir(STAGING_DIR):
            for f in os.listdir(STAGING_DIR):
                p = os.path.join(STAGING_DIR, f)
                if os.path.isfile(p) and os.path.getmtime(p) < cutoff:
                    os.remove(p)
    except Exception as e:  # noqa: BLE001
        log.warning("staging cleanup failed: %s", e)
    await _set_command_menus(app)


async def track_user(update: Update, context: ContextTypes.DEFAULT_TYPE):
    u = update.effective_user
    if u and not u.is_bot:
        try:
            db_touch_user(u.id, u.full_name, u.username)
        except Exception as e:  # noqa: BLE001
            log.warning("track_user failed: %s", e)


def main():
    db_init()
    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .concurrent_updates(True)
        .post_init(_on_startup)
        .build()
    )
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("ping", cmd_ping))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("name", cmd_name))
    app.add_handler(CommandHandler("owner", cmd_owner))
    app.add_handler(CommandHandler("skill", cmd_skill))
    app.add_handler(CommandHandler("myid", cmd_myid))
    app.add_handler(CommandHandler("whois", cmd_whois))
    app.add_handler(CommandHandler("restart_bot", cmd_restart_bot))
    app.add_handler(CommandHandler("users", cmd_users))
    app.add_handler(TypeHandler(Update, track_user), group=-1)
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    log.info("Telegram Bot Kit starting (primary=%s, fallback=%s, vision=%s)...", LLM_MODEL, FALLBACK_MODEL, VISION_MODEL)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()