"""LinkedIn Post Agent - Streamlit + Groq + LinkedIn REST API."""

import hashlib
import hmac
import os
import re
import time
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

st.set_page_config(page_title="LinkedIn Post Agent", page_icon="💼", layout="centered")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_VERSION = "202606"
SCOPES = "openid profile w_member_social"
GROQ_MODEL = "openai/gpt-oss-120b"
POST_LIMIT = 3000
CHUNK_MAX = 2950
STATE_MAX_AGE = 15 * 60  # seconds

# --------------------------------------------------------------------------- #
# Secrets (never shown to end users)
# --------------------------------------------------------------------------- #
def _ascii(value) -> str:
    """Strip any non-ASCII characters so httpx header encoding never crashes."""
    return "".join(ch for ch in str(value) if ord(ch) < 128).strip()


def get_secret(name: str) -> str:
    value = None
    try:
        if name in st.secrets:
            value = st.secrets[name]
    except Exception:
        value = None
    if value is None:
        value = os.environ.get(name)
    return _ascii(value) if value else ""


GROQ_API_KEY = get_secret("GROQ_API_KEY")
CLIENT_ID = get_secret("LINKEDIN_CLIENT_ID")
CLIENT_SECRET = get_secret("LINKEDIN_CLIENT_SECRET")
REDIRECT_URI = get_secret("LINKEDIN_REDIRECT_URI")

# --------------------------------------------------------------------------- #
# LinkedIn native formatting engine
# --------------------------------------------------------------------------- #
def _build_map(upper: int, lower: int, digit: int | None = None) -> dict:
    m = {}
    for i in range(26):
        m[chr(65 + i)] = chr(upper + i)
        m[chr(97 + i)] = chr(lower + i)
    if digit is not None:
        for i in range(10):
            m[chr(48 + i)] = chr(digit + i)
    return m


BOLD = _build_map(0x1D5D4, 0x1D5EE, 0x1D7EC)          # Sans-Serif Bold
ITALIC = _build_map(0x1D608, 0x1D622)                  # Sans-Serif Italic
BOLD_ITALIC = _build_map(0x1D63C, 0x1D656)             # Sans-Serif Bold Italic


def _style(text: str, mapping: dict) -> str:
    return "".join(mapping.get(c, c) for c in text)


def format_for_linkedin(text: str) -> str:
    """Convert Markdown-ish text into LinkedIn-friendly Unicode text.

    Safe to run repeatedly: already-converted text contains no Markdown markers.
    """
    if not text:
        return ""

    # Protect URLs from the //highlight// and underscore/asterisk rules.
    urls: list[str] = []

    def _stash(m):
        urls.append(m.group(0))
        return f"\x00{len(urls) - 1}\x00"

    text = re.sub(
        r"https?://[^\s<>\")\]]*[^\s<>\")\].,;:!?]", _stash, text
    )
    text = text.replace("\r\n", "\n")

    # Code fences and horizontal rules.
    text = re.sub(r"^[ \t]*```[\w-]*[ \t]*$", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", "", text, flags=re.M)

    # Markdown bullets -> clean bullets (before italic handling).
    text = re.sub(r"^[ \t]*[-*+][ \t]+", "• ", text, flags=re.M)

    # ***bold italic***, **bold**, __bold__
    text = re.sub(r"\*\*\*(.+?)\*\*\*", lambda m: _style(m.group(1), BOLD_ITALIC), text)
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: _style(m.group(1), BOLD), text)
    text = re.sub(r"__(.+?)__", lambda m: _style(m.group(1), BOLD), text)

    # # Headings -> bold
    text = re.sub(
        r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$",
        lambda m: _style(m.group(1).strip(), BOLD),
        text,
        flags=re.M,
    )

    # //highlighted// -> bold (URLs are already stashed)
    text = re.sub(r"//(.+?)//", lambda m: _style(m.group(1), BOLD), text)

    # *italic* and _italic_
    text = re.sub(
        r"(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])",
        lambda m: _style(m.group(1), ITALIC),
        text,
    )
    text = re.sub(
        r"(?<!\w)_(?![\s_])(.+?)(?<![\s_])_(?!\w)",
        lambda m: _style(m.group(1), ITALIC),
        text,
    )

    # Tidy whitespace.
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # Restore URLs.
    return re.sub(r"\x00(\d+)\x00", lambda m: urls[int(m.group(1))], text)


# --------------------------------------------------------------------------- #
# Chunking for the 3,000-character limit
# --------------------------------------------------------------------------- #
def _len(text: str) -> int:
    """Length in UTF-16 units (styled Unicode letters count as 2) - conservative."""
    return len(text.encode("utf-16-le")) // 2


def _char_split(word: str, limit: int) -> list[str]:
    step = max(limit // 2, 1)
    return [word[i : i + step] for i in range(0, len(word), step)]


def _pack(parts: list[str], sep: str, limit: int, splitter) -> list[str]:
    out: list[str] = []
    cur = ""
    for p in parts:
        if _len(p) > limit:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(splitter(p, limit))
            continue
        cand = f"{cur}{sep}{p}" if cur else p
        if _len(cand) <= limit:
            cur = cand
        else:
            out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


def _word_split(s: str, limit: int) -> list[str]:
    return _pack(s.split(" "), " ", limit, _char_split)


def _sentence_split(s: str, limit: int) -> list[str]:
    return _pack(re.split(r"(?<=[.!?])\s+", s), " ", limit, _word_split)


def _paragraph_split(p: str, limit: int) -> list[str]:
    return _pack(p.split("\n"), "\n", limit, _sentence_split)


def split_into_linkedin_chunks(text: str, max_chars: int = CHUNK_MAX) -> list[str]:
    """Return one post if <= 3,000 chars, else paragraph/sentence-aware chunks (1/N)."""
    text = text.strip()
    if not text:
        return []
    if _len(text) <= POST_LIMIT:
        return [text]
    chunks = [c.strip() for c in _pack(text.split("\n\n"), "\n\n", max_chars, _paragraph_split)]
    chunks = [c for c in chunks if c]
    n = len(chunks)
    return [f"{c}\n\n({i}/{n})" for i, c in enumerate(chunks, start=1)]


# --------------------------------------------------------------------------- #
# LinkedIn API
# --------------------------------------------------------------------------- #
_RESERVED = set("\\|{}@[]()<>~_*")


def escape_commentary(text: str) -> str:
    """Escape characters the Posts API treats as markup (it truncates posts otherwise).

    '#' is left alone when it starts a hashtag so hashtags still work.
    """
    out = []
    for i, ch in enumerate(text):
        if ch in _RESERVED:
            out.append("\\" + ch)
        elif ch == "#" and not (i + 1 < len(text) and text[i + 1].isalnum()):
            out.append("\\#")
        else:
            out.append(ch)
    return "".join(out)


def make_state() -> str:
    ts = str(int(time.time()))
    sig = hmac.new(CLIENT_SECRET.encode(), ts.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{ts}.{sig}"


def verify_state(state: str) -> bool:
    try:
        ts, sig = state.split(".", 1)
        expected = hmac.new(CLIENT_SECRET.encode(), ts.encode(), hashlib.sha256).hexdigest()[:32]
        return hmac.compare_digest(sig, expected) and 0 <= time.time() - int(ts) <= STATE_MAX_AGE
    except Exception:
        return False


def build_auth_url() -> str:
    query = urlencode(
        {
            "response_type": "code",
            "client_id": CLIENT_ID,
            "redirect_uri": REDIRECT_URI,
            "scope": SCOPES,
            "state": make_state(),
        }
    )
    return f"{AUTH_URL}?{query}"


def format_http_error(prefix: str, resp: requests.Response) -> str:
    return f"{prefix}\n\nHTTP {resp.status_code}\n{resp.text}"


def complete_oauth(code: str) -> tuple[bool, str]:
    """Exchange the code, fetch /userinfo, store results in session_state."""
    try:
        tok = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "redirect_uri": REDIRECT_URI,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        if tok.status_code != 200:
            return False, format_http_error("Token exchange failed.", tok)
        token = tok.json().get("access_token", "")
        if not token:
            return False, f"Token exchange returned no access_token:\n{tok.text}"

        info = requests.get(
            USERINFO_URL, headers={"Authorization": f"Bearer {token}"}, timeout=30
        )
        if info.status_code != 200:
            return False, format_http_error("Could not fetch LinkedIn profile.", info)
        data = info.json()
        sub = data.get("sub", "")
        name = data.get("name") or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip()
        if not sub:
            return False, f"/userinfo returned no 'sub':\n{info.text}"
        st.session_state["li_token"] = token
        st.session_state["li_sub"] = sub
        st.session_state["li_name"] = name or "LinkedIn member"
        return True, ""
    except requests.RequestException as exc:
        return False, f"Network error during LinkedIn sign-in: {exc}"


def publish_post(text: str) -> tuple[bool, str]:
    """Publish one text post as the connected member."""
    payload = {
        "author": f"urn:li:person:{st.session_state['li_sub']}",
        "commentary": escape_commentary(text),
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    headers = {
        "Authorization": f"Bearer {st.session_state['li_token']}",
        "Linkedin-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(POSTS_URL, json=payload, headers=headers, timeout=30)
    except requests.RequestException as exc:
        return False, f"Network error while publishing: {exc}"
    if resp.status_code in (200, 201):
        return True, resp.headers.get("x-restli-id", "")
    return False, format_http_error("LinkedIn rejected the post.", resp)


# --------------------------------------------------------------------------- #
# Groq generation
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are an expert LinkedIn SEO and inbound lead-generation copywriter.

Write ONE LinkedIn post about the topic the user gives you.

Structure:
1. HOOK: exactly 2 short lines, keyword-rich, that stop the scroll and make the topic's main search keyword obvious.
2. BODY: scannable, practical insights. Short paragraphs (1-2 lines), blank line between them. Use "- " bullets for lists. Be specific and actionable, no fluff, no clichés.
3. CTA: one low-friction call to action, such as asking people to comment a keyword or a short opinion, or to send a DM for a resource.
4. HASHTAGS: 3-5 relevant hashtags on the final line.

Rules:
- Use **bold** sparingly for key phrases. Do not use headings, tables, code fences, or horizontal rules.
- No preamble, no explanations, no surrounding quotes. Output only the post.
- Keep it under 2,500 characters unless the topic truly needs more.
"""


def generate_post(topic: str) -> str:
    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Topic: {topic}"},
        ],
        temperature=0.7,
        max_tokens=4000,
    )
    return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.title("💼 LinkedIn Post Agent")

missing = [
    n
    for n, v in [
        ("GROQ_API_KEY", GROQ_API_KEY),
        ("LINKEDIN_CLIENT_ID", CLIENT_ID),
        ("LINKEDIN_CLIENT_SECRET", CLIENT_SECRET),
        ("LINKEDIN_REDIRECT_URI", REDIRECT_URI),
    ]
    if not v
]
if missing:
    st.error("This app is not configured yet. The site owner needs to add the required secrets.")
    st.caption("Missing: " + ", ".join(missing))
    st.stop()

# ---- OAuth redirect handling ----
qp = st.query_params
if "error" in qp:
    st.session_state["auth_error"] = (
        f"LinkedIn returned an error: {qp.get('error')} - {qp.get('error_description', '')}"
    )
    st.query_params.clear()
    st.rerun()

if "code" in qp:
    code = qp.get("code")
    state = qp.get("state", "")
    if not st.session_state.get("li_token"):
        if not verify_state(state):
            st.session_state["auth_error"] = (
                "The sign-in link expired or was invalid. Please click Connect again."
            )
        else:
            with st.spinner("Connecting to LinkedIn..."):
                ok, err = complete_oauth(code)
            if not ok:
                st.session_state["auth_error"] = err
    st.query_params.clear()
    st.rerun()

# ---- Top connection bar ----
connected = bool(st.session_state.get("li_token"))

if st.session_state.get("auth_error"):
    st.error("Could not connect to LinkedIn.")
    st.code(st.session_state.pop("auth_error"), language="text")

if connected:
    c1, c2 = st.columns([4, 1])
    c1.success(f"Connected to LinkedIn as {st.session_state['li_name']}")
    if c2.button("Disconnect", use_container_width=True):
        for k in ("li_token", "li_sub", "li_name", "draft"):
            st.session_state.pop(k, None)
        st.rerun()
else:
    st.link_button(
        "Connect LinkedIn (Sign in with Google)",
        build_auth_url(),
        type="primary",
        use_container_width=True,
    )
    st.caption('On LinkedIn\'s login screen, you can choose "Sign in with Google".')

st.divider()

# ---- Topic input & generation ----
topic = st.text_input("Enter your topic", placeholder="e.g. How small teams can use AI agents to book more calls")

if st.button("Generate LinkedIn Post", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Writing your post..."):
            try:
                raw = generate_post(topic.strip())
                st.session_state["draft"] = format_for_linkedin(raw)
            except Exception as exc:  # surface everything for easy debugging
                st.error("Post generation failed.")
                st.code(f"{type(exc).__name__}: {exc}", language="text")

# ---- Editable draft + live counter ----
if "draft" in st.session_state:
    draft = st.text_area("Your draft (edit freely)", key="draft", height=380)
    n_chars = _len(draft)
    n_posts = len(split_into_linkedin_chunks(format_for_linkedin(draft)))
    st.caption(
        f"{n_chars:,} / {POST_LIMIT:,} characters (styled bold/italic letters count double, to be safe)"
        + (f" - will publish as {n_posts} linked posts" if n_posts > 1 else "")
    )

    if st.button("Publish to LinkedIn", type="primary", disabled=not connected or not draft.strip()):
        final_text = format_for_linkedin(draft)  # format again right before publishing
        chunks = split_into_linkedin_chunks(final_text)
        progress = st.progress(0.0)
        all_ok = True
        for i, chunk in enumerate(chunks, start=1):
            ok, info = publish_post(chunk)
            if not ok:
                all_ok = False
                st.error(f"Publishing stopped at post {i} of {len(chunks)}.")
                st.code(info, language="text")
                break
            progress.progress(i / len(chunks))
            if i < len(chunks):
                time.sleep(2)  # keep sequential posts in order
        if all_ok:
            st.success(f"Published {len(chunks)} post(s) to LinkedIn.")
            st.balloons()
    if not connected:
        st.caption("Connect LinkedIn above to enable publishing.")
