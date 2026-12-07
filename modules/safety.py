"""Guards shared by the tools and the HTTP entry point.

Everything a remote caller can use to reach past Plex itself lives here:
credentials in tool output, paths on the machine running this server, URLs the
server is asked to fetch, and the opt-in switches for destructive actions.
"""

import os
import re
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}
_TOKEN_PARAM = re.compile(r"(X-Plex-Token[=:]\s*)[^&\s\"'<>,)]+", re.IGNORECASE)
REDACTED = "<redacted>"


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean setting, refusing values that could be mistaken for either state."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name} must be true or false, not {raw!r}")


def redact(text):
    """Remove Plex tokens from text that is about to leave the server."""
    if not isinstance(text, str) or not text:
        return text
    text = _TOKEN_PARAM.sub(lambda match: match.group(1) + REDACTED, text)
    secret = os.environ.get("PLEX_TOKEN", "")
    if len(secret) >= 8:
        text = text.replace(secret, REDACTED)
    return text


def strip_token(url: str) -> str:
    """Return a Plex URL without its X-Plex-Token query parameter."""
    parts = urlsplit(url)
    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
             if key.lower() != "x-plex-token"]
    return urlunsplit(parts._replace(query=urlencode(query)))


def check_remote_url(url: str) -> str:
    """Accept only plain http(s) URLs for artwork that Plex is asked to download."""
    parts = urlsplit(url or "")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Artwork URL must be an http or https URL")
    return url


def local_files_dir() -> Optional[str]:
    root = os.environ.get("MCP_LOCAL_FILES_DIR", "").strip()
    return os.path.realpath(root) if root else None


def resolve_local_path(path: str, must_exist: bool = True) -> str:
    """Map a caller-supplied path into MCP_LOCAL_FILES_DIR, or refuse it.

    Local file access is off unless that directory is configured, because the path
    is on the machine running this server, not on the caller's machine.
    """
    root = local_files_dir()
    if not root:
        raise ValueError("Local file paths are disabled on this server. Use a URL, "
                         "or set MCP_LOCAL_FILES_DIR to a directory the server may use.")
    target = os.path.realpath(os.path.join(root, path or ""))
    if target != root and os.path.commonpath([root, target]) != root:
        raise ValueError("Path is outside the directory this server may use")
    if must_exist and not os.path.isfile(target):
        raise ValueError("File not found in the directory this server may use")
    return target


def safe_filename(name: str, fallback: str = "image") -> str:
    """Reduce a media title to a single harmless filename component."""
    cleaned = re.sub(r"[^A-Za-z0-9 ._()-]+", "_", str(name or "")).strip(" .")
    return cleaned[:120] or fallback


def media_delete_allowed() -> bool:
    return env_flag("MCP_ALLOW_MEDIA_DELETE", False)
