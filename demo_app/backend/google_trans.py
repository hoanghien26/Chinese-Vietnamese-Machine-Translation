"""Google Translate wrapper dùng deep_translator (miễn phí)."""
from deep_translator import GoogleTranslator


def google_translate(text: str, source: str = "zh-CN", target: str = "vi") -> str:
    try:
        result = GoogleTranslator(source=source, target=target).translate(text)
        return result or ""
    except Exception as e:
        raise RuntimeError(f"Google Translate lỗi: {e}")
