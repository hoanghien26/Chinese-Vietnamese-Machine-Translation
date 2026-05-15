"""
Inference: Beam Search, Greedy Decode, Attention Extraction cho TransformerV15.
Bao gồm tiền xử lý (normalize_chinese, normalize_vietnamese_for_bpe)
được sao chép từ data_processing.ipynb — nhất quán với dữ liệu huấn luyện.
"""
import math
import re
import unicodedata
import torch
import torch.nn.functional as F
from .model import generate_square_subsequent_mask

# OpenCC: chuyển Phồn thể → Giản thể (cần: pip install opencc-python-reimplemented)
try:
    from opencc import OpenCC
    _cc = OpenCC('t2s')
    _OPENCC_AVAILABLE = True
except ImportError:
    _cc = None
    _OPENCC_AVAILABLE = False


# ── Preprocessing từ data_processing.ipynb ───────────────────────────────────

def normalize_chinese(text: str) -> str:
    """
    Chuẩn hóa văn bản tiếng Trung trước khi tokenize.
    Sao chép từ data_processing.ipynb — nhất quán với dữ liệu huấn luyện.

    Bước 1: Phồn thể → Giản thể (dùng OpenCC, nếu có).
    Bước 2: Dấu chấm ASCII '.' → '。' (trừ số thập phân / URL).
    Bước 3: Ngoặc kép 「」『』 → "".
    Bước 4: Xoá khoảng trắng giữa các ký tự CJK.
    Bước 5: Dọn khoảng trắng thừa.
    """
    # 1. Phồn thể → Giản thể
    if _OPENCC_AVAILABLE and _cc is not None:
        text = _cc.convert(text)

    # 2. '.' → '。' (an toàn: không đụng số thập phân / URL)
    text = re.sub(r'(?<!\d)\.(?!\d)', '。', text)

    # 3. Ngoặc kép
    text = text.replace('「', '\u201c').replace('」', '\u201d')
    text = text.replace('『', '\u201c').replace('』', '\u201d')

    # 4. Xoá khoảng trắng giữa ký tự CJK
    text = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', text)

    # 5. Khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def normalize_vietnamese_for_bpe(text: str) -> str:
    """
    Chuẩn hóa văn bản tiếng Việt — khớp pipeline huấn luyện.
    Sao chép từ data_processing.ipynb.

    Bước 1: Unicode NFC.
    Bước 2: Chữ thường (model train trên lowercase).
    Bước 3: Tách dấu câu (giữ nguyên '...').
    Bước 4: Loại ký tự lạ.
    Bước 5: Dọn khoảng trắng thừa.
    """
    # 1. NFC
    text = unicodedata.normalize('NFC', text)

    # 2. Lowercase + chuẩn hóa dấu chấm lửng
    text = text.lower()
    text = text.replace('\u2026', '...')

    # 3. Tách dấu câu (giữ '...' nguyên vẹn)
    text = re.sub(r'(\.{3}|[.,!?():;])', r' \1 ', text)

    # 4. Loại ký tự không mong muốn
    text = re.sub(
        r'[^a-z0-9'
        r'\u00e0\u00e1\u1ea1\u1ea3\u00e3'
        r'\u00e2\u1ea7\u1ea5\u1eab\u1ea9\u1eaad'
        r'\u0103\u1eb1\u1eaf\u1eb7\u1eb3\u1eb5'
        r'\u00e8\u00e9\u1eb9\u1ebb\u1ebd'
        r'\u00ea\u1ec1\u1ebf\u1ec7\u1ec3\u1ec5'
        r'\u00ec\u00ed\u1ecb\u1ec9\u0129'
        r'\u00f2\u00f3\u1ecd\u1ecf\u00f5'
        r'\u00f4\u1ed3\u1ed1\u1ed9\u1ed5\u1ed7'
        r'\u01a1\u1edd\u1edb\u1ee3\u1edf\u1ee1'
        r'\u00f9\u00fa\u1ee5\u1ee7\u0169'
        r'\u01b0\u1eeb\u1ee9\u1ef1\u1eed\u1eef'
        r'\u1ef3\u00fd\u1ef5\u1ef7\u1ef9\u0111'
        r'_\s.,!?():;-]',
        ' ', text
    )

    # 5. Khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ── Text Helpers ──────────────────────────────────────────────────────────────

def ids_to_text(ids, sp, bos_id, eos_id, pad_id):
    """SPM decode → chuỗi tiếng Việt đã normalize."""
    ids = [i for i in ids if i not in (pad_id, bos_id)]
    if eos_id in ids:
        ids = ids[:ids.index(eos_id)]
    raw = sp.decode(ids)
    return normalize_vietnamese_for_bpe(raw)


# ── Greedy Decode với Attention ───────────────────────────────────────────────

@torch.no_grad()
def greedy_with_attention(model, memory, src_pad, sp_vi, device, max_len=80):
    """
    Greedy decode từng bước, capture cross-attention ở mỗi bước.
    Trả về: text, tokens (subwords), confidence (softmax prob), attention dict.
    """
    BOS_ID = sp_vi.bos_id()
    EOS_ID = sp_vi.eos_id()
    PAD_ID = sp_vi.pad_id()

    ys = [BOS_ID]
    per_token_conf = []
    # all_cross_attn[step][layer] = tensor [H, Tq, Tk]
    all_cross_attn = []

    for _ in range(max_len):
        tgt = torch.tensor([ys], dtype=torch.long, device=device)
        tgt_mask = generate_square_subsequent_mask(len(ys), device)

        # Decode với attention extraction
        dec_out, cross_attns = model.decode(
            tgt, memory, tgt_mask, None, src_pad,
            return_cross_attn=True)

        # Lưu attention của step hiện tại
        # cross_attns: list[n_layers] of [B, H, Tq, Tk]
        step_attn = []
        for layer_attn in cross_attns:
            # Lấy attention của token cuối (token vừa generate): [..., -1, :]
            step_attn.append(layer_attn[0, :, -1, :].cpu())  # [H, Tk]
        all_cross_attn.append(step_attn)

        # Lấy token tiếp theo
        logits = model.generator(dec_out[:, -1])   # [1, vocab]
        probs = torch.softmax(logits, dim=-1)[0]
        next_tok = probs.argmax().item()
        per_token_conf.append(float(probs[next_tok]))

        ys.append(next_tok)
        if next_tok == EOS_ID:
            break

    # Chuyển về text
    text = ids_to_text(ys, sp_vi, BOS_ID, EOS_ID, PAD_ID)
    tgt_subwords = sp_vi.encode(text, out_type=str) if text else []

    # Cắt confidence theo độ dài thực (bỏ BOS, giữ đến EOS)
    real_len = len(tgt_subwords)
    conf = per_token_conf[:real_len]

    # Tổ chức attention: [n_layers][n_heads][tgt_len][src_len]
    n_layers = len(all_cross_attn[0]) if all_cross_attn else 0
    tgt_len = min(len(all_cross_attn), real_len)
    attn_data = []
    for l in range(n_layers):
        n_heads = all_cross_attn[0][l].shape[0]
        layer_data = []
        for h in range(n_heads):
            head_data = [all_cross_attn[t][l][h].tolist() for t in range(tgt_len)]
            layer_data.append(head_data)  # [n_heads, tgt_len, src_len]
        attn_data.append(layer_data)

    return {
        "text": text,
        "tokens": tgt_subwords,
        "confidence": conf,
        "attention": attn_data,   # [n_layers][n_heads][tgt_len][src_len]
    }


# ── Beam Search ───────────────────────────────────────────────────────────────

@torch.no_grad()
def beam_search(model, memory, src_pad, sp_vi, device,
                beam_size=2, alpha=0.3, max_len=80):
    """
    Beam search, trả về top beam_size hypotheses (text, score, tokens).
    """
    BOS_ID = sp_vi.bos_id()
    EOS_ID = sp_vi.eos_id()
    PAD_ID = sp_vi.pad_id()

    # (score, token_list)
    live_beams = [(0.0, [BOS_ID])]
    completed = []

    def length_penalty(length):
        return ((5 + length) / 6.0) ** alpha

    for _ in range(max_len):
        if not live_beams:
            break
        new_beams = []
        for score, tokens in live_beams:
            tgt = torch.tensor([tokens], dtype=torch.long, device=device)
            tgt_mask = generate_square_subsequent_mask(len(tokens), device)
            dec_out = model.decode(tgt, memory, tgt_mask, None, src_pad)
            logits = model.generator(dec_out[:, -1])
            log_probs = F.log_softmax(logits, dim=-1)[0]  # [vocab]

            lp = length_penalty(len(tokens))
            # Top beam_size candidates
            top_lp, top_ids = torch.topk(log_probs, k=beam_size)
            for lp_val, tok_id in zip(top_lp.tolist(), top_ids.tolist()):
                new_score = (score * length_penalty(len(tokens) - 1) + lp_val) / lp
                new_tokens = tokens + [tok_id]
                if tok_id == EOS_ID:
                    completed.append((new_score, new_tokens))
                else:
                    new_beams.append((new_score, new_tokens))

        # Giữ top beam_size live beams
        new_beams.sort(key=lambda x: x[0], reverse=True)
        live_beams = new_beams[:beam_size]

    # Thêm live beams chưa kết thúc vào completed
    for score, tokens in live_beams:
        lp = length_penalty(len(tokens))
        completed.append((score, tokens))

    # Sắp xếp và lấy top beam_size
    completed.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, tokens in completed[:beam_size]:
        text = ids_to_text(tokens, sp_vi, BOS_ID, EOS_ID, PAD_ID)
        subwords = sp_vi.encode(text, out_type=str) if text else []
        results.append({
            "text": text,
            "score": round(score, 4),
            "tokens": subwords,
        })
    return results


# ── Preprocessing ────────────────────────────────────────────────────────────

MAX_TOK = 80  # Giống hệt training (filter_raw trong notebook v15)


def preprocess_zh(text: str, sp_zh) -> tuple[list[int], list[str], bool]:
    """
    Tiền xử lý câu tiếng Trung trước khi encode:
      1. normalize_chinese  (từ data_processing.ipynb)
         • Phồn thể → Giản thể (OpenCC, nếu có)
         • Chuẩn hoá dấu chấm, ngoặc kép, khoảng trắng CJK
      2. SentencePiece encode (deterministic, KHÔNG dùng BPE dropout)
      3. Truncate nếu > MAX_TOK (giống training filter)
    Trả về: (ids, subwords, was_truncated)
    """
    # Bước 1: Normalize (giống dử liệu huấn luyện)
    text = normalize_chinese(text.strip())

    # Bước 2: SentencePiece encode
    ids      = sp_zh.encode(text, out_type=int)
    subwords = sp_zh.encode(text, out_type=str)

    # Bước 3: Truncate
    was_truncated = False
    if len(ids) > MAX_TOK:
        ids      = ids[:MAX_TOK]
        subwords = subwords[:MAX_TOK]
        was_truncated = True

    return ids, subwords, was_truncated


# ── Main Translate Function ───────────────────────────────────────────────────

@torch.no_grad()
def translate(model, sp_zh, sp_vi, text, device,
              beam_size=2, alpha=0.3):
    """
    Dịch một câu tiếng Trung sang tiếng Việt.
    Tiền xử lý: strip → SentencePiece encode → truncate MAX_TOK=80.
    Trả về greedy result, beam results, attention, src tokens.
    """
    model.eval()

    # ── Tiền xử lý (Preprocessing) ──────────────────────────────────────────
    src_ids, src_subwords, was_truncated = preprocess_zh(text, sp_zh)

    if not src_ids:
        return {"error": "Câu đầu vào trống sau tiền xử lý"}

    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    # Dùng PAD_ID từ sp_zh cho src_pad mask (nhất quán với vocabulary nguồn)
    SRC_PAD_ID = sp_zh.pad_id()        # thường = 0, giống sp_vi.pad_id()
    src_pad    = (src == SRC_PAD_ID)   # False cho toàn bộ (1 câu, không padding)
    src_mask   = torch.zeros(src.size(1), src.size(1), device=device)

    # ── Encode (1 lần dùng cho cả greedy + beam) ─────────────────────────────
    memory = model.encode(src, src_mask, src_pad)

    # ── Greedy decode với attention ───────────────────────────────────────────
    greedy = greedy_with_attention(model, memory, src_pad, sp_vi, device)

    # ── Beam search ───────────────────────────────────────────────────────────
    beams = beam_search(model, memory, src_pad, sp_vi, device,
                        beam_size=beam_size, alpha=alpha)

    return {
        "src_tokens": src_subwords,
        "truncated": was_truncated,   # Cảnh báo nếu câu bị cắt
        "greedy": {
            "text": greedy["text"],
            "tokens": greedy["tokens"],
            "confidence": greedy["confidence"],
        },
        "beams": beams,
        "attention": {
            "data": greedy["attention"],
            "src_labels": src_subwords,
            "tgt_labels": greedy["tokens"],
            "n_layers": len(greedy["attention"]),
            "n_heads": len(greedy["attention"][0]) if greedy["attention"] else 0,
        }
    }
