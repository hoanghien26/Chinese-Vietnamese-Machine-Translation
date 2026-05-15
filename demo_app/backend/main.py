"""
FastAPI Backend cho NMT v15 Demo.
Chạy trên Google Colab, phục vụ cả API lẫn frontend tĩnh.
"""
import os
import sys
from pathlib import Path

import torch
import sentencepiece as spm
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Thêm thư mục backend vào sys.path
sys.path.insert(0, str(Path(__file__).parent))
from model import load_v15_model
from inference import translate as do_translate
from google_trans import google_translate

# ── Cấu hình ─────────────────────────────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BEAM_SIZE = 2
ALPHA = 0.3

# Đường dẫn model (sau khi copy từ Drive)
MODEL_PATH = os.environ.get("MODEL_PATH", "/content/ckpt_v15.pt")
SPM_ZH_PATH = os.environ.get("SPM_ZH_PATH", "/content/spm_zh.model")
SPM_VI_PATH = os.environ.get("SPM_VI_PATH", "/content/spm_vi.model")

# ── Khởi tạo app ─────────────────────────────────────────────────────────────

app = FastAPI(title="NMT v15 Demo", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
MODEL = None
SP_ZH = None
SP_VI = None


@app.on_event("startup")
async def startup_event():
    global MODEL, SP_ZH, SP_VI
    print(f"🔧 Device: {DEVICE}")
    print(f"📦 Loading SentencePiece models...")
    SP_ZH = spm.SentencePieceProcessor(model_file=SPM_ZH_PATH)
    SP_VI = spm.SentencePieceProcessor(model_file=SPM_VI_PATH)
    print(f"   ZH vocab: {SP_ZH.get_piece_size()} | VI vocab: {SP_VI.get_piece_size()}")
    print(f"🤖 Loading TransformerV15...")
    MODEL = load_v15_model(MODEL_PATH, device=DEVICE)
    MODEL.pad_id = SP_VI.pad_id()
    print("✅ Server ready!")


# ── Pydantic Models ───────────────────────────────────────────────────────────

class TranslateRequest(BaseModel):
    text: str
    beam_size: int = BEAM_SIZE
    alpha: float = ALPHA


class GoogleRequest(BaseModel):
    text: str


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "device": DEVICE,
        "beam_size": BEAM_SIZE,
        "alpha": ALPHA,
    }


@app.post("/api/translate")
async def translate_endpoint(req: TranslateRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model chưa được tải")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Văn bản đầu vào trống")
    try:
        result = do_translate(
            MODEL, SP_ZH, SP_VI,
            req.text,
            device=DEVICE,
            beam_size=req.beam_size,
            alpha=req.alpha,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/google_translate")
async def google_translate_endpoint(req: GoogleRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Văn bản đầu vào trống")
    try:
        result = google_translate(req.text)
        return {"translation": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tokenize")
async def tokenize(text: str):
    if SP_ZH is None:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng")
    tokens = SP_ZH.encode(text.strip(), out_type=str)
    return {"tokens": tokens}


# ── Phục vụ Frontend ──────────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
