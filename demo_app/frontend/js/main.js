/* ── main.js — NMT v15 Demo App ──────────────────────────────────────────── */

// ── Cấu hình ──────────────────────────────────────────────────────────────
const API_BASE = window.API_BASE || '';   // Colab notebook sẽ set biến này

// Câu mẫu theo domain
const DEMO_SENTENCES = {
  'Văn học': [
    '人生若只如初见，何事秋风悲画扇。',
    '床前明月光，疑是地上霜。',
    '但愿人长久，千里共婵娟。',
    '会当凌绝顶，一览众山小。',
  ],
  'Tin tức': [
    '中国经济今年保持稳定增长态势。',
    '科技公司发布了最新的人工智能产品。',
    '国际社会呼吁各国加强环境保护合作。',
    '新冠疫情对全球经济造成了深远影响。',
  ],
  'Hội thoại': [
    '你好！今天天气怎么样？',
    '我想学习越南语，你能帮助我吗？',
    '这道菜很好吃，你是怎么做的？',
    '请问最近的地铁站在哪里？',
  ],
  'Tục ngữ': [
    '千里之行始于足下。',
    '有志者事竟成。',
    '学而时习之，不亦说乎？',
    '知己知彼，百战百胜。',
  ],
};

// ── State ─────────────────────────────────────────────────────────────────
let lastResult = null;

// ── DOM refs ──────────────────────────────────────────────────────────────
const inputEl       = document.getElementById('input-text');
const translateBtn  = document.getElementById('translate-btn');
const translateText = document.getElementById('translate-btn-text');
const translateSpinner = document.getElementById('translate-spinner');
const clearBtn      = document.getElementById('clear-btn');
const copyBtn       = document.getElementById('copy-btn');
const charCount     = document.getElementById('char-count');
const outputArea    = document.getElementById('output-area');
const outputSkeleton= document.getElementById('output-skeleton');
const bpeSection    = document.getElementById('bpe-section');
const bpeTokensEl   = document.getElementById('bpe-tokens');
const statusBadge   = document.getElementById('status-badge');
const refInput      = document.getElementById('reference-input');
const bleuSection   = document.getElementById('bleu-section');
const bleuResult    = document.getElementById('bleu-result');

// ── Utility ───────────────────────────────────────────────────────────────
function showToast(msg, duration = 2500) {
  const toast = document.getElementById('toast');
  toast.textContent = msg;
  toast.style.display = 'block';
  setTimeout(() => { toast.style.display = 'none'; }, duration);
}

function setLoading(on) {
  translateBtn.disabled = on;
  translateText.style.display = on ? 'none' : 'inline';
  translateSpinner.style.display = on ? 'inline-block' : 'none';
  outputSkeleton.style.display = on ? 'flex' : 'none';
  if (on) outputArea.style.display = 'none';
}

// ── Health check ──────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (res.ok) {
      const data = await res.json();
      statusBadge.textContent = data.model_loaded ? '✅ Sẵn sàng' : '⚠️ Model chưa tải';
      statusBadge.className   = 'badge ' + (data.model_loaded ? 'badge-green' : 'badge-orange');
    }
  } catch {
    statusBadge.textContent = '❌ Không kết nối được';
    statusBadge.className   = 'badge badge-orange';
  }
}

// ── BPE Tokenization ──────────────────────────────────────────────────────
function renderBPE(tokens) {
  bpeTokensEl.innerHTML = '';
  tokens.forEach(tok => {
    const span = document.createElement('span');
    span.className   = 'bpe-token';
    span.textContent = tok;
    bpeTokensEl.appendChild(span);
  });
  bpeSection.style.display = 'block';
}

// ── Output (Token Confidence) ─────────────────────────────────────────────
function renderOutput(greedy) {
  outputArea.innerHTML = '';
  outputArea.style.display = '';

  if (!greedy || !greedy.text) {
    outputArea.innerHTML = '<p class="output-placeholder">Không có kết quả.</p>';
    return;
  }

  if (greedy.tokens && greedy.tokens.length > 0) {
    greedy.tokens.forEach((tok, i) => {
      const prob = greedy.confidence[i] ?? 0.5;
      const col  = confidenceColor(prob);
      const span = document.createElement('span');
      span.className   = 'output-token';
      span.textContent = tok + ' ';
      span.style.background   = col.bg;
      span.style.borderBottom = `2px solid ${col.border}`;
      span.style.color        = col.text;
      span.title = `p=${(prob * 100).toFixed(1)}%`;
      outputArea.appendChild(span);
    });
  } else {
    outputArea.textContent = greedy.text;
  }
}

// ── Google Translate ──────────────────────────────────────────────────────
async function fetchGoogleTranslate(text) {
  const googleLoading = document.getElementById('google-loading');
  const googleResult  = document.getElementById('google-result');
  googleLoading.style.display = 'inline-block';
  googleResult.innerHTML = '<span class="compare-placeholder">Đang dịch...</span>';
  try {
    const res  = await fetch(`${API_BASE}/api/google_translate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    googleResult.textContent = data.translation || '(trống)';
  } catch (e) {
    googleResult.innerHTML = `<span style="color:var(--red)">Lỗi: ${e.message}</span>`;
  } finally {
    googleLoading.style.display = 'none';
  }
}

// ── Tab Switching ─────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
  });
});

// ── Main Translate ────────────────────────────────────────────────────────
async function doTranslate() {
  const text = inputEl.value.trim();
  if (!text) { showToast('⚠️ Vui lòng nhập câu tiếng Trung!'); return; }

  setLoading(true);
  bleuSection.style.display = 'none';
  bleuResult.style.display  = 'none';
  copyBtn.style.display     = 'none';

  try {
    const res  = await fetch(`${API_BASE}/api/translate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, beam_size: 2, alpha: 0.3 }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi server');
    }
    const data = await res.json();
    lastResult = data;

    // ── BPE tokens ──
    renderBPE(data.src_tokens || []);

    // ── Output (beam best) ──
    const bestBeam = data.beams && data.beams.length > 0 ? data.beams[0] : data.greedy;
    renderOutput({ text: bestBeam.text, tokens: bestBeam.tokens, confidence: data.greedy.confidence });
    bleuSection.style.display = 'block';
    copyBtn.style.display     = 'block';

    // Cảnh báo câu bị cắt ngắn
    if (data.truncated) {
      showToast('⚠️ Câu quá dài (>80 token), đã tự động cắt bớt để đảm bảo chất lượng dịch.', 5000);
    }

    // ── Tab: Beam + Greedy ──
    document.getElementById('beam-empty').style.display   = 'none';
    document.getElementById('beam-content').style.display = 'block';
    renderBeamGreedy(data.greedy, data.beams || []);

    // ── Tab: Attention ──
    if (data.attention && data.attention.data && data.attention.data.length > 0) {
      document.getElementById('attn-empty').style.display   = 'none';
      document.getElementById('attn-content').style.display = 'block';
      initAttentionControls(data.attention);
    }

    // ── Tab: Google ──
    document.getElementById('google-empty').style.display   = 'none';
    document.getElementById('google-content').style.display = 'block';
    document.getElementById('v15-result').textContent = bestBeam.text;
    fetchGoogleTranslate(text);  // async, không block

  } catch (err) {
    showToast('❌ ' + err.message, 4000);
    outputArea.style.display = '';
    outputArea.innerHTML = `<p style="color:var(--red)">Lỗi: ${err.message}</p>`;
  } finally {
    setLoading(false);
    outputSkeleton.style.display = 'none';
  }
}

// ── BLEU Calculator ───────────────────────────────────────────────────────
function simpleBLEU(hypothesis, reference) {
  // Tính BLEU-1 đơn giản phía client
  const hyp = hypothesis.toLowerCase().split(/\s+/).filter(Boolean);
  const ref  = reference.toLowerCase().split(/\s+/).filter(Boolean);
  if (hyp.length === 0 || ref.length === 0) return 0;
  const refSet = {};
  ref.forEach(w => refSet[w] = (refSet[w] || 0) + 1);
  let matches = 0;
  const hyp2 = [...hyp];
  hyp2.forEach(w => {
    if (refSet[w] > 0) { matches++; refSet[w]--; }
  });
  const precision = matches / hyp.length;
  const bp = hyp.length < ref.length ? Math.exp(1 - ref.length / hyp.length) : 1;
  return (bp * precision * 100).toFixed(2);
}

refInput?.addEventListener('keyup', () => {
  const ref = refInput.value.trim();
  if (!ref || !lastResult) { bleuResult.style.display = 'none'; return; }
  const hyp  = lastResult.beams?.[0]?.text || lastResult.greedy?.text || '';
  const score = simpleBLEU(hyp, ref);
  bleuResult.style.display = 'block';
  bleuResult.innerHTML = `BLEU-1 (client): <strong>${score}</strong>`;
});

// ── Demo Sentences ────────────────────────────────────────────────────────
document.getElementById('demo-chips').addEventListener('click', e => {
  const btn = e.target.closest('.chip');
  if (!btn) return;
  const cat  = btn.dataset.cat;
  const list = DEMO_SENTENCES[cat] || [];
  if (list.length === 0) return;
  const sent = list[Math.floor(Math.random() * list.length)];
  inputEl.value = sent;
  charCount.textContent = `${sent.length} ký tự`;
  doTranslate();
});

// ── Event Listeners ───────────────────────────────────────────────────────
translateBtn.addEventListener('click', doTranslate);

inputEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) doTranslate();
});

inputEl.addEventListener('input', () => {
  charCount.textContent = `${inputEl.value.length} ký tự`;
});

clearBtn.addEventListener('click', () => {
  inputEl.value = '';
  charCount.textContent = '0 ký tự';
  outputArea.innerHTML = '<p class="output-placeholder">Bản dịch sẽ hiển thị ở đây...</p>';
  bpeSection.style.display = 'none';
  bleuSection.style.display = 'none';
  copyBtn.style.display = 'none';
  lastResult = null;
});

copyBtn.addEventListener('click', () => {
  const text = lastResult?.beams?.[0]?.text || lastResult?.greedy?.text || '';
  if (text) {
    navigator.clipboard.writeText(text).then(() => showToast('✅ Đã sao chép!'));
  }
});

// ── Init ──────────────────────────────────────────────────────────────────
checkHealth();
setInterval(checkHealth, 30000);  // Kiểm tra mỗi 30 giây
