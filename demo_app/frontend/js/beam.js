/* ── Beam Search & Greedy Display ────────────────────────────────────────── */

/**
 * Tô màu confidence cho output tokens.
 * Xanh lá = chắc chắn cao, đỏ = không chắc.
 */
function confidenceColor(prob) {
  // prob in [0, 1]
  const p = Math.max(0, Math.min(1, prob));
  if (p >= 0.9)       return { bg: 'rgba(22,163,74,.15)',  border: 'rgba(22,163,74,.3)',  text: '#14532d' };
  if (p >= 0.75)      return { bg: 'rgba(37,99,235,.10)',  border: 'rgba(37,99,235,.2)',  text: '#1e3a8a' };
  if (p >= 0.5)       return { bg: 'rgba(234,179,8,.15)',  border: 'rgba(234,179,8,.3)',  text: '#713f12' };
  return              { bg: 'rgba(220,38,38,.12)',          border: 'rgba(220,38,38,.25)', text: '#7f1d1d' };
}

/**
 * Render kết quả Beam Search + Greedy vào tab.
 */
function renderBeamGreedy(greedy, beams) {
  const container = document.getElementById('beam-content');
  container.innerHTML = '';

  // ── Section: Greedy ──
  const greSection = document.createElement('div');
  greSection.className = 'decode-section';

  const greTitle = document.createElement('div');
  greTitle.className = 'decode-title';
  greTitle.innerHTML = `<span>⚡</span> Greedy Decode <span style="font-size:11px;font-weight:400;color:var(--text-muted);">(tham lam – nhanh)</span>`;
  greSection.appendChild(greTitle);

  const greBox = document.createElement('div');
  greBox.className = 'greedy-box';
  greBox.setAttribute('title', 'Token confidence: xanh=cao, đỏ=thấp');

  if (greedy.tokens && greedy.tokens.length > 0) {
    greedy.tokens.forEach((tok, i) => {
      const prob = greedy.confidence[i] ?? 0.5;
      const col  = confidenceColor(prob);
      const span = document.createElement('span');
      span.className = 'output-token';
      span.textContent = tok + ' ';
      span.style.background   = col.bg;
      span.style.borderBottom = `2px solid ${col.border}`;
      span.style.color        = col.text;
      span.title = `${tok}: p=${(prob * 100).toFixed(1)}%`;
      greBox.appendChild(span);
    });
  } else {
    greBox.textContent = greedy.text || '(trống)';
  }
  greSection.appendChild(greBox);

  // Legend confidence
  const legend = document.createElement('div');
  legend.style.cssText = 'display:flex;gap:12px;margin-top:8px;flex-wrap:wrap;';
  legend.innerHTML = `
    <span style="font-size:11px;color:var(--text-muted);">Confidence:</span>
    <span class="output-token" style="background:rgba(22,163,74,.15);border-bottom:2px solid rgba(22,163,74,.3);color:#14532d;font-size:11px;">≥90%</span>
    <span class="output-token" style="background:rgba(37,99,235,.10);border-bottom:2px solid rgba(37,99,235,.2);color:#1e3a8a;font-size:11px;">75–90%</span>
    <span class="output-token" style="background:rgba(234,179,8,.15);border-bottom:2px solid rgba(234,179,8,.3);color:#713f12;font-size:11px;">50–75%</span>
    <span class="output-token" style="background:rgba(220,38,38,.12);border-bottom:2px solid rgba(220,38,38,.25);color:#7f1d1d;font-size:11px;">&lt;50%</span>
  `;
  greSection.appendChild(legend);
  container.appendChild(greSection);

  // ── Divider ──
  const hr = document.createElement('hr');
  hr.className = 'beam-divider';
  container.appendChild(hr);

  // ── Section: Beam ──
  const beamSection = document.createElement('div');
  beamSection.className = 'decode-section';

  const beamTitle = document.createElement('div');
  beamTitle.className = 'decode-title';
  beamTitle.innerHTML = `<span>🔍</span> Beam Search <span style="font-size:11px;font-weight:400;color:var(--text-muted);">(beam=2, α=0.3)</span>`;
  beamSection.appendChild(beamTitle);

  const beamList = document.createElement('div');
  beamList.className = 'beam-list';

  const medals = ['🥇', '🥈', '🥉'];
  const maxScore = beams.length > 0 ? Math.abs(beams[0].score) : 1;

  beams.forEach((beam, idx) => {
    const item = document.createElement('div');
    item.className = 'beam-item' + (idx === 0 ? ' best' : '');

    const rankRow = document.createElement('div');
    rankRow.className = 'beam-rank';
    rankRow.innerHTML = `
      <span>${medals[idx] || `#${idx + 1}`}</span>
      <span>${idx === 0 ? 'Bản dịch tốt nhất' : `Phương án ${idx + 1}`}</span>
      <span class="beam-score">score: ${beam.score.toFixed(4)}</span>
    `;
    item.appendChild(rankRow);

    const textDiv = document.createElement('div');
    textDiv.className = 'beam-text';
    textDiv.textContent = beam.text;
    item.appendChild(textDiv);

    // Score bar (normalize)
    const barWrap = document.createElement('div');
    barWrap.className = 'score-bar';
    const barFill = document.createElement('div');
    barFill.className = 'score-bar-fill';
    const pct = Math.max(10, Math.min(100, 100 - (Math.abs(beam.score) / (maxScore || 1)) * 100 * 0.3));
    barFill.style.width = pct + '%';
    barWrap.appendChild(barFill);
    item.appendChild(barWrap);

    beamList.appendChild(item);
  });

  beamSection.appendChild(beamList);

  // Note: greedy vs beam diff
  if (beams.length > 0 && greedy.text !== beams[0].text) {
    const note = document.createElement('div');
    note.style.cssText = 'margin-top:10px;padding:8px 12px;background:#fffbeb;border:1px solid #fde68a;border-radius:6px;font-size:12px;color:#92400e;';
    note.innerHTML = `<strong>💡 Lưu ý:</strong> Kết quả Greedy và Beam Search khác nhau — Beam Search tìm được chuỗi có điểm số tổng thể tốt hơn.`;
    beamSection.appendChild(note);
  } else if (beams.length > 0) {
    const note = document.createElement('div');
    note.style.cssText = 'margin-top:10px;padding:8px 12px;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:6px;font-size:12px;color:#14532d;';
    note.innerHTML = `<strong>✅ Đồng thuận:</strong> Greedy và Beam Search cho cùng kết quả — token tốt nhất nhất quán.`;
    beamSection.appendChild(note);
  }

  container.appendChild(beamSection);
}
