/* ── D3.js Attention Heatmap ──────────────────────────────────────────────── */

let attnData = null;

function renderAttentionHeatmap(attention, layerIdx, headIdx, colorScheme) {
  const container = document.getElementById('attn-heatmap');
  container.innerHTML = '';

  if (!attention || !attention.data || attention.data.length === 0) return;

  const data      = attention.data[layerIdx][headIdx]; // [tgt_len][src_len]
  const srcLabels = attention.src_labels;
  const tgtLabels = attention.tgt_labels;

  if (!data || data.length === 0) return;

  const tgtLen = data.length;
  const srcLen = data[0].length;

  // ── Dimensions ──
  const margin = { top: 60, right: 30, bottom: 30, left: 80 };
  const cellSize = Math.min(Math.max(28, Math.floor(480 / srcLen)), 48);
  const width  = srcLen  * cellSize + margin.left + margin.right;
  const height = tgtLen  * cellSize + margin.top  + margin.bottom;

  const svg = d3.select('#attn-heatmap')
    .append('svg')
    .attr('width',  width)
    .attr('height', height);

  const g = svg.append('g')
    .attr('transform', `translate(${margin.left},${margin.top})`);

  // ── Scales ──
  const xScale = d3.scaleBand()
    .domain(d3.range(srcLen))
    .range([0, srcLen * cellSize])
    .padding(0.04);

  const yScale = d3.scaleBand()
    .domain(d3.range(tgtLen))
    .range([0, tgtLen * cellSize])
    .padding(0.04);

  const allVals = data.flat();
  const colorScale = d3.scaleSequential(d3[`interpolate${colorScheme}`])
    .domain([0, d3.max(allVals)]);

  // ── Tooltip ──
  const tooltip = d3.select('body')
    .selectAll('.attn-tooltip').data([null])
    .join('div')
    .attr('class', 'attn-tooltip')
    .style('position', 'fixed')
    .style('background', 'rgba(15,23,42,.9)')
    .style('color', '#fff')
    .style('padding', '6px 10px')
    .style('border-radius', '6px')
    .style('font-size', '12px')
    .style('pointer-events', 'none')
    .style('opacity', 0)
    .style('z-index', '1000')
    .style('font-family', 'Inter,sans-serif');

  // ── Cells ──
  data.forEach((row, ti) => {
    row.forEach((val, si) => {
      g.append('rect')
        .attr('x', xScale(si))
        .attr('y', yScale(ti))
        .attr('width',  xScale.bandwidth())
        .attr('height', yScale.bandwidth())
        .attr('rx', 2)
        .attr('fill', colorScale(val))
        .on('mouseover', function(event) {
          d3.select(this).attr('stroke', '#1e293b').attr('stroke-width', 1.5);
          tooltip.style('opacity', 1)
            .html(`<strong>${tgtLabels[ti] || '?'}</strong> → <strong>${srcLabels[si] || '?'}</strong><br>Attention: <strong>${val.toFixed(4)}</strong>`);
        })
        .on('mousemove', function(event) {
          tooltip
            .style('left',  (event.clientX + 12) + 'px')
            .style('top',   (event.clientY - 28) + 'px');
        })
        .on('mouseout', function() {
          d3.select(this).attr('stroke', 'none');
          tooltip.style('opacity', 0);
        });
    });
  });

  // ── X-Axis (src) ──
  g.append('g')
    .call(d3.axisTop(xScale).tickFormat(i => srcLabels[i] || ''))
    .call(ax => ax.select('.domain').remove())
    .call(ax => ax.selectAll('line').remove())
    .selectAll('text')
    .style('font-size', '11px')
    .style('fill', '#475569')
    .style('font-family', 'Inter,sans-serif')
    .attr('dy', '-.4em')
    .attr('transform', 'rotate(-35)')
    .style('text-anchor', 'start');

  // ── Y-Axis (tgt) ──
  g.append('g')
    .call(d3.axisLeft(yScale).tickFormat(i => tgtLabels[i] || ''))
    .call(ax => ax.select('.domain').remove())
    .call(ax => ax.selectAll('line').remove())
    .selectAll('text')
    .style('font-size', '11px')
    .style('fill', '#475569')
    .style('font-family', 'Inter,sans-serif');

  // ── Axis labels ──
  svg.append('text')
    .attr('x', margin.left + (srcLen * cellSize) / 2)
    .attr('y', 14)
    .attr('text-anchor', 'middle')
    .style('font-size', '11px')
    .style('fill', '#94a3b8')
    .style('font-family', 'Inter,sans-serif')
    .text('Tokens nguồn (tiếng Trung)');

  svg.append('text')
    .attr('transform', 'rotate(-90)')
    .attr('x', -(margin.top + (tgtLen * cellSize) / 2))
    .attr('y', 16)
    .attr('text-anchor', 'middle')
    .style('font-size', '11px')
    .style('fill', '#94a3b8')
    .style('font-family', 'Inter,sans-serif')
    .text('Tokens đích (tiếng Việt)');
}

function initAttentionControls(attention) {
  attnData = attention;

  const layerSel = document.getElementById('layer-select');
  const headSel  = document.getElementById('head-select');
  const colorSel = document.getElementById('color-select');

  layerSel.innerHTML = '';
  headSel.innerHTML  = '';

  for (let l = 0; l < attention.n_layers; l++) {
    const opt = document.createElement('option');
    opt.value = l;
    opt.textContent = `Lớp ${l + 1}`;
    layerSel.appendChild(opt);
  }
  for (let h = 0; h < attention.n_heads; h++) {
    const opt = document.createElement('option');
    opt.value = h;
    opt.textContent = `Đầu ${h + 1}`;
    headSel.appendChild(opt);
  }

  function redraw() {
    renderAttentionHeatmap(
      attention,
      +layerSel.value,
      +headSel.value,
      colorSel.value
    );
  }

  layerSel.onchange = redraw;
  headSel.onchange  = redraw;
  colorSel.onchange = redraw;

  redraw();
}
