import { parseSnapshots, summarize } from './telemetry.js';

const el = (id) => document.getElementById(id);
const examples = JSON.parse(el('example-data').content.textContent);
const IDR_RATE = 165;
const number = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 2 });
const idrFormat = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 0, signDisplay: 'exceptZero' });
const money = new Intl.NumberFormat('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: 'exceptZero' });
const date = new Intl.DateTimeFormat('id-ID', { dateStyle: 'medium', timeZone: 'Asia/Jakarta' });
const timestamp = new Intl.DateTimeFormat('id-ID', { dateStyle: 'medium', timeStyle: 'short', timeZone: 'Asia/Jakarta' });
const shortDate = new Intl.DateTimeFormat('id-ID', { day: 'numeric', month: 'short', timeZone: 'Asia/Jakarta' });
const pageSize = 10;
const canvas = el('chart');
const emptyPlot = el('chart-empty');
let rows = examples;
let shown = [];
let points = [];
let page = 0;

function drawChart() {
  if (!points.length) return;

  const { width, height } = canvas.getBoundingClientRect();
  if (width < 100 || height < 75) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext('2d');
  if (!context) return;
  context.scale(ratio, ratio);

  const bounds = { left: 50, right: width - 16, top: 16, bottom: height - 28 };
  let minimum = 0;
  let maximum = 0;
  for (const point of points) {
    minimum = Math.min(minimum, point.value);
    maximum = Math.max(maximum, point.value);
  }
  const spread = maximum - minimum || 1;
  maximum += spread * 0.1;
  minimum -= spread * 0.1;
  const widthOfPlot = bounds.right - bounds.left;
  const heightOfPlot = bounds.bottom - bounds.top;
  const first = points[0].date;
  const duration = points.at(-1).date - first || 1;
  const x = (time) =>
    points.length === 1
      ? bounds.left + widthOfPlot * 0.5
      : bounds.left + ((time - first) / duration) * widthOfPlot;
  const y = (value) => bounds.bottom - ((value - minimum) / (maximum - minimum)) * heightOfPlot;

  context.font = '11px ui-monospace, SFMono-Regular, monospace';
  context.fillStyle = '#93a4b5';
  context.textBaseline = 'middle';
  context.textAlign = 'right';
  for (let index = 0; index <= 4; index += 1) {
    const value = maximum - ((maximum - minimum) * index) / 4;
    const position = y(value);
    context.strokeStyle = 'rgba(230, 237, 243, 0.08)';
    context.beginPath();
    context.moveTo(bounds.left, position);
    context.lineTo(bounds.right, position);
    context.stroke();
    context.fillText(number.format(value), bounds.left - 8, position, bounds.left - 10);
  }

  context.strokeStyle = 'rgba(230, 237, 243, 0.22)';
  context.beginPath();
  context.moveTo(bounds.left, y(0));
  context.lineTo(bounds.right, y(0));
  context.stroke();

  const lastValue = points.at(-1).value;
  const lineColor = lastValue >= 0 ? '#10b981' : '#f43f5e';
  const fillColor = lastValue >= 0 ? 'rgba(16, 185, 129, 0.16)' : 'rgba(244, 63, 94, 0.16)';

  if (points.length === 1) {
    const px = x(points[0].date);
    context.beginPath();
    context.moveTo(bounds.left, y(0));
    context.lineTo(px, y(points[0].value));
    context.strokeStyle = lineColor;
    context.lineWidth = 2.5;
    context.stroke();
  } else {
    context.beginPath();
    context.moveTo(x(first), y(0));
    for (const point of points) context.lineTo(x(point.date), y(point.value));
    context.strokeStyle = lineColor;
    context.lineWidth = 2.5;
    context.lineJoin = 'round';
    context.stroke();
    context.lineTo(x(points.at(-1).date), y(0));
    context.closePath();
    context.fillStyle = fillColor;
    context.fill();
  }

  context.beginPath();
  context.arc(x(points.at(-1).date), y(lastValue), 4.5, 0, 2 * Math.PI);
  context.fillStyle = lineColor;
  context.fill();

  context.fillStyle = '#93a4b5';
  context.textBaseline = 'top';
  context.textAlign = 'left';
  context.fillText(shortDate.format(first), bounds.left, bounds.bottom + 10);
  const last = points.at(-1).date;
  if (shortDate.format(last) !== shortDate.format(first)) {
    context.textAlign = 'right';
    context.fillText(shortDate.format(last), bounds.right, bounds.bottom + 10);
  }
}

function tone(value) {
  if (value > 0) return 'positive';
  if (value < 0) return 'negative';
  return 'neutral';
}

function cell(value, className = '') {
  const td = document.createElement('td');
  td.textContent = value;
  td.className = className;
  return td;
}

function renderTable() {
  const table = el('trade-rows');
  const start = page * pageSize;
  const visible = shown.slice(start, start + pageSize);
  if (!visible.length) {
    const row = document.createElement('tr');
    const message = cell('Tidak ada posisi tutup. Ubah filter atau pilih CSV dengan transaksi yang sudah ditutup.', 'empty-row');
    message.colSpan = 6;
    row.append(message);
    table.replaceChildren(row);
    el('page-label').textContent = '0 posisi';
  } else {
    table.replaceChildren(...visible.map((exit) => {
      const row = document.createElement('tr');
      row.append(
        cell(exit.symbol, 'symbol'),
        cell(exit.direction || '—', `direction ${exit.direction === 'BUY' ? 'positive' : exit.direction === 'SELL' ? 'negative' : ''}`),
        cell(timestamp.format(exit.date)),
        cell(exit.reason || '—', 'reason'),
        cell(money.format(exit.profit), `numeric ${tone(exit.profit)}`),
        cell(exit.rMultiple === null ? '—' : money.format(exit.rMultiple), `numeric ${exit.rMultiple !== null ? tone(exit.rMultiple) : ''}`),
      );
      return row;
    }));
    el('page-label').textContent = `${number.format(start + 1)}–${number.format(start + visible.length)} dari ${number.format(shown.length)} posisi`;
  }
  el('previous-page').disabled = page === 0;
  el('next-page').disabled = start + visible.length >= shown.length;
}

function render() {
  const selectedSymbol = el('symbol').value;
  const selectedDirection = el('direction').value;
  const days = Number(el('range').value);
  const latest = rows.at(-1)?.date ?? Date.now();
  const earliest = latest - days * 24 * 60 * 60 * 1000;
  const filtered = rows.filter(
    (row) =>
      (!selectedSymbol || row.symbol === selectedSymbol)
      && (!selectedDirection || row.direction === selectedDirection)
      && (!days || row.date >= earliest),
  );
  const { wins, losses, grossProfit, grossLoss, net, maxDrawdown, avgR, points: series } = summarize(filtered);
  const count = filtered.length;

  el('net-value').textContent = count ? `${money.format(net)} USC` : '— USC';
  el('net-value').className = `chart-value ${tone(net)}`;
  el('net-idr').textContent = count ? `~Rp ${idrFormat.format(net * IDR_RATE)}` : '—';
  el('exit-count').textContent = number.format(count);
  const breakEven = count - wins - losses;
  el('exit-split').textContent = `${wins} untung · ${losses} rugi${breakEven ? ` · ${breakEven} impas` : ''}`;
  el('win-rate').textContent = count ? `${number.format((wins / count) * 100)}%` : '—';
  el('pf-expectancy').textContent = count ? `Rata-rata ${money.format(net / count)} USC/posisi` : '—';
  el('profit-factor').textContent = grossLoss ? number.format(grossProfit / grossLoss) : grossProfit ? '∞' : '—';
  el('gross-split').textContent = count ? `+${number.format(grossProfit)} / -${number.format(grossLoss)} USC` : '—';
  el('max-dd').textContent = count ? `-${number.format(maxDrawdown)} USC` : '—';
  el('avg-r').textContent = avgR !== null ? `Rata-rata ${money.format(avgR)}R` : '—';
  el('period-label').textContent = count
    ? `${date.format(filtered[0].date)} – ${date.format(filtered.at(-1).date)}`
    : 'Tidak ada transaksi pada periode ini.';

  points = series;
  canvas.hidden = !count;
  emptyPlot.hidden = Boolean(count);
  canvas.setAttribute('aria-label', count ? `PnL kumulatif ${money.format(net)} USC setelah ${count} posisi tutup.` : 'Tidak ada posisi tutup.');
  drawChart();

  shown = filtered.toReversed();
  page = 0;
  renderTable();
}

function setData(nextRows, description, showReset) {
  rows = nextRows;
  el('data-description').textContent = description;
  el('reset-example').hidden = !showReset;
  const symbols = [...new Set(rows.map((row) => row.symbol))].sort();
  el('symbol').replaceChildren(new Option('Semua simbol', ''), ...symbols.map((symbol) => new Option(symbol, symbol)));
  el('direction').value = '';
  el('range').value = 'all';
  render();
}

function setStatus(message, error = false) {
  const node = el('import-message');
  node.textContent = message;
  node.classList.toggle('form-error', error);
  node.hidden = !message;
}

el('import-csv').addEventListener('click', () => el('csv-file').click());
el('csv-file').addEventListener('change', async (event) => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  if (file.size > 32 * 1024 * 1024) {
    setStatus('Ukuran CSV melebihi 32 MB. Gunakan ekspor dengan periode yang lebih pendek.', true);
    return;
  }
  el('import-csv').disabled = true;
  setStatus('Membaca CSV…');
  try {
    const { exits, skipped } = parseSnapshots(await file.text());
    setData(exits, `CSV lokal · ${file.name} · ${number.format(exits.length)} posisi selesai`, true);
    setStatus(skipped ? `${number.format(skipped)} baris EXIT dilewati karena kolom wajib tidak valid.` : '');
  } catch (error) {
    setStatus(error instanceof Error ? error.message : 'CSV gagal dibaca.', true);
  } finally {
    el('import-csv').disabled = false;
  }
});

el('reset-example').addEventListener('click', () => {
  setStatus('');
  setData(examples, 'Contoh riwayat · 8 posisi selesai · 7–13 November 2026', false);
});
el('range').addEventListener('change', render);
el('symbol').addEventListener('change', render);
el('direction').addEventListener('change', render);
el('previous-page').addEventListener('click', () => {
  page -= 1;
  renderTable();
});
el('next-page').addEventListener('click', () => {
  page += 1;
  renderTable();
});
new ResizeObserver(drawChart).observe(el('plot'));
setData(examples, 'Contoh riwayat · 8 posisi selesai · 7–13 November 2026', false);
