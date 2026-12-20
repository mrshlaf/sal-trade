function document(title, body, pageClass) {
  return `<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${title} · Sal-Trade MT5</title>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg">
  <link rel="stylesheet" href="/styles.css">
</head>
<body class="${pageClass}">${body}</body>
</html>`;
}

const brand = `<div class="brand"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>Sal-Trade <strong>MT5</strong></span></div>`;

export function loginPage(error = '') {
  const alert = error ? `<p class="form-error" role="alert">${error}</p>` : '';
  return document('Masuk', `
  <main class="gate">
    ${brand}
    <h1>Masuk ke dashboard</h1>
    <p class="gate-sub">Buka riwayat posisi selesai Sal-Trade MT5 dari file <code>trade_snapshots.csv</code>.</p>
    <form method="post" action="/" class="login-form">
      <input type="hidden" name="action" value="login">
      <label for="password">Kata sandi dashboard</label>
      <input id="password" name="password" type="password" autocomplete="current-password" maxlength="256" required autofocus>
      ${alert}
      <button class="primary" type="submit">Masuk</button>
    </form>
  </main>`, 'login-page');
}

export function unavailablePage() {
  return document('Dashboard belum tersedia', `
  <main class="gate">${brand}<h1>Dashboard belum tersedia</h1><p class="gate-sub">Konfigurasi akses server (<code>DASHBOARD_PASSWORD</code> &amp; <code>DASHBOARD_SESSION_SECRET</code>) perlu dilengkapi sebelum dashboard bisa dibuka.</p></main>`, 'login-page');
}

// Sanitized closed-trade exits recorded in sal_trade/trade_snapshots.csv
function baselineSnapshotRows() {
  return [
    { date: Date.parse('2026-11-07T18:26:03Z'), symbol: 'BTCUSDc', direction: 'BUY', profit: -15.28, rMultiple: -1.0, reason: 'STOP_LOSS' },
    { date: Date.parse('2026-11-07T18:34:35Z'), symbol: 'BTCUSDc', direction: 'SELL', profit: -4.5, rMultiple: -1.0, reason: 'STOP_LOSS' },
    { date: Date.parse('2026-11-12T17:47:08Z'), symbol: 'BTCUSDc', direction: 'SELL', profit: 9.73, rMultiple: 0.67, reason: 'TRAILING_STOP_PROFIT' },
    { date: Date.parse('2026-11-13T03:07:32Z'), symbol: 'USDJPYc', direction: 'BUY', profit: 2.63, rMultiple: 0.19, reason: 'CUSTOM_EXIT' },
    { date: Date.parse('2026-11-13T03:15:33Z'), symbol: 'USOILc', direction: 'BUY', profit: -6.88, rMultiple: -0.61, reason: 'CUSTOM_EXIT' },
    { date: Date.parse('2026-11-13T03:25:34Z'), symbol: 'EURUSDc', direction: 'SELL', profit: -2.75, rMultiple: -0.29, reason: 'CUSTOM_EXIT' },
    { date: Date.parse('2026-11-13T03:40:34Z'), symbol: 'GBPJPYc', direction: 'SELL', profit: 1.5, rMultiple: 0.15, reason: 'CUSTOM_EXIT' },
    { date: Date.parse('2026-11-13T03:52:42Z'), symbol: 'USDJPYc', direction: 'BUY', profit: -3.45, rMultiple: -0.25, reason: 'CUSTOM_EXIT' },
  ];
}

export function dashboardPage() {
  return document('Kinerja trading', `
  <header class="topbar">
    <div class="frame topbar-inner">
      ${brand}
      <div class="topbar-meta">
        <span id="status-pill" class="status-pill">Riwayat CSV</span>
        <form method="post" action="/">
          <input type="hidden" name="action" value="logout">
          <button class="logout" type="submit">Keluar</button>
        </form>
      </div>
    </div>
  </header>
  <main class="frame workspace">
    <div class="intro">
      <div>
        <h1>Kinerja trading &amp; audit telemetri</h1>
        <p id="data-description">Memuat data live VPS…</p>
      </div>
      <div class="source-actions">
        <button id="refresh-live" class="quiet" type="button" hidden>Segarkan Live</button>
        <button id="reset-example" class="quiet" type="button" hidden>Snapshot bawaan</button>
        <button id="import-csv" class="primary" type="button">Impor CSV</button>
        <input type="file" id="csv-file" accept=".csv,text/csv" hidden>
      </div>
    </div>

    <p id="import-message" class="import-message" role="status" hidden></p>
    <noscript><p class="form-error">Aktifkan JavaScript untuk membaca CSV dan menampilkan grafik.</p></noscript>

    <section id="live-status-strip" class="live-strip" aria-label="Ringkasan Live VPS" hidden>
      <div class="live-card">
        <span class="live-label">PnL &amp; Batas Rugi Hari Ini</span>
        <strong id="live-daily-pnl" class="live-value">—</strong>
        <span id="live-risk-sub" class="live-sub">—</span>
      </div>
      <div class="live-card">
        <span class="live-label">Biaya Token AI Harian</span>
        <strong id="live-ai-cost" class="live-value">—</strong>
        <span id="live-ai-sub" class="live-sub">—</span>
      </div>
      <div class="live-card">
        <span class="live-label">Posisi Aktif &amp; Filter Entry</span>
        <strong id="live-open-count" class="live-value">—</strong>
        <span id="live-filter-sub" class="live-sub">—</span>
      </div>
      <div class="live-card">
        <span class="live-label">Keputusan Entry (Terpadu)</span>
        <strong id="live-decisions-summary" class="live-value">—</strong>
        <span id="live-decisions-sub" class="live-sub">—</span>
      </div>
    </section>

    <section id="open-positions-section" class="history" aria-labelledby="open-title" hidden>
      <div class="section-header">
        <div>
          <h2 id="open-title">Posisi Aktif (Snapshot Terkini)</h2>
          <p id="open-positions-sub">Diperbarui otomatis dari <code>trade_snapshots.csv</code> tiap 30 detik.</p>
        </div>
      </div>
      <div class="table-scroll" tabindex="0" role="region" aria-label="Daftar posisi aktif">
        <table>
          <thead><tr><th scope="col">Tiket</th><th scope="col">Simbol</th><th scope="col">Arah</th><th scope="col">Lot</th><th scope="col" class="numeric">Harga Buka / Live</th><th scope="col" class="numeric">Floating (USC)</th><th scope="col" class="numeric">R</th></tr></thead>
          <tbody id="open-rows"></tbody>
        </table>
      </div>
    </section>

    <section class="performance" aria-labelledby="performance-title">
      <div class="performance-main">
        <div class="section-header">
          <div>
            <h2 id="performance-title">Hasil kumulatif posisi selesai</h2>
            <p>Ringkasan dari baris EXIT. Cek Telegram untuk kas harian, deal parsial dan posisi terbuka.</p>
          </div>
          <label class="select-field" for="range">Periode
            <select id="range">
              <option value="all">Semua waktu</option>
              <option value="7">7 hari terakhir</option>
              <option value="30">30 hari terakhir</option>
            </select>
          </label>
        </div>
        <div class="chart-headline">
          <div class="chart-value" id="net-value">—</div>
          <div class="chart-sub" id="net-idr">—</div>
        </div>
        <div class="plot" id="plot">
          <canvas id="chart" role="img" aria-label="Grafik PnL kumulatif"></canvas>
          <p class="chart-empty" id="chart-empty" hidden>Tidak ada posisi tutup pada filter ini.</p>
        </div>
      </div>
      <div class="metrics-panel">
        <h2>Ringkasan</h2>
        <dl class="metrics">
          <div><dt>Posisi tutup</dt><dd id="exit-count">—</dd><span id="exit-split">—</span></div>
          <div><dt>Win rate</dt><dd id="win-rate">—</dd><span id="pf-expectancy">—</span></div>
          <div><dt>Profit factor</dt><dd id="profit-factor">—</dd><span id="gross-split">—</span></div>
          <div><dt>Max drawdown</dt><dd id="max-dd">—</dd><span id="avg-r">—</span></div>
        </dl>
        <p id="period-label" class="period-label">—</p>
      </div>
    </section>

    <section class="history" aria-labelledby="trades-title">
      <div class="section-header">
        <div>
          <h2 id="trades-title">Riwayat posisi tutup</h2>
          <p>Waktu transaksi ditampilkan dalam WIB (Asia/Jakarta).</p>
        </div>
        <div class="filters-row">
          <label class="select-field" for="direction">Arah
            <select id="direction">
              <option value="">Semua arah</option>
              <option value="BUY">BUY</option>
              <option value="SELL">SELL</option>
            </select>
          </label>
          <label class="select-field" for="symbol">Simbol
            <select id="symbol"><option value="">Semua simbol</option></select>
          </label>
        </div>
      </div>
      <div class="table-scroll" tabindex="0" role="region" aria-label="Daftar posisi tutup">
        <table>
          <thead><tr><th scope="col">Simbol</th><th scope="col">Arah</th><th scope="col">Waktu tutup</th><th scope="col">Alasan</th><th scope="col" class="numeric">Hasil (USC)</th><th scope="col" class="numeric">R</th></tr></thead>
          <tbody id="trade-rows"></tbody>
        </table>
      </div>
      <div class="pagination">
        <span id="page-label" aria-live="polite">—</span>
        <div class="pagination-buttons">
          <button id="previous-page" type="button" class="quiet" disabled>Sebelumnya</button>
          <button id="next-page" type="button" class="quiet" disabled>Berikutnya</button>
        </div>
      </div>
    </section>
    <p class="privacy-note">CSV dibaca sepenuhnya di browser Anda (0 byte dikirim ke server). Muat ulang halaman untuk kembali ke snapshot bawaan.</p>
  </main>
  <template id="example-data">${JSON.stringify(baselineSnapshotRows())}</template>
  <script type="module" src="/dashboard.js"></script>`, 'dashboard-page');
}
