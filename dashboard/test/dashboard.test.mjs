import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import handler from '../api/dashboard.js';
import { createDashboardServer } from '../local.mjs';
import { parseActivePositions, parseSnapshots, summarize, summarizeDecisions } from '../public/telemetry.js';

const testEnv = {
  DASHBOARD_PASSWORD: 'test-password-only',
  DASHBOARD_SESSION_SECRET: '0123456789abcdef0123456789abcdef0123456789abcdef',
};

async function withEnv(env, fn) {
  const previous = {};
  for (const [key, val] of Object.entries(env)) {
    previous[key] = process.env[key];
    if (val === undefined) delete process.env[key];
    else process.env[key] = val;
  }
  try {
    return await fn();
  } finally {
    for (const [key, val] of Object.entries(previous)) {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    }
  }
}

test('returns 503 when dashboard access env vars are missing', async () => {
  await withEnv({ DASHBOARD_PASSWORD: undefined, DASHBOARD_SESSION_SECRET: undefined }, async () => {
    const res = await handler.fetch(new Request('https://example.vercel.app/'));
    assert.equal(res.status, 503);
    assert.match(await res.text(), /Dashboard belum tersedia/);
  });
});

test('enforces login, rejects invalid password, issues HttpOnly cookie, and allows logout', async () => {
  await withEnv(testEnv, async () => {
    const anon = await handler.fetch(new Request('https://example.vercel.app/'));
    assert.equal(anon.status, 200);
    const anonHtml = await anon.text();
    assert.match(anonHtml, /Masuk ke dashboard/);
    assert.doesNotMatch(anonHtml, /test-password-only/);

    const bad = await handler.fetch(new Request('https://example.vercel.app/', {
      method: 'POST',
      headers: { 'content-type': 'application/x-www-form-urlencoded', origin: 'https://example.vercel.app' },
      body: 'action=login&password=wrong',
    }));
    assert.equal(bad.status, 401);

    const cross = await handler.fetch(new Request('https://example.vercel.app/', {
      method: 'POST',
      headers: { 'content-type': 'application/x-www-form-urlencoded', origin: 'https://evil.example' },
      body: 'action=login&password=test-password-only',
    }));
    assert.equal(cross.status, 403);

    const ok = await handler.fetch(new Request('https://example.vercel.app/', {
      method: 'POST',
      headers: { 'content-type': 'application/x-www-form-urlencoded', origin: 'https://example.vercel.app' },
      body: 'action=login&password=test-password-only',
    }));
    assert.equal(ok.status, 303);
    const cookie = ok.headers.get('set-cookie');
    assert.ok(cookie);
    assert.match(cookie, /sal_trade_session=/);
    assert.match(cookie, /HttpOnly/);
    assert.match(cookie, /SameSite=Strict/);

    const authed = await handler.fetch(new Request('https://example.vercel.app/', {
      headers: { cookie: cookie.split(';')[0] },
    }));
    assert.equal(authed.status, 200);
    const dashHtml = await authed.text();
    assert.match(dashHtml, /Kinerja trading/);
    assert.match(dashHtml, /id="live-decisions-summary"/);
    assert.doesNotMatch(dashHtml, /test-password-only/);

    const out = await handler.fetch(new Request('https://example.vercel.app/', {
      method: 'POST',
      headers: {
        'content-type': 'application/x-www-form-urlencoded',
        origin: 'https://example.vercel.app',
        cookie: cookie.split(';')[0],
      },
      body: 'action=logout',
    }));
    assert.equal(out.status, 303);
    assert.match(out.headers.get('set-cookie'), /Max-Age=0/);
  });
});

test('parseSnapshots parses EXIT rows, skips invalid rows, and summarize calculates drawdown & avgR', () => {
  const csv = [
    '\uFEFFtimestamp,symbol,direction,event_type,profit_usc,r_multiple,exit_reason,exit_time_utc',
    '2026-11-07 18:23:07 UTC,BTCUSDc,BUY,ENTRY,0,0,,',
    '2026-11-07 18:26:03 UTC,BTCUSDc,BUY,EXIT,-10.0,-1.0,STOP_LOSS,2026-11-07 18:26:03 UTC',
    '2026-11-12 17:47:08 UTC,BTCUSDc,SELL,EXIT,25.0,2.5,"TRAILING, STOP",2026-11-12 17:47:08 UTC',
    '2026-11-12 18:00:00 UTC,,SELL,EXIT,5.0,0.5,BAD_ROW,',
  ].join('\n');
  const { exits, skipped } = parseSnapshots(csv);
  assert.equal(exits.length, 2);
  assert.equal(skipped, 1);
  assert.equal(exits[1].reason, 'TRAILING, STOP');

  const stats = summarize(exits);
  assert.equal(stats.wins, 1);
  assert.equal(stats.losses, 1);
  assert.equal(stats.net, 15.0);
  assert.equal(stats.maxDrawdown, 10.0);
  assert.equal(stats.avgR, 0.75);

  assert.throws(() => parseSnapshots('a,b\n1,2'), /Format CSV berbeda/);
});

test('parseActivePositions extracts open tickets without matching EXIT and /api/live-telemetry enforces session auth', async () => {
  const csv = [
    'timestamp,ticket,symbol,direction,volume,event_type,elapsed_minutes,price,profit_usc,r_multiple,sl_level,tp_level,entry_price',
    '2026-12-16 14:33:11 UTC,1001,BTCUSDc,SELL,0.02,ENTRY,0,43540.31,0.0,0.0,43983.91,42655.96,43540.31',
    '2026-12-16 14:38:11 UTC,1001,BTCUSDc,SELL,0.02,SNAPSHOT_5M,5,43320.0,4.4,0.5,43983.91,42655.96,43540.31',
    '2026-12-16 14:33:12 UTC,1002,EURUSDc,SELL,0.06,ENTRY,0,1.0707,0.0,0.0,1.0718,1.06851,1.0707',
    '2026-12-16 14:46:10 UTC,1002,EURUSDc,SELL,0.06,EXIT,13,1.07016,3.24,0.49,1.07016,1.06851,1.0707',
  ].join('\n');
  const active = parseActivePositions(csv);
  assert.equal(active.length, 1);
  assert.equal(active[0].ticket, '1001');
  assert.equal(active[0].profit, 4.4);

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'sal-dash-'));
  try {
    await fs.writeFile(path.join(tmpDir, 'trade_snapshots.csv'), csv, 'utf8');
    await fs.writeFile(path.join(tmpDir, 'ai_call_budget.json'), JSON.stringify({ day: '2026-12-16', count: 5, cost_idr: 12.5 }), 'utf8');
    await fs.writeFile(path.join(tmpDir, 'risk_state.json'), JSON.stringify({ total_pnl_usc: 7.64, remaining_budget_usc: 60.0 }), 'utf8');
    await fs.writeFile(path.join(tmpDir, 'config.json'), JSON.stringify({ watched_symbols: ['BTCUSDc'], ai_filter: { openai: { max_daily_cost_idr: 500 } } }), 'utf8');

    await withEnv(testEnv, async () => {
      const server = createDashboardServer(tmpDir);
      await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
      const { port } = server.address();
      const base = `http://127.0.0.1:${port}`;
      try {
        const unauth = await fetch(`${base}/api/live-telemetry`);
        assert.equal(unauth.status, 401);

        const login = await fetch(`${base}/`, {
          method: 'POST',
          redirect: 'manual',
          headers: { 'content-type': 'application/x-www-form-urlencoded', origin: base },
          body: 'action=login&password=test-password-only',
        });
        assert.equal(login.status, 303);
        const cookie = login.headers.get('set-cookie').split(';')[0];

        const live = await fetch(`${base}/api/live-telemetry`, { headers: { cookie } });
        assert.equal(live.status, 200);
        const body = await live.json();
        assert.equal(body.hasLive, true);
        assert.equal(body.aiBudget.cost_idr, 12.5);
        assert.equal(body.configSummary.aiMaxDailyCostIdr, 500);
        assert.match(body.csvText, /1001/);
      } finally {
        await new Promise((resolve) => server.close(resolve));
      }
    });
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test('summarizeDecisions keeps final outcomes over feed waits and fixes stale SETUP_READY', () => {
  const csv = [
    'timestamp,symbol,decision_id,decision,stage,reason_code,reason',
    '2026-12-20 01:00:00 UTC,BTCUSDc,id1,CANDLE_EXPIRED,preflight,CANDLE_EXPIRED,data belum tersedia',
    '2026-12-20 01:00:10 UTC,BTCUSDc,id1,SKIPPED_EXPOSURE,candidate,SETUP_READY,exposure cap',
    '2026-12-20 01:00:20 UTC,BTCUSDc,id1,CANDLE_EXPIRED,preflight,CANDLE_EXPIRED,data belum tersedia',
    '2026-12-20 01:01:00 UTC,ETHUSDc,id2,CANDLE_EXPIRED,preflight,CANDLE_EXPIRED,data belum tersedia',
    '2026-12-20 01:02:00 UTC,USOILc,id3,AI_PENDING,ai,AI_PENDING,menunggu AI',
    '2026-12-20 01:03:00 UTC,XAUUSDc,,CAPACITY_FULL,preflight,CAPACITY_FULL,penuh',
  ].join('\n');
  const summary = summarizeDecisions(csv);
  assert.equal(summary.recordedIds, 3);
  assert.equal(summary.finalCount, 1);
  assert.equal(summary.dataWaitOnly, 1);
  assert.equal(summary.unresolvedPending, 1);
  assert.equal(summary.reasons.SKIPPED_EXPOSURE, 1);
  assert.equal(summary.reasons.SETUP_READY, undefined);
  assert.equal(summary.runnerEvents, 1);
});
