import assert from 'node:assert/strict';
import test from 'node:test';
import handler from '../api/dashboard.js';
import { parseSnapshots, summarize } from '../public/telemetry.js';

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
