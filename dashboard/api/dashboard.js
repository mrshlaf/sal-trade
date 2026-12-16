import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { dashboardPage, loginPage, unavailablePage } from '../lib/views.js';

const sessionCookie = 'sal_trade_session';
const lifetime = 8 * 60 * 60;

const commonHeaders = {
  'Cache-Control': 'private, no-store, max-age=0',
  'Vercel-CDN-Cache-Control': 'no-store',
  'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
  'Content-Type': 'text/html; charset=utf-8',
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'X-Robots-Tag': 'noindex, nofollow',
};

function html(body, status = 200, headers = {}) {
  return new Response(body, { status, headers: { ...commonHeaders, ...headers } });
}

function redirect(headers = {}) {
  return html(null, 303, { ...headers, Location: '/' });
}

function digest(value) {
  return createHash('sha256').update(value).digest();
}

function signer(secret, password) {
  const key = createHmac('sha256', secret).update(digest(password)).digest();
  return (value) => createHmac('sha256', key).update(value).digest('base64url');
}

function cookieHeader(request, token, maxAge) {
  const secure = process.env.VERCEL || new URL(request.url).protocol === 'https:';
  return `${sessionCookie}=${token}; Max-Age=${maxAge}; Path=/; HttpOnly; SameSite=Strict${secure ? '; Secure' : ''}`;
}

function hasSession(request, sign) {
  const header = request.headers.get('cookie') || '';
  const match = header.match(/(?:^|;\s*)sal_trade_session=(\d{10}\.[\w-]{22})\.([\w-]{43})(?:;|$)/);
  if (!match) return false;
  const [, payload, signature] = match;
  const expiry = Number(payload.split('.')[0]);
  if (expiry <= Math.floor(Date.now() / 1000)) return false;
  return timingSafeEqual(Buffer.from(signature), Buffer.from(sign(payload)));
}

async function parseForm(request) {
  if (!request.headers.get('content-type')?.startsWith('application/x-www-form-urlencoded') || !request.body) {
    return null;
  }
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let size = 0;
  let body = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return new URLSearchParams(body + decoder.decode());
      size += value.byteLength;
      if (size > 4096) {
        await reader.cancel();
        return null;
      }
      body += decoder.decode(value, { stream: true });
    }
  } finally {
    reader.releaseLock();
  }
}

async function handle(request) {
  const password = process.env.DASHBOARD_PASSWORD;
  const secret = process.env.DASHBOARD_SESSION_SECRET;
  if (!password || !secret || secret.length < 32) return html(unavailablePage(), 503);

  const sign = signer(secret, password);
  if (request.method === 'GET' || request.method === 'HEAD') {
    const render = hasSession(request, sign) ? dashboardPage : loginPage;
    return html(request.method === 'HEAD' ? null : render());
  }
  if (request.method !== 'POST') {
    return html(null, 405, { Allow: 'GET, HEAD, POST' });
  }

  const origin = request.headers.get('origin');
  const sameOrigin = origin === new URL(request.url).origin;
  if ((origin && !sameOrigin) || request.headers.get('sec-fetch-site') === 'cross-site') {
    return html(loginPage('Permintaan ini harus berasal dari halaman dashboard.'), 403);
  }

  let form;
  try {
    form = await parseForm(request);
  } catch {
    return html(loginPage('Formulir tidak dapat dibaca.'), 400);
  }
  if (form?.get('action') === 'logout') {
    return redirect({ 'Set-Cookie': cookieHeader(request, '', 0) });
  }
  if (form?.get('action') !== 'login') return html(loginPage('Formulir tidak dikenali.'), 400);

  const candidate = form.get('password') || '';
  if (!timingSafeEqual(digest(candidate), digest(password))) {
    return html(loginPage('Kata sandi salah. Coba lagi.'), 401);
  }

  const expiry = Math.floor(Date.now() / 1000) + lifetime;
  const payload = `${expiry}.${randomBytes(16).toString('base64url')}`;
  return redirect({
    'Set-Cookie': cookieHeader(request, `${payload}.${sign(payload)}`, lifetime),
  });
}

export function isAuthenticatedRequest(request) {
  const password = process.env.DASHBOARD_PASSWORD;
  const secret = process.env.DASHBOARD_SESSION_SECRET;
  if (!password || !secret || secret.length < 32) return false;
  return hasSession(request, signer(secret, password));
}

export default { fetch: handle };
