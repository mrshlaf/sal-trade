import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import handler from './api/dashboard.js';

const root = path.dirname(fileURLToPath(import.meta.url));
const publicDir = path.join(root, 'public');
const mimeTypes = {
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.html': 'text/html; charset=utf-8',
};

const port = Number(process.env.PORT || 3000);

function requestBaseUrl(req) {
  const rawProto = String(req.headers['x-forwarded-proto'] || 'http').split(',')[0].trim().toLowerCase();
  const proto = rawProto === 'https' ? 'https' : 'http';
  const rawHost = String(req.headers['x-forwarded-host'] || req.headers.host || `127.0.0.1:${port}`).split(',')[0].trim();
  const safeHost = /^[a-zA-Z0-9._:-]+$/.test(rawHost) ? rawHost : `127.0.0.1:${port}`;
  return `${proto}://${safeHost}`;
}

createServer(async (req, res) => {
  const url = new URL(req.url || '/', requestBaseUrl(req));
  if (url.pathname !== '/' && url.pathname !== '/api/dashboard') {
    const candidate = path.normalize(path.join(publicDir, url.pathname));
    if (candidate.startsWith(publicDir + path.sep)) {
      try {
        const body = await readFile(candidate);
        res.writeHead(200, {
          'Content-Type': mimeTypes[path.extname(candidate)] || 'application/octet-stream',
          'X-Content-Type-Options': 'nosniff',
        });
        res.end(body);
        return;
      } catch {
        // Fall through to 404
      }
    }
    res.writeHead(404);
    res.end('Not found');
    return;
  }

  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const request = new Request(url, {
    method: req.method,
    headers: req.headers,
    body: req.method === 'GET' || req.method === 'HEAD' ? undefined : Buffer.concat(chunks),
  });
  const response = await handler.fetch(request);
  const setCookie = response.headers.getSetCookie?.() || [];
  const headers = Object.fromEntries(response.headers.entries());
  res.writeHead(response.status, setCookie.length ? { ...headers, 'set-cookie': setCookie } : headers);
  res.end(response.body ? Buffer.from(await response.arrayBuffer()) : undefined);
}).listen(port, '127.0.0.1', () => {
  console.log(`Dashboard running at http://127.0.0.1:${port}`);
});
