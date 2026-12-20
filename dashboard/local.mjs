import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import handler, { isAuthenticatedRequest } from './api/dashboard.js';
import { summarizeDecisions } from './public/telemetry.js';

const root = path.dirname(fileURLToPath(import.meta.url));
const publicDir = path.join(root, 'public');
const liveDataDir = process.env.LIVE_DATA_DIR || path.resolve(root, '..', 'sal_trade');
const mimeTypes = {
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.html': 'text/html; charset=utf-8',
};

const port = Number(process.env.PORT || 3000);

async function readOptionalText(filePath) {
  try {
    return await readFile(filePath, 'utf8');
  } catch {
    return null;
  }
}

async function readOptionalJson(filePath) {
  const raw = await readOptionalText(filePath);
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export async function buildLiveTelemetryPayload(dataDir = liveDataDir) {
  const [csvText, decisionsCsv, riskState, aiBudget, rawConfig] = await Promise.all([
    readOptionalText(path.join(dataDir, 'trade_snapshots.csv')),
    readOptionalText(path.join(dataDir, 'signal_decisions.csv')),
    readOptionalJson(path.join(dataDir, 'risk_state.json')),
    readOptionalJson(path.join(dataDir, 'ai_call_budget.json')),
    readOptionalJson(path.join(dataDir, 'config.json')),
  ]);
  let decisionSummary = null;
  if (decisionsCsv) {
    try {
      decisionSummary = summarizeDecisions(decisionsCsv);
    } catch {
      decisionSummary = null;
    }
  }
  const aiOpenai = rawConfig?.ai_filter?.openai || {};
  const qtCfg = rawConfig?.quant_trend || {};
  const configSummary = rawConfig ? {
    strategyMode: rawConfig.strategy_mode || 'quant_trend',
    watchedSymbols: Array.isArray(rawConfig.watched_symbols) ? rawConfig.watched_symbols : [],
    maxOpenTrades: rawConfig.max_open_trades ?? 4,
    maxDailyLossUsc: rawConfig.max_daily_loss_usc ?? 0,
    dailyTimezone: rawConfig.daily_timezone || 'Asia/Jakarta',
    aiModel: aiOpenai.model || 'deepseek-v4.1-flash',
    aiMaxDailyCostIdr: aiOpenai.max_daily_cost_idr ?? 0,
    aiMaxDailyCalls: aiOpenai.max_daily_calls ?? 0,
    aiMinConfidence: aiOpenai.min_confidence ?? 0,
    minVolumeRatio: qtCfg.min_volume_ratio ?? null,
    minTrendStrength: qtCfg.min_trend_strength ?? null,
  } : null;

  return {
    hasLive: Boolean(csvText || riskState || aiBudget || decisionSummary),
    csvText: csvText || '',
    riskState,
    aiBudget,
    decisionSummary,
    configSummary,
    updatedAt: new Date().toISOString(),
  };
}

function requestBaseUrl(req) {
  const rawProto = String(req.headers['x-forwarded-proto'] || 'http').split(',')[0].trim().toLowerCase();
  const proto = rawProto === 'https' ? 'https' : 'http';
  const rawHost = String(req.headers['x-forwarded-host'] || req.headers.host || `127.0.0.1:${port}`).split(',')[0].trim();
  const safeHost = /^[a-zA-Z0-9._:-]+$/.test(rawHost) ? rawHost : `127.0.0.1:${port}`;
  return `${proto}://${safeHost}`;
}

export function createDashboardServer(dataDir = liveDataDir) {
  return createServer(async (req, res) => {
    const url = new URL(req.url || '/', requestBaseUrl(req));
    if (url.pathname === '/api/live-telemetry') {
      const request = new Request(url, { method: req.method, headers: req.headers });
      if (!isAuthenticatedRequest(request)) {
        res.writeHead(401, {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'private, no-store, max-age=0',
        });
        res.end(JSON.stringify({ error: 'Unauthorized' }));
        return;
      }
      const payload = await buildLiveTelemetryPayload(dataDir);
      res.writeHead(200, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'private, no-store, max-age=0',
      });
      res.end(JSON.stringify(payload));
      return;
    }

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
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  createDashboardServer().listen(port, '127.0.0.1', () => {
    console.log(`Dashboard running at http://127.0.0.1:${port}`);
  });
}
