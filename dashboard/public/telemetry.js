const requiredColumns = ['event_type', 'symbol', 'profit_usc', 'timestamp'];

function readCsv(text, onRow) {
  const input = text.replace(/^\uFEFF/, '');
  let row = [];
  let field = '';
  let quoted = false;
  let closedQuote = false;

  for (let index = 0; index < input.length; index += 1) {
    const character = input[index];
    if (quoted) {
      if (character !== '"') field += character;
      else if (input[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = false;
        closedQuote = true;
      }
      continue;
    }

    if (character === ',' || character === '\r' || character === '\n') {
      row.push(field);
      field = '';
      closedQuote = false;
      if (character !== ',') {
        if (character === '\r' && input[index + 1] === '\n') index += 1;
        if (row.some((column) => column !== '')) onRow(row);
        row = [];
      }
      continue;
    }
    if (character === '"' && field === '' && !closedQuote) quoted = true;
    else if (character === '"' || closedQuote) throw new Error('Tanda kutip pada CSV tidak valid.');
    else field += character;
  }

  if (quoted) throw new Error('Ada kolom CSV dengan tanda kutip yang belum ditutup.');
  if (row.length || field || closedQuote) onRow([...row, field]);
}

function numeric(value) {
  if (!value?.trim()) return null;
  const result = Number(value);
  return Number.isFinite(result) ? result : null;
}

export function parseSnapshots(text) {
  const exits = [];
  let columns;
  let skipped = 0;

  readCsv(text, (row) => {
    if (!columns) {
      columns = new Map(row.map((column, index) => [column.trim().toLowerCase(), index]));
      if (requiredColumns.some((column) => !columns.has(column))) {
        throw new Error('Format CSV berbeda. Pilih trade_snapshots.csv dari Sal-Trade MT5.');
      }
      return;
    }
    const get = (column) => row[columns.get(column)]?.trim();
    if (get('event_type')?.toUpperCase() !== 'EXIT') return;
    const profit = numeric(get('profit_usc'));
    const date = Date.parse(get('exit_time_utc') || get('timestamp'));
    const symbol = get('symbol');
    if (profit === null || !Number.isFinite(date) || !symbol) {
      skipped += 1;
      return;
    }
    exits.push({
      date,
      symbol,
      profit,
      direction: get('direction')?.toUpperCase() || '',
      rMultiple: numeric(get('r_multiple')),
      reason: get('exit_reason') || '',
    });
  });

  if (!columns) throw new Error('CSV kosong. Pilih hasil ekspor yang memiliki judul kolom.');
  exits.sort((left, right) => left.date - right.date);
  return { exits, skipped };
}

export function summarize(exits) {
  let wins = 0;
  let losses = 0;
  let grossProfit = 0;
  let grossLoss = 0;
  let net = 0;
  let peak = 0;
  let maxDrawdown = 0;
  let rSum = 0;
  let rCount = 0;

  const points = exits.map(({ date, profit, rMultiple }) => {
    if (profit > 0) {
      wins += 1;
      grossProfit += profit;
    } else if (profit < 0) {
      losses += 1;
      grossLoss -= profit;
    }
    net += profit;
    if (net > peak) peak = net;
    const dd = peak - net;
    if (dd > maxDrawdown) maxDrawdown = dd;
    if (typeof rMultiple === 'number' && Number.isFinite(rMultiple)) {
      rSum += rMultiple;
      rCount += 1;
    }
    return { date, value: net };
  });

  return {
    wins,
    losses,
    grossProfit,
    grossLoss,
    net,
    maxDrawdown,
    avgR: rCount ? rSum / rCount : null,
    points,
  };
}

export function parseActivePositions(text) {
  if (!text || !text.trim()) return [];
  const latestByTicket = new Map();
  const closedTickets = new Set();
  let columns;

  readCsv(text, (row) => {
    if (!columns) {
      columns = new Map(row.map((column, index) => [column.trim().toLowerCase(), index]));
      return;
    }
    if (!columns.has('event_type') || !columns.has('ticket') || !columns.has('symbol')) return;
    const get = (column) => (columns.has(column) ? row[columns.get(column)]?.trim() : '');
    const ticket = get('ticket');
    const eventType = get('event_type')?.toUpperCase() || '';
    if (!ticket) return;
    if (eventType === 'EXIT') {
      closedTickets.add(ticket);
      latestByTicket.delete(ticket);
      return;
    }
    if (closedTickets.has(ticket)) return;
    const date = Date.parse(get('timestamp'));
    const profit = numeric(get('profit_usc')) ?? 0;
    const symbol = get('symbol');
    if (!symbol || !Number.isFinite(date)) return;
    latestByTicket.set(ticket, {
      ticket,
      symbol,
      direction: get('direction')?.toUpperCase() || '',
      volume: numeric(get('volume')),
      entryPrice: numeric(get('entry_price')),
      price: numeric(get('price')),
      sl: numeric(get('sl_level')),
      tp: numeric(get('tp_level')),
      profit,
      rMultiple: numeric(get('r_multiple')),
      elapsedMinutes: numeric(get('elapsed_minutes')),
      date,
    });
  });

  return [...latestByTicket.values()].sort((a, b) => b.date - a.date);
}
