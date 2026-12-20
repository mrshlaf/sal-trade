"""
telegram_bot.py - Telegram Daemon & UI Controller for @saaaltrade_bot.
Provides real-time alert cards, inline action buttons, and remote telemetry.
"""

import os
import json
import math
import time
import socket
import secrets
import queue
import threading
import urllib.request
import urllib.parse
import urllib.error
from sal_trade.tls import create_tls_context
from sal_trade.cost_settings import cost_readiness
from sal_trade.runtime import MT5DataError
from datetime import datetime, timezone
from typing import Any, Optional

from sal_trade.mt5_client import (
    load_config, get_account_summary, get_open_positions,
    get_current_quote, get_today_deals_summary,
    get_day_deals_summary, get_multi_timeframe_ohlcv, bot_magics, idr_rate
)
from sal_trade.risk_guardian import (
    load_risk_state, sync_risk_status, reset_daily_risk
)
from sal_trade.broker import (
    close_position_by_ticket, modify_position_bep, emergency_lockdown
)
from sal_trade.strategy import calculate_multi_tf_matrix

SEPARATOR = "━━━━━━━━━━━━━━━━━━━━"
RISK_RESET_CONFIRM_SEC = 120

def get_runner_environment() -> str:
    user = os.environ.get("USERNAME", "").lower()
    host = socket.gethostname().lower()
    if "administrator" in user or "ubuntu" in user or "vps" in host or host.startswith("vm-"):
        return "☁️ VPS TENCENT UBUNTU (Production 24/7)"
    return "💻 LAPTOP LOKAL (Bukan VPS)"


class TelegramBot:
    def __init__(self, token: str, chat_id: str, owner_id: str = None):
        if not token or chat_id is None or not (owner_id or chat_id):
            raise ValueError("Telegram token, chat ID and owner ID are required")
        self.token = token
        self.chat_id = str(chat_id)
        self.owner_id = str(owner_id or chat_id)
        self.base_url = f"https://api.telegram.org/bot{self.token}"
        self.ssl_context = create_tls_context()
        self._incoming = queue.Queue(maxsize=100)
        self._outgoing = queue.Queue(maxsize=300)
        self._documents = queue.Queue(maxsize=32)
        self._stop_io = threading.Event()
        self._background = False
        self._poll_thread = None
        self._send_thread = None
        self._upload_thread = None
        self.pending_risk_reset = None

    def is_authorized(self, payload):
        message = payload.get("message", payload)
        return (str(message.get("chat", {}).get("id", "")) == self.chat_id
                and str(payload.get("from", {}).get("id", "")) == self.owner_id)

    def start_background_io(self):
        if self._background:
            return
        self._background = True
        self._stop_io.clear()
        self.ensure_background_io()

    def ensure_background_io(self):
        """Restarts Telegram polling or delivery threads if one exited unexpectedly."""
        if not self._background or self._stop_io.is_set():
            return
        for attr, target, args, name in (
            ("_poll_thread", self._poll_loop, (), "telegram-poll"),
            ("_send_thread", self._send_loop, (), "telegram-send"),
            ("_upload_thread", self._send_loop, (self._documents,), "telegram-upload"),
        ):
            thread = getattr(self, attr, None)
            if thread is None or not thread.is_alive():
                if thread is not None:
                    from sal_trade.error_logger import log_warning
                    log_warning("telegram.watchdog", f"Restarting stopped background thread: {name}")
                new_thread = threading.Thread(target=target, args=args, name=name, daemon=True)
                setattr(self, attr, new_thread)
                new_thread.start()

    def stop_background_io(self):
        self._stop_io.set()
        self._background = False

    def _poll_loop(self):
        offset = getattr(self, "_poll_offset", None)
        failures = 0
        while not self._stop_io.is_set():
            try:
                data = {"timeout": 2, "allowed_updates": ["message", "callback_query"]}
                if offset is not None:
                    data["offset"] = offset
                result = self.api_request("getUpdates", data) or {}
                for update in result.get("result", []) if result.get("ok") else []:
                    while not self._stop_io.is_set():
                        try:
                            self._incoming.put(update, timeout=0.5)
                            offset = update["update_id"] + 1
                            self._poll_offset = offset
                            break
                        except queue.Full:
                            continue
                if result.get("ok"):
                    failures = 0
                else:
                    # Exponential backoff (1,2,4..30s), honouring Telegram's retry_after on 429.
                    # Hammering every second during Telegram outages caused 429/502 bursts.
                    failures += 1
                    if failures <= 3 or failures % 10 == 0:
                        self._log_api_failure("telegram.polling", "getUpdates", result)
                    retry_after = (result.get("parameters") or {}).get("retry_after") or 0
                    self._stop_io.wait(max(float(retry_after), min(30.0, 2.0 ** (failures - 1))))
            except Exception as error:
                failures += 1
                self._log_api_failure("telegram.polling", "getUpdates", {"error": str(error)})
                self._stop_io.wait(min(30.0, 2.0 ** (failures - 1)))

    def poll_updates(self):
        result = []
        while len(result) < 20:
            try:
                result.append(self._incoming.get_nowait())
            except queue.Empty:
                break
        return {"ok": True, "result": result}

    def _send_loop(self, outgoing=None):
        outgoing = self._outgoing if outgoing is None else outgoing
        while not self._stop_io.is_set():
            try:
                method, args, kwargs = outgoing.get(timeout=0.5)
            except queue.Empty:
                continue
            except Exception as error:
                self._log_api_failure("telegram.delivery", "queue.get", {"error": str(error)})
                self._stop_io.wait(0.5)
                continue
            try:
                result = getattr(self, method)(*args, **kwargs, _synchronous=True) or {}
                if not result.get("ok"):
                    self._log_api_failure("telegram.delivery", method, result)
                    retry_after = (result.get("parameters") or {}).get("retry_after")
                    if retry_after:
                        self._stop_io.wait(min(60.0, float(retry_after)))
            except Exception as error:
                self._log_api_failure("telegram.delivery", method, {"error": str(error)})
            finally:
                outgoing.task_done()

    def _log_api_failure(self, context, method, result):
        from sal_trade.error_logger import log_warning
        reason = str(result.get("description") or result.get("error") or "Unknown Telegram error")
        reason = " ".join(reason.replace(str(self.token), "[redacted]").split())[:300]
        code = result.get("error_code", "transport")
        log_warning(context, f"{method} failed ({code}): {reason}")

    def _enqueue(self, method, args, kwargs):
        outgoing = self._documents if method == "send_document" else self._outgoing
        try:
            outgoing.put_nowait((method, args, kwargs))
            return {"ok": True, "queued": True}
        except queue.Full:
            from sal_trade.error_logger import log_warning
            error = f"Telegram delivery queue is full ({method})"
            log_warning("telegram.delivery", error)
            return {"ok": False, "error": error}

    def api_request(self, method: str, data: dict = None) -> dict:
        url = f"{self.base_url}/{method}"
        last_err = None
        req_timeout = max(15, int((data or {}).get("timeout", 0)) + 12) if isinstance(data, dict) else 15
        for attempt in range(3):
            try:
                if data is not None:
                    encoded = json.dumps(data).encode("utf-8")
                    req = urllib.request.Request(
                        url, data=encoded,
                        headers={"Content-Type": "application/json", "User-Agent": "FreqTrade-MT5/1.0"}
                    )
                else:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "FreqTrade-MT5/1.0"}
                    )
                with urllib.request.urlopen(req, timeout=req_timeout, context=self.ssl_context) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                try:
                    payload = json.loads(error.read().decode("utf-8"))
                    message = payload.get("description", f"HTTP {error.code}")
                    parameters = payload.get("parameters") or {}
                except (ValueError, UnicodeError):
                    message, parameters = f"HTTP {error.code}", {}
                return {"ok": False, "error_code": error.code, "parameters": parameters,
                        "error": message.replace(str(self.token), "[redacted]")}
            except Exception as e:
                last_err = str(e).replace(str(self.token), "[redacted]")
                if attempt < 2:
                    time.sleep(0.3)
        return {"ok": False, "error": str(last_err)}

    def send_message(self, text: str, reply_markup: dict = None, parse_mode: str = "Markdown", *, _synchronous=False) -> dict:
        if self._background and not _synchronous:
            return self._enqueue("send_message", (text,), {"reply_markup": reply_markup, "parse_mode": parse_mode})
        text = str(text or "")
        chunks = []
        while len(text) > 4096:
            split_at = text.rfind("\n", 0, 4096)
            if split_at <= 0:
                split_at = 4096
            chunks.append(text[:split_at])
            text = text[split_at:].lstrip("\n")
        chunks.append(text)
        last_res = {"ok": False}
        for idx, chunk in enumerate(chunks):
            payload = {
                "chat_id": self.chat_id,
                "text": chunk,
                "disable_web_page_preview": True
            }
            if parse_mode:
                payload["parse_mode"] = parse_mode
            if reply_markup and idx == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            res = self.api_request("sendMessage", payload)
            # Fallback to plain text if Markdown parsing fails due to unescaped special characters
            err_l = str(res.get("error", "")).lower()
            if not res.get("ok") and parse_mode and "too long" not in err_l and any(k in err_l for k in ["can't parse", "entity", "bad request"]):
                payload.pop("parse_mode", None)
                res = self.api_request("sendMessage", payload)
            last_res = res
        return last_res

    def edit_message(self, message_id: int, text: str, reply_markup: dict = None, parse_mode: str = "Markdown", *, _synchronous=False) -> dict:
        if self._background and not _synchronous:
            return self._enqueue("edit_message", (message_id, text), {"reply_markup": reply_markup, "parse_mode": parse_mode})
        payload = {
            "chat_id": self.chat_id,
            "message_id": message_id,
            "text": text,
            "disable_web_page_preview": True
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        res = self.api_request("editMessageText", payload)
        if not res.get("ok") and parse_mode and any(k in str(res.get("error", "")).lower() for k in ["can't parse", "entity", "bad request"]):
            payload.pop("parse_mode", None)
            return self.api_request("editMessageText", payload)
        return res

    def answer_callback(self, callback_query_id: str, text: str = "", show_alert: bool = False, *, _synchronous=False) -> dict:
        if self._background and not _synchronous:
            return self._enqueue("answer_callback", (callback_query_id, text), {"show_alert": show_alert})
        return self.api_request("answerCallbackQuery", {
            "callback_query_id": callback_query_id,
            "text": text,
            "show_alert": show_alert
        })

    def send_document(self, file_path: str, caption: str = "", *, _synchronous=False) -> dict:
        if self._background and not _synchronous:
            return self._enqueue("send_document", (file_path, caption), {})
        if not os.path.exists(file_path):
            return {"ok": False, "error": "File not found"}
        boundary = "----WebKitFormBoundaryTelegramDoc"
        filename = os.path.basename(file_path)
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="chat_id"\r\n\r\n{self.chat_id}\r\n'
        ).encode("utf-8")
        if caption:
            body += (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="caption"\r\n\r\n{caption}\r\n'
            ).encode("utf-8")
        mime_type = "text/csv" if filename.lower().endswith(".csv") else "text/plain"
        body += (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="document"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        url = f"{self.base_url}/sendDocument"
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": "FreqTrade-MT5/1.0"}
        )
        try:
            with urllib.request.urlopen(req, timeout=60, context=self.ssl_context) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"ok": False, "error": str(e).replace(str(self.token), "[redacted]")}

    def get_main_keyboard(self) -> dict:
        return {
            "keyboard": [
                [{"text": "📊 Status Akun"}, {"text": "🔍 Scan Pasar"}],
                [{"text": "📋 Posisi Aktif"}, {"text": "🎯 Matriks Multi-TF"}],
                [{"text": "💰 Rekap Hari Ini"}, {"text": "📈 Audit CSV"}],
                [{"text": "🔄 Reset Risk"}, {"text": "⚠️ Log Error"}],
                [{"text": "🟢 Buka Kunci"}, {"text": "🛑 Kunci Darurat"}],
                [{"text": "🔎 Cek Kenapa Ga Entry"}, {"text": "🧹 Bersihkan Log"}],
                [{"text": "🧠 Cek Posisi AI"}, {"text": "💵 Daily Profit"}],
                [{"text": "📑 Laporan Hari Ini"}]
            ],
            "resize_keyboard": True,
            "persistent": True
        }


def _safe_md_value(value: Any) -> str:
    return str(value or "").replace("`", "'").replace("*", "").replace("_", " ").strip()


def format_executed_trade_card(setup: dict, exec_result: dict, risk_info: dict, lot: float, *, balance: Optional[float] = None) -> str:
    """Formats full-auto trade execution card."""
    sym = setup["symbol"]
    direction = setup["direction"]
    arrow = "🔵" if direction == "BUY" else "🟡"
    ticket = exec_result.get("ticket", "N/A")
    lot = exec_result.get("volume", lot)
    actual_rr = exec_result.get("risk_reward_ratio", setup.get("risk_reward_ratio"))
    rr_label = f"{actual_rr:.3f}R harga fill" if actual_rr is not None else "Tidak valid pada harga fill"
    net_rr = exec_result.get("net_risk_reward_ratio", risk_info.get("net_risk_reward_ratio"))
    if net_rr is not None:
        rr_label += f" | estimasi bersih {net_rr:.3f}R"
    risk_usc = risk_info.get("risk_usc", 0.0)
    risk_idr = risk_info.get("risk_idr", 0.0)
    rem_budget = risk_info.get("remaining_budget_usc", 100.0)
    profit_buffer = risk_info.get("profit_buffer_usc", 0.0)
    buffer_tag = f" (+{profit_buffer:.1f} Profit)" if profit_buffer > 0 else ""
    entry_px = exec_result.get("price")
    entry_str = f"{entry_px}" if entry_px is not None else f"{setup.get('entry_price', '-')}"

    ai_info = setup.get("ai_filter") if isinstance(setup.get("ai_filter"), dict) else {}
    if setup.get("strategy_mode") == "quant_trend" or bool(ai_info):
        conf = float(ai_info.get("confidence", setup.get("ai_confidence", 0.0)) or 0.0)
        quality = _safe_md_value(ai_info.get("quality") or setup.get("quality") or "Standard")
        risk_pct = float(ai_info.get("risk_pct", setup.get("ai_risk_pct", risk_info.get("risk_pct", 0.0))) or 0.0)
        sl_atr = float(ai_info.get("sl_atr_mult", setup.get("sl_atr_mult", 0.0)) or 0.0)
        tp_rr_val = ai_info.get("tp_rr", setup.get("tp_rr", actual_rr))
        tp_rr = float(tp_rr_val if tp_rr_val is not None else 0.0)
        reason = _safe_md_value(ai_info.get("reason") or setup.get("ai_reason") or "Approved")
        regime = _safe_md_value(setup.get("regime") or "TRENDING")
        side_label = "BUY/LONG" if str(direction).upper() == "BUY" else "SELL/SHORT"
        sl_val = exec_result.get("sl", setup.get("stop_price"))
        tp_val = exec_result.get("tp", setup.get("target_price"))
        acc_balance = balance if balance is not None else (
            risk_info.get("balance") if risk_info.get("balance") is not None else (
                risk_info.get("balance_usc") if risk_info.get("balance_usc") is not None else exec_result.get("balance")
            )
        )
        balance_line = (
            f"• *Balance / Sisa Kuota*: `{float(acc_balance):.2f} USC` / `{rem_budget:.2f} USC`{buffer_tag}\n"
            if acc_balance is not None else
            f"• *Balance / Sisa Kuota*: `{rem_budget:.2f} USC`{buffer_tag}\n"
        )
        ai_section = ""
        if ai_info and ai_info.get("enabled", True):
            ai_section = (
                f"🤖 *AI ANALYSIS*\n"
                f"• *Confidence* : `{conf:.1f}%`\n"
                f"• *Quality*    : `{quality}`\n"
                f"• *Risk*       : `{risk_pct:.1f}%`\n"
                f"• *SL ATR*     : `{sl_atr:.1f}`\n"
                f"• *TP RR*      : `{tp_rr:.1f}`\n"
                f"• *Reason*     : {reason}\n"
                f"{SEPARATOR}\n"
            )
        retest_line = ""
        if setup.get("trigger_time"):
            retest_line = f"• *Retest M5* · H4/M30 searah · candle `{_safe_md_value(setup['trigger_time'])}`\n"
        return (
            f"{SEPARATOR}\n"
            + ai_section +
            f"🚀 *OPEN POSITION*\n"
            f"{SEPARATOR}\n"
            f"• *Pair*       : `{sym}`\n"
            f"{retest_line}"
            f"• *Side*       : {arrow} *{side_label}*\n"
            f"• *Regime*     : `{regime}`\n"
            f"• *Quality*    : `{quality}`\n"
            f"• *Qty*        : `{lot} Lot`\n"
            f"• *Entry*      : `{entry_str}`\n"
            f"• *SL*         : `{sl_val}` (~{risk_usc} USC / Rp {int(risk_idr):,})\n"
            f"• *TP*         : `{tp_val}`\n"
            f"• *Risk*       : `{risk_pct:.1f}%`\n"
            f"• *SL ATR*     : `{sl_atr:.1f}`\n"
            f"• *TP RR*      : `{tp_rr:.1f}`\n"
            f"• *Ticket*     : `#{ticket}`\n"
            f"{balance_line}"
            f"{SEPARATOR}"
        )

    score_pct = setup.get("confluence_score_pct")
    matrix_info = setup.get("multi_tf_matrix", {})
    aligned_tfs = ", ".join(matrix_info.get("aligned_tfs", [])) if matrix_info else ""
    setup_name = str(setup.get("setup_name") or "Trend Follow")
    mtf_str = ""
    if setup_name.startswith("Swing Donchian"):
        d1_bias = setup.get("htf_bias") or aligned_tfs or "1D"
        mtf_str = f"• *Regime D1*     : `{d1_bias}`\n"
    elif score_pct is not None:
        aligned_note = f" ({aligned_tfs} Selaras)" if aligned_tfs else ""
        thresh_val = float(setup.get("threshold_pct") or 65.0)
        mtf_str = f"• *Multi-TF Score* : `{score_pct:.1f}%` (Ambang ≥ {thresh_val:.0f}%{aligned_note})\n"
    risk_tier = _safe_md_value(risk_info.get("risk_tier", setup.get("risk_tier", "")))
    tier_tag = f" [{risk_tier}]" if risk_tier and risk_tier != "Standard" else ""
    safe_setup_name = _safe_md_value(setup_name)
    entry_str = f"{entry_px}" if entry_px is not None else "-"
    return (
        f"{SEPARATOR}\n"
        f"{arrow} *ORDER DIEKSEKUSI (FULL AUTO)*\n"
        f"{SEPARATOR}\n"
        f"• *Simbol*        : `{sym}`\n"
        f"• *Arah*          : *{direction}*\n"
        f"• *Setup*         : {safe_setup_name}\n"
        f"{mtf_str}"
        f"• *Volume*        : `{lot} Lot`{tier_tag}\n"
        f"• *Harga Masuk*   : `{entry_str}`\n"
        f"• *Stop Loss*     : `{exec_result.get('sl', setup['stop_price'])}` (~{risk_usc} USC / Rp {int(risk_idr):,})\n"
        f"• *Take Profit*   : `{exec_result.get('tp', setup['target_price'])}` (RR: {rr_label})\n"
        f"• *Tiket MT5*     : `#{ticket}`\n"
        f"• *Sisa Kuota*    : `{rem_budget:.2f} USC`{buffer_tag}\n"
        f"{SEPARATOR}"
    )

def format_closed_trade_card(closed_info: dict) -> str:
    """Formats Telegram notification card when a trade closes (TP, Trailing Stop, or SL)."""
    sym = closed_info["symbol"]
    direction = closed_info["direction"]
    ticket = closed_info["ticket"]
    volume = closed_info["volume"]
    open_price = closed_info["open_price"]
    exit_price = closed_info["exit_price"]
    final_profit = closed_info["final_profit"]
    final_r = closed_info["final_r"]
    duration_min = closed_info["duration_min"]
    exit_reason = closed_info["exit_reason"]
    exit_comment = closed_info.get("exit_comment", "")
    profit_idr = int(final_profit * idr_rate())

    if exit_reason == "TAKE_PROFIT":
        header = "🎯 *TRANSAKSI SELESAI: TAKE PROFIT HIT!*"
        badge = f"🟢 *TAKE PROFIT* (`+{final_profit:.2f} USC` / ~Rp {profit_idr:,})"
    elif exit_reason == "TRAILING_STOP_PROFIT":
        header = "🛡️ *TRANSAKSI SELESAI: PROFIT TERKUNCI (TRAILING STOP)*"
        badge = f"🟢 *PROFIT TERKUNCI* (`+{final_profit:.2f} USC` / ~Rp {profit_idr:,})"
    elif exit_reason == "BREAKEVEN":
        header = "🛡️ *TRANSAKSI SELESAI: BREAKEVEN (BEP)*"
        badge = f"⚪ *BREAKEVEN* (`{final_profit:+.2f} USC`)"
    elif "CUSTOM_EXIT" in exit_reason:
        header = "⚡ *TRANSAKSI SELESAI: CUSTOM EXIT*"
        badge = f"🟡 *CUSTOM EXIT* (`{final_profit:+.2f} USC` / ~Rp {profit_idr:,})"
    elif exit_reason == "MANUAL_CLOSE":
        header = "✋ *TRANSAKSI SELESAI: MANUAL CLOSE*"
        icon = "🟢" if final_profit > 0 else ("⚪" if final_profit == 0 else "🔴")
        badge = f"{icon} *MANUAL CLOSE* (`{final_profit:+.2f} USC` / ~Rp {profit_idr:,})"
    else:
        header = "🛑 *TRANSAKSI SELESAI: STOP LOSS HIT*"
        badge = f"🔴 *STOP LOSS* (`{final_profit:.2f} USC` / ~Rp {abs(profit_idr):,})"

    grade = closed_info.get("exit_grade")
    eff_pct = closed_info.get("exit_efficiency_pct")
    left_r = closed_info.get("left_on_table_r")
    eff_line = ""
    if grade:
        left_str = f" (Sisa `+{float(left_r):.2f}R` di meja)" if left_r not in ("", None) and float(left_r) > 0 else ""
        if eff_pct not in ("", None):
            eff_line = f"• *Efisiensi Exit*: `{float(eff_pct):.1f}%` [{grade}]{left_str}\n"
        elif grade == "DEFENSIVE":
            eff_line = f"• *Efisiensi Exit*: `[DEFENSIVE]`{left_str}\n"
    diagnosis_text = {
        "NOISE_STOP": "SL kena noise <10 menit (SL terlalu sempit / entry terlalu dekat)",
        "REVERSAL_AFTER_PROFIT": "Sempat profit ≥0.3R lalu berbalik ke SL",
        "NEVER_WORKED": "Tidak pernah profit (arah entry salah)",
        "SLOW_BLEED": "Turun perlahan >60 menit",
        "GAVE_BACK_PARTIAL": "TP1 sudah diamankan, sisa posisi kena SL",
        "LATE_ENTRY": "Profit kecil lalu SL (entry di ujung gerakan)",
    }.get(closed_info.get("loss_diagnosis") or "")
    if diagnosis_text:
        eff_line += f"• *Diagnosa*      : `{closed_info['loss_diagnosis']}` – {diagnosis_text}\n"
    return (
        f"{SEPARATOR}\n"
        f"{header}\n"
        f"{SEPARATOR}\n"
        f"• *Simbol*        : `{sym}` ({direction})\n"
        f"• *Volume*        : `{volume} Lot`\n"
        f"• *Hasil Akhir*   : {badge}\n"
        f"• *Capaian R harga*: `{final_r:+.2f}R`\n"
        + (f"• *Puncak Cuan (MFE)*: `+{float(mfe_r):.2f}R` (Menit ke-{float(mfe_min):.1f}){' (TP1 Diamankan)' if closed_info.get('partial_tp_hit') else ''}\n"
           f"• *Max Drawdown (MAE)*: `{float(closed_info.get('mae_r') or 0.0):.2f}R` (Menit ke-{float(closed_info.get('mae_minutes') or 0.0):.1f})\n"
           if (mfe_r := closed_info.get("mfe_r")) is not None and (mfe_min := closed_info.get("mfe_minutes")) is not None and float(mfe_r) > 0 else "")
        + eff_line
        + f"• *Durasi Trade*  : `{duration_min:.1f} Menit`\n"
        f"• *Harga Masuk*   : `{open_price}`\n"
        f"• *Harga Keluar*  : `{exit_price}`\n"
        f"• *Tiket MT5*     : `#{ticket}`\n"
        f"• *Keterangan*    : `{_safe_md_value(exit_comment)}`\n"
        f"{SEPARATOR}"
    )


def format_daily_risk_basis(risk: dict) -> str:
    daily_pnl = (risk.get("risk_pnl_usc") if risk.get("risk_basis_available")
                 else risk.get("daily_pnl_usc", risk.get("total_pnl_usc")))
    if daily_pnl is None or not risk.get("pnl_data_available", True):
        return "Tidak terverifikasi; entry diblokir"
    return f"{daily_pnl:+.2f} USC"


def format_control_basis(risk: dict) -> str:
    if risk.get("risk_accounting_basis") == "flat_cash_recovery":
        return "Jendela baru saat akun flat"
    if risk.get("risk_accounting_basis") == "continuous_equity" or risk.get("daily_baseline_status") == "continuous_overnight":
        return "Equity Kontinu 24/7"
    if risk.get("daily_baseline_available"):
        return "Equity sejak tengah malam"
    return "Belum terverifikasi"


def entry_readiness(risk: dict, config: dict):
    status = "HALTED" if risk.get("halted") else "ACTIVE"
    if not risk.get("data_available", True) and not risk.get("halted"):
        status = "ENTRY DIBLOKIR"
    try:
        states = cost_readiness(config)
        ready = sum(state["ready"] for state in states.values())
        label = f"{ready}/{len(states)} simbol lengkap"
        if ready < len(states) and not risk.get("halted") and risk.get("data_available", True):
            status = "ENTRY TERBATAS" if ready else "ENTRY DIBLOKIR"
    except (ValueError, TypeError):
        label = "Konfigurasi biaya tidak valid"
        if not risk.get("halted"):
            status = "ENTRY DIBLOKIR"
    return status, label


def format_midnight_baseline(risk: dict) -> str:
    if risk.get("daily_baseline_status") == "continuous_overnight":
        return "Kontinu 24/7 (Otomatis)"
    value = risk.get("day_start_floating_usc")
    if not risk.get("daily_baseline_available") or value is None:
        return "Belum terverifikasi"
    basis = "statement" if risk.get("daily_baseline_status") == "imported_midnight" else "flat"
    return f"{value:+.2f} USC ({basis})"


def handle_status_command(bot: TelegramBot):
    acc = get_account_summary()
    risk = sync_risk_status()
    cfg = load_config()
    max_loss = float(cfg.get("max_daily_loss_usc", 100.0))
    open_pos = get_open_positions(magics=[cfg.get("mt5", {}).get("magic", 777888), 959595])

    entry_status, costs_label = entry_readiness(risk, cfg)
    status_icon = {"ACTIVE": "🟢", "HALTED": "🛑"}.get(entry_status, "⚠️") + " " + entry_status
    base_loss = risk.get("base_daily_loss_usc", max_loss)
    zone = cfg.get("daily_timezone", "Asia/Jakarta")
    reserved = risk.get("reserved_risk_usc", 0.0)
    reserved_text = f"{reserved:.2f} USC" if reserved is not None else "Tidak tersedia"
    available = risk.get("available_entry_budget_usc", risk.get("remaining_budget_usc", 0.0))
    profit_buffer = risk.get("profit_buffer_usc", 0.0)
    effective_limit = risk.get("effective_daily_loss_limit_usc", base_loss + profit_buffer)
    rem_quota = risk.get("remaining_budget_usc", base_loss + risk["total_pnl_usc"])
    buffer_str = f" (+{profit_buffer:.2f} Profit Buffer)" if profit_buffer > 0 else ""
    rate = idr_rate()
    env_str = get_runner_environment()
    warning_header = ""
    if "LAPTOP" in env_str:
        warning_header = (
            f"⚠️ *PERINGATAN: RUNNING DI LAPTOP LOKAL (BUKAN VPS)!*\n"
            f"{SEPARATOR}\n"
        )
    version = cfg.get("version", "")
    loss_cd_min = int(cfg.get("loss_cooldown_sec", 900)) // 60

    ai_budget_line = ""
    try:
        from sal_trade.ai_filter import get_daily_ai_budget_status
        ai_b = get_daily_ai_budget_status(cfg)
        if ai_b.get("max_daily_cost_idr", 0.0) > 0:
            ai_day = ai_b.get("budget_day_utc") or ai_b.get("day") or "UTC"
            ai_budget_line = f"• *Biaya AI ({ai_day} UTC)*: `Rp {ai_b['cost_idr']:.2f} / Rp {ai_b['max_daily_cost_idr']:.0f}` (`{ai_b['count']}` call)\n"
    except Exception:
        ai_budget_line = ""

    profit_lock_line = ""
    lock_cfg = cfg.get("daily_profit_lock") or {}
    if lock_cfg.get("enabled", False) or risk.get("profit_lock_floor_usc") is not None:
        floor_v = risk.get("profit_lock_floor_usc")
        peak_v = float(risk.get("daily_peak_pnl_usc") or 0.0)
        if floor_v is not None:
            profit_lock_line = f"• *Kunci Profit Harian*: 🔒 Lantai `+{float(floor_v):.2f} USC` (Puncak `+{peak_v:.2f} USC`)\n"
        else:
            tiers = lock_cfg.get("tiers") or []
            tier_str = " / ".join(
                f"+{float(t['trigger_usc']):g}→+{float(t['lock_floor_usc']):g}"
                for t in tiers if isinstance(t, dict) and "trigger_usc" in t and "lock_floor_usc" in t
            ) or "+60→+30 / +90→+65"
            profit_lock_line = f"• *Kunci Profit Harian*: ⏳ `{tier_str} USC` (Puncak `+{peak_v:.2f} USC`)\n"

    auto_exec_line = "🟢 FULL-AUTO AKTIF" if cfg.get("auto_execution", True) else "⏸️ MONITOR ONLY (OFF)"
    text = (
        f"{SEPARATOR}\n"
        + warning_header +
        f"📊 *TELEMETRI FREQTRADE MT5{' v' + version if version else ''}*\n"
        f"{SEPARATOR}\n"
        f"• *Status Engine* : {status_icon}\n"
        f"• *Auto BUY/SELL* : {auto_exec_line}\n"
        f"• *Biaya entry*   : {costs_label}\n"
        + ai_budget_line +
        profit_lock_line +
        f"• *Host Runner*   : *{env_str}*\n"
        f"• *Akun / Server* : `{acc.get('login')}` ({acc.get('server')})\n"
        f"• *Saldo (USC)*   : `{float(acc.get('balance') or 0.0):.2f} USC` (~Rp {int(float(acc.get('balance') or 0.0)*rate):,})\n"
        f"• *Equity (USC)*  : `{float(acc.get('equity') or 0.0):.2f} USC`\n"
        f"• *Margin Bebas*  : `{float(acc.get('free_margin') or 0.0):.2f} USC`\n"
        f"🛡️ *PEMANTAUAN RISIKO DINAMIS*\n"
        f"• *Batas Dasar*   : `{base_loss:.2f} USC` (~Rp {int(base_loss*rate):,})\n"
        f"• *Profit Buffer* : `+{profit_buffer:.2f} USC` (Kredit risiko terverifikasi)\n"
        f"• *Kapasitas Max* : `{effective_limit:.2f} USC`{buffer_str}\n"
        f"• *Periode Harian*: {zone}\n"
        f"• *Basis kontrol risiko*: {format_control_basis(risk)}\n"
        f"• *Floating awal hari*: `{format_midnight_baseline(risk)}`\n"
        f"• *PnL kontrol risiko*: `{format_daily_risk_basis(risk)}`\n"
        f"  └ Kas terealisasi: `{risk['realized_pnl_usc']:+.2f}` | Floating total: `{risk['floating_pnl_usc']:+.2f}`\n"
        f"• *Sisa Batas Rugi*: `{rem_quota:.2f} USC` (~Rp {int(rem_quota*rate):,})\n"
        f"• *Risiko hingga SL*: {reserved_text} | Sisa entry: {available:.2f} USC\n"
        + (f"• *Jeda setelah SL*: {loss_cd_min} menit per simbol\n" if loss_cd_min > 0 else "") +
        f"• *Posisi Aktif*  : `{len(open_pos)} / {cfg.get('max_open_trades', 10)}`\n"
        f"{SEPARATOR}"
    )
    bot.send_message(text, reply_markup=bot.get_main_keyboard())


def handle_positions_command(bot: TelegramBot):
    cfg = load_config()
    magics = [cfg.get("mt5", {}).get("magic", 777888), 959595]
    positions = get_open_positions(magics=magics)

    if not positions:
        bot.send_message("ℹ️ *Tidak ada posisi terbuka saat ini.*", reply_markup=bot.get_main_keyboard())
        return

    # 1. Summary Header
    total_pnl = sum(p["profit"] for p in positions)
    pnl_sign = "🟢" if total_pnl >= 0 else "🔴"
    rate = idr_rate()
    total_idr = int(total_pnl * rate)
    max_trades = cfg.get("max_open_trades", 10)
    header_card = (
        f"{SEPARATOR}\n"
        f"📋 *RINGKASAN POSISI TERBUKA ({len(positions)}/{max_trades})*\n"
        f"{SEPARATOR}\n"
        f"• *Total Floating*: {pnl_sign} `{total_pnl:+.2f} USC` (~Rp {total_idr:,})\n"
        f"{SEPARATOR}"
    )
    header_markup = {
        "inline_keyboard": [
            [{"text": "🚨 Tutup Semua Posisi", "callback_data": "close_all_positions"}]
        ]
    }
    bot.send_message(header_card, reply_markup=header_markup)

    # 2. Individual Cards
    for p in positions:
        pnl_usc = p["profit"]
        pnl_icon = "🟢" if pnl_usc >= 0 else "🔴"
        direction_icon = "🔵" if p["direction"] == "BUY" else "🟡"
        pnl_idr = int(pnl_usc * rate)
        pnl_str = f"{pnl_icon} +{pnl_usc:.2f} USC (+Rp {pnl_idr:,})" if pnl_usc >= 0 else f"{pnl_icon} {pnl_usc:.2f} USC (-Rp {abs(pnl_idr):,})"

        card = (
            f"{SEPARATOR}\n"
            f"{pnl_icon} *POSISI AKTIF #{p['ticket']}*\n"
            f"{SEPARATOR}\n"
            f"• *Simbol*     : `{p['symbol']}` ({direction_icon} {p['direction']})\n"
            f"• *Volume*     : `{p['volume']} Lot`\n"
            f"• *Harga Buka* : `{p['price_open']:.5f}`\n"
            f"• *Harga Live* : `{p['price_current']:.5f}`\n"
            f"• *SL / TP*    : `{p['sl']:.5f}` / `{p['tp']:.5f}`\n"
            f"• *Floating*   : *{pnl_str}*\n"
            f"{SEPARATOR}"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🛡️ Geser BEP", "callback_data": f"bep_{p['ticket']}"},
                    {"text": "❌ Tutup Posisi", "callback_data": f"close_{p['ticket']}"}
                ]
            ]
        }
        bot.send_message(card, reply_markup=markup)

def handle_callback_query(bot: TelegramBot, cb: dict):
    if not bot.is_authorized(cb):
        return
    data = cb.get("data", "")
    if data == "close_all_positions":
        # Must be handled before the generic "close_<ticket>" branch, which would
        # otherwise try int("all_positions") and reject the button.
        res = emergency_lockdown(manual=True)
        closed_count = res.get("closed_count", 0)
        errors = res.get("errors", [])
        bot.answer_callback(cb["id"], f"🚨 {closed_count} posisi ditutup penuh. {len(errors)} kendala.", show_alert=True)
        msg_id = cb.get("message", {}).get("message_id")
        if msg_id:
            bot.edit_message(msg_id, f"🚨 *HASIL TUTUP SEMUA POSISI*\n• Ditutup penuh: `{closed_count}`\n"
                                     f"• Kendala: `{len(errors)}`\n"
                                     f"• Kunci darurat aktif. Ketik /resume untuk membuka kembali.")
        return
    reset_action, _, nonce = data.partition(":")
    if reset_action in ("risk_reset_confirm", "risk_reset_cancel"):
        pending = bot.pending_risk_reset
        if not pending or nonce != pending[0] or time.monotonic() >= pending[1]:
            bot.answer_callback(cb["id"], "Konfirmasi kedaluwarsa. Buka Reset Risk lagi.", show_alert=True)
            return
        bot.pending_risk_reset = None
        bot.answer_callback(cb["id"])
        msg_id = cb.get("message", {}).get("message_id")
        if reset_action == "risk_reset_cancel":
            if msg_id:
                bot.edit_message(msg_id, "Reset penuh dibatalkan. Rugi harian tetap dihitung.")
            return
        if msg_id:
            bot.edit_message(msg_id, "Reset penuh dikonfirmasi.")
        handle_reset_risk_command(bot, wipe_loss=True)
        return
    if data.startswith(("bep_", "close_")):
        try:
            ticket = int(data.split("_", 1)[1])
        except (ValueError, IndexError):
            bot.answer_callback(cb["id"], "Tiket tidak valid", show_alert=True)
            return
        cfg = load_config()
        try:
            positions = get_open_positions(magics=[cfg.get("mt5", {}).get("magic", 777888), 959595])
        except Exception:
            bot.answer_callback(cb["id"], "MT5 belum terhubung", show_alert=True)
            return
        if not any(p["ticket"] == ticket for p in positions):
            bot.answer_callback(cb["id"], "Posisi bot tidak ditemukan", show_alert=True)
            return
    cb_id = cb["id"]
    data = cb.get("data", "")
    msg = cb.get("message", {})
    msg_id = msg.get("message_id")

    if data.startswith("bep_"):
        ticket = int(data.replace("bep_", ""))
        res = modify_position_bep(ticket)
        if res.get("success"):
            bot.answer_callback(cb_id, f"✅ Stop Loss #{ticket} berhasil digeser ke BEP ({res['new_sl']})!", show_alert=True)
            if msg_id:
                bot.edit_message(msg_id, f"🛡️ *Posisi #{ticket} ({res['symbol']}) telah diamankan ke BEP pada {res['new_sl']}!*")
        else:
            bot.answer_callback(cb_id, f"❌ Gagal BEP: {res.get('error')}", show_alert=True)

    elif data.startswith("close_"):
        ticket = int(data.replace("close_", ""))
        res = close_position_by_ticket(ticket)
        if res.get("success") and res.get("partial_fill"):
            bot.answer_callback(cb_id, f"⚠️ Posisi #{ticket} ditutup sebagian. Sisa {res['remaining_volume']:g} lot.",
                                show_alert=True)
        elif res.get("success"):
            bot.answer_callback(cb_id, f"✅ Posisi #{ticket} berhasil ditutup pada {res['price']:.5f}!", show_alert=True)
            if msg_id:
                bot.edit_message(msg_id, f"❌ *Posisi #{ticket} ({res['symbol']}) telah ditutup pada harga {res['price']:.5f}*")
        else:
            bot.answer_callback(cb_id, f"❌ Gagal Tutup: {res.get('error')}", show_alert=True)
    else:
        bot.answer_callback(cb_id)


def handle_audit_command(bot: TelegramBot):
    """Send position telemetry and entry decisions independently."""
    from sal_trade.decision_report import read_decision_report
    from sal_trade.telemetry_logger import SIGNAL_LOG_PATH
    _send_snapshot_audit(bot)
    try:
        report = read_decision_report(SIGNAL_LOG_PATH)
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        bot.send_message("Log keputusan entry belum bisa dibaca. Berkas dapat diperiksa terpisah.",
                         parse_mode=None)
    else:
        lines = [
            "🧭 Keputusan Entry Tercatat",
            (
                f"{report['recorded_candles']} ID · "
                f"{report.get('final_count', report['recorded_candles'])} final · "
                f"{report.get('data_wait_only', 0)} tunggu data · "
                f"{report.get('unresolved_pending', report['pending'])} pending"
            ),
        ]
        lines.extend(f"• {reason} · {count} candle" for reason, count in report["reasons"].most_common(5))
        lines.extend(f"• {reason} · {count} catatan operasional"
                     for reason, count in report["runner_events"].most_common(5))
        bot.send_message("\n".join(lines), parse_mode=None)
    _send_signal_attachments(bot)


def _send_snapshot_audit(bot):
    from sal_trade.telemetry_logger import CSV_PATH, _CSV_LOCK
    if not os.path.exists(CSV_PATH):
        bot.send_message("ℹ️ *Belum ada data rekaman audit CSV.*", reply_markup=bot.get_main_keyboard())
        return
    try:
        import pandas as pd
        with _CSV_LOCK:
            df = pd.read_csv(CSV_PATH)
        if len(df) == 0:
            bot.send_message("ℹ️ *File CSV audit masih kosong.*", reply_markup=bot.get_main_keyboard())
            return

        total_entries = df.loc[df["event_type"].isin(["ENTRY", "RECOVERED_POSITION"]), "ticket"].nunique()
        total_exits = len(df[df["event_type"] == "EXIT"])
        total_snapshots = len(df[df["event_type"].str.startswith("SNAPSHOT", na=False)])

        recent_rows = df.tail(6)
        recent_summary = []
        for _, r in recent_rows.iterrows():
            pnl_str = f"{r['profit_usc']:+.2f} USC"
            recent_summary.append(f"• `{r['event_type']:<12}` | #{r['ticket']} | {pnl_str} ({r['r_multiple']:+.2f}R)")

        env_str = get_runner_environment()
        audit_card = (
            f"{SEPARATOR}\n"
            f"📈 *AUDIT TELEMETRI TRANSAKSI (CSV)*\n"
            f"{SEPARATOR}\n"
            f"• *Host Runner*          : *{env_str}*\n"
            f"• *Total Posisi Tercatat*: {total_entries}\n"
            f"• *Snapshot 5-Menit*     : {total_snapshots} rekaman\n"
            f"• *Posisi Selesai (Exit)*: {total_exits}\n"
            f"• *Lokasi Berkas CSV*    : `sal_trade/trade_snapshots.csv`\n"
            f"{SEPARATOR}\n"
            f"*Catatan Perjalanan Posisi Terkini:*\n"
            + "\n".join(recent_summary) + "\n"
            f"{SEPARATOR}\n"
            f"ℹ️ R, MFE dan MAE berbasis jarak harga. PnL EXIT bersih mencakup biaya; snapshot floating belum mencakup seluruh biaya penutupan."
        )
        bot.send_message(audit_card, reply_markup=bot.get_main_keyboard())
        bot.send_document(CSV_PATH, caption="📊 Unduh Berkas CSV: Rekaman Snapshot 5-Menit Transaksi MT5")
    except Exception as e:
        bot.send_message(f"❌ Gagal membaca CSV audit: {e}", reply_markup=bot.get_main_keyboard(), parse_mode=None)


def _send_signal_attachments(bot):
    from sal_trade.telemetry_logger import SIGNAL_LOG_PATH
    from sal_trade.signal_features import FEATURES_PATH, OUTCOMES_PATH
    horizon = int((load_config().get("signal_logging") or {}).get("horizon_minutes", 60))
    for path, caption in ((SIGNAL_LOG_PATH, "🧭 Log keputusan sinyal (signal_decisions.csv)"),
                          (FEATURES_PATH, "🧬 Fitur semua sinyal (signal_features.csv)"),
                          (OUTCOMES_PATH, f"🎯 Hasil shadow {horizon} menit (signal_outcomes.csv)")):
        try:
            if os.path.getsize(path) > 0:
                bot.send_document(path, caption=caption)
        except OSError:
            continue


def handle_matrix_command(bot: TelegramBot):
    """Generates visual live trend/breakout matrix across all watched assets."""
    cfg = load_config()
    symbols = cfg.get("watched_symbols", [])
    thresh = float(cfg.get("confluence_threshold_pct", 65.0))
    matrix_lines = []

    if cfg.get("strategy_mode") == "swing_donchian":
        from sal_trade.mt5_client import get_ohlcv
        from sal_trade.strategy import evaluate_market_setup
        tf = cfg.get("timeframe", "1h")
        sd_cfg = cfg.get("swing_donchian") or {}
        dc_period = int(sd_cfg.get("channel_period", 40))
        for s in symbols:
            df = get_ohlcv(s, timeframe=tf, count=250, closed_only=True)
            multi_tf = get_multi_timeframe_ohlcv(s, timeframes=["1d"], closed_only=True)
            quote = get_current_quote(s)
            if df is None or not quote:
                matrix_lines.append(f"• `{s:<8}` : ⚠️ *Data belum tersedia*")
                continue
            setup = evaluate_market_setup(
                s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                multi_tf_dfs=multi_tf, config=cfg, query_broker=False
            )
            d1_bias = setup.get("htf_bias", "NEUTRAL")
            dc_hi, dc_lo = setup.get("dc_high"), setup.get("dc_low")
            c = setup.get("close", setup.get("entry_price", 0.0))
            if setup.get("has_setup"):
                icon = "🔵" if setup["direction"] == "BUY" else "🟡"
                matrix_lines.append(f"• `{s:<8}` : {icon} *{setup['direction']} BREAKOUT!* (D1 `{d1_bias}`)")
            else:
                icon = "🟢" if d1_bias == "BULLISH" else ("🔴" if d1_bias == "BEARISH" else "🟡")
                rng_txt = f" | `L {dc_lo}`..`H {dc_hi}`" if (dc_hi is not None and dc_lo is not None) else ""
                matrix_lines.append(f"• `{s:<8}` : {icon} D1 `{d1_bias:<7}` | `{c}`{rng_txt}")
        card = (
            f"{SEPARATOR}\n"
            f"🎯 *MATRIKS REGIME D1 & DONCHIAN-{dc_period} ({tf.upper()})*\n"
            f"{SEPARATOR}\n"
            f"• *Filter Makro* : D1 EMA20 vs EMA50\n"
            f"• *Pemicu Entry* : Close {tf.upper()} tembus High/Low {dc_period} bar\n"
            f"{SEPARATOR}\n"
            + "\n".join(matrix_lines) + "\n"
            f"{SEPARATOR}\n"
            f"ℹ️ Order otomatis BUY saat D1 BULLISH + tembus High-{dc_period}; SELL saat D1 BEARISH + tembus Low-{dc_period}."
        )
        bot.send_message(card, reply_markup=bot.get_main_keyboard())
        return

    if cfg.get("strategy_mode") == "quant_trend":
        from sal_trade import retest
        from sal_trade.mt5_client import get_ohlcv
        from sal_trade.strategy import (
            calculate_ema, calculate_rsi, calculate_atr, evaluate_market_setup
        )
        use_retest = retest.enabled(cfg)
        tf = cfg.get("timeframe", "15m")
        qt_cfg = cfg.get("quant_trend") or {}
        ema_fast_p = int(qt_cfg.get("ema_fast", 20))
        ema_slow_p = int(qt_cfg.get("ema_slow", 50))
        rsi_p = int(qt_cfg.get("rsi_period", 14))
        atr_p = int(qt_cfg.get("atr_period", 14))
        min_ts = float(qt_cfg.get("min_trend_strength", 0.5))
        offline_cfg = dict(cfg, ai_filter={"openai": {"enabled": False}, "gemini": {"enabled": False}})

        def _ema_trend_tag(df_tf):
            if df_tf is None or len(df_tf) < ema_slow_p or ema_fast_p >= ema_slow_p:
                return "⚪ N/A"
            ef = float(calculate_ema(df_tf["close"], ema_fast_p).iloc[-1])
            es = float(calculate_ema(df_tf["close"], ema_slow_p).iloc[-1])
            if not (math.isfinite(ef) and math.isfinite(es)):
                return "⚪ N/A"
            if ef > es:
                return "🟢 BULL"
            if ef < es:
                return "🔴 BEAR"
            return "🟡 FLAT"

        for s in symbols:
            df = get_ohlcv(s, timeframe=tf, count=250, closed_only=True)
            multi_tf = get_multi_timeframe_ohlcv(s, timeframes=retest.timeframes(cfg), closed_only=True)
            quote = get_current_quote(s)
            if df is None or getattr(df, "empty", False) or not quote:
                matrix_lines.append(f"• `{s:<8}` : ⚠️ *Data belum tersedia*")
                continue
            setup = evaluate_market_setup(
                s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                multi_tf_dfs=multi_tf, config=offline_cfg, query_broker=False, run_ai_filter=False,
                as_of=datetime.now(timezone.utc),
            )
            raw_ef = setup.get("ema_fast") if setup.get("ema_fast") is not None else (setup.get("ema_20") if ema_fast_p == 20 else None)
            raw_es = setup.get("ema_slow") if setup.get("ema_slow") is not None else (setup.get("ema_50") if ema_slow_p == 50 else None)
            ef_val = float(raw_ef if raw_ef is not None else calculate_ema(df["close"], ema_fast_p).iloc[-1])
            es_val = float(raw_es if raw_es is not None else calculate_ema(df["close"], ema_slow_p).iloc[-1])
            atr_val = float(setup["atr"]) if setup.get("atr") is not None else (
                float(calculate_atr(df, atr_p).iloc[-1]) if len(df) >= atr_p else 0.0
            )
            if not math.isfinite(atr_val):
                atr_val = 0.0
            rsi_val = float(setup.get("rsi") if setup.get("rsi") is not None else calculate_rsi(df["close"], rsi_p).iloc[-1])
            if not math.isfinite(rsi_val):
                rsi_val = 50.0
            rvol_raw = setup.get("rvol_raw", setup.get("volume_ratio", setup.get("rvol")))
            rvol_text = f"{float(rvol_raw):.6f}x" if rvol_raw is not None and math.isfinite(float(rvol_raw)) else "N/A"
            ts_val = float(setup.get("trend_strength") if setup.get("trend_strength") is not None else (abs(ef_val - es_val) / atr_val if atr_val > 0 else 0.0))
            regime = _safe_md_value(setup.get("regime") or ("TRENDING" if ts_val >= min_ts else "SIDEWAYS"))
            reg_icon = "🟢" if regime == "TRENDING" else "🟡"

            trend_frames = ("4h", "30m", "15m") if use_retest else ("5m", "15m", "1h")
            trend_line = " · ".join(
                f"`{name}` {_ema_trend_tag(df if name == '15m' else (multi_tf or {}).get(name))}"
                for name in trend_frames
            )
            reaction = ""
            if use_retest:
                status = "Retest valid · perlu AI dan cek risiko" if setup.get("has_setup") else setup.get("reason", "Tunggu")
                reaction = f"  ├ *M5* · {_safe_md_value(status)}\n"
            sig_tag = f" | 🚀 *{setup['direction']}*" if setup.get("has_setup") else ""
            matrix_lines.append(
                f"• `{s:<8}` : {reg_icon} *Regime: {regime}*{sig_tag}\n"
                f"  ├ *EMA{ema_fast_p}/{ema_slow_p}* · {trend_line}\n"
                f"{reaction}"
                f"  └ *Metrics*   : TS `{ts_val:.2f}` · RVOL `{rvol_text}` · RSI `{rsi_val:.1f}`"
            )

        oa_cfg = ((cfg.get("ai_filter") or {}).get("openai") or {})
        oa_conf = float(oa_cfg.get("min_confidence", 75.0))
        oa_state = f"ON (min {oa_conf:.0f}%)" if oa_cfg.get("enabled", False) else "OFF"
        frame_title = "H4 / M30 / M15 / M5" if use_retest else "5M / 15M / 1H"
        requirements = ("H4 dan M30 searah · M15 lolos tren, RSI dan RVOL · retest EMA 8/21/55 M5 · AI dan risiko"
                        if use_retest else "Tren M15, RSI, RVOL, AI dan risiko harus lolos.")
        card = (
            f"{SEPARATOR}\n"
            f"🎯 *MATRIKS QUANT TREND ({frame_title})*\n"
            f"{SEPARATOR}\n"
            f"• *Struktur*  : EMA{ema_fast_p}/{ema_slow_p} · Trend Strength ≥ `{min_ts:.2f}`\n"
            f"• *AI Filter* : OpenAI `{oa_state}` · Gemini `disabled`\n"
            f"{SEPARATOR}\n"
            + "\n".join(matrix_lines) + "\n"
            f"{SEPARATOR}\n"
            f"ℹ️ {requirements}"
        )
        bot.send_message(card, reply_markup=bot.get_main_keyboard())
        return

    for s in symbols:
        multi_tf = get_multi_timeframe_ohlcv(s, closed_only=True)
        # Evaluate BUY and SELL confluence
        res_buy = calculate_multi_tf_matrix(multi_tf, "BUY", threshold_pct=thresh)
        res_sell = calculate_multi_tf_matrix(multi_tf, "SELL", threshold_pct=thresh)
        
        score_buy = res_buy["confluence_score_pct"]
        score_sell = res_sell["confluence_score_pct"]

        if not res_buy.get("data_complete", True) or not res_sell.get("data_complete", True):
            missing = ", ".join(res_buy.get("invalid_tfs", []))
            matrix_lines.append(f"• `{s:<8}` : ⚠️ *WAIT* (Data TF tidak lengkap: {missing})")
        elif res_buy.get("passes_threshold", score_buy >= thresh):
            aligned_str = ", ".join(res_buy["aligned_tfs"][:3])
            matrix_lines.append(f"• `{s:<8}` : 🔵 *BUY  {score_buy:.0f}%* ({aligned_str})")
        elif res_sell.get("passes_threshold", score_sell >= thresh):
            aligned_str = ", ".join(res_sell["aligned_tfs"][:3])
            matrix_lines.append(f"• `{s:<8}` : 🟡 *SELL {score_sell:.0f}%* ({aligned_str})")
        else:
            best_score = max(score_buy, score_sell)
            best_dir = "Buy" if score_buy >= score_sell else "Sell"
            opp_list = res_buy["opposing_tfs"] if score_buy >= score_sell else res_sell["opposing_tfs"]
            opp_note = f" (Lawan: {', '.join(opp_list[:2])})" if opp_list else ""
            matrix_lines.append(f"• `{s:<8}` : 🟡 *WAIT {best_score:.0f}%* ({best_dir}{opp_note})")

    card = (
        f"{SEPARATOR}\n"
        f"🎯 *MATRIKS KONFLUENSI MULTI-TIMEFRAME*\n"
        f"{SEPARATOR}\n"
        f"• *Bobot 5 TF*      : M5(15%) · M15(25%) · M30(20%) · H1(25%) · H4(15%)\n"
        f"• *Ambang Eksekusi* : `≥ {thresh:.1f}%` Confluence Score\n"
        f"{SEPARATOR}\n"
        + "\n".join(matrix_lines) + "\n"
        f"{SEPARATOR}\n"
        f"ℹ️ Order otomatis hanya dieksekusi jika skor konfluensi ≥ {thresh:.0f}% dan bebas benturan tren H1/M15."
    )
    bot.send_message(card, reply_markup=bot.get_main_keyboard())


def handle_recap_command(bot: TelegramBot):
    """Displays comprehensive daily performance recap and profit cushion telemetry."""
    cfg = load_config()
    summary = get_today_deals_summary(magics=bot_magics(cfg))
    risk = sync_risk_status()
    env_str = get_runner_environment()

    pf = summary["profit_factor"]
    pf_text = f"{pf:.2f}" if pf is not None else ("∞" if summary["gross_profit"] > 0 else "—")
    win_rate = f"{summary['win_rate_pct']:.1f}%" if summary["total_trades"] else "—"
    pnl_val = summary["realized_pnl"]
    pnl_sign = "🟢" if pnl_val > 0 else ("🔴" if pnl_val < 0 else "⚪")
    rate = idr_rate()
    closed = summary.get("closed_trade_pnl")
    closed_text = f"{closed:+.2f} USC" if closed is not None else "—"
    floating = risk.get("floating_pnl_usc") if risk.get("pnl_data_available", True) else None
    floating_text = f"{floating:+.2f} USC" if floating is not None else "—"
    unclassified = _unclassified_note(summary)

    card = (
        f"{SEPARATOR}\n"
        f"💰 *REKAPITULASI KINERJA HARI INI*\n"
        f"{SEPARATOR}\n"
        f"• *Host Runner*       : *{env_str}*\n"
        f"• *Posisi baru*      : `{summary.get('opened_positions', '—')}`\n"
        f"• *Deal tutup parsial* : `{summary.get('partial_close_deals', '—')}`\n"
        f"• *Posisi selesai*   : `{summary['total_trades']}`\n"
        f"• *Tingkat Menang*   : *{win_rate}* ({summary['wins']}W / {summary['losses']}L / {summary['breakeven']}BE)\n"
        f"• *Kas bersih hari ini* : {pnl_sign} `{pnl_val:+.2f} USC` (~Rp {int(pnl_val * rate):,})\n"
        f"• *Hasil posisi selesai* : `{closed_text}`\n"
        f"• *Floating sekarang* : `{floating_text}`\n"
        f"• *Gross Profit*      : `+{summary['gross_profit']:.2f} USC`\n"
        f"• *Gross Loss*        : `-{summary['gross_loss']:.2f} USC`\n"
        f"• *Profit Factor*     : `{pf_text}`\n"
        f"{unclassified}"
        f"{SEPARATOR}\n"
        f"🛡️ *KAPASITAS RISIKO DINAMIS*\n"
        f"• *Batas Dasar*       : `{risk['base_daily_loss_usc']:.2f} USC` (~Rp {int(risk['base_daily_loss_usc'] * rate):,})\n"
        f"• *Basis kontrol risiko*: {format_control_basis(risk)}\n"
        f"• *PnL kontrol risiko*: `{format_daily_risk_basis(risk)}`\n"
        f"• *Floating awal hari*: `{format_midnight_baseline(risk)}`\n"
        f"• *Buffer Profit*     : `+{risk['profit_buffer_usc']:.2f} USC` (Kredit terverifikasi)\n"
        f"• *Kapasitas Total*   : `{risk['effective_daily_loss_limit_usc']:.2f} USC`\n"
        f"• *Sisa Batas Rugi*   : `{risk['remaining_budget_usc']:.2f} USC` (~Rp {int(risk['remaining_budget_usc'] * rate):,})\n"
        f"{SEPARATOR}"
    )
    bot.send_message(card, reply_markup=bot.get_main_keyboard())



def handle_reset_risk_command(bot: TelegramBot, wipe_loss: bool = False):
    """/resume & 🟢 Buka Kunci (wipe_loss=False): unlock, daily loss keeps counting.
    Confirmed /reset (wipe_loss=True): also forgives today's realized loss."""
    state = reset_daily_risk(offset_loss=wipe_loss)
    status, _ = entry_readiness(state, load_config())
    note = ("Reset penuh: rugi terealisasi hari ini tidak lagi dihitung."
            if wipe_loss else
            "Buka kunci tidak menghapus kerugian harian; jika batas rugi masih habis, bot terkunci lagi.")
    bot.send_message(
        f"Status risiko: {status}. Basis: {format_control_basis(state)}. "
        f"PnL kontrol risiko {format_daily_risk_basis(state)}. "
        f"Sisa batas rugi {state.get('remaining_budget_usc', 0):.2f} USC. "
        + note,
        reply_markup=bot.get_main_keyboard())


def request_full_risk_reset(bot: TelegramBot):
    """/reset & 🔄 Reset Risk: asks for inline confirmation before wiping today's loss."""
    nonce = secrets.token_urlsafe(12)
    bot.pending_risk_reset = (nonce, time.monotonic() + RISK_RESET_CONFIRM_SEC)
    bot.send_message(
        "⚠️ *Reset penuh* akan menghapus rugi terealisasi hari ini dari perhitungan "
        "batas rugi harian (anggaran kembali penuh).\n"
        "Untuk sekadar membuka kunci tanpa menghapus rugi, pakai 🟢 Buka Kunci.",
        reply_markup={"inline_keyboard": [[
            {"text": "✅ Ya, reset penuh", "callback_data": f"risk_reset_confirm:{nonce}"},
            {"text": "Batal", "callback_data": f"risk_reset_cancel:{nonce}"}]]})


DIAGNOSIS_LABELS = {
    "NOISE_STOP": "SL kena noise <10 menit",
    "REVERSAL_AFTER_PROFIT": "Sempat profit lalu balik ke SL",
    "NEVER_WORKED": "Tidak pernah profit",
    "SLOW_BLEED": "Turun perlahan >60 menit",
    "GAVE_BACK_PARTIAL": "TP1 aman, sisa kena SL",
    "LATE_ENTRY": "Entry di ujung gerakan",
}


def _unclassified_note(deals):
    count = deals.get("unclassified_positions", 0)
    return f"• {count} posisi belum bisa diklasifikasi dari riwayat deal.\n" if count else ""


def format_daily_report(summary: dict, title: str, *, deals: Optional[dict] = None) -> str:
    """Show broker cash and completed-position statistics alongside snapshot analysis."""
    rate = idr_rate()
    lines = [SEPARATOR, f"📑 *{title}* ({summary['date']})", SEPARATOR]
    if deals is not None:
        stats = deals
        total = deals["total_trades"]
        net = deals["closed_trade_pnl"]
        gross_profit = deals["gross_profit"]
        lines.extend([
            "Sumber statistik · Riwayat deal MT5",
            f"• *Posisi baru* · `{deals['opened_positions']}`",
            f"• *Deal tutup parsial* · `{deals['partial_close_deals']}`",
            f"• *Kas bersih periode* · `{deals['realized_pnl']:+.2f} USC`",
        ])
        if note := _unclassified_note(deals):
            lines.append(note.rstrip())
    else:
        stats = summary
        total = summary["trades"]
        net = summary.get("net_usc", 0)
        gross_profit = summary.get("gross_profit_usc", max(net, 0))
        lines.append("Sumber statistik · Baris EXIT di snapshot CSV")
        lines.append("Kas periode, posisi baru dan deal parsial belum tersedia.")
    pf = stats.get("profit_factor")
    pf_text = f"{pf:.2f}" if pf is not None else ("∞" if gross_profit > 0 else "—")
    win_rate = f"{stats['win_rate_pct']:.1f}%" if total else "—"
    lines.extend([
        f"• *Posisi selesai* · `{total}` ({stats.get('wins', 0)}W / {stats.get('losses', 0)}L / "
        f"{stats.get('breakeven', 0)}BE)",
        f"• *Hasil posisi selesai* · `{net:+.2f} USC` (~Rp {int(net * rate):,})",
        f"• *Tingkat menang* · `{win_rate}`",
        f"• *Profit Factor* · `{pf_text}`",
    ])
    if not total:
        lines.append("Tidak ada posisi yang tercatat selesai pada periode ini.")
    if summary.get("avg_r") is not None:
        lines.append(f"• *Rata-rata R (snapshot CSV)* · `{summary['avg_r']:+.3f}R`")
    symbols = list(summary.get("by_symbol", {}).items())
    if symbols:
        worst, best = symbols[0], symbols[-1]
        lines.append(f"• *Per simbol (snapshot CSV)* · terbaik `{best[0]}` {best[1]:+.2f} | "
                     f"terburuk `{worst[0]}` {worst[1]:+.2f}")
    if summary.get("diagnosis"):
        lines.append(f"{SEPARATOR}\n🩺 *Penyebab kekalahan*:")
        for label, info in summary["diagnosis"].items():
            lines.append(f"  • {DIAGNOSIS_LABELS.get(label, label)}: `{info['count']}x` ({info['net_usc']:+.2f} USC)")
    lines.append(SEPARATOR)
    return "\n".join(lines)


def send_daily_report(bot: TelegramBot, day, *, title: str = "LAPORAN HARIAN", attach: bool = True):
    """Sends the summary card for local `day` plus unified decision summary and CSV/decision logs."""
    from sal_trade.telemetry_logger import daily_summary, CSV_PATH, SIGNAL_LOG_PATH
    from sal_trade.decision_report import read_decision_report
    cfg = load_config()
    zone = cfg.get("daily_timezone", "Asia/Jakarta")
    try:
        deals = get_day_deals_summary(day, bot_magics(cfg))
    except MT5DataError:
        deals = None
    text = format_daily_report(daily_summary(day, zone), title, deals=deals)
    try:
        dec = read_decision_report(SIGNAL_LOG_PATH)
        top = ", ".join(f"{r} ({c})" for r, c in dec["reasons"].most_common(3)) or "-"
        text += (
            f"\n🧭 *Keputusan Entry Terpadu*: `{dec.get('final_count', 0)}` final · "
            f"`{dec.get('data_wait_only', 0)}` tunggu data · "
            f"`{dec.get('unresolved_pending', 0)}` pending · "
            f"`{dec['decisions'].get('EXECUTED', 0)}` executed\n"
            f"• *Alasan Teratas*: `{_safe_md_value(top)}`"
        )
    except (FileNotFoundError, OSError, ValueError):
        pass
    bot.send_message(text, reply_markup=bot.get_main_keyboard())
    if attach:
        try:
            if os.path.getsize(CSV_PATH) > 0:
                bot.send_document(CSV_PATH, caption="📊 trade_snapshots.csv")
        except OSError:
            pass
        _send_signal_attachments(bot)


def handle_daily_profit_command(bot: TelegramBot):
    """Logs today's live daily profit snapshot and sends daily profit history + CSV."""
    from sal_trade.ai_filter import get_daily_ai_budget_status
    from sal_trade.telemetry_logger import (
        DAILY_PROFIT_LOG_PATH,
        read_daily_profit_log,
        record_daily_profit_snapshot,
    )

    cfg = load_config()
    rate = idr_rate()
    mt5_live = True
    try:
        risk = sync_risk_status()
    except MT5DataError:
        mt5_live = False
        risk = load_risk_state()

    ai_b = get_daily_ai_budget_status(cfg)
    today_row = record_daily_profit_snapshot(risk, ai_budget=ai_b, rate_idr=rate)
    history = read_daily_profit_log(limit=7)

    total_usc = float(risk.get("total_pnl_usc") or 0.0)
    realized_usc = float(risk.get("realized_pnl_usc") or 0.0)
    floating_usc = float(risk.get("floating_pnl_usc") or 0.0)
    total_idr = int(round(total_usc * rate))
    pnl_icon = "🟢" if total_usc >= 0 else "🔴"
    peak_usc = float(risk.get("daily_peak_pnl_usc") or 0.0)
    floor_v = risk.get("profit_lock_floor_usc")
    lock_txt = f"🔒 Lantai `+{float(floor_v):.2f} USC`" if floor_v is not None else "⏳ Menunggu `+60→+30 / +90→+65`"
    max_cost = float(ai_b.get("max_daily_cost_idr") or 500.0)

    hist_lines = []
    for item in history:
        d_total = float(item.get("total_pnl_usc") or 0.0)
        d_idr = int(float(item.get("total_pnl_idr") or 0))
        d_peak = float(item.get("daily_peak_pnl_usc") or 0.0)
        h_icon = "🟢" if d_total >= 0 else "🔴"
        lock_flag = f" · 🔒 +{item['profit_lock_floor_usc']}" if item.get("profit_lock_floor_usc") else ""
        hist_lines.append(
            f"• `{item['date']}`: {h_icon} `{d_total:+.2f} USC` (~Rp {d_idr:,}) · Puncak `+{d_peak:.2f}`{lock_flag}"
        )

    sync_note = "Live MT5" if mt5_live else "Cache lokal (MT5 offline)"
    msg = (
        f"{SEPARATOR}\n"
        f"💵 *DAILY PROFIT & LOG HARIAN*\n"
        f"{SEPARATOR}\n"
        f"• *Tanggal*      : `{today_row['date']}` ({sync_note})\n"
        f"• *Total PnL*    : {pnl_icon} `{total_usc:+.2f} USC` (~Rp {total_idr:,})\n"
        f"  ├ Realized     : `{realized_usc:+.2f} USC`\n"
        f"  └ Floating     : `{floating_usc:+.2f} USC`\n"
        f"• *Puncak Hari*  : `+{peak_usc:.2f} USC`\n"
        f"• *Profit Lock*  : {lock_txt}\n"
        f"• *Biaya AI ({ai_b.get('budget_day_utc') or ai_b.get('day') or 'UTC'} UTC)*: `Rp {float(ai_b.get('cost_idr') or 0.0):.2f} / Rp {max_cost:.0f}` (`{int(ai_b.get('count') or 0)}` call)\n"
        f"• *Tercatat di*  : `sal_trade/daily_profit_log.csv`\n"
        f"{SEPARATOR}\n"
        f"📆 *Riwayat Terakhir ({len(history)} hari)*:\n"
        + ("\n".join(hist_lines) if hist_lines else "• Belum ada histori.") +
        f"\n{SEPARATOR}"
    )
    bot.send_message(msg, reply_markup=bot.get_main_keyboard())
    try:
        if os.path.exists(DAILY_PROFIT_LOG_PATH) and os.path.getsize(DAILY_PROFIT_LOG_PATH) > 0:
            bot.send_document(DAILY_PROFIT_LOG_PATH, caption="💵 Log Profit Harian (daily_profit_log.csv)")
    except OSError:
        pass
