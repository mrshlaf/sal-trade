import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import MetaTrader5 as mt5
from sal_trade import engine, mt5_client as client, risk_guardian as risk
from sal_trade.runtime import MT5DataError, atomic_json, day_window

calculate_reserved_risk = risk.calculate_reserved_risk


class DailyRiskTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.folder = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.cfg = {'max_daily_loss_usc': 100, 'daily_timezone': 'Asia/Jakarta',
                    'mt5': {'magic': 777888}}
        for module in (risk, client, engine):
            self.stack.enter_context(patch.object(module, 'load_config', return_value=self.cfg))
        self.stack.enter_context(patch.object(risk, 'STATE_PATH', str(Path(self.folder) / 'risk.json')))
        self.pnl = self.stack.enter_context(patch.object(risk, 'get_today_deals_profit', return_value=0))
        self.positions = self.stack.enter_context(patch.object(risk, 'get_open_positions', return_value=[]))
        self.baseline = self.stack.enter_context(patch.object(risk, 'get_day_start_position_ids', return_value=[]))
        self.reserve = self.stack.enter_context(patch.object(risk, 'calculate_reserved_risk', return_value=0))
        self.stack.enter_context(patch.object(client, 'ensure_mt5_connected', return_value=True))
        for name in ('initialize', 'terminal_info', 'account_info', 'positions_get',
                     'history_deals_get', 'order_send', 'order_calc_profit', 'symbol_info'):
            self.stack.enter_context(patch.object(mt5, name, side_effect=AssertionError('Unmocked MT5: ' + name)))

    def test_reservation_failure_still_triggers_daily_halt_and_is_persisted(self):
        self.pnl.return_value = -125
        self.reserve.side_effect = MT5DataError('invalid stop')
        state = risk.sync_risk_status()
        self.assertTrue(state['halted'])
        self.assertEqual(state['halt_type'], 'daily_loss')
        self.assertFalse(state['data_available'])
        self.assertTrue(state['pnl_data_available'])
        self.assertEqual(state['available_entry_budget_usc'], 0)
        self.assertTrue(risk.load_risk_state()['halted'])

    def test_manual_halt_still_closes_on_failed_entry_data(self):
        self._management({'halted': True, 'halt_type': 'manual', 'data_available': False}, True)

    def test_realized_limit_still_halts_if_positions_query_fails(self):
        self.pnl.return_value = -125
        self.positions.side_effect = MT5DataError('positions unavailable')
        state = risk.sync_risk_status()
        self.assertTrue(state['halted'])
        self.assertEqual(state['halt_type'], 'daily_loss')

    def test_daily_halt_still_closes_on_failed_entry_data(self):
        self._management({'halted': True, 'halt_type': 'daily_loss', 'data_available': False}, True)

    def test_protective_management_reads_positions_on_failed_entry_data(self):
        self._management({'halted': False, 'data_available': False}, False)

    def _management(self, state, close_expected):
        with patch.object(engine, 'sync_risk_status', return_value=state), \
             patch.object(engine, 'get_open_positions', return_value=[]) as positions, \
             patch.object(engine, 'emergency_lockdown', return_value={'closed_count': 0, 'errors': []}) as close, \
             patch.object(engine, 'record_closed_positions_telemetry'), \
             patch.object(engine, 'POSITION_MEMORY', {}):
            engine.manage_active_positions_and_exits(MagicMock())
            self.assertEqual(close.called, close_expected)
            positions.assert_called_once()

    def test_overnight_unknown_baseline_does_not_grant_profit_credit(self):
        self.baseline.return_value = [1]
        self.pnl.return_value = 40
        self.positions.return_value = [{'profit': 10, 'swap': 0}]
        state = risk.sync_risk_status()
        self.assertFalse(state['daily_baseline_available'])
        self.assertEqual(state['daily_baseline_status'], 'unavailable_overnight')
        self.assertIsNone(state['daily_pnl_usc'])
        self.assertEqual(state['raw_total_pnl_usc'], 50)
        self.assertEqual(state['profit_buffer_usc'], 0)
        self.assertEqual(state['available_entry_budget_usc'], 0)

    def test_unknown_baseline_never_suppresses_observed_large_loss(self):
        self.baseline.return_value = [1]
        self.pnl.return_value = -120
        self.assertTrue(risk.sync_risk_status()['halted'])

    def test_baseline_failure_keeps_management_pnl_and_blocks_entry(self):
        self.baseline.side_effect = MT5DataError('history unavailable')
        state = risk.sync_risk_status()
        self.assertFalse(state['data_available'])
        self.assertTrue(state['pnl_data_available'])
        self.assertEqual(state['daily_baseline_status'], 'unavailable_history')

    def test_verified_flat_baseline_survives_restart(self):
        self.assertTrue(risk.sync_risk_status()['daily_baseline_available'])
        self.baseline.side_effect = AssertionError('must reuse durable proven baseline')
        self.pnl.return_value = 25
        state = risk.sync_risk_status()
        self.assertEqual(state['daily_pnl_usc'], 25)
        self.assertEqual(state['available_entry_budget_usc'], 125)

    def test_new_day_never_reuses_yesterday_baseline(self):
        atomic_json(risk.STATE_PATH, {'date': '2020-01-01', 'daily_baseline_available': True,
                                     'halted': False})
        self.baseline.return_value = [1]
        self.assertFalse(risk.sync_risk_status()['daily_baseline_available'])

    def test_resume_cannot_reset_a_missing_baseline_or_realized_loss(self):
        self.baseline.return_value = [1]
        self.pnl.return_value = -120
        state = risk.reset_daily_risk()
        self.assertTrue(state['halted'])
        self.assertFalse(state['daily_baseline_available'])
        self.assertEqual(state['realized_pnl_usc'], -120)

    def _deal(self, side, volume, timestamp, entry):
        return NS(type=side, volume=volume, time=timestamp, position_id=42,
                  magic=777888, entry=entry, profit=0, commission=0, swap=0, fee=0)

    def test_full_overnight_close_is_detected_even_when_currently_flat(self):
        self._overnight_close(1)

    def test_partial_overnight_close_is_detected(self):
        self._overnight_close(0.4)

    def _overnight_close(self, volume):
        cutoff = day_window(self.cfg)[0].timestamp()
        entry = self._deal(mt5.DEAL_TYPE_BUY, 1, cutoff-100, mt5.DEAL_ENTRY_IN)
        close = self._deal(mt5.DEAL_TYPE_SELL, volume, cutoff+10, mt5.DEAL_ENTRY_OUT)
        with patch.object(mt5, 'history_deals_get', side_effect=lambda *a, **k: [entry, close] if k else [close]):
            self.assertEqual(client.get_day_start_position_ids([777888], []), [42])

    def test_flat_midnight_position_opened_today_has_no_carry(self):
        cutoff = day_window(self.cfg)[0].timestamp()
        entry = self._deal(mt5.DEAL_TYPE_BUY, 1, cutoff+10, mt5.DEAL_ENTRY_IN)
        with patch.object(mt5, 'history_deals_get', return_value=[entry]):
            self.assertEqual(client.get_day_start_position_ids([777888], []), [])

    def test_missing_position_time_is_not_assumed_to_be_today(self):
        with self.assertRaises(MT5DataError):
            client.get_day_start_position_ids([777888], [{'ticket': 42}])

    def test_no_history_response_is_not_a_flat_baseline(self):
        with patch.object(mt5, 'history_deals_get', return_value=None):
            with self.assertRaises(MT5DataError):
                client.get_day_start_position_ids([777888], [])

    def test_close_only_history_cannot_prove_a_flat_midnight(self):
        cutoff = day_window(self.cfg)[0].timestamp()
        close = self._deal(mt5.DEAL_TYPE_SELL, 1, cutoff+10, mt5.DEAL_ENTRY_OUT)
        with patch.object(mt5, 'history_deals_get', return_value=[close]):
            with self.assertRaises(MT5DataError):
                client.get_day_start_position_ids([777888], [])

    def test_open_reservation_includes_future_fees_swap_and_slippage(self):
        self.cfg['trade_costs'] = {'default': {'commission_per_lot_usc': 2,
            'expected_swap_per_lot_usc': 1, 'slippage_points': 2}}
        position = {'direction': 'BUY', 'symbol': 'TEST', 'volume': 1,
                    'sl': 99, 'price_current': 100}
        with patch.object(mt5, 'symbol_info', return_value=NS(point=0.1)), \
             patch.object(mt5, 'order_calc_profit', side_effect=lambda side, sym, volume, start, stop: stop-start):
            self.assertAlmostEqual(calculate_reserved_risk([position]), 4.2)

    def test_aggregate_pnl_overflow_blocks_entries_without_throwing(self):
        self.pnl.return_value = 1e308
        self.positions.return_value = [{'profit': 1e308}]
        state = risk.sync_risk_status()
        self.assertFalse(state['data_available'])
        self.assertEqual(state['available_entry_budget_usc'], 0)

    def test_nonfinite_daily_limits_fail_closed(self):
        for value in (float('nan'), float('inf'), -1, 0, None, 'invalid'):
            with self.subTest(value=value):
                self.cfg['max_daily_loss_usc'] = value
                state = risk.sync_risk_status()
                self.assertTrue(state['halted'])
                self.assertFalse(state['data_available'])

    def test_reserve_overflow_never_masks_a_daily_halt(self):
        self.reserve.return_value = float('inf')
        self.pnl.return_value = -125
        state = risk.sync_risk_status()
        self.assertTrue(state['halted'])
        self.assertFalse(state['data_available'])

    def test_bad_baseline_metadata_blocks_entry_without_throwing(self):
        self.baseline.side_effect = TypeError('bad timestamp')
        self.assertFalse(risk.sync_risk_status()['data_available'])

    def test_risk_save_failure_preserves_in_memory_daily_halt(self):
        risk.load_risk_state()
        self.pnl.return_value = -125
        with patch.object(risk, 'save_risk_state', side_effect=OSError('disk full')):
            state = risk.sync_risk_status()
        self.assertTrue(state['halted'])
        self.assertFalse(state['data_available'])
        self.assertIn('disk full', state['persistence_error'])

    def test_engine_risk_sync_failure_still_manages_positions(self):
        with patch.object(engine, 'sync_risk_status', side_effect=OSError('disk full')), \
             patch.object(engine, 'load_risk_state', return_value={'halted': True, 'halt_type': 'manual'}), \
             patch.object(engine, 'log_error'), \
             patch.object(engine, 'get_open_positions', return_value=[]) as positions, \
             patch.object(engine, 'emergency_lockdown', return_value={'closed_count': 0, 'errors': []}) as close, \
             patch.object(engine, 'record_closed_positions_telemetry'), \
             patch.object(engine, 'POSITION_MEMORY', {}):
            engine.manage_active_positions_and_exits(MagicMock())
            close.assert_called_once()
            positions.assert_called_once()


if __name__ == '__main__':
    unittest.main()
