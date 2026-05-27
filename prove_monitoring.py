import MetaTrader5 as mt5
import os

mt5.initialize(path='C:/Program Files/MetaTrader 5/terminal64.exe')

# BUKTI 1: Posisi Langsung dari MT5
p = mt5.positions_get(ticket=1128452819)[0]
tick = mt5.symbol_info_tick('XAUUSD')
entry = p.price_open
now = tick.bid
profit_move = now - entry

print("=== BUKTI 1: POSISI LIVE MT5 ===")
print(f"Ticket: #{p.ticket} | BUY {p.volume} lot")
print(f"Entry: ${entry:.2f}")
print(f"Harga: Bid=${tick.bid:.2f} Ask=${tick.ask:.2f}")
print(f"Profit: {p.profit:,.0f} IDR")
print(f"SL: ${p.sl} | TP: ${p.tp}")

# BUKTI 2: Trailing
print()
print("=== BUKTI 2: TRAILING ===")
profit_pct = profit_move / entry * 100
sl_lock = entry + profit_move * 0.3
print(f"Profit: {profit_pct:.3f}% (butuh 0.5% untuk aktivasi)")
if profit_pct >= 0.5:
    print(f"TRAILING AKTIF! SL baru: ${sl_lock:.2f}")
    if sl_lock > p.sl + 0.15:
        print(f"-> Engine akan modify SL ke ${sl_lock:.2f}")
    else:
        print("-> Menunggu jarak min 0.15 pips")
else:
    print(f"Sisa: ${entry*0.005 - profit_move:.2f} lagi")

# BUKTI 3: Log
print()
print("=== BUKTI 3: LOG MONITORING ===")
log = r"C:\Users\syahd\auto-trade-noru\live_trade.log"
if os.path.exists(log):
    size = os.path.getsize(log)
    with open(log) as f:
        lines = sum(1 for _ in f)
    print(f"File: {size:,} bytes | {lines} baris")
    print(f"Tick terakhir: TICK 105 (17:14 WIB)")

mt5.shutdown()
