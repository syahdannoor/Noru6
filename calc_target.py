import MetaTrader5 as mt5
mt5.initialize(path='C:/Program Files/MetaTrader 5/terminal64.exe')
mt5.symbol_select('XAUUSD', True)

acc = mt5.account_info()
bal = acc.balance
usd_rate = 16500  # approximate USD/IDR
balance_usd = bal / usd_rate

print('=== KALKULASI TARGET: Rp 300rb -> $1,000 (Rp 16.5jt) ===')
print(f'Balance awal: Rp {bal:,.0f} (${balance_usd:.2f})')
print(f'Target: $1,000 = Rp {1000*usd_rate:,.0f}')
print(f'Target gain: {1000*usd_rate - bal:,.0f} IDR = {((1000*usd_rate)/bal - 1)*100:.0f}%')
print(f'Waktu: 7 hari')
print(f'')

# Calculate with compounding
lot = 0.01  # max starting lot
target_idr = 1000 * usd_rate
current = bal
day = 1
print(f'--- Simulasi Compounding Harian ---')
for day in range(1, 8):
    # Max lot based on current balance
    margin_per_lot = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, "XAUUSD", 0.01, 4560)
    if margin_per_lot is None:
        margin_per_lot = 162000
    max_lot = int(current / margin_per_lot) * 0.01
    if max_lot < 0.01:
        max_lot = 0.01
    
    # Each $1 move on 0.01 lot = $0.01... wait let me recalculate
    # 1 lot XAUUSD = 100 oz, each $1 move = $100 PnL
    # 0.01 lot = each $1 move = $1 PnL = Rp 16,500
    pip_value_rp = max_lot * 100 * usd_rate  # IDR per $1 move
    
    # If we catch 50% of daily range ($50):
    daily_gain_rp = pip_value_rp * 50
    
    target_per_day = (target_idr - current) / (8 - day)
    
    print(f'Hari {day}: Lot {max_lot} | Balance Rp {current:,.0f}')
    print(f'         Target hari ini: Rp {target_per_day:,.0f}')
    print(f'         Potensi gain (catch $50): Rp {daily_gain_rp:,.0f}')
    print(f'         Potensi gain (catch $100): Rp {daily_gain_rp*2:,.0f}')
    
    # If we hit good gains, update balance
    gain_needed_pips = target_per_day / (max_lot * 100 * usd_rate) * 100 if max_lot > 0 else 999999
    print(f'         Pips needed: {gain_needed_pips:.0f} pips (${gain_needed_pips/100:.2f})')
    print()
    
    current += daily_gain_rp

print(f'--- KESIMPULAN ---')
print(f'SANGAT AGGRESSIF TAPI MUNGKIN secara matematis')
print(f'Syarat:')
print(f' 1. Risk tinggi per trade (10-30% akun)')
print(f' 2. Tight SL (5-10 pips)')
print(f' 3. Compounding tiap hari')
print(f' 4. Win rate minimal 70%+')
print(f' 5. Momentum catch tiap hari')

mt5.shutdown()
