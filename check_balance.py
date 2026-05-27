import MetaTrader5 as mt5
mt5.initialize(path='C:/Program Files/MetaTrader 5/terminal64.exe')
mt5.symbol_select('XAUUSD', True)
acc = mt5.account_info()
info = mt5.symbol_info('XAUUSD')

print('=== ANALISA KEBUTUHAN MARGIN ===')
bal = acc.balance
usd_rate = 16500
print(f'Balance: {bal:.0f} IDR (~${bal/usd_rate:.2f})')
print(f'Min lot XAUUSD: 0.01')
margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, "XAUUSD", 0.01, info.ask)
if margin:
    print(f'Margin 0.01 lot: {margin:.0f} IDR')
    print(f'')
    print(f'Setelah buka 0.01 lot:')
    free_after = bal - margin
    print(f'  Sisa free margin: {free_after:.0f} IDR')
print(f'')
print(f'Risk per trade 0.01 lot:')
atr_sl = 22  # 1.5x ATR in pips
for sl_pips in [22, 14, 10, 7]:
    loss_idr = sl_pips * usd_rate * 0.01 * 100
    loss_pct = loss_idr / bal * 100
    print(f'  SL {sl_pips} pip = Rp {loss_idr:,.0f} ({loss_pct:.1f}% akun)')

print(f'')
print(f'KESIMPULAN:')
print(f'Dengan Rp {bal:,.0f}, 0.01 lot XAUUSD bisa dibuka tapi risk besar')
print(f'SL ATR = Rp {22*usd_rate*0.01*100:,.0f} = melebihi balance!')
print(f'Harus pakai SL super ketat atau balance lebih besar')
print(f'')
print(f'SARAN: Buat akun demo USD $500-1000 biar proper trading')

mt5.shutdown()
