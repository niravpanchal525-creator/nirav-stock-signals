Perfect! I've used your actual V3 code to prepare the complete **NIRAV STOCK SIGNALS V4** replacement.

Python syntax check passed

**Download your new scanner**

# **scanner_v4.py**

Complete 528-line replacement file

Download scanner_v4.py

### **What's improved in V4?**

1. **Intraday:** NIFTY VWAP trend filter, stock VWAP, EMA 9/21, RSI 55–68 for BUY, 32–45 for SELL, 1.5× volume and two completed candles.
2. **Swing:** EMA 20/50, RSI, MACD histogram, 1.3× volume and two completed daily candles.
3. **Telegram:** Only confirmed qualifying signals. No WAIT or other stock reports.
4. **Duplicate control:** Prevents repeated alerts for the same signal.
5. **Risk management:** BUY entry, stop-loss, two targets and indicative quantity.
6. **SELL:** Exit-review alert only. No short selling.

### **Step 1 — Replace your existing file**

1. Download `scanner_v4.py` using the link above.
2. Open your GitHub repository: `nirav-stock-signals`.
3. Open the existing `scanner.py`.
4. Click the pencil (Edit) icon.
5. Replace all existing code with the contents of the downloaded V4 file.
6. Commit changes with the message `Upgrade to NIRAV STOCK SIGNALS V4`.

**Important:** Do not change your workflow YAML, Telegram secrets, or `requirements.txt`. Keep `scanner_state.json` too.

### **Step 2 — Test**

After committing, go to Actions → NIRAV STOCK SIGNALS V2 → Run workflow.

Wait for the green tick and check Telegram.

One important caution: these are experimental filters, not proven profitable criteria. The scanner is not backtested, Yahoo data can be delayed, and the NIFTY filter will suppress intraday signals if index data is unavailable. Don't use its alerts for real trades until we've validated the results.

**Tell me when you've replaced&#x20;**`scanner.py`**&#x20;and committed V4.** We'll test it together. 💚
