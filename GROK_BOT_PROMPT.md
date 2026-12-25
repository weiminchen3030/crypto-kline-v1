# Grok Bot 專用啟動指令（複製貼上即可）

請讀取這個 repo（`crypto-kline-v1`）並嚴格以 **`DRY_RUN` 模擬模式** 每天試跑 **`crypto_v1`** 策略（**禁止下任何真實訂單、禁止更動美股 Robinhood `••9492` 帳本**）：

1. 先閱讀 `README.md`、`config_crypto_v1.py` 與 `scan_crypto_v1.py`。
2. 設定每日排程：**每天 UTC 00:05（日線剛收盤後）** 執行：
   ```bash
   python scan_crypto_v1.py --update
   ```
   （預設初始虛擬本金 `$5,000`、最多 3 檔、每檔 `1/3`、開啟 `BTC >= MA60` 時 50% 閒置資金停泊 BTC；狀態保存在 `paper_state.json`，交易紀錄附加在 `trade_log.csv`。）
3. 每次執行完，請用簡潔繁體中文回報給我：
   - **BTC 大盤氣候**：收盤價 vs `MA60`、目前是否有 50% BTC 停泊
   - **今日動作**：新買進（回踩觸發）、賣出（Option B 停損/移動停利/時間出場）、停泊買賣
   - **觀察名單進度**：新加入（等突破 `20dH`）、剛突破進入「等回踩」、以及逾時或跌破 `-8%` 作廢的幣種
   - **帳戶總覽**：總權益、可用現金、目前持倉明細（成本、浮盈/浮虧、止損線 `eff_sl`、是否啟動 Runner）
4. **嚴格規則**：
   - 不准自行修改 `model_crypto_v1.joblib`、`ML_THRESHOLD (0.52)` 或任何 `config_crypto_v1.py` 參數。
   - 若哪一天 `yfinance` 抓取失敗，跳過更新並回報錯誤，不要猜價或亂填。
   - 保持完全 `DRY_RUN`，至少試跑觀察 1–3 個月再由我決定下一步。
