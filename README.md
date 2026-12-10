# AIxTech Crypto Trading System v162

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class (incl. CCI proxy, Williams %R proxy, volume confirmation, adaptive weighting, MACD histogram proxy, Bollinger Band position, adaptive volatility-based thresholds, StochRSI proxy, simplified Ichimoku cloud proxy, enhanced multi-horizon 5/10/20-period ROC, refined indicators from prior versions including TEMA, DPO, TRIX, PPO, Fisher Transform, etc.), and strengthened zero-trust cyber and data security architecture with dedicated security module for expanded redaction (incl. wallets/txs/seeds/private keys/AWS/SSH/PEM/JWT/API tokens/base58), entropy, HMAC rotation sim with timestamp and nonce, improved Merkle tree audits, differential privacy noise sim, multi-stat + kurtosis + skewness + correlation + z-score + autocorrelation + Jarque-Bera anomaly detection, audit chaining, rate limit sim, simulated policy checks, and AI-agent harness principles for safe development.

**Disclaimer:** Research and educational purposes only. No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Builds on previous versions (v11–v161) and the AI coding-agent harness from [zeekiankok92/aixtech-agent-harness-demo](https://github.com/zeekiankok92/aixtech-agent-harness-demo). Features:

- Asset-class specific strategies: Majors (BTC/ETH), Large Alts, DeFi tokens, Stablecoins, High-Volatility alts, Perpetual Futures, with refined thresholds and dynamic weights
- Advanced multi-factor signals with CCI, Williams %R, volume confirmation, MACD hist, Bollinger position, StochRSI and Ichimoku proxies for better momentum, overbought/oversold, and support/resistance confirmation, plus multi-period regime detection and TEMA cycle/trend tools
- Adaptive sizing based on volatility targeting, regime, trend strength, anomalies (z-score + kurtosis + skewness + indicator disagreement + autocorr + normality + volume), multi-horizon agreement, and asset class
- Adaptive risk gates with volatility-adjusted thresholds and anomaly veto and multi-stat detection
- Zero-trust security enhancements including expanded redaction, entropy checks, simulated Merkle tree, HMAC rotation via dedicated module, DP noise, audit chaining, rate limiting simulation, key derivation sim, policy checks
- Synthetic data mode by default

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
```

## Security
See SECURITY.md and src/crypto_trading/security.py. Paper-only; no live keys or execution.

## Licence
MIT
