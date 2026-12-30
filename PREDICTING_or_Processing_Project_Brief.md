# PREDICTING or Processing

## Project brief

**PREDICTING or Processing** is an experimental AI research system for discovering, testing, and forecasting financial-market behaviour. Its purpose is not to follow a fixed set of buy/sell rules. It should investigate how markets behave, learn which relationships are useful under which conditions, recognise when those relationships stop working, and produce evidence-based forecasts with explicit uncertainty.

The initial research will focus on liquid markets such as gold (XAU), silver (XAG), and Bitcoin (BTC), with relevant market, macroeconomic, and news data where reliable timestamps are available.

## Core hypothesis

**Financial markets contain conditional and changing patterns that an AI can discover from historical data; by matching those patterns to current market conditions, testing them continuously, and learning from prediction errors, the system can produce more robust probabilistic forecasts than fixed indicator rules or static models.**

A second, exploratory hypothesis is that disagreement and similarity among independent analytical agents may contain useful information about uncertainty and market behaviour. If many automated agents act on similar signals, their collective actions may also change liquidity, prices, and the future usefulness of those signals.

## Three research cores

1. **Market Discovery Engine** — Search historical data for candidate patterns and relationships. Explore conventional indicators (e.g. VWAP, RSI, volatility, and volume) alongside automatically generated features and combinations. Use statistical tests and out-of-sample validation to distinguish repeatable evidence from chance discoveries.

2. **Adaptive Intelligence Agent** — For each forecast cycle, analyse the latest available market conditions and timestamped news; identify the current regime; retrieve relevant historical analogues; and select or recalibrate model parameters based only on information available at that time. Afterward, compare forecasts with outcomes, diagnose failures, and update the research knowledge base. Parameter changes must earn their place through validation, not simply change every day.

3. **Collective Intelligence Engine** — Run independent analytical agents with different methods or hypotheses (for example momentum, mean reversion, macro, volume, and volatility). Measure their agreement and disagreement, explain the main sources of conflict, and test whether these measures relate to forecast uncertainty or subsequent market behaviour. Later research can simulate how widespread use of similar AI strategies affects market dynamics.

## Operating loop

**Observe → Generate hypotheses → Backtest → Diagnose failures → Validate → Adapt → Forecast → Measure outcomes → Repeat.**

The system should maintain a stable baseline model, a validated adaptive model, and experimental challengers. It must prevent look-ahead bias, keep genuinely unseen test periods, account for multiple testing and transaction costs where relevant, and record every forecast with its data cutoff, model version, features, parameters, and confidence or uncertainty estimates.

## Expected output

For each asset and forecast horizon, produce a phased outlook (for example, near-term, intraday, and multi-session) containing:

- Probabilities or distributions for possible outcomes, not a forced buy/sell instruction.
- The market regime and historical analogues used.
- Relevant discovered patterns and the evidence supporting them.
- Agent consensus, disagreement, and key alternative scenarios.
- Uncertainty, invalidation conditions, and what would cause the forecast to change.

## What success means

Success is not finding a backtest with a high win rate. It is demonstrating that discovered relationships survive rigorous out-of-sample testing, that adaptation improves robustness across changing regimes, and that forecast uncertainty is meaningfully calibrated. Negative results and failed hypotheses should be preserved as research findings rather than hidden.

## Guiding question

**Is the system genuinely learning to predict changing market behaviour—or merely processing and overfitting patterns from the past?**
