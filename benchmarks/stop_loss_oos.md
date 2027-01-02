# Stop-loss OOS evidence

I backtested the ten stop policies in libquant on sector-ETF breakouts
(SPY + 11 sector ETFs, daily, 2000-2026): close above the prior
20-day high, 20-day cooldown, 20-day holding cap, 5bps per side.
1,740 entries, same entries for every rule (paired). Entry itself had
no edge (+0.571% mean vs +0.783% unconditional), so this measures what
stops do to a mediocre entry, not a trading system.

## Mean return is the wrong scoreboard; tail is the point

| Rule | Mean | p5 | CVaR95 | Worst | MaxDD | Calmar |
|---|---:|---:|---:|---:|---:|---:|
| No stop | +0.571% | -7.30% | -10.49% | -31.57% | -24.0% | 0.122 |
| Kovner technical level | +0.567% | -6.88% | -8.71% | -16.83% | -23.6% | 0.124 |
| Minervini split -6/-10 | +0.508% | -8.09% | -8.22% | -9.72% | -26.1% | 0.100 |
| O'Neil -8% | +0.504% | -8.09% | -8.40% | -13.35% | -26.0% | 0.099 |
| Darvas box | +0.297% | -4.10% | -4.51% | -6.73% | -22.4% | 0.067 |
| Kullamagi entry-day low | -0.086% | -2.18% | -3.09% | -11.60% | -17.8% | -0.027 |

CVaR95 is the mean of the worst 5% of trades. Full table for all ten
rules is in my research notes; the pattern is what matters:

- **No rule improved expectancy.** Kovner was near-free (-0.004pp).
- **Fixed-percentage stops worsened p5.** -6% to -10% is where
  post-breakout throwbacks live on daily ETF bars; the stop crystallises
  losses that mean reversion would have repaired, and gap-downs fill
  through the level. Minervini and O'Neil have worse p5 and Calmar than
  no stop, despite truncating the extreme tail.
- **Kovner is cheap insurance.** The stop sits below prior structure,
  outside the normal throwback band, so it only fires on structural
  breaks: CVaR95 -10.49% -> -8.71%, worst -31.57% -> -16.83%, Calmar
  slightly better, premium ~zero.
- **Tight stops buy pretty tails with expectancy.** Kullamagi/Brandt/
  Livermore whipsaw 47-58% of the time; their small MaxDD is just short
  exposure.

These rules were designed for single growth stocks. On ETFs the
pullback is usually noise, so tight stops sell the noise. Asset
mismatch, not proof the rules are fake on their home turf -- but I have
no evidence they help there either until tested on a stock pool.

## Scheduling stops with a bandit does not help

I tried selecting among stop rules with the librl linear contextual
Thompson sampler (5 arms, then 2 arms with a strong prior on the wide
stop). Both lost to always-Kovner out of sample (mean R 0.251-0.255 vs
0.263). When one arm is near-dominant and arm rewards are highly
correlated, every exploration pick is pure regret, and delayed reward
(a trade resolves weeks after the context was seen) mismatches the
posterior update. I keep the meta-labeler for entry filtering and
allocation problems, not exit-rule selection.

## Vol timing is risk shaping, not alpha

The one overlay that improved risk-adjusted shape in walk-forward
(2019-2026): vol targeting annualised 15.57% vs SPY 15.94%, Sharpe
0.89 vs 0.86, MaxDD -26.3% vs -33.7%, Calmar 0.592 vs 0.473. Caveats I
keep attached: it leans on up to 1.5x leverage in quiet periods (charge
financing -- libquant's margin_rate_annual exists for this; ignoring it
flatters the result), it made only +3.2% in 2020 because realised vol
stayed high through the V-recovery, and it lagged in other windows.
Useful if you have a drawdown budget; not a return engine.

## Bottom line

Stops are insurance. Structure-level stops are cheap insurance on this
data; fixed-percentage and tight stops are expensive or harmful;
scheduling them with a bandit adds regret, not skill. I keep all ten
policies in libquant as benchmark controls with these conclusions
attached, and Kovner-style structure stops plus vol targeting as the
risk overlay I would actually reach for.
