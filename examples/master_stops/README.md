# master_stops — Thompson dispatch over ten stop-loss rules

My cross-library showcase: libquant's ten stop policies, dispatched
by librl's linear contextual Thompson sampling, drawn with libplot.
Five arms, one per school — tight (Kullamagi), ATR (Dennis), box
(Darvas), split (Minervini), time (PTJ). Each arm is a LinTS
posterior over reward R (trade return / initial risk); at a 20-day
breakout entry every arm samples a score for the context (vol
regime, trend strength, entry-bar range, distance to a round
number) and the argmax arm's stop runs the trade. Only the chosen
arm updates at exit — bandit feedback.

Data is synthetic regime-switching paths (trend / chop / bear)
generated in the program, seeded and bit-reproducible, so the
example needs no downloads. That shows the machinery and the
selection behaviour; it is not evidence about real markets. On
real sector ETFs I already found none of the ten stops improved
expectancy.

Honest result (seed 42, 40 paths, 616 OOS trades after a 615-trade
online warm-up): Thompson mean R +0.863, best single master
(Minervini) +1.079, no stop +1.044. Other seeds tell the same
story — dispatch learns to favour the ATR arm in every regime
(~60% of picks) but pays exploration cost and does not beat the
best fixed rule or simply holding. Selection is not a free lunch
when the arms' rewards are this correlated.

```sh
make            # builds ./master_stops
./master_stops  # seed 42, 40 paths; writes master_stops.svg
make test
```

![master stops](master_stops.svg)
