#include "quant_stops.h"
#include <stdio.h>
#include <math.h>
static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } } while (0)
#define NEAR(a,b) (fabs((a)-(b)) < 1e-9)

int main(void) {
  /* 40 flat bars at 100, entry at bar 25 close 100 */
  QuantBar b[64];
  for (int i = 0; i < 64; i++) { b[i].open=100; b[i].high=101; b[i].low=99; b[i].close=100; b[i].volume=1; }
  QuantStopPolicy pol; QuantStopPosition pos = {25, 100.0, 1.0};
  QuantStopAction a;

  /* O'Neil -8% */
  CHECK(quant_stop_init(&pol, QUANT_STOP_ONEIL, b, 25, NULL)==0, "oneil init");
  a = quant_stop_step(&pol, b, 25, &pos);
  CHECK(NEAR(a.stop_price, 92.0) && NEAR(a.sell_fraction, 1.0), "oneil stop");

  /* Minervini tranches */
  quant_stop_init(&pol, QUANT_STOP_MINERVINI, b, 25, NULL);
  a = quant_stop_step(&pol, b, 25, &pos);
  CHECK(NEAR(a.stop_price, 94.0) && NEAR(a.sell_fraction, 0.5), "minervini t1");
  pos.remaining = 0.5;
  a = quant_stop_step(&pol, b, 26, &pos);
  CHECK(NEAR(a.stop_price, 90.0) && NEAR(a.sell_fraction, 0.5), "minervini t2");
  pos.remaining = 1.0;

  /* Dennis 2ATR: TR=2 flat -> stop 96 */
  quant_stop_init(&pol, QUANT_STOP_DENNIS, b, 25, NULL);
  a = quant_stop_step(&pol, b, 25, &pos);
  CHECK(NEAR(a.stop_price, 96.0), "dennis stop");

  /* Kovner prior-20 low = 99; Raschke prior-5 low = 99 */
  quant_stop_init(&pol, QUANT_STOP_KOVNER, b, 25, NULL);
  CHECK(NEAR(quant_stop_step(&pol,b,25,&pos).stop_price, 99.0), "kovner");
  quant_stop_init(&pol, QUANT_STOP_RASCHKE, b, 25, NULL);
  CHECK(NEAR(quant_stop_step(&pol,b,25,&pos).stop_price, 99.0), "raschke");

  /* Kullamagi: entry-day low, day-4 partial + stop to entry */
  quant_stop_init(&pol, QUANT_STOP_KULLAMAGI, b, 25, NULL);
  a = quant_stop_step(&pol, b, 25, &pos);
  CHECK(NEAR(a.stop_price, 99.0), "kullamagi initial");
  a = quant_stop_step(&pol, b, 29, &pos);
  CHECK(a.exit_now && NEAR(a.exit_fraction, 1.0/3.0) && NEAR(a.stop_price, 100.0), "kullamagi partial");
  b[30].close = 90; /* below 10MA */
  a = quant_stop_step(&pol, b, 30, &pos);
  CHECK(a.exit_now, "kullamagi ma exit");
  b[30].close = 100;

  /* Brandt: new high, setup day close below high-day low, stop=setup low */
  quant_stop_init(&pol, QUANT_STOP_BRANDT, b, 25, NULL);
  b[26].high = 110; b[26].low = 105; b[26].close = 109;
  a = quant_stop_step(&pol, b, 26, &pos);
  CHECK(a.stop_price == 0, "brandt no stop on high day");
  b[27].close = 104; b[27].low = 103; b[27].high = 106;
  a = quant_stop_step(&pol, b, 27, &pos);
  CHECK(NEAR(a.stop_price, 103.0), "brandt setup stop");
  b[28].high = 111; b[28].low = 108; b[28].close = 110;
  a = quant_stop_step(&pol, b, 28, &pos);
  CHECK(a.stop_price == 0, "brandt reset on new high");

  /* PTJ time stop */
  quant_stop_init(&pol, QUANT_STOP_PTJ, b, 25, NULL);
  a = quant_stop_step(&pol, b, 35, &pos); /* day 10, close == entry */
  CHECK(a.exit_now, "ptj exit");
  b[35].close = 105;
  quant_stop_init(&pol, QUANT_STOP_PTJ, b, 25, NULL);
  a = quant_stop_step(&pol, b, 35, &pos);
  CHECK(!a.exit_now, "ptj hold when up");
  b[35].close = 100;

  /* Darvas ratchet only up */
  quant_stop_init(&pol, QUANT_STOP_DARVAS, b, 25, NULL);
  a = quant_stop_step(&pol, b, 25, &pos);
  CHECK(NEAR(a.stop_price, 96.0), "darvas initial");
  for (int i = 26; i <= 30; i++) { b[i].low = 104; b[i].close = 106; b[i].high = 107; }
  a = quant_stop_step(&pol, b, 30, &pos);
  CHECK(NEAR(a.stop_price, 104.0*0.99), "darvas ratchet");
  b[31].close = 105; b[31].low = 90;
  a = quant_stop_step(&pol, b, 31, &pos);
  CHECK(NEAR(a.stop_price, 104.0*0.99), "darvas never down");

  /* Livermore key = prior-20 high = 101 (flat bars), close below exits */
  for (int i = 0; i < 64; i++) { b[i].open=100; b[i].high=101; b[i].low=99; b[i].close=100; }
  quant_stop_init(&pol, QUANT_STOP_LIVERMORE, b, 25, NULL);
  a = quant_stop_step(&pol, b, 26, &pos);
  CHECK(a.exit_now, "livermore exit below key");
  QuantStopParams p = quant_stop_params_default(QUANT_STOP_LIVERMORE);
  p.key_level = 99.5;
  quant_stop_init(&pol, QUANT_STOP_LIVERMORE, b, 25, &p);
  a = quant_stop_step(&pol, b, 26, &pos);
  CHECK(!a.exit_now, "livermore hold above key");

  /* Gap fill: open through stop fills at open; touch fills at stop */
  QuantBar gap = {88, 89, 87, 88, 1}, touch = {95, 96, 91, 93, 1}, none = {95, 96, 93, 94, 1};
  CHECK(NEAR(quant_stop_fill_price(&gap, 92.0), 88.0), "gap fill open");
  CHECK(NEAR(quant_stop_fill_price(&touch, 92.0), 92.0), "touch fill stop");
  CHECK(quant_stop_fill_price(&none, 92.0) == 0, "no trigger");

  /* Callback adapter + names + bad args */
  quant_stop_init(&pol, QUANT_STOP_ONEIL, b, 25, NULL);
  a = quant_stop_callback(b, 25, &pos, &pol);
  CHECK(NEAR(a.stop_price, 92.0), "callback");
  CHECK(quant_stop_name(QUANT_STOP_BRANDT)[0] == 'b', "name");
  CHECK(quant_stop_init(&pol, QUANT_STOP_COUNT, b, 25, NULL) == -1, "bad kind");

  printf(fails ? "test_stops: %d FAIL\n" : "test_stops: PASS\n", fails);
  return fails ? 1 : 0;
}
