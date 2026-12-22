# Large delivery tours and deep reinforcement learning: design

Written on 2026-12-21, before any result was seen. Later deviations are listed at the end.

## Problem
Same model as the three-zone problem (paper, Section 7), with Z = 20, 40 or 60 zones. Each zone receives at most one
new parcel a day, a parcel is stored 4 days and allows 2 reattempts, and leaves by the cheaper of redirect and return.
A day costs c_R per stop plus the tour length. At most C reattempts a day. Measure: long-run average cost per day.

48 problems, 16 per size, drawn from the ranges of the three-zone experiment, except:
- zones: half the problems uniform in a square centred on the depot, half in 3-6 clusters;
- tour scale: length of a tour through all zones, per zone, log-uniform in [0.15, 2] c_R;
- C / Z uniform in [0.2, 1].

## Policies
All policies choose the day's stops with the same tour heuristic and pay the length it finds.
1. Myopic.
2. Price, blind to routes (7 fixed costs per reattempt).
3. Price, true tour today (same 7 values).
4. Zone prices from the bound.
5. Zone prices, tuned (fee per visit 0.25, 0.5, 0.75 of a reference; price per stop 0, 0.5, 1.5). The reference is the
   out-and-back distance in the three-zone experiment. For long tours it is the cost of inserting the zone in the full tour.
6. Rollout: one improvement step on the best of 3-5, by simulation (12 problems, see below).
7. Deep reinforcement learning (12 problems).
Tuning uses separate random numbers from testing. Test: 256 paths x 100 days after a warm-up, same random numbers for all.

## Lower bound
Dantzig-Wolfe: one column per zone policy (cost, visits, stops), plus a linear relaxation of the tour with subtour cuts.
Valid for every policy. It was up to 15.4% below the optimum with three zones, so the gap to it only limits the loss.

## Deep reinforcement learning
PPO, trained separately for every problem it is tested on (this favours learning). The 12 problems are the first four of
each size. Three seeds each. The network sees all zones; the weights are shared by the zones and neighbours exchange messages.
- A: starts from the best simple rule and learns corrections to the value of waiting and reattempting; tour heuristic chooses.
- B: learns those values from nothing; the tour heuristic chooses.
- C: chooses wait / reattempt / exit for each parcel directly, from nothing.
Report: cost relative to the best simple rule on the test paths, mean over seeds and each seed. No selection of seeds on test
paths. Check: the same code on three-zone problems with a known optimum.

## What would count as what
Learning "helps" on a problem if the mean over seeds is lower than the best simple rule by more than two standard errors of
the paired difference. All problems are reported.

## Deviations

The list below was started on 2026-12-21, before the learning runs on the 12 problems finished.
- The warm-up was left open above. It is 10 days.
- Rollout is slow, so it uses 48 scenarios, looks 5 days ahead, and is tested on 64 paths x 50 days, not 256 x 100.
- Training settings were chosen on one other problem (20 zones, number 4), which is not among the 12. Chosen there: noise,
  learning rate, and for arm B a starting bias towards waiting. Without that bias arm B stayed at "never reattempt".
- Every run has 120 updates. Each update uses 32 days in 1280/Z copies of the problem. The network with the best cost on
  separate validation paths is kept.
- Arm C still improved slowly after 120 updates. On the tuning problem it reached 43.25 after 150 updates; the best
  simple rule costs 41.81. Its results show what it reaches with this budget, not its limit.

Added after the results of the 12 problems were known:

- Finer tuning of the simple rules (`route_large_fine.py`, compared in `route_large_fine_compare.py`): 138-177 settings instead
  of short lists, same tuning paths. It changes the cost by -0.27% to +0.35% on the test paths. Arm A beats both versions of the
  simple rule by more than two standard errors on only 3 of 12 problems (0.17-0.57%).
- The three arms were also trained on three of the 48 three-zone problems (numbers 38, 27 and 7, three seeds each), where the
  optimum is known. No arm is clearly better than the finely tuned simple rules there.
