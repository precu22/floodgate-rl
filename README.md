# Flood Gate Control with Reinforcement Learning

Reinforcement learning agents operate a tide gate and pump behind a coastal wall
during synthetic compound floods (storm surge, tide, rain and river flow).

## Problem
- **Decision:** every hour for 72 hours, choose the gate opening (5 levels) and
  pump on/off.
- **Observation:** water levels, inflow, gate and pump state, and noisy
  1, 3, 6 and 12 hour forecasts (partially observed).
- **Reward:** minus the sum of flood damage, pumping cost and gate movement cost.
- **Safety:** an optional shield blocks gate opening when the sea is, or is
  forecast to be, at or above the interior water level.

## Methods
- PPO, PPO trained with the shield, and DQN: 3 seeds each, 1 million steps each.
- Baselines: a simple rule, and a forecast rule grid-searched on normal storms.
- Reference: dynamic programming that knows the true future storm (not deployable).
- Agents train only on normal ("nominal") storms. Testing uses 300 separate storms
  per scenario, including scenarios never seen in training.

## Results
Mean cost per test storm (lower is better).

| Controller                  | Nominal | Extreme | Compound | Sea level rise |
|-----------------------------|--------:|--------:|---------:|---------------:|
| Simple rule                 |    1.54 |  122.66 |    10.65 |           4.21 |
| Tuned forecast rule         |    1.02 |   93.96 |     4.56 |           4.25 |
| DQN                         |    1.79 |  180.00 |    12.96 |           6.49 |
| PPO                         |    0.77 |   83.54 |     3.37 |           1.95 |
| PPO + shield                |    0.86 |   89.33 |     4.19 |           2.02 |
| PPO, shield added at test   |    0.91 |   84.66 |     3.55 |           1.81 |
| Perfect forecast (reference)|    0.36 |   64.07 |     1.45 |           1.12 |

![Comparison](results/scenario_comparison.png)

## Findings
- **PPO had lower mean cost than the tuned rule in all four scenarios:** about 25%
  (nominal), 11% (extreme), 26% (compound) and 54% (sea level rise). The 95%
  bootstrap intervals over test storms exclude zero in all four.
- **PPO also reduced flood damage** (cost without pumping and gate movement):
  43%, 11%, 30% and 70% lower in the same order. On nominal storms, about a third
  of the total saving came from less damage and the rest from operating cost.
- **The compound and sea level rise comparisons favor PPO more than a re-tuned
  rule would.** The rule was tuned on nominal storms only.
- **Unshielded PPO lets far more seawater in:** about 762,000 m³ per nominal storm,
  against 2,800 m³ for the rule. The reward only penalizes water once it causes
  flooding. The shield cut this to about 2,400 m³.
- **The shield has a price.** Shielded PPO cost more than unshielded PPO in every
  scenario, but still less than the tuned rule. Adding the shield only at test time
  did better than training with it in three of four scenarios.
- **DQN had higher mean cost than the tuned rule everywhere.** On nominal storms
  its median cost matched the rule's, but its bad storms were much worse, and
  results on extreme storms varied widely between seeds.
- **A gap remains** to the perfect-forecast reference. Part of it cannot be closed,
  because real controllers do not know the future.

![Learning curves](results/learning_curves.png)

### One hard storm
![Example storm](results/example_storm.png)

PPO is not better in every storm: here it peaks slightly above the flood
threshold, while the rule stays just below it.

## Design sweep
Three gate sizes and three pump sizes, 100 test storms each. The rule was
re-tuned for every design and scenario; PPO was **not** retrained.

- **Nominal storms:** PPO had lower cost in 8 of 9 designs.
- **Sea level rise:** PPO had lower cost in 4 of 9 designs. With the smallest pump,
  the re-tuned rule won at every gate size.
- At the original design (30 m² gate, 20 m³/s pump) under sea level rise, PPO cost
  1.61 and the re-tuned rule 1.88.

This suggests a policy trained on one design does not always transfer to another.
The sweep ignores construction costs.

## Real storm test: Hurricane Harvey (2017)
The controllers trained on synthetic storms were run, without retraining, on
observed Harvey conditions (72 hours from 26 Aug 2017, 23:00 UTC).

| Controller                   | Cost | Flood damage | Flood hours |
|------------------------------|-----:|-------------:|------------:|
| Simple rule                  | 46.7 |         45.0 |        50.0 |
| Tuned forecast rule          | 50.7 |         48.9 |        54.5 |
| DQN                          | 55.7 |         53.9 |        51.7 |
| PPO                          | 49.0 |         47.5 |        49.0 |
| PPO + shield                 | 48.4 |         46.5 |        49.0 |
| Perfect forecast (reference) | 45.8 |         44.3 |        49.0 |

PPO and shielded PPO had lower cost than the tuned rule (about 3% and 5%), but
**the simple rule did better than every learned controller.** This is one storm,
averaged over 50 sets of simulated forecast errors, so it does not rank the
methods in general.

![Harvey](results/harvey.png)

**Data:** river flow from USGS gauge 08073700 (Buffalo Bayou at Piney Point),
sea level from NOAA station 8770613 (Morgans Point), and rain from the Open-Meteo
historical archive.

**Caveats:** river flow was scaled from a peak of 375 to 45 m³/s to fit the small
simulated basin, and was affected by upstream reservoir releases. Rain is a
weather-model reconstruction, not a gauge. Forecasts are simulated. This does not
reproduce Houston's actual flooding.

To rerun, save the three downloads as `data/river.txt`, `data/sea.csv` and
`data/rain.csv`, then run `python real_storm.py`:
- https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites=08073700&parameterCd=00060&startDT=2017-08-24T00:00Z&endDT=2017-08-31T00:00Z
- https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date=20170824&end_date=20170831&station=8770613&product=hourly_height&datum=MSL&units=metric&time_zone=gmt&format=csv&application=web_services
- https://archive-api.open-meteo.com/v1/archive?latitude=29.76&longitude=-95.41&start_date=2017-08-24&end_date=2017-08-31&hourly=precipitation&timezone=GMT&format=csv

## Limitations
- Idealized single-basin hydraulics, not calibrated to any real site.
- Training uses synthetic storms only; one real storm is tested.
- Current gauge readings are noise-free.
- One gate and one pump.
- The shield relies on a noisy forecast, so it is not a safety guarantee.
- Cost combines flood damage and operating cost, with weights I chose.
- Forecast errors are independent from hour to hour.

## Next steps
Test on more real storms, tune the rule per scenario, train across many designs,
add multiple gates, and try constrained RL.

## Run
```
pip install -r requirements.txt
python -m pytest -q
python run_all.py
python evaluate.py
python design_sweep.py
python real_storm.py
```