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