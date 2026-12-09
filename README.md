# Paper Presentation: Predicting Top Misinformation Spreaders

Group presentation for the **Social Networks** course in the MSc in Artificial Intelligence at the University of Bologna (2026).

We presented and discussed the paper:

> E. Verdolotti, L. Luceri, S. Giordano. *Predicting, evaluating, and explaining top misinformation spreaders via archetypal user behavior.* Online Social Networks and Media 50 (2025) 100336. [doi:10.1016/j.osnem.2025.100336](https://doi.org/10.1016/j.osnem.2025.100336) (open access, CC BY 4.0)

**Presenters:** Sara Tajernia, Fateme Valipourpasha, Mohammad Choupan, Mahdiye Ebrahimpour, Mohsen Mohammadian

## What the paper does

The question is whether an account's past behaviour on a platform is enough to tell, before content goes viral, which users are likely to become the main spreaders of misinformation.

- **Data**: two COVID-19 Twitter datasets (VaccinItaly and a multilingual one), where every shared link is labelled by the credibility of its source domain (NewsGuard score ≤ 39 means low credibility).
- **Three behavioural archetypes**: *amplifiers* (who mostly reshare others' low-credibility posts), *coordinated accounts* (who reshare in sync with others), and *super-spreaders* (whose own posts get reshared a lot).
- **Ranking scores** for each archetype, such as repost count, Early Reposter index, co-reshare network centrality, influence score and h-index, plus new time-aware versions, and a Random Forest that combines all of them.
- **Evaluation** by "dismantling" the future reshare network: removing the top-ranked users and measuring how much misinformation spread is prevented (Quality@k, nDCG@k).
- **Explanation** with SHAP values, showing which archetype drives each user's rank.

## Files

- `presentation.pptx` / `presentation.pdf`: our slides
- `Predicting, evaluating.pdf`: the original paper
