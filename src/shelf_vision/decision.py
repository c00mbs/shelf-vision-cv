"""Decision-cost analysis: a detector is only useful inside a decision.

Shelf-audit framing. A human auditor is dispatched to a shelf image
when the detector's output looks wrong (no boxes, implausible
coverage); every false positive box also costs a glance, and every
missed product can mean a missed empty facing. We parameterise that
with two costs, in arbitrary units:

- ``fp_cost``: cost of one false-positive box (auditor attention).
- ``fn_cost``: cost of one missed product (unseen stock-out risk).

The ratio fn/fp is what matters, and it is a business choice, not a
measurable constant -- so this module sweeps ratios instead of
asserting one. Costs here are illustrative parameters, never claimed
as measured dollars. On synthetic scenes (known ground truth) the
expected cost per image of each pipeline variant can be computed
exactly; on real photos without box ground truth only the audit-flag
*rate* (workload) can be reported, which is what ``audit_flag`` is for.
"""
from __future__ import annotations


def expected_cost_per_image(tp, fp, fn, images, fp_cost=1.0, fn_cost=5.0):
    """(fp*fp_cost + fn*fn_cost) / images. TPs cost nothing extra."""
    if images <= 0:
        raise ValueError("images must be positive")
    if fp_cost < 0 or fn_cost < 0:
        raise ValueError("costs must be >= 0")
    return (fp * fp_cost + fn * fn_cost) / images


def cost_sweep(variants, ratios=(1.0, 2.0, 5.0, 10.0, 20.0)):
    """variants: {name: (tp, fp, fn, images)}. Returns {ratio: {name: cost}}
    plus the cheapest variant per ratio under key ``best``."""
    table = {}
    for ratio in ratios:
        costs = {name: expected_cost_per_image(tp, fp, fn, images,
                                               fp_cost=1.0, fn_cost=ratio)
                 for name, (tp, fp, fn, images) in variants.items()}
        table[ratio] = {"costs": costs, "best": min(costs, key=costs.get)}
    return table


def audit_flag(boxes, coverage, min_coverage=0.02, max_coverage=0.85):
    """Should a human look at this shelf image?

    Flags the two operationally suspicious outputs: nothing detected
    (empty shelf or detector failure -- indistinguishable without a
    human), and foreground covering almost the whole frame (merged
    mass / lighting failure). Thresholds are stated parameters, chosen
    a priori, not tuned on the real sample they are applied to.
    """
    if not boxes:
        return True
    return coverage < min_coverage or coverage > max_coverage
