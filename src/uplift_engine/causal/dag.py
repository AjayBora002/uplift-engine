from pgmpy.base import DAG


def campaign_dag() -> DAG:
    """
    Assumed causal graph:

    features -> treatment
    features -> outcome
    treatment -> outcome

    In a randomized experiment, treatment assignment should not depend on
    observed customer features.
    """
    return DAG(
        ebunch=[
            ("features", "treatment"),
            ("features", "outcome"),
            ("treatment", "outcome"),
        ]
    )