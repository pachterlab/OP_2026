"""Console entry points for the top-level PING scripts."""

from __future__ import annotations


def fit_main() -> None:
    from ping.fit import main

    main()


def predict_main() -> None:
    from ping.predict import main

    main()


def nmf_rank_main() -> None:
    from ping.nmf_rank import main

    main()


def annotate_main() -> None:
    from ping.annotate import main

    main()
